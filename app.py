"""
PhishGuard — Phishing URL Scanner
Flask web app that scores a URL as legitimate or phishing using a
RandomForest model trained on the PhiUSIIL Phishing URL dataset.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from feature_extractor import FEATURE_NAMES, extract_features, extract_features_detail, is_local_address, is_valid_url, origin_only
from enrichment import get_virustotal_report, get_whois_info, get_dns_info
from holistic import compute_holistic

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("phishguard")

# --------------------------------------------------------------------------- #
# Configuration (all values can be overridden through environment variables)  #
# --------------------------------------------------------------------------- #
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "model", "phishing_model.pkl")
MAX_URL_LENGTH = 2048
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "5000"))
DEBUG = os.getenv("FLASK_DEBUG", "0") == "1"

# How much the path/query part of a URL may move the model's score (0 to 1).
# The bundled model was trained on data where legitimate URLs never had long
# paths, so it treats "long path" as "phishing". Scoring mainly on the host and
# letting the path nudge the result avoids that. Set to 1.0 after retraining
# with the improved augmentation in train_model.py.
PATH_WEIGHT = float(os.getenv("PATH_WEIGHT", "0.2"))

# Read from the environment / .env file, never hardcoded in source control.
VIRUSTOTAL_API_KEY = os.getenv("VIRUSTOTAL_API_KEY", "").strip()

app = Flask(__name__)

try:
    _bundle = joblib.load(MODEL_PATH)
except (TypeError, AttributeError, ModuleNotFoundError, ImportError, ValueError) as exc:
    import sklearn

    raise SystemExit(
        "\nCould not load the saved model with scikit-learn "
        f"{sklearn.__version__} ({exc.__class__.__name__}: {exc}).\n"
        "Saved models only load with the scikit-learn version that created them. Fix:\n"
        "    python -m pip install -r requirements.txt\n"
        "or retrain the model with your installed version:\n"
        "    python train_model.py --csv path/to/PhiUSIIL_Phishing_URL_Dataset.csv\n"
    ) from exc
MODEL = _bundle["model"]
TRAIN_ACCURACY = _bundle.get("accuracy")
TRAIN_AUC = _bundle.get("roc_auc")

# Human-readable descriptions for the signal breakdown panel shown in the UI
SIGNAL_DEFS = [
    ("IsHTTPS", "Uses HTTPS", lambda v: "Yes" if v else "No", lambda v: v == 0),
    ("IsDomainIP", "Domain is a raw IP address", lambda v: "Yes" if v else "No", lambda v: v == 1),
    ("HasAtSymbol", "Contains '@' symbol", lambda v: "Yes" if v else "No", lambda v: v == 1),
    ("HasObfuscation", "Contains %-encoded characters", lambda v: "Yes" if v else "No", lambda v: v == 1),
    ("IsShortenedURL", "Uses a known URL shortener", lambda v: "Yes" if v else "No", lambda v: v == 1),
    ("HasSuspiciousWords", "Contains suspicious keywords", lambda v: "Yes" if v else "No", lambda v: v == 1),
    ("NoOfSubDomain", "Number of subdomains", lambda v: str(v), lambda v: v >= 3),
    ("URLLength", "URL length (characters)", lambda v: str(v), lambda v: v >= 250),
    ("HasPort", "Explicit port in URL", lambda v: "Yes" if v else "No", lambda v: v == 1),
    ("IsTyposquatSuspected", "Looks like a brand lookalike (typosquat)", lambda v: "Yes" if v else "No", lambda v: v == 1),
]


def build_signal_breakdown(feats: dict):
    signals = []
    for key, label, fmt, is_risky in SIGNAL_DEFS:
        value = feats[key]
        signals.append(
            {
                "label": label,
                "value": fmt(value),
                "risky": bool(is_risky(value)),
            }
        )
    return signals


def _phishing_probability(url: str) -> float:
    vector = np.array([[extract_features(url)[name] for name in FEATURE_NAMES]], dtype=float)
    return 1.0 - float(MODEL.predict_proba(vector)[0][1])


def blended_phishing_probability(url: str) -> float:
    """Model score driven mostly by the host, with the path allowed a limited say."""
    host_score = _phishing_probability(origin_only(url))
    full_score = _phishing_probability(url)
    return host_score + PATH_WEIGHT * (full_score - host_score)


def predict_url(url: str):
    feats = extract_features_detail(url)
    proba_phish = blended_phishing_probability(url)
    proba_legit = 1.0 - proba_phish

    # Safety net: typosquatting a well-known brand (e.g. "g00gle.com",
    # "paypa1.com") is a near-certain phishing signal, but it's rare in the
    # training data, so the ML model alone sometimes under-weights it. Floor
    # the phishing probability rather than relying purely on the learned
    # weight for this specific, high-precision rule.
    if feats.get("IsTyposquatSuspected") and not feats.get("IsBrandExactMatch"):
        proba_phish = max(proba_phish, 0.93)
        proba_legit = 1.0 - proba_phish

    label = "legitimate" if proba_legit >= 0.5 else "phishing"

    return {
        "url": url,
        "label": label,
        "probability_legitimate": round(proba_legit * 100, 2),
        "probability_phishing": round(proba_phish * 100, 2),
        "domain": feats["_domain"],
        "tld": feats["_tld"],
        "matched_suspicious_words": feats["_matched_suspicious_words"],
        "signals": build_signal_breakdown(feats),
    }


def read_url_from_request():
    """Return (url, error_response). Exactly one of the two is None."""
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    if len(url) > MAX_URL_LENGTH:
        return None, (jsonify({"error": f"URL is too long (max {MAX_URL_LENGTH} characters).", "code": "invalid_url"}), 400)
    if is_local_address(url):
        return None, (jsonify({"error": "That's a local address (your own computer or network), so it can't be scanned. Please enter a public URL.", "code": "local_address"}), 400)
    if not is_valid_url(url):
        return None, (jsonify({"error": "Please enter a valid URL, for example https://example.com", "code": "invalid_url"}), 400)
    return url, None


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "style-src 'self' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "script-src 'self'; "
        "frame-ancestors 'none'",
    )
    return response


@app.route("/")
def index():
    return render_template(
        "index.html",
        accuracy=round((TRAIN_ACCURACY or 0) * 100, 2),
        auc=round((TRAIN_AUC or 0) * 100, 2),
        vt_configured=bool(VIRUSTOTAL_API_KEY),
    )


@app.route("/api/scan", methods=["POST"])
def api_scan():
    url, error = read_url_from_request()
    if error:
        return error

    try:
        result = predict_url(url)
    except Exception:  # noqa: BLE001
        logger.exception("Scan failed for %r", url)
        return jsonify({"error": "We couldn't analyze that URL. Check that it is a valid link."}), 400

    return jsonify(result)


@app.route("/api/enrich", methods=["POST"])
def api_enrich():
    """VirusTotal + WHOIS + DNS, run alongside (not inside) the ML scan.

    Kept as a separate endpoint so the fast ML verdict from /api/scan is
    never delayed by these slower, third-party lookups. Model logic is
    untouched -- this is purely additional context for the UI.
    """
    url, error = read_url_from_request()
    if error:
        return error

    try:
        feats = extract_features_detail(url)
        ml_result = predict_url(url)
    except Exception:  # noqa: BLE001
        logger.exception("Enrichment failed for %r", url)
        return jsonify({"error": "We couldn't analyze that URL. Check that it is a valid link."}), 400

    domain = feats["_domain"]

    with ThreadPoolExecutor(max_workers=3) as ex:
        vt_future = ex.submit(get_virustotal_report, url, VIRUSTOTAL_API_KEY)
        whois_future = ex.submit(get_whois_info, domain)
        dns_future = ex.submit(get_dns_info, domain)
        virustotal = vt_future.result()
        whois_info = whois_future.result()
        dns_info = dns_future.result()

    holistic = compute_holistic(
        ml_proba_phish=ml_result["probability_phishing"] / 100.0,
        typosquat_suspected=bool(feats.get("IsTyposquatSuspected")) and not bool(feats.get("IsBrandExactMatch")),
        vt_info=virustotal,
        whois_info=whois_info,
        dns_info=dns_info,
    )

    return jsonify(
        {
            "url": url,
            "domain": domain,
            "ml": ml_result,
            "virustotal": virustotal,
            "whois": whois_info,
            "dns": dns_info,
            "holistic": holistic,
        }
    )


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=DEBUG, host=HOST, port=PORT)
