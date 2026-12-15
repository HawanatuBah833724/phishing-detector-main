"""
Train and evaluate URL-only phishing classifiers on the PhiUSIIL dataset.

The raw, deduplicated URLs are split before augmentation. Only the training
partition is augmented; every reported test metric uses untouched URLs.

Usage:
    python train_model.py --csv path/to/PhiUSIIL_Phishing_URL_Dataset.csv
"""

import argparse
import csv
import random
import time
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from feature_extractor import FEATURE_NAMES, extract_features_vector
from holistic import compute_holistic

ROOT_SLASH_PROB = 0.30
PATH_POOL = [
    "/index.html", "/about", "/about-us", "/contact", "/contact-us",
    "/login", "/signin", "/account", "/products", "/product/12345",
    "/blog", "/blog/2024/03/article-title", "/search?q=example+query",
    "/news/latest-headlines", "/support", "/help", "/careers", "/en/home",
    "/category/electronics", "/user/profile", "/cart", "/checkout",
    "/api/v1/users", "/docs/getting-started", "/pricing", "/faq",
    "/terms", "/privacy-policy", "/2024/03/15/breaking-news",
    "/watch?v=dQw4w9WgXcQ", "/videos/123456", "/store/item?id=42",
    "/wiki/Main_Page", "/settings", "/dashboard", "/download",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
CHALLENGE_PER_CLASS = 20
CLASS_NAMES = {0: "phishing", 1: "legitimate"}


LONG_PATH_PROB = 0.35
_WORDS = [
    "news", "article", "product", "blog", "guide", "how", "to", "best", "review",
    "world", "technology", "business", "support", "docs", "help", "category",
    "update", "release", "notes", "summary", "report", "annual", "global", "policy",
]
_QUERY_KEYS = ["utm_source", "utm_medium", "utm_campaign", "ref", "id", "q", "page", "lang", "sort", "t"]


def _long_realistic_path(rng: random.Random) -> str:
    """Long, ordinary-looking path/query, like real article, product and search URLs.

    Without examples like these the model learns that any long path means
    phishing, because every legitimate URL in the raw dataset is a bare domain.
    """
    segments = []
    for _ in range(rng.randint(2, 6)):
        kind = rng.random()
        if kind < 0.5:
            segments.append("-".join(rng.choices(_WORDS, k=rng.randint(2, 7))))
        elif kind < 0.7:
            segments.append(str(rng.randint(1000, 99999999)))
        elif kind < 0.85:
            segments.append("".join(rng.choices("abcdef0123456789", k=rng.randint(8, 24))))
        else:
            segments.append(rng.choice(_WORDS))
    path = "/" + "/".join(segments)
    if rng.random() < 0.4:
        path += rng.choice([".html", ".php", ".aspx", ""])
    if rng.random() < 0.5:
        params = [f"{rng.choice(_QUERY_KEYS)}={rng.choice(_WORDS)}{rng.randint(0, 999)}"
                  for _ in range(rng.randint(1, 5))]
        path += "?" + "&".join(params)
    return path


def _pick_path(rng: random.Random) -> str:
    roll = rng.random()
    if roll < ROOT_SLASH_PROB:
        return "/"
    if roll < ROOT_SLASH_PROB + LONG_PATH_PROB:
        return _long_realistic_path(rng)
    return rng.choice(PATH_POOL)


def augment_legitimate_urls(
    df: pd.DataFrame,
    path_frac: float = 0.5,
    strip_www_frac: float = 0.45,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Augment only training examples to reduce the dataset's URL shortcuts."""
    rng = random.Random(seed)
    df = df.copy()
    legit_idx = list(df.index[df["label"] == 1])

    strip_idx = set(rng.sample(legit_idx, int(len(legit_idx) * strip_www_frac)))
    path_idx = set(rng.sample(legit_idx, int(len(legit_idx) * path_frac)))

    for idx in legit_idx:
        url = str(df.at[idx, "URL"])
        if idx in strip_idx:
            url = url.replace("://www.", "://", 1)
        if idx in path_idx:
            url = url + _pick_path(rng)
        df.at[idx, "URL"] = url
    return df


def build_feature_matrix(urls: pd.Series) -> np.ndarray:
    return np.asarray(
        [extract_features_vector(url) for url in urls],
        dtype=float,
    )


def evaluate_model(model, X_train, y_train, X_test, y_test) -> dict:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "model": model,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "classes": {
            CLASS_NAMES[label]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate([0, 1])
        },
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support)),
        "predictions": y_pred,
        "probability_legitimate": y_proba,
    }


def make_model_factories() -> dict:
    return {
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            class_weight="balanced_subsample",
        ),
        "Logistic Regression": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        "Decision Tree": lambda: DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced",
        ),
    }


def evaluate_holistic_scenarios() -> list:
    """Exercise the aggregation layer with controlled, illustrative inputs."""
    cases = [
        {
            "name": "All sources available; low risk",
            "ml": 0.10,
            "typosquat": False,
            "vt": {
                "available": True, "status": "completed", "malicious": 0,
                "suspicious": 0, "harmless": 70, "undetected": 0,
                "total_engines": 70, "flagged": 0,
            },
            "whois": {"available": True, "domain_age_days": 4000},
            "dns": {"available": True, "resolves": True},
            "expected": "legitimate",
        },
        {
            "name": "Only ML available; elevated risk",
            "ml": 0.80,
            "typosquat": False,
            "vt": {"available": False},
            "whois": {"available": False},
            "dns": {"available": False},
            "expected": "phishing",
        },
        {
            "name": "Three malicious VT engines trigger escalation",
            "ml": 0.20,
            "typosquat": False,
            "vt": {
                "available": True, "status": "completed", "malicious": 3,
                "suspicious": 0, "harmless": 27, "undetected": 0,
                "total_engines": 30, "flagged": 3,
            },
            "whois": {"available": True, "domain_age_days": 4000},
            "dns": {"available": True, "resolves": True},
            "expected": "phishing",
        },
        {
            "name": "Unavailable enrichment is excluded",
            "ml": 0.40,
            "typosquat": False,
            "vt": {"available": False},
            "whois": {"available": True, "domain_age_days": 4000},
            "dns": {"available": False},
            "expected": "legitimate",
        },
        {
            "name": "Typosquat rule triggers escalation",
            "ml": 0.10,
            "typosquat": True,
            "vt": {"available": False},
            "whois": {"available": False},
            "dns": {"available": False},
            "expected": "phishing",
        },
    ]

    results = []
    for case in cases:
        score = compute_holistic(
            ml_proba_phish=case["ml"],
            typosquat_suspected=case["typosquat"],
            vt_info=case["vt"],
            whois_info=case["whois"],
            dns_info=case["dns"],
        )
        results.append({
            "name": case["name"],
            "expected": case["expected"],
            "actual": score["label"],
            "score": score["score"],
            "sources_used": score["sources_used"],
            "overrides": score["overrides"],
            "passed": score["label"] == case["expected"],
        })
    return results


def _format_class_metrics(results: dict) -> str:
    rows = []
    for name in ("phishing", "legitimate"):
        metrics = results["classes"][name]
        rows.append(
            f"| {name} | {metrics['precision']:.4f} | {metrics['recall']:.4f} "
            f"| {metrics['f1']:.4f} | {metrics['support']:,} |"
        )
    return "\n".join(rows)


def write_report(
    report_path: Path,
    dataset_path: Path,
    original_shape: tuple,
    rows_before_dropna: int,
    rows_after_dropna: int,
    duplicate_rows: int,
    legit_stats: dict,
    train_count: int,
    test_count: int,
    train_label_counts: dict,
    test_label_counts: dict,
    results: dict,
    rf_importances: list,
    challenge_count: int,
    challenge_correct: int,
    challenge_confusion: list,
    challenge_path: Path,
    holistic_cases: list,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    model_names = list(results)
    lines = [
        "# PhishGuard Training and Evaluation",
        "",
        f"Run date: {pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Dataset audit",
        "",
        "Loaded the UCI PhiUSIIL CSV with pandas. The source CSV had "
        f"**{original_shape[0]:,} rows and {original_shape[1]} columns**. "
        "UCI describes 54 features; the CSV has those 54 non-target features "
        "plus `FILENAME` and `label` (56 total columns).",
        "",
        f"- Rows before dropping missing URL/label values: {rows_before_dropna:,}",
        f"- Rows after dropping missing URL/label values: {rows_after_dropna:,}",
        f"- Exact duplicate URL rows removed before splitting: {duplicate_rows:,}",
        f"- Legitimate (`label=1`) rows checked: {legit_stats['count']:,}",
        f"- Legitimate URLs starting with `http(s)://www.`: "
        f"{legit_stats['www_percent']:.2f}%",
        f"- Legitimate URLs with an empty parsed path: "
        f"{legit_stats['empty_path_percent']:.2f}%",
        f"- Legitimate URLs with only `/` as path: "
        f"{legit_stats['root_slash_percent']:.2f}%",
        f"- Legitimate URLs with a non-root path: "
        f"{legit_stats['other_path_percent']:.2f}%",
        "",
        "The raw legitimate URLs in this dataset all start with `www.` and "
        "have an empty path. The path/`www` augmentation is therefore "
        "applied **only to the training partition**; the test URLs remain "
        "unchanged. This addresses those dataset artifacts for training, "
        "but does not make the test set an external or future-time sample.",
        "",
        "## Protocol",
        "",
        f"- Data source: UCI PhiUSIIL CSV at `{dataset_path.name}`.",
        "- Label convention: 0 = phishing; 1 = legitimate.",
        f"- Exact URL duplicates are dropped before the split; {rows_after_dropna - duplicate_rows:,} unique labeled rows remain.",
        f"- Stratified split: {train_count:,} train / {test_count:,} test "
        f"({TEST_SIZE:.0%} test), random_state={RANDOM_STATE}.",
        "- URL feature vectors are built from the same raw URL-only extractor "
        "used by the app. No page content or live destination requests are used.",
        "- Logistic Regression is standardized; Decision Tree and Random "
        "Forest use their stated defaults/configuration in `train_model.py`.",
        "- All models use the same split, with training-only URL augmentation. "
        "Precision/recall/F1 and confusion matrices use test rows unchanged.",
        "",
        "Class counts after split:",
        "",
        f"- Train: phishing {train_label_counts[0]:,}; legitimate {train_label_counts[1]:,}.",
        f"- Test: phishing {test_label_counts[0]:,}; legitimate {test_label_counts[1]:,}.",
        "",
        "## Model comparison",
        "",
        "| Model | Accuracy | ROC AUC | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in model_names:
        metric = results[name]
        lines.append(
            f"| {name} | {metric['accuracy']:.4f} | {metric['roc_auc']:.4f} "
            f"| {metric['macro_f1']:.4f} | {metric['weighted_f1']:.4f} |"
        )

    lines.extend(["", "Per-class test metrics:", ""])
    for name in model_names:
        metric = results[name]
        lines.extend([
            f"### {name}",
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
            _format_class_metrics(metric),
            "",
            "Confusion matrix (rows = actual, columns = predicted; order "
            "`[phishing, legitimate]`):",
            "",
            "```text",
            str(metric["confusion_matrix"]),
            "```",
            "",
        ])

    lines.extend([
        "## IsHTTPS ablation",
        "",
        "The Random Forest was retrained on the same split and same augmented "
        "training URLs after removing only `IsHTTPS`. This is an ablation, "
        "not a causal claim about HTTPS or a feature-selection procedure.",
        "",
        f"- Full-feature Random Forest accuracy: {results['Random Forest']['accuracy']:.4f}; "
        f"ROC AUC: {results['Random Forest']['roc_auc']:.4f}.",
        f"- Without `IsHTTPS` accuracy: {results['Random Forest without IsHTTPS']['accuracy']:.4f}; "
        f"ROC AUC: {results['Random Forest without IsHTTPS']['roc_auc']:.4f}.",
        "",
        "Random Forest feature importances (full feature model):",
        "",
        "| Rank | Feature | Importance |",
        "|---:|---|---:|",
    ])
    for rank, (name, importance) in enumerate(rf_importances[:10], 1):
        lines.append(f"| {rank} | `{name}` | {importance:.4f} |")

    lines.extend([
        "",
        "## Small unseen raw-URL challenge sample",
        "",
        f"A deterministic stratified sample of {challenge_count} URLs "
        f"({CHALLENGE_PER_CLASS} per class) was drawn from the untouched "
        "held-out test partition. Exact URL strings were removed from the "
        "training partition before fitting, and the sampled predictions "
        f"are recorded in `{challenge_path.name}`. These are real URL strings "
        "from the UCI dataset, but this sample is nested in the same source "
        "and split as the main test results; it is **not** a newly collected "
        "external or time-separated benchmark. A fresh labeled external set "
        "is still needed to support real-world generalization claims.",
        "",
        f"- Challenge sample correct: {challenge_correct}/{challenge_count} "
        f"({challenge_correct / challenge_count:.2%}).",
        "- Challenge confusion matrix (rows = actual, columns = predicted; "
        "order `[phishing, legitimate]`):",
        "",
        "```text",
        str(challenge_confusion),
        "```",
        "",
        "## Holistic scoring behavior checks",
        "",
        "The holistic layer combines fixed source weights (ML 55%, VirusTotal "
        "30%, WHOIS 10%, DNS 5%), renormalizes available sources, and has "
        "escalation overrides. There is no labeled historical scan dataset "
        "to validate those weights as predictive. The following controlled "
        "scenarios check implementation behavior only; they are not a "
        "holistic accuracy estimate or empirical validation.",
        "",
        "| Scenario | Expected | Result | Score | Sources used | Check |",
        "|---|---|---|---:|---|---|",
    ])
    for case in holistic_cases:
        lines.append(
            f"| {case['name']} | {case['expected']} | {case['actual']} "
            f"| {case['score']:.2f}% | {', '.join(case['sources_used']) or 'none'} "
            f"| {'PASS' if case['passed'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "## Scope and limitations",
        "",
        "`/api/scan` computes lexical features from the submitted string and "
        "does not fetch the destination. That claim does **not** apply to "
        "`/api/enrich`: it performs DNS lookups, WHOIS requests, and VirusTotal "
        "API calls; the VirusTotal helper submits a URL when no report exists. "
        "Those actions disclose the queried domain/URL to the relevant "
        "infrastructure. The browser also triggers enrichment separately from "
        "the instant model scan.",
        "",
        "This evaluation does not establish safety, calibration, or "
        "performance on current phishing campaigns. Metrics describe the "
        "specified random, source-dataset split only. Future evaluation "
        "should use a time-separated, externally labeled URL set and "
        "validated holistic outcomes.",
        "",
        "Dataset citation: Prasad, A. & Chandra, S. (2024). *PhiUSIIL "
        "Phishing URL (Website)*. UCI Machine Learning Repository. "
        "https://doi.org/10.1016/j.cose.2023.103545. CC BY 4.0.",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to PhiUSIIL CSV")
    parser.add_argument("--out", default="model/phishing_model.pkl")
    parser.add_argument("--report", default="docs/TRAINING_EVALUATION.md")
    parser.add_argument("--challenge-out", default="docs/UNSEEN_URL_EVALUATION.csv")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    report_path = Path(args.report)
    challenge_path = Path(args.challenge_out)
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    original_shape = df.shape
    rows_before_dropna = len(df)
    df = df.dropna(subset=["URL", "label"]).copy()
    rows_after_dropna = len(df)
    df["URL"] = df["URL"].astype(str)
    df["label"] = df["label"].astype(int)
    legit_urls = df.loc[df["label"] == 1, "URL"]
    paths = legit_urls.map(
        lambda url: urlparse(url if "://" in url else "http://" + url).path
    )
    legit_stats = {
        "count": len(legit_urls),
        "www_percent": float(legit_urls.str.match(
            r"^https?://www\.", case=False
        ).mean() * 100),
        "empty_path_percent": float(paths.eq("").mean() * 100),
        "root_slash_percent": float(paths.eq("/").mean() * 100),
        "other_path_percent": float((~paths.isin(["", "/"])).mean() * 100),
    }

    duplicate_rows = int(df.duplicated("URL").sum())
    df = df.drop_duplicates("URL", keep="first").reset_index(drop=True)
    print(f"  {rows_after_dropna:,} usable rows; {original_shape[1]} columns")
    print(f"  removed {duplicate_rows:,} duplicate URL rows")

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    train_df = augment_legitimate_urls(train_df)

    train_urls = set(train_df["URL"])
    test_urls = set(test_df["URL"])
    overlap = train_urls.intersection(test_urls)
    if overlap:
        raise ValueError(f"Found {len(overlap)} exact URL(s) in both partitions.")

    print("Extracting URL features ...")
    started = time.time()
    X_train = build_feature_matrix(train_df["URL"])
    y_train = train_df["label"].to_numpy()
    X_test = build_feature_matrix(test_df["URL"])
    y_test = test_df["label"].to_numpy()
    print(
        f"  done in {time.time() - started:.1f}s; "
        f"train={X_train.shape}, test={X_test.shape}"
    )

    results = {}
    factories = make_model_factories()
    for name, factory in factories.items():
        print(f"Training {name} ...")
        started = time.time()
        results[name] = evaluate_model(
            factory(), X_train, y_train, X_test, y_test
        )
        print(
            f"  {time.time() - started:.1f}s; "
            f"accuracy={results[name]['accuracy']:.4f}; "
            f"ROC AUC={results[name]['roc_auc']:.4f}"
        )

    https_index = FEATURE_NAMES.index("IsHTTPS")
    print("Training Random Forest without IsHTTPS ...")
    ablation_result = evaluate_model(
        make_model_factories()["Random Forest"](),
        np.delete(X_train, https_index, axis=1),
        y_train,
        np.delete(X_test, https_index, axis=1),
        y_test,
    )
    results["Random Forest without IsHTTPS"] = ablation_result
    print(
        f"  accuracy={ablation_result['accuracy']:.4f}; "
        f"ROC AUC={ablation_result['roc_auc']:.4f}"
    )

    rf = results["Random Forest"]["model"]
    rf_importances = sorted(
        zip(FEATURE_NAMES, rf.feature_importances_),
        key=lambda item: -item[1],
    )

    challenge_parts = []
    for label in (0, 1):
        class_rows = test_df.loc[test_df["label"] == label]
        if len(class_rows) < CHALLENGE_PER_CLASS:
            raise ValueError(
                f"Not enough test rows for class {label} challenge sample."
            )
        challenge_parts.append(
            class_rows.sample(
                n=CHALLENGE_PER_CLASS,
                random_state=RANDOM_STATE,
            )
        )
    challenge_df = pd.concat(challenge_parts).sample(
        frac=1, random_state=RANDOM_STATE
    )
    challenge_indexes = challenge_df.index.to_numpy()
    challenge_urls = challenge_df["URL"].tolist()
    challenge_truth = challenge_df["label"].to_numpy()
    X_challenge = build_feature_matrix(challenge_df["URL"])
    challenge_prediction = rf.predict(X_challenge)
    challenge_probability = rf.predict_proba(X_challenge)[:, 1]
    challenge_correct = int((challenge_prediction == challenge_truth).sum())
    challenge_confusion = confusion_matrix(
        challenge_truth, challenge_prediction, labels=[0, 1]
    ).tolist()
    challenge_path.parent.mkdir(parents=True, exist_ok=True)
    with challenge_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "url", "true_label", "predicted_label",
            "probability_legitimate", "correct",
        ])
        for i, row_index in enumerate(challenge_indexes):
            true_label = int(test_df.loc[row_index, "label"])
            writer.writerow([
                challenge_urls[i],
                CLASS_NAMES[true_label],
                CLASS_NAMES[int(challenge_prediction[i])],
                f"{challenge_probability[i]:.6f}",
                bool(challenge_prediction[i] == true_label),
            ])

    holistic_cases = evaluate_holistic_scenarios()
    if not all(case["passed"] for case in holistic_cases):
        raise RuntimeError("One or more holistic scoring behavior checks failed.")

    report_metrics = {
        name: {
            key: value
            for key, value in metric.items()
            if key not in {"model", "predictions", "probability_legitimate"}
        }
        for name, metric in results.items()
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(
        report_path=report_path,
        dataset_path=csv_path,
        original_shape=original_shape,
        rows_before_dropna=rows_before_dropna,
        rows_after_dropna=rows_after_dropna,
        duplicate_rows=duplicate_rows,
        legit_stats=legit_stats,
        train_count=len(train_df),
        test_count=len(test_df),
        train_label_counts={
            label: int((y_train == label).sum()) for label in (0, 1)
        },
        test_label_counts={
            label: int((y_test == label).sum()) for label in (0, 1)
        },
        results=results,
        rf_importances=rf_importances,
        challenge_count=len(challenge_df),
        challenge_correct=challenge_correct,
        challenge_confusion=challenge_confusion,
        challenge_path=challenge_path,
        holistic_cases=holistic_cases,
    )

    print("Retraining deployable Random Forest on all deduplicated data ...")
    full_df = augment_legitimate_urls(df.reset_index(drop=True))
    X_full = build_feature_matrix(full_df["URL"])
    y_full = full_df["label"].to_numpy()
    deploy_model = make_model_factories()["Random Forest"]()
    deploy_model.fit(X_full, y_full)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": deploy_model,
            "feature_names": FEATURE_NAMES,
            "accuracy": results["Random Forest"]["accuracy"],
            "roc_auc": results["Random Forest"]["roc_auc"],
            "evaluation": report_metrics,
            "evaluation_protocol": {
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "training_augmentation_only": True,
                "duplicate_url_rows_removed": duplicate_rows,
            },
        },
        output_path,
    )

    print(f"\nReport saved to {report_path}")
    print(f"Challenge predictions saved to {challenge_path}")
    print(f"Full-data Random Forest saved to {output_path}")


if __name__ == "__main__":
    main()
