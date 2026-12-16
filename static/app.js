/**
 * PhishGuard front end.
 *
 * Flow: POST /api/scan for the instant model verdict, then POST /api/enrich
 * for VirusTotal / WHOIS / DNS. Server-provided text is only ever inserted
 * with textContent, never innerHTML.
 */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const RING_LENGTH = 364.42;       // 2 * PI * r (r = 58)
  const MIN_SCAN_MS = 500;
  const HISTORY_LIMIT = 8;

  const ui = {
    form: $('scan-form'), input: $('url-input'), button: $('scan-btn'),
    buttonLabel: $('scan-btn').querySelector('.btn-label'), examples: $('examples'),
    clearBtn: $('clear-btn'), formError: $('form-error'),
    historyList: $('history-log'), historyEmpty: $('history-empty'), historyCount: $('history-count'),
    zone: $('result-zone'), loading: $('radar-panel'), error: $('error-panel'), errorText: $('error-text'),
    grid: $('results-grid'), scoreCard: $('score-card'), banner: $('banner'),
    ringFg: $('ring-fg'), ringValue: $('ring-value'), ringWrap: $('risk-ring-wrap'),
    verdict: $('verdict-label'), confidence: $('verdict-confidence'),
    bannerTitle: $('banner-title'), metaUrl: $('meta-url'), metaDomain: $('meta-domain'), metaTld: $('meta-tld'),
    rescan: $('rescan-btn'), copy: $('copy-btn'), vtLink: $('vt-link'),
    detection: $('detection-body'), override: $('holistic-override'),
    details: $('details-body'), signals: $('signal-log'),
  };

  const ICONS = {
    check: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
    alert: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 6v7M12 18h.01"/></svg>',
  };

  /** Everything the result view renders from. Reset on each scan. */
  let state = { url: '', scan: null, enrich: null, enrichFailed: false };
  let currentScan = 0;

  // ---------------------------------------------------------------- helpers

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }
  const pill = (tone, text) => el('span', 'pill ' + tone, text);
  const loadingPill = () => el('span', 'pill loading');
  const yesNo = (value, badWhenYes) => {
    const yes = Boolean(value);
    return el('span', (yes === badWhenYes) ? 't-bad' : 't-ok', yes ? 'Yes' : 'No');
  };

  function chips(values, limit) {
    const row = el('div', 'chip-row');
    values.slice(0, limit || 6).forEach((v) => row.appendChild(el('span', 'chip mono', v)));
    return row;
  }

  function toneForRisk(pct) { return pct >= 50 ? 'bad' : pct >= 30 ? 'warn' : 'ok'; }

  function formatDate(iso) {
    if (!iso) return null;
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? String(iso)
      : d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
  }

  function formatAge(days) {
    if (days === null || days === undefined || days < 0) return null;
    if (days < 30) return `${days} day${days === 1 ? '' : 's'}`;
    if (days < 365) { const m = Math.floor(days / 30); return `about ${m} month${m === 1 ? '' : 's'}`; }
    const y = Math.floor(days / 365); return `about ${y} year${y === 1 ? '' : 's'}`;
  }

  // ------------------------------------------------------------------- tabs

  function initTabs(root) {
    const tabs = Array.from(root.querySelectorAll('[role="tab"]'));
    function select(tab) {
      tabs.forEach((t) => {
        const on = t === tab;
        t.classList.toggle('is-active', on);
        t.setAttribute('aria-selected', String(on));
        t.tabIndex = on ? 0 : -1;
        $(t.getAttribute('aria-controls')).hidden = !on;
      });
    }
    tabs.forEach((tab, i) => {
      tab.addEventListener('click', () => select(tab));
      tab.addEventListener('keydown', (e) => {
        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
        const next = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
        select(next); next.focus();
      });
    });
    return select;
  }
  const selectHeroTab = initTabs($('hero-tabs'));
  initTabs($('result-tabs'));

  // ------------------------------------------------------------- view state

  const INVALID_URL_MESSAGE = 'Please enter a valid URL, for example https://example.com';

  function showFormError(message) {
    ui.formError.textContent = message;
    ui.formError.hidden = false;
    ui.input.setAttribute('aria-invalid', 'true');
  }

  function clearFormError() {
    ui.formError.hidden = true;
    ui.input.removeAttribute('aria-invalid');
  }

  function updateClearButton() {
    ui.clearBtn.hidden = ui.input.value.length === 0;
  }

  function setInputValue(value) {
    ui.input.value = value;
    updateClearButton();
    clearFormError();
  }

  function setBusy(busy) {
    ui.button.disabled = busy;
    ui.buttonLabel.textContent = busy ? 'Scanning…' : 'Scan URL';
    ui.zone.setAttribute('aria-busy', String(busy));
  }

  function showLoading() {
    ui.zone.hidden = false; ui.loading.hidden = false; ui.error.hidden = true; ui.grid.hidden = true;
  }

  function showError(message) {
    ui.loading.hidden = true; ui.grid.hidden = true;
    ui.errorText.textContent = message; ui.error.hidden = false;
  }

  // ------------------------------------------------------------ result view

  function renderHeader() {
    const s = state.scan;
    const isLegit = s.label === 'legitimate';
    const risk = Math.round(s.probability_phishing);
    const tone = toneForRisk(risk);
    const confidence = isLegit ? s.probability_legitimate : s.probability_phishing;

    ui.scoreCard.dataset.tone = tone;
    ui.banner.dataset.tone = tone;
    ui.ringValue.textContent = String(risk);
    ui.ringWrap.setAttribute('aria-label', `Risk score ${risk} out of 100`);
    ui.ringFg.style.strokeDashoffset = String(RING_LENGTH);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      ui.ringFg.style.strokeDashoffset = String(RING_LENGTH * (1 - Math.min(Math.max(risk, 0), 100) / 100));
    }));

    ui.verdict.textContent = isLegit ? 'Legitimate' : 'Phishing';
    ui.confidence.textContent = `Model confidence ${confidence}%`;
    ui.bannerTitle.textContent = isLegit
      ? 'This link is legitimate'
      : 'This link is phishing';
    ui.metaUrl.textContent = s.url;
    ui.metaDomain.textContent = s.domain || '—';
    ui.metaTld.textContent = s.tld ? '.' + s.tld : '—';
  }

  function detectionRows() {
    const s = state.scan;
    const e = state.enrich;
    const rows = [];
    const failed = state.enrichFailed;
    const pending = () => (failed ? pill('muted', 'Not checked') : loadingPill());

    // Model
    const isLegit = s.label === 'legitimate';
    rows.push(['PhishGuard model', pill(isLegit ? 'ok' : 'bad', isLegit ? 'Clean' : 'Phishing'),
      `${s.probability_phishing}% chance of phishing, based on the structure of the URL.`]);

    // VirusTotal
    if (!e) {
      rows.push(['VirusTotal', pending(), failed ? 'The extra checks could not be completed.' : 'Checking about 90 security vendors…']);
    } else {
      const vt = e.virustotal;
      if (!vt || !vt.available) {
        const messages = {
          no_api_key: 'Not set up. Add VIRUSTOTAL_API_KEY to your .env file.',
          invalid_api_key: 'The configured API key was rejected.',
          rate_limited: 'Rate limit reached. Try again in a minute.',
          network_error: "Couldn't reach VirusTotal from this server.",
        };
        rows.push(['VirusTotal', pill('muted', 'Not checked'), messages[vt && vt.reason] || 'Unavailable.']);
      } else if (vt.status === 'pending') {
        rows.push(['VirusTotal', pill('muted', 'Analyzing'), vt.message || 'VirusTotal is still analyzing this URL.']);
      } else {
        const flagged = vt.flagged || 0;
        const tone = flagged === 0 ? 'ok' : flagged <= 2 ? 'warn' : 'bad';
        rows.push(['VirusTotal', pill(tone, flagged === 0 ? 'Clean' : `${flagged} flagged`),
          `${flagged} of ${vt.total_engines || 0} vendors flagged this URL (${vt.harmless || 0} harmless, ${vt.undetected || 0} undetected).`]);
      }
    }

    // Domain age
    if (!e) {
      rows.push(['Domain age', pending(), 'Looking up WHOIS…']);
    } else {
      const w = e.whois;
      const age = w && w.available ? formatAge(w.domain_age_days) : null;
      if (!age) rows.push(['Domain age', pill('muted', 'Unknown'), 'No WHOIS record could be read for this domain.']);
      else if (w.domain_age_days < 30) rows.push(['Domain age', pill('bad', 'New domain'), `Registered ${age} ago. New domains are a common phishing sign.`]);
      else rows.push(['Domain age', pill('ok', 'Established'), `Registered ${age} ago.`]);
    }

    // DNS
    if (!e) {
      rows.push(['DNS', pending(), 'Resolving the domain…']);
    } else {
      const d = e.dns;
      if (!d || !d.available) rows.push(['DNS', pill('muted', 'Not checked'), 'The DNS lookup is unavailable.']);
      else if (!d.resolves) rows.push(['DNS', pill('bad', 'No address'), "This domain doesn't resolve right now."]);
      else rows.push(['DNS', pill('ok', 'Resolves'), `Points to ${((d.records && d.records.A) || []).length || 'no'} IPv4 address(es).`]);
    }
    return rows;
  }

  function renderDetection() {
    ui.detection.replaceChildren();

    const e = state.enrich;
    if (e && e.holistic) {
      const h = e.holistic;
      const isLegit = h.label === 'legitimate';
      const tr = el('tr');
      const detail = el('td', 'detail', `Model, VirusTotal, domain age and DNS weighted together (${h.confidence}% confidence).`);
      tr.append(el('td', null, 'Combined verdict'), el('td'), detail);
      tr.children[1].appendChild(pill(isLegit ? 'ok' : 'bad', isLegit ? 'Clean' : 'Phishing'));
      ui.detection.appendChild(tr);
      if (h.overrides && h.overrides.length) {
        ui.override.textContent = h.overrides.join('. ');
        ui.override.hidden = false;
      } else { ui.override.hidden = true; }
    } else {
      ui.override.hidden = true;
    }

    detectionRows().forEach(([name, result, detail]) => {
      const tr = el('tr');
      const resultCell = el('td'); resultCell.appendChild(result);
      tr.append(el('td', null, name), resultCell, el('td', 'detail', detail));
      ui.detection.appendChild(tr);
    });
  }

  function detailRows() {
    const s = state.scan;
    const e = state.enrich;
    const risk = Math.round(s.probability_phishing);
    const wait = () => (state.enrichFailed ? el('span', 't-warn', 'Not checked') : loadingPill());
    const text = (v) => (v ? el('span', 'mono', String(v)) : el('span', 'detail', '—'));
    const rows = [];

    const riskCell = el('span', risk >= 50 ? 't-bad' : risk >= 30 ? 't-warn' : 't-ok', `${risk} / 100`);
    rows.push(['Risk score', riskCell]);
    rows.push(['Phishing', yesNo(s.label === 'phishing', true)]);
    rows.push(['Suspicious keywords', (s.matched_suspicious_words || []).length
      ? el('span', 't-warn', s.matched_suspicious_words.join(', ')) : el('span', 't-ok', 'None')]);
    rows.push(['Connection', /^https:/i.test(s.url) ? el('span', 't-ok', 'HTTPS') : el('span', 't-warn', 'Not HTTPS')]);
    rows.push(['Domain', text(s.domain)]);

    if (!e) {
      ['Domain age', 'Registrar', 'Created', 'Expires', 'DNS resolves', 'IP addresses', 'Mail servers', 'Name servers', 'VirusTotal flags']
        .forEach((k) => rows.push([k, wait()]));
      return rows;
    }

    const w = e.whois && e.whois.available ? e.whois : null;
    rows.push(['Domain age', w && formatAge(w.domain_age_days) ? text(formatAge(w.domain_age_days)) : text(null)]);
    rows.push(['Registrar', text(w && w.registrar)]);
    rows.push(['Created', text(w && formatDate(w.creation_date))]);
    rows.push(['Expires', text(w && formatDate(w.expiration_date))]);
    if (w && (w.org || w.country)) rows.push(['Organization', text([w.org, w.country].filter(Boolean).join(', '))]);

    const d = e.dns && e.dns.available ? e.dns : null;
    rows.push(['DNS resolves', d ? yesNo(d.resolves, false) : text(null)]);
    const rec = (d && d.records) || {};
    rows.push(['IP addresses', (rec.A && rec.A.length) ? chips(rec.A, 4) : text(null)]);
    rows.push(['Mail servers', (rec.MX && rec.MX.length) ? chips(rec.MX, 3) : text(null)]);
    const ns = (w && w.name_servers) || rec.NS || [];
    rows.push(['Name servers', ns.length ? chips(ns, 4) : text(null)]);

    const vt = e.virustotal;
    rows.push(['VirusTotal flags', vt && vt.available && vt.status !== 'pending'
      ? el('span', (vt.flagged || 0) === 0 ? 't-ok' : 't-bad', `${vt.flagged || 0} / ${vt.total_engines || 0} vendors`)
      : text(null)]);
    return rows;
  }

  function renderDetails() {
    ui.details.replaceChildren();
    detailRows().forEach(([key, value]) => {
      const tr = el('tr');
      const cell = el('td'); cell.appendChild(value);
      tr.append(el('td', null, key), cell);
      ui.details.appendChild(tr);
    });
  }

  function renderSignals() {
    ui.signals.replaceChildren();
    state.scan.signals.forEach((sig) => {
      const li = el('li');
      const flag = el('span', 'signal-flag ' + (sig.risky ? 'risk' : 'ok'));
      flag.innerHTML = sig.risky ? ICONS.alert : ICONS.check;   // constant SVG, not user data
      flag.setAttribute('role', 'img');
      flag.setAttribute('aria-label', sig.risky ? 'Risk signal' : 'No concern');
      li.append(flag, el('span', 'signal-label', sig.label), el('span', 'signal-value' + (sig.risky ? ' risk' : ''), sig.value));
      ui.signals.appendChild(li);
    });
  }

  function renderVtLink() {
    const vt = state.enrich && state.enrich.virustotal;
    if (vt && vt.available && vt.permalink) { ui.vtLink.href = vt.permalink; ui.vtLink.hidden = false; }
    else { ui.vtLink.hidden = true; }
  }

  function renderAll() {
    renderHeader();
    renderDetection();
    renderDetails();
    renderSignals();
    renderVtLink();
  }

  // ---------------------------------------------------------------- history

  function addHistoryEntry(data) {
    const isLegit = data.label === 'legitimate';
    const percent = isLegit ? data.probability_legitimate : data.probability_phishing;

    Array.from(ui.historyList.children).forEach((li) => { if (li.dataset.url === data.url) li.remove(); });

    const li = el('li');
    li.dataset.url = data.url;
    const item = el('button', 'history-item');
    item.type = 'button';
    item.title = 'Scan this link again';
    item.append(
      pill(isLegit ? 'ok' : 'bad', isLegit ? 'Clean' : 'Phishing'),
      el('span', 'history-url', data.url),
      el('span', 'history-pct', `${percent}%`)
    );
    item.addEventListener('click', () => { setInputValue(data.url); selectHeroTab($('tab-scan')); scan(data.url); });
    li.appendChild(item);
    ui.historyList.prepend(li);
    while (ui.historyList.children.length > HISTORY_LIMIT) ui.historyList.lastElementChild.remove();

    ui.historyEmpty.hidden = true;
    ui.historyCount.textContent = String(ui.historyList.children.length);
  }

  // ------------------------------------------------------------- networking

  async function postJson(path, payload) {
    const response = await fetch(path, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    const data = await response.json().catch(() => ({}));
    return { ok: response.ok, data };
  }

  async function enrich(url, scanId) {
    try {
      const { ok, data } = await postJson('/api/enrich', { url });
      if (scanId !== currentScan) return;
      if (ok) state.enrich = data; else state.enrichFailed = true;
    } catch (err) {
      if (scanId !== currentScan) return;
      state.enrichFailed = true;
    }
    renderDetection(); renderDetails(); renderVtLink();
  }

  async function scan(url) {
    const scanId = ++currentScan;
    state = { url, scan: null, enrich: null, enrichFailed: false };
    clearFormError();
    showLoading();
    setBusy(true);
    const started = Date.now();
    try {
      const { ok, data } = await postJson('/api/scan', { url });
      const wait = Math.max(0, MIN_SCAN_MS - (Date.now() - started));
      if (wait) await new Promise((r) => setTimeout(r, wait));
      if (scanId !== currentScan) return;
      if (!ok && (data.code === 'invalid_url' || data.code === 'local_address')) {
        ui.zone.hidden = true;
        showFormError(data.error || INVALID_URL_MESSAGE);
        ui.input.focus();
        return;
      }
      if (!ok) { showError(data.error || "We couldn't analyze that URL."); return; }

      state.scan = data;
      renderAll();
      ui.loading.hidden = true; ui.grid.hidden = false;
      addHistoryEntry(data);
      ui.zone.scrollIntoView({ behavior: 'smooth', block: 'start' });
      enrich(url, scanId);
    } catch (err) {
      if (scanId === currentScan) showError("Couldn't reach the PhishGuard server. Check that it is running and try again.");
    } finally {
      if (scanId === currentScan) setBusy(false);
    }
  }

  // ----------------------------------------------------------------- events

  ui.form.addEventListener('submit', (event) => {
    event.preventDefault();
    const url = ui.input.value.trim();
    if (!url) { showFormError(INVALID_URL_MESSAGE); ui.input.focus(); return; }
    scan(url);
  });
  ui.input.addEventListener('input', () => { updateClearButton(); clearFormError(); });

  ui.clearBtn.addEventListener('click', () => {
    setInputValue('');
    ui.input.focus();
  });

  ui.examples.addEventListener('click', (event) => {
    const chip = event.target.closest('[data-url]');
    if (!chip) return;
    setInputValue(chip.dataset.url);
    scan(chip.dataset.url);
  });

  ui.rescan.addEventListener('click', () => { if (state.url) scan(state.url); });

  ui.copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(state.url);
      ui.copy.textContent = 'Copied';
    } catch (err) {
      ui.copy.textContent = 'Copy failed';
    }
    setTimeout(() => { ui.copy.textContent = 'Copy URL'; }, 1500);
  });
})();
