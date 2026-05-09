/**
 * DisasterIQ — Offline Frontend Script
 * Backend: Flask + sentence-transformers + Ollama (LLaMA)
 * Shows semantic similarity scores alongside NLP result.
 */

const API      = 'http://127.0.0.1:5000';
const DEBOUNCE = 700;

const textarea  = document.getElementById('tweet-area');
const resultBar = document.getElementById('result-bar');
const nlpPanel  = document.getElementById('nlp-panel');
const charCount = document.getElementById('char-count');
const histList  = document.getElementById('history-list');
const apiStatus = document.getElementById('api-status');
const apiText   = document.getElementById('api-text');

let dTimer = null;
let history = [];
let currentModel = 'llama3';

/* ── Helpers ────────────────────────────────────── */
function esc(s) {
  return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function now() {
  return new Date().toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
}
function sevBadge(s) {
  const cls = {high:'sev-high',medium:'sev-medium',low:'sev-low'}[(s||'low').toLowerCase()]||'sev-low';
  return `<span class="sev-badge ${cls}">${(s||'low').toUpperCase()}</span>`;
}
function confBar(v, label) {
  const pct = Math.round(v * 100);
  const col = pct >= 70 ? '#f85149' : pct >= 45 ? '#e3b341' : '#3ddbd9';
  return `
    <div class="conf-label">
      <span>${label || 'Confidence'}</span>
      <span style="color:${col};font-weight:600;">${pct}%</span>
    </div>
    <div class="conf-track">
      <div class="conf-fill" style="width:${pct}%;background:${col};"></div>
    </div>`;
}

/* ── Semantic scores panel ─────────────────────── */
function semPanel(sem) {
  if (!sem) return '';
  const dp  = Math.round(sem.disaster_score    * 100);
  const ndp = Math.round(sem.nondisaster_score * 100);
  const dCol  = dp  >= 50 ? '#f85149' : '#3ddbd9';
  const ndCol = ndp >= 50 ? '#3ddbd9' : '#8b949e';
  return `
    <div class="sem-panel">
      <div class="sem-title">Semantic Meaning Similarity</div>
      <div class="sem-row">
        <span class="sem-lbl">Disaster meaning</span>
        <div class="sem-bar-wrap">
          <div class="sem-bar" style="width:${dp}%;background:${dCol};"></div>
        </div>
        <span class="sem-pct" style="color:${dCol}">${dp}%</span>
      </div>
      <div class="sem-row">
        <span class="sem-lbl">Non-disaster meaning</span>
        <div class="sem-bar-wrap">
          <div class="sem-bar" style="width:${ndp}%;background:${ndCol};"></div>
        </div>
        <span class="sem-pct" style="color:${ndCol}">${ndp}%</span>
      </div>
      <div class="sem-match">Closest match: <em>${esc((sem.top_match||'').slice(0,70))}…</em></div>
    </div>`;
}

/* ── Model switcher ─────────────────────────────── */
function updateModel(val) {
  currentModel = val;
  const hint = document.getElementById('model-hint');
  if (hint) hint.textContent = `Active: ${val}`;
}
async function loadModels() {
  try {
    const r = await fetch(API + '/models');
    if (!r.ok) return;
    const d = await r.json();
    const sel = document.getElementById('model-select');
    if (!sel || !d.models || !d.models.length) return;
    sel.innerHTML = d.models.map(m =>
      `<option value="${esc(m)}" ${m===currentModel?'selected':''}>${esc(m)}</option>`
    ).join('');
    const hint = document.getElementById('model-hint');
    if (hint) hint.textContent = `${d.models.length} model(s) available`;
  } catch(_) {}
}

/* ── Result bar ─────────────────────────────────── */
function setBar(state, label, cat) {
  resultBar.className = 'result-bar ' + state;
  resultBar.innerHTML = `
    <div class="result-dot"></div>
    <span class="result-label">${label}</span>
    ${cat ? `<span class="result-cat">${esc(cat)}</span>` : ''}`;
}

/* ── Full result render ──────────────────────────── */
function renderResult(d) {
  const isD = d.is_disaster === true;
  setBar(
    isD ? 'disaster' : 'safe',
    isD ? '⚠ Disaster detected' : '✓ Non-disaster',
    d.disaster_type
  );

  nlpPanel.style.display = 'block';
  nlpPanel.className = 'nlp-panel ' + (isD ? 'disaster' : 'safe');

  const engineTag = d._engine
    ? `<span class="engine-tag">${esc(d._engine)}</span>`
    : d._source === 'semantic_fallback'
      ? `<span class="engine-tag fallback">Semantic Fallback</span>`
      : '';

  nlpPanel.innerHTML = `
    <div class="nlp-grid">
      <div class="nlp-cell">
        <div class="nlp-cell-label">Language</div>
        <div class="nlp-cell-val">${esc(d.language_detected || '—')}</div>
      </div>
      <div class="nlp-cell">
        <div class="nlp-cell-label">Type</div>
        <div class="nlp-cell-val" style="text-transform:capitalize;font-size:13px">
          ${esc((d.disaster_type||'—').replace(/_/g,' '))}
        </div>
      </div>
      <div class="nlp-cell">
        <div class="nlp-cell-label">Severity</div>
        <div class="nlp-cell-val">${sevBadge(d.severity)}</div>
      </div>
    </div>
    ${d.location ? `
    <div class="nlp-grid" style="border-top:1px solid var(--border);">
      <div class="nlp-cell" style="grid-column:1/-1;">
        <div class="nlp-cell-label">Location Detected</div>
        <div class="nlp-cell-val" style="font-size:13px">📍 ${esc(d.location)}</div>
      </div>
    </div>` : ''}
    ${semPanel(d._semantic)}
    ${confBar(d.confidence || 0)}
    <div class="explain-box">
      <div class="explain-label">Explanation ${engineTag}</div>
      <div class="explain-text">${esc(d.explanation || '')}</div>
    </div>
    <div class="json-toggle" onclick="this.nextElementSibling.classList.toggle('open')">
      ▶ Raw JSON output
    </div>
    <div class="json-raw">
      <pre>${esc(JSON.stringify(d, null, 2))}</pre>
    </div>`;
}

/* ── API call ────────────────────────────────────── */
async function analyze(text) {
  if (!text || text.trim().length < 2) {
    setBar('idle', 'Waiting for input…');
    nlpPanel.style.display = 'none';
    return;
  }
  setBar('loading', 'Encoding meaning with sentence-transformers…');
  nlpPanel.style.display = 'none';
  try {
    const r = await fetch(API + '/analyze', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({text: text.trim(), model: currentModel}),
    });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const d = await r.json();
    if (d.error) { setBar('error', 'Error: ' + d.error.slice(0,60)); return; }
    renderResult(d);
    addHistory(text, d);
    setApiOnline(true);
  } catch(e) {
    setBar('error', 'Backend offline — start Flask on port 5000');
    setApiOnline(false);
  }
}

/* ── History ─────────────────────────────────────── */
function addHistory(text, d) {
  history.unshift({text, d, t: now()});
  if (history.length > 8) history.pop();
  renderHistory();
}
function renderHistory() {
  if (!history.length) return;
  histList.innerHTML = history.map(item => {
    const isD    = item.d.is_disaster;
    const accent = isD ? '#f85149' : '#3ddbd9';
    const tag    = isD ? (item.d.disaster_type||'disaster').replace(/_/g,' ') : 'Non-Disaster';
    const pct    = item.d.confidence ? Math.round(item.d.confidence*100)+'%' : '';
    const semD   = item.d._semantic  ? Math.round(item.d._semantic.disaster_score*100)+'%' : '';
    const short  = item.text.length > 70 ? item.text.slice(0,70)+'…' : item.text;
    return `
      <div class="hist-item" style="border:1px solid ${isD?'rgba(248,81,73,0.2)':'rgba(61,219,217,0.15)'}">
        <div class="hist-dot" style="background:${accent}"></div>
        <div class="hist-text">
          <div class="hist-main">${esc(short)}</div>
          <div class="hist-meta">
            <span>${item.t}</span>
            ${item.d.language_detected ? `<span>${esc(item.d.language_detected)}</span>` : ''}
            ${item.d.severity ? `<span>${item.d.severity.toUpperCase()}</span>` : ''}
            ${semD ? `<span>sem: ${semD}</span>` : ''}
          </div>
        </div>
        <span class="hist-badge" style="background:${isD?'rgba(248,81,73,0.1)':'rgba(61,219,217,0.08)'};color:${accent}">
          ${esc(tag)}${pct?' · '+pct:''}
        </span>
      </div>`;
  }).join('');
}

/* ── API status ──────────────────────────────────── */
function setApiOnline(ok) {
  apiStatus.className = 'api-status ' + (ok ? 'connected' : 'disconnected');
  apiText.textContent  = ok ? 'Backend Active' : 'Backend Offline';
}
async function checkHealth() {
  try {
    const r = await fetch(API + '/health');
    const d = await r.json();
    if (r.ok && d.status === 'ok') {
      setApiOnline(true);
      apiText.textContent = `${d.semantic_encoder} + ${d.active_model}`;
      return true;
    }
  } catch(_) {}
  setApiOnline(false);
  return false;
}

/* ── Events ──────────────────────────────────────── */
textarea.addEventListener('input', function() {
  charCount.textContent = this.value.length;
  clearTimeout(dTimer);
  if (this.value.trim().length < 2) {
    setBar('idle','Waiting for input…');
    nlpPanel.style.display = 'none';
    return;
  }
  setBar('loading','Analyzing…');
  dTimer = setTimeout(() => analyze(this.value), DEBOUNCE);
});

document.querySelectorAll('.ex-pill').forEach(pill => {
  pill.addEventListener('click', function() {
    const t = this.dataset.text;
    if (!t) return;
    textarea.value = t;
    charCount.textContent = t.length;
    analyze(t);
  });
});

/* ── Init ────────────────────────────────────────── */
checkHealth();
loadModels();
setInterval(checkHealth, 30000);
