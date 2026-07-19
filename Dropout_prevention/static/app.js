/* ══════════════════════════════════════════════════════
   app.js  —  DropoutIQ Dashboard
   Form · Validation · API · Gauge · Cards
══════════════════════════════════════════════════════ */

// ── DOM refs ───────────────────────────────────────────────────────────────────
const form         = document.getElementById('predict-form');
const submitBtn    = document.getElementById('submit-btn');
const clearBtn     = document.getElementById('clear-btn');
const progressFill = document.getElementById('progress-fill');
const progressCnt  = document.getElementById('progress-count');
const resultsEl    = document.getElementById('results-section');

const scoreNumber  = document.getElementById('score-number');
const riskBadge    = document.getElementById('risk-badge');
const riskDesc     = document.getElementById('risk-descriptor');
const gaugeFill    = document.getElementById('gauge-fill');
const gaugeNeedle  = document.getElementById('gauge-needle');
const gaugeHub     = document.querySelector('.gauge-hub');
const metricsGrid  = document.getElementById('metrics-grid');
const intGrid      = document.getElementById('interventions-grid');
const nCritical    = document.getElementById('n-critical');
const nWarn        = document.getElementById('n-warn');
const btnReassess  = document.getElementById('btn-reassess');

// Field ID → wrapper suffix map
const FIELD_WRAPPER = {
  attendance: 'attendance', gpa: 'gpa', study_hours: 'study',
  stress_level: 'stress', sleep_hours: 'sleep', motivation_level: 'motivation'
};
const FIELD_IDS = Object.keys(FIELD_WRAPPER);

// ── Progress bar ───────────────────────────────────────────────────────────────
function updateProgress() {
  const filled = FIELD_IDS.filter(id => {
    const el = document.getElementById(id);
    return el && el.value !== '' && el.value !== null;
  }).length;
  progressFill.style.width = (filled / FIELD_IDS.length * 100) + '%';
  progressCnt.textContent  = `${filled} / ${FIELD_IDS.length}`;
}
FIELD_IDS.forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener('input', updateProgress);
});

// ── Validation ─────────────────────────────────────────────────────────────────
function validateField(id) {
  const el      = document.getElementById(id);
  const wrapper = document.getElementById('f-' + FIELD_WRAPPER[id]);
  if (!el || !wrapper) return true;

  const val = el.value.trim();
  let ok = val !== '';
  if (ok && el.type === 'number') {
    const n = parseFloat(val);
    ok = !isNaN(n) && n >= parseFloat(el.min) && n <= parseFloat(el.max);
  }
  wrapper.classList.toggle('invalid', !ok);
  return ok;
}

FIELD_IDS.forEach(id => {
  const el = document.getElementById(id);
  if (!el) return;
  el.addEventListener('blur',  () => validateField(id));
  el.addEventListener('input', () => {
    const wrapper = document.getElementById('f-' + FIELD_WRAPPER[id]);
    if (wrapper) wrapper.classList.remove('invalid');
  });
});

// ── Clear ──────────────────────────────────────────────────────────────────────
clearBtn.addEventListener('click', () => {
  form.reset();
  FIELD_IDS.forEach(id => {
    const w = document.getElementById('f-' + FIELD_WRAPPER[id]);
    if (w) w.classList.remove('invalid');
  });
  updateProgress();
});

// ── SVG Gauge (semicircle arc, total length ≈ 251.2) ─────────────────────────
const GAUGE_LEN = 251.2;
const RISK_COLOURS = { low: '#34d17a', moderate: '#f5a623', high: '#ff4d6d' };

function setGauge(pct, riskClass) {
  const p   = Math.min(Math.max(pct, 0), 100);
  const col = RISK_COLOURS[riskClass] || '#c8a84b';

  gaugeFill.style.strokeDashoffset = GAUGE_LEN - (GAUGE_LEN * p) / 100;
  gaugeFill.style.stroke = col;

  const angle = -90 + (p / 100) * 180;
  gaugeNeedle.setAttribute('transform', `rotate(${angle} 100 100)`);
  gaugeNeedle.style.stroke = col;
  if (gaugeHub) gaugeHub.style.fill = col;
}

// ── Animated number counter ────────────────────────────────────────────────────
function animateCount(el, target, duration) {
  const start = performance.now();
  (function step(now) {
    const t = Math.min((now - start) / duration, 1);
    const v = (1 - Math.pow(1 - t, 3)) * target;
    el.textContent = v.toFixed(1);
    if (t < 1) requestAnimationFrame(step);
    else el.textContent = target.toFixed(1);
  })(start);
}

// ── Metric status → display label ─────────────────────────────────────────────
const STATUS_LABEL = { good: 'On Track', warn: 'At Risk', critical: 'Critical' };

// ── Render metric cards ────────────────────────────────────────────────────────
function renderMetrics(metrics) {
  metricsGrid.innerHTML = '';
  metrics.forEach((m, i) => {
    const card = document.createElement('div');
    card.className = `metric-card ${m.status}`;
    card.style.animationDelay = `${i * 0.06}s`;

    card.innerHTML = `
      <div class="mc-header">
        <span class="mc-label">${m.label}</span>
        <span class="mc-pill ${m.status}">${STATUS_LABEL[m.status] || m.status}</span>
      </div>
      <div class="mc-value">${m.display}</div>
      <div class="mc-bar-track">
        <div class="mc-bar-fill" data-pct="${m.pct}" style="width:0%"></div>
      </div>
      <div class="mc-bench">Target: <strong>${m.benchmark}</strong></div>
      <p class="mc-insight">${m.insight}</p>
    `;
    metricsGrid.appendChild(card);
  });

  // Animate bars
  requestAnimationFrame(() => requestAnimationFrame(() => {
    metricsGrid.querySelectorAll('.mc-bar-fill').forEach(b => {
      b.style.width = b.dataset.pct + '%';
    });
  }));
}

// ── Render intervention cards ──────────────────────────────────────────────────
function renderInterventions(interventions) {
  intGrid.innerHTML = '';
  interventions.forEach((iv, i) => {
    const card = document.createElement('div');
    card.className = 'int-card';
    card.style.animationDelay = `${0.1 + i * 0.08}s`;

    const priClass = iv.priority.replace(/\s+/g, '-');

    card.innerHTML = `
      <div class="int-top">
        <span class="int-icon">${iv.icon}</span>
        <span class="int-priority ${priClass}">${iv.priority}</span>
      </div>
      <h3 class="int-title">${iv.title}</h3>
      <p class="int-body">${iv.body}</p>
    `;
    intGrid.appendChild(card);
  });
}

// ── Risk text descriptors ─────────────────────────────────────────────────────
const DESCRIPTORS = {
  Low:      'This student displays healthy academic and psychological indicators. Dropout probability is within a manageable range. Maintain monitoring and offer proactive support.',
  Moderate: 'Several risk factors were detected that may lead to disengagement. Without targeted intervention, academic withdrawal is a real possibility. Action is recommended.',
  High:     'Multiple compounding risk factors place this student in a high-risk zone. Immediate institutional intervention is critical — every week of delay increases dropout probability.',
};

// ── Submit ────────────────────────────────────────────────────────────────────
form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const allValid = FIELD_IDS.map(id => validateField(id)).every(Boolean);
  if (!allValid) return;

  submitBtn.classList.add('loading');
  submitBtn.disabled = true;

  const payload = {
    attendance:       parseFloat(document.getElementById('attendance').value),
    gpa:              parseFloat(document.getElementById('gpa').value),
    study_hours:      parseFloat(document.getElementById('study_hours').value),
    stress_level:     parseFloat(document.getElementById('stress_level').value),
    sleep_hours:      parseFloat(document.getElementById('sleep_hours').value),
    motivation_level: document.getElementById('motivation_level').value,
  };

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || 'Prediction failed');
    showResults(data);
  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    submitBtn.classList.remove('loading');
    submitBtn.disabled = false;
  }
});

// ── Show results ──────────────────────────────────────────────────────────────
function showResults(data) {
  const risk  = data.risk.toLowerCase();
  const prob  = data.probability;

  // Score hero
  animateCount(scoreNumber, prob, 1100);
  setTimeout(() => setGauge(prob, risk), 60);

  riskBadge.textContent = data.risk + ' Risk';
  riskBadge.className   = 'risk-badge ' + risk;
  riskDesc.textContent  = DESCRIPTORS[data.risk] || '';

  nCritical.textContent = data.critical_count ?? 0;
  nWarn.textContent     = data.warn_count ?? 0;

  renderMetrics(data.metrics || []);
  renderInterventions(data.interventions || []);

  resultsEl.classList.remove('hidden');
  resultsEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ── Reassess ──────────────────────────────────────────────────────────────────
btnReassess.addEventListener('click', () => {
  resultsEl.classList.add('hidden');
  form.reset();
  updateProgress();
  scoreNumber.textContent = '0';
  gaugeFill.style.strokeDashoffset = GAUGE_LEN;
  gaugeNeedle.setAttribute('transform', 'rotate(-90 100 100)');
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ── Init ──────────────────────────────────────────────────────────────────────
updateProgress();
