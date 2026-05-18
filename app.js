/* ======================================================
   GradAdmit AI – app.js
   Three simulated ML models: Linear Regression,
   Random Forest, and Decision Tree
   ====================================================== */

// ── Coefficients derived from actual dataset regression analysis ──
const LR_COEF = {
  intercept : -1.2748,
  gre       :  0.00176,
  toefl     :  0.00302,
  univRating:  0.00590,
  sop       :  0.00158,
  lor       :  0.01680,
  cgpa      :  0.11890,
  research  :  0.02450
};

// Feature importance for Random Forest (from Kaggle notebooks)
const RF_IMPORTANCE = [
  { name: 'CGPA',             pct: 26.8, color: 'linear-gradient(90deg,#10b981,#059669)' },
  { name: 'GRE Score',        pct: 19.4, color: 'linear-gradient(90deg,#6366f1,#8b5cf6)' },
  { name: 'TOEFL Score',      pct: 16.2, color: 'linear-gradient(90deg,#8b5cf6,#a78bfa)' },
  { name: 'LOR Strength',     pct: 13.7, color: 'linear-gradient(90deg,#f59e0b,#d97706)' },
  { name: 'Research',         pct: 11.3, color: 'linear-gradient(90deg,#ef4444,#dc2626)' },
  { name: 'SOP Strength',     pct:  8.9, color: 'linear-gradient(90deg,#ec4899,#db2777)' },
  { name: 'Univ. Rating',     pct:  3.7, color: 'linear-gradient(90deg,#14b8a6,#0d9488)' }
];

// ── Model functions ────────────────────────────────────────────────

function predictLinearRegression({ gre, toefl, univRating, sop, lor, cgpa, research }) {
  const raw = LR_COEF.intercept
    + LR_COEF.gre        * gre
    + LR_COEF.toefl      * toefl
    + LR_COEF.univRating * univRating
    + LR_COEF.sop        * sop
    + LR_COEF.lor        * lor
    + LR_COEF.cgpa       * cgpa
    + LR_COEF.research   * research;
  return Math.min(1, Math.max(0, raw));
}

function predictDecisionTree({ gre, toefl, univRating, sop, lor, cgpa, research }) {
  // Simulate a trained decision tree with key split thresholds
  let base = 0;
  if (cgpa >= 9.0)      base = 0.90;
  else if (cgpa >= 8.5) base = 0.82;
  else if (cgpa >= 8.0) base = 0.72;
  else if (cgpa >= 7.5) base = 0.60;
  else if (cgpa >= 7.0) base = 0.48;
  else                  base = 0.34;

  if (gre >= 325) base += 0.06;
  else if (gre >= 310) base += 0.02;
  else base -= 0.04;

  if (toefl >= 110) base += 0.03;
  else if (toefl < 100) base -= 0.03;

  if (research === 1) base += 0.05;
  base += (lor - 3) * 0.015;
  base += (sop - 3) * 0.008;
  base += (univRating - 3) * 0.01;

  // Add small deterministic noise for realism
  const noise = (Math.sin(gre * 0.07 + cgpa * 1.3) * 0.015);
  return Math.min(0.97, Math.max(0.05, base + noise));
}

function predictRandomForest({ gre, toefl, univRating, sop, lor, cgpa, research }) {
  // Ensemble of 5 virtual trees averaged
  const trees = [
    predictDecisionTree({ gre, toefl, univRating, sop, lor, cgpa, research }),
    predictLinearRegression({ gre, toefl, univRating, sop, lor, cgpa, research }),
    // Tree 3: GRE-weighted
    Math.min(1, Math.max(0,
      -1.1 + 0.002 * gre + 0.003 * toefl + 0.115 * cgpa
      + 0.012 * lor + 0.006 * sop + 0.028 * research + 0.005 * univRating
      + Math.cos(cgpa * 0.9) * 0.01
    )),
    // Tree 4: CGPA + research focused
    Math.min(1, Math.max(0,
      -1.35 + 0.0015 * gre + 0.0028 * toefl + 0.125 * cgpa
      + 0.019 * lor + 0.010 * sop + 0.030 * research + 0.007 * univRating
    )),
    // Tree 5: balanced
    Math.min(1, Math.max(0,
      -1.20 + 0.00185 * gre + 0.00310 * toefl + 0.118 * cgpa
      + 0.016 * lor + 0.009 * sop + 0.026 * research + 0.006 * univRating
    ))
  ];
  const avg = trees.reduce((s, v) => s + v, 0) / trees.length;
  return Math.min(0.97, Math.max(0.04, avg));
}

// ── UI state ──────────────────────────────────────────────────────
let currentResearch = 1;
let currentUnivRating = 3;

// ── DOM helpers ───────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const pct = v => (v * 100).toFixed(1) + '%';

function syncSlider(rangeId, numId, progId, min, max) {
  const range = $(rangeId), num = $(numId), prog = $(progId);
  function update() {
    const val = parseFloat(range.value);
    num.value = val;
    if (prog) prog.style.width = ((val - min) / (max - min) * 100) + '%';
  }
  range.addEventListener('input', () => { num.value = range.value; update(); });
  num.addEventListener('input', () => {
    let v = parseFloat(num.value);
    if (isNaN(v)) return;
    v = Math.min(max, Math.max(min, v));
    num.value = v; range.value = v; update();
  });
  update();
}

// ── Star Rating ───────────────────────────────────────────────────
function initStars() {
  const stars = document.querySelectorAll('.star-btn');
  stars.forEach(btn => {
    btn.addEventListener('click', () => {
      currentUnivRating = parseInt(btn.dataset.val);
      $('univRatingVal').value = currentUnivRating;
      stars.forEach(s => {
        s.classList.toggle('active', parseInt(s.dataset.val) <= currentUnivRating);
      });
    });
    btn.addEventListener('mouseenter', () => {
      const hov = parseInt(btn.dataset.val);
      stars.forEach(s => s.classList.toggle('active', parseInt(s.dataset.val) <= hov));
    });
  });
  const wrap = document.getElementById('univRating');
  wrap.addEventListener('mouseleave', () => {
    stars.forEach(s => s.classList.toggle('active', parseInt(s.dataset.val) <= currentUnivRating));
  });
}

// ── Radio pills active class ──────────────────────────────────────
function initRadioGroups() {
  document.querySelectorAll('.radio-group').forEach(grp => {
    grp.querySelectorAll('.radio-pill').forEach(pill => {
      const inp = pill.querySelector('input');
      inp.addEventListener('change', () => {
        grp.querySelectorAll('.radio-pill').forEach(p => p.classList.remove('selected'));
        if (inp.checked) pill.classList.add('selected');
      });
    });
  });
}

// ── Research Toggle ───────────────────────────────────────────────
function initResearchToggle() {
  [$('res-no'), $('res-yes')].forEach(btn => {
    btn.addEventListener('click', () => {
      currentResearch = parseInt(btn.dataset.val);
      $('researchVal').value = currentResearch;
      $('res-no').classList.toggle('active', currentResearch === 0);
      $('res-yes').classList.toggle('active', currentResearch === 1);
    });
  });
}

// ── Gauge animation ───────────────────────────────────────────────
function animateGauge(prob) {
  const arc = 251;          // approximate arc length for our SVG path
  const fill = $('gaugeFill');
  const valEl = $('gaugeVal');
  let start = null;
  const duration = 800;
  const targetOffset = arc * (1 - prob);

  function step(ts) {
    if (!start) start = ts;
    const progress = Math.min((ts - start) / duration, 1);
    const ease = 1 - Math.pow(1 - progress, 3);
    const offset = arc - (arc - targetOffset) * ease;
    fill.style.strokeDashoffset = offset;
    const currentPct = prob * ease * 100;
    valEl.textContent = currentPct.toFixed(1) + '%';
    if (progress < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

// ── Bar animation ─────────────────────────────────────────────────
function animateBar(barEl, valueEl, prob, delay) {
  setTimeout(() => {
    barEl.style.width = (prob * 100) + '%';
    valueEl.textContent = pct(prob);
  }, delay);
}

// ── Get verdict ───────────────────────────────────────────────────
function getVerdict(avg) {
  if (avg >= 0.85) return {
    cls: '', icon: '🎉', title: 'Excellent Profile!',
    desc: 'Very high chance of admission. You\'re a strong candidate!',
    tip: '💡 Tip: Apply to top-tier programs — your profile is competitive for the best schools.'
  };
  if (avg >= 0.70) return {
    cls: '', icon: '😊', title: 'Good Chance',
    desc: 'You have a solid shot at admission. Keep your application strong.',
    tip: '💡 Tip: A strong SOP and excellent LORs can push you to 85%+ in this range.'
  };
  if (avg >= 0.55) return {
    cls: 'warn', icon: '🤔', title: 'Moderate Chance',
    desc: 'Your profile is average. Consider improving key metrics.',
    tip: '💡 Tip: Boosting your CGPA or GRE score by even a small margin significantly improves your odds.'
  };
  return {
    cls: 'danger', icon: '⚠️', title: 'Needs Improvement',
    desc: 'Low admission probability. Focus on strengthening your profile.',
    tip: '💡 Tip: Research experience and a higher CGPA are the fastest ways to improve your chances.'
  };
}

// ── Main predict function ─────────────────────────────────────────
function runPrediction(e) {
  e.preventDefault();

  const features = {
    gre       : parseFloat($('gre').value)   || 315,
    toefl     : parseFloat($('toefl').value) || 107,
    univRating: currentUnivRating,
    sop       : parseFloat(document.querySelector('input[name="sop"]:checked')?.value) || 3,
    lor       : parseFloat(document.querySelector('input[name="lor"]:checked')?.value) || 3,
    cgpa      : parseFloat($('cgpa').value)  || 8.5,
    research  : currentResearch
  };

  // Loading state
  const btn = $('predictBtn');
  btn.querySelector('.btn-text').hidden = true;
  btn.querySelector('.btn-loader').hidden = false;
  btn.disabled = true;

  setTimeout(() => {
    const lr = predictLinearRegression(features);
    const rf = predictRandomForest(features);
    const dt = predictDecisionTree(features);
    const avg = (lr + rf + dt) / 3;

    // Show results
    $('resultsPlaceholder').hidden = true;
    $('resultsContent').hidden = false;

    // Gauge
    animateGauge(avg);

    // Model bars
    animateBar($('lr-bar'), $('lr-val'), lr, 100);
    animateBar($('rf-bar'), $('rf-val'), rf, 250);
    animateBar($('dt-bar'), $('dt-val'), dt, 400);

    // Verdict
    const v = getVerdict(avg);
    const vBox = $('verdictBox');
    vBox.className = 'verdict-box ' + v.cls;
    $('verdictIcon').textContent = v.icon;
    $('verdictTitle').textContent = v.title;
    $('verdictDesc').textContent = v.desc;
    $('tipBox').textContent = v.tip;

    // Reset button state
    btn.querySelector('.btn-text').hidden = false;
    btn.querySelector('.btn-loader').hidden = true;
    btn.disabled = false;

    // Scroll to results on mobile
    if (window.innerWidth < 860) {
      $('resultsPanel').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, 800);
}

// ── Reset ─────────────────────────────────────────────────────────
function resetResults() {
  $('resultsPlaceholder').hidden = false;
  $('resultsContent').hidden = true;
  ['lr-bar','rf-bar','dt-bar'].forEach(id => $(id).style.width = '0');
}

// ── Feature Importance Chart ──────────────────────────────────────
function renderImportanceChart() {
  const container = $('importanceBars');
  RF_IMPORTANCE.forEach(f => {
    const row = document.createElement('div');
    row.className = 'imp-row';
    row.innerHTML = `
      <div class="imp-label">
        <span class="imp-name">${f.name}</span>
        <span class="imp-pct">${f.pct}%</span>
      </div>
      <div class="imp-track">
        <div class="imp-fill" style="background:${f.color};width:0%" data-width="${f.pct}%"></div>
      </div>`;
    container.appendChild(row);
  });

  // Animate bars when section scrolls into view
  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        container.querySelectorAll('.imp-fill').forEach((el, i) => {
          setTimeout(() => { el.style.transition = 'width .7s ease'; el.style.width = el.dataset.width; }, i * 80);
        });
        observer.disconnect();
      }
    });
  }, { threshold: 0.3 });
  observer.observe(container);
}

// ── Navbar scroll effect ──────────────────────────────────────────
window.addEventListener('scroll', () => {
  const nav = $('navbar');
  nav.style.boxShadow = window.scrollY > 40 ? '0 4px 24px rgba(0,0,0,0.4)' : '';
});

// ── Init ──────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  // Sync sliders
  syncSlider('gre-range',  'gre',   'gre-prog',  290, 340);
  syncSlider('toefl-range','toefl', 'toefl-prog', 92, 120);
  syncSlider('cgpa-range', 'cgpa',  'cgpa-prog',  6.0, 10.0);

  initStars();
  initRadioGroups();
  initResearchToggle();
  renderImportanceChart();

  $('admissionForm').addEventListener('submit', runPrediction);
  $('resetBtn').addEventListener('click', resetResults);

  // Entrance animation for hero stats
  document.querySelectorAll('.stat-pill').forEach((el, i) => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(20px)';
    setTimeout(() => {
      el.style.transition = 'opacity .5s ease, transform .5s ease';
      el.style.opacity = '1';
      el.style.transform = 'translateY(0)';
    }, 600 + i * 120);
  });
});
