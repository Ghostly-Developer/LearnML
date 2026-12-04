/* Module 11 — Classic machine learning (part a): regression and classification metrics */
(function () {
'use strict';
const { h, ui, M, Task } = LML;
const say = (el, html) => { el.innerHTML = html; };
const num = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : 'n/a');
const pctS = v => (Number.isFinite(v) ? (v * 100).toFixed(1) + '%' : 'n/a');
const grid = (...kids) => h('div', { style: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(240px,1fr))', gap: '10px' } }, kids);
const cell = () => h('div', { style: { minWidth: '0' } });

/* ===================================================================== */
/* Classification metrics                                                  */
/* ===================================================================== */
/* A toy classifier: each example gets a score in (0,1). Positives tend to score higher. */
function makeScores({ n, prev, sep, seed }) {
  const r = M.rng(seed), zp = [], zn = [];
  for (let i = 0; i < n; i++) { zp.push(M.randn(r)); zn.push(M.randn(r)); }
  const np = Math.max(1, Math.round(n * prev)), d = [];
  for (let i = 0; i < np; i++) d.push({ s: M.sigmoid(sep / 2 + zp[i]), y: 1 });
  for (let i = 0; i < n - np; i++) d.push({ s: M.sigmoid(-sep / 2 + zn[i]), y: 0 });
  return d;
}
function confusion(d, t) {
  const c = { tp: 0, fp: 0, fn: 0, tn: 0 };
  for (const e of d) { if (e.s >= t) c[e.y ? 'tp' : 'fp']++; else c[e.y ? 'fn' : 'tn']++; }
  return c;
}
function scoresOf({ tp, fp, fn, tn }) {
  const n = tp + fp + fn + tn;
  return { accuracy: (tp + tn) / n, precision: tp / (tp + fp), recall: tp / (tp + fn), fpr: fp / (fp + tn), f1: 2 * tp / (2 * tp + fp + fn), baseline: (fp + tn) / n };
}
/* sweep the threshold from high to low; tied scores move together */
function curves(d) {
  const s = d.slice().sort((a, b) => b.s - a.s); const P = s.filter(e => e.y).length, N = s.length - P;
  const roc = [[0, 0]], pr = []; let tp = 0, fp = 0, auc = 0, ap = 0, prevR = 0;
  for (let i = 0; i < s.length; i++) {
    if (s[i].y) tp++; else fp++;
    if (i + 1 < s.length && s[i + 1].s === s[i].s) continue;
    const x = fp / N, y = tp / P, [px, py] = roc[roc.length - 1];
    auc += (x - px) * (y + py) / 2; roc.push([x, y]);
    const prec = tp / (tp + fp); ap += (y - prevR) * prec; prevR = y; pr.push([y, prec]);
  }
  return { roc, pr, auc, ap, P, N };
}

/* two histograms back to back: positives upwards, negatives downwards, each scaled to its own tallest bar */
function histView(c, d, t) {
  const T = ui.theme(), g = c.g, B = 30, pos = new Array(B).fill(0), neg = new Array(B).fill(0);
  d.forEach(e => { (e.y ? pos : neg)[Math.min(B - 1, Math.floor(e.s * B))]++; });
  ui.clear(c);
  const L = 8, W = c.w - 16, mid = c.h / 2 - 6, H = mid - 20, mp = Math.max(1, ...pos), mn = Math.max(1, ...neg), bw = W / B;
  for (let i = 0; i < B; i++) {
    const flagged = (i + .5) / B >= t; g.globalAlpha = flagged ? 1 : .4;
    g.fillStyle = T.cat[1]; g.fillRect(L + i * bw + 1, mid - pos[i] / mp * H, bw - 2, pos[i] / mp * H);
    g.fillStyle = T.cat[0]; g.fillRect(L + i * bw + 1, mid, bw - 2, neg[i] / mn * H);
  }
  g.globalAlpha = 1; g.strokeStyle = T.muted; g.beginPath(); g.moveTo(L, mid); g.lineTo(L + W, mid); g.stroke();
  const x = L + t * W; g.strokeStyle = T.text; g.lineWidth = 2; g.beginPath(); g.moveTo(x, 6); g.lineTo(x, c.h - 18); g.stroke(); g.lineWidth = 1;
  g.font = '11px system-ui,sans-serif'; g.fillStyle = T.text; g.textAlign = 'left'; g.fillText('actually positive (up)', L, 12); g.fillText('actually negative (down)', L, c.h - 22);
  g.fillStyle = T.muted; g.fillText('score 0', L, c.h - 5); g.textAlign = 'right'; g.fillText('score 1', L + W, c.h - 5);
  g.textAlign = 'center'; g.fillText('flagged to the right of the line', L + W / 2, c.h - 5);
}
function curveViews(c1, c2, cv, now) {
  const T = ui.theme(), prev = cv.P / (cv.P + cv.N); ui.clear(c1); ui.clear(c2);
  ui.plot(c1.g, { x: 0, y: 0, w: c1.w, h: c1.h, xmin: 0, xmax: 1, ymin: 0, ymax: 1, xticks: 4, xlabel: 'false positive rate', ylabel: 'recall (TPR)',
    series: [{ pts: [[0, 0], [1, 1]], color: T.muted, width: 1, dash: [5, 4] }, { pts: cv.roc, color: T.accent, width: 2.5 }],
    dots: [{ x: now.fpr, y: now.recall, r: 6, color: T.bad }] });
  ui.plot(c2.g, { x: 0, y: 0, w: c2.w, h: c2.h, xmin: 0, xmax: 1, ymin: 0, ymax: 1, xticks: 4, xlabel: 'recall', ylabel: 'precision',
    series: [{ pts: [[0, prev], [1, prev]], color: T.muted, width: 1, dash: [5, 4] }, { pts: cv.pr, color: T.cat[2], width: 2.5 }],
    dots: Number.isFinite(now.precision) ? [{ x: now.recall, y: now.precision, r: 6, color: T.bad }] : [] });
}
const matrix = c => ui.table(['', 'Flagged positive', 'Flagged negative'], [
  ['<b>Actually positive</b>', `<b class="good">TP ${c.tp}</b> caught`, `<b class="bad">FN ${c.fn}</b> missed`],
  ['<b>Actually negative</b>', `<b class="bad">FP ${c.fp}</b> false alarm`, `<b class="good">TN ${c.tn}</b> left alone`]]);

function metricsPlay(el) {
  const S = { t: .5, prev: .2, sep: 2, seed: 4 };
  const th = ui.slider('decision threshold', { min: 0, max: 1, step: .01, value: S.t, fmt: v => v.toFixed(2), onInput: v => { S.t = v; draw(); } });
  const pv = ui.slider('share of positives', { min: .01, max: .6, step: .01, value: S.prev, fmt: v => Math.round(v * 100) + '%', onInput: v => { S.prev = v; draw(); } });
  const sp = ui.slider('model quality (class separation)', { min: 0, max: 5, step: .1, value: S.sep, fmt: v => v.toFixed(1), onInput: v => { S.sep = v; draw(); } });
  el.append(th, pv, sp, h('div', { class: 'row' }, ui.btn('Fresh sample', () => { S.seed++; draw(); }, 'sec'), ui.btn('Reset', () => { Object.assign(S, { t: .5, prev: .2, sep: 2, seed: 4 }); th.set(.5); pv.set(.2); sp.set(2); draw(); }, 'sec')));
  const hc = ui.canvas(el, 190), table = h('div');
  const st = {}; const stats = h('div', {}, ['accuracy', 'always say "no"', 'precision', 'recall', 'F1', 'false positive rate', 'ROC AUC', 'avg precision'].map(k => (st[k] = ui.stat(k, ''))));
  const note = h('div', { class: 'callout' });
  const a = cell(), b = cell(); el.append(table, stats, note, grid(a, b));
  const c1 = ui.canvas(a, 240), c2 = ui.canvas(b, 240);
  a.append(h('div', { class: 'small muted' }, 'ROC curve. Dashed line = random guessing.')); b.append(h('div', { class: 'small muted' }, 'Precision–recall curve. Dashed line = share of positives.'));
  function draw() {
    const d = makeScores({ n: 2000, prev: S.prev, sep: S.sep, seed: S.seed }), c = confusion(d, S.t), m = scoresOf(c), cv = curves(d);
    histView(hc, d, S.t); table.innerHTML = ''; table.append(matrix(c));
    st['accuracy'].set(pctS(m.accuracy)); st['always say "no"'].set(pctS(m.baseline)); st['precision'].set(pctS(m.precision)); st['recall'].set(pctS(m.recall));
    st['F1'].set(num(m.f1, 3)); st['false positive rate'].set(pctS(m.fpr)); st['ROC AUC'].set(num(cv.auc, 3)); st['avg precision'].set(num(cv.ap, 3));
    say(note, !(c.tp + c.fp) ? '<b>Nothing is flagged.</b> Recall is 0 and precision is undefined, because there are no flagged cases to be right or wrong about.'
      : m.accuracy < m.baseline ? `<b class="warn">Accuracy is below the do-nothing model</b> (${pctS(m.baseline)}), yet this model catches ${c.tp} positives and the do-nothing model catches none. Accuracy alone cannot tell you which is useful.`
        : `Of ${c.tp + c.fp} flagged cases, ${c.tp} are real (precision). Of ${c.tp + c.fn} real positives, ${c.tp} were caught (recall).`);
    curveViews(c1, c2, cv, m);
  }
  hc.redraw = c1.redraw = c2.redraw = draw; draw();
}

const FRAUD = { n: 2000, prev: .04, sep: 2.6, seed: 5 }, NEED_R = .75, NEED_P = .35;
const metricsTasks = [
  { title: 'Pick a fraud threshold', desc: `2,000 card payments, 80 of them fraud. The team requires <b>recall of at least ${NEED_R * 100}%</b> (catch the fraud) and <b>precision of at least ${NEED_P * 100}%</b> (do not drown reviewers in false alarms). Move the threshold until both hold.`,
    hint: 'Raising the threshold flags fewer payments: precision tends to rise and recall falls. The default 0.50 has plenty of recall to give away.',
    mount(el, { complete }) {
      let done = false; const d = makeScores(FRAUD);
      const th = ui.slider('decision threshold', { min: 0, max: 1, step: .01, value: .5, fmt: v => v.toFixed(2), onInput: () => draw() });
      el.append(th); const c = ui.canvas(el, 170), table = h('div'), sr = ui.stat(`recall (need ≥ ${NEED_R * 100}%)`, ''), sp = ui.stat(`precision (need ≥ ${NEED_P * 100}%)`, ''), sa = ui.stat('accuracy', ''), msg = h('div', { class: 'callout' });
      el.append(table, h('div', {}, sr, sp, sa), msg);
      function draw() {
        const t = th.get(), k = confusion(d, t), m = scoresOf(k), okR = m.recall >= NEED_R, okP = m.precision >= NEED_P;
        histView(c, d, t); table.innerHTML = ''; table.append(matrix(k)); sr.set(pctS(m.recall)); sp.set(pctS(m.precision)); sa.set(pctS(m.accuracy));
        msg.className = 'callout ' + (okR && okP ? 'good' : '');
        say(msg, okR && okP ? `<b>Both goals met.</b> ${k.tp} frauds caught, ${k.fn} missed, ${k.fp} honest payments sent to review.` : !okR && !okP ? 'Both goals are missed.' : okR ? `Recall is fine, but only ${pctS(m.precision)} of flagged payments are fraud.` : `Few false alarms, but ${k.fn} frauds slip through.`);
        if (okR && okP && !done) { done = true; complete(); }
      }
      c.redraw = draw; draw();
    } },
  { title: 'F1 from a confusion matrix', desc: 'A spam filter was tested on 1,000 emails: <b>TP = 45, FP = 15, FN = 30, TN = 910</b>.',
    hint: 'Precision = TP / (TP + FP). Recall = TP / (TP + FN). F1 = 2PR / (P + R).',
    mount(el, { complete }) { Task.numeric(el, { q: 'What is the F1 score, as a number between 0 and 1?', answer: 2 / 3, tol: .005, why: 'Precision = 45/60 = 0.75, recall = 45/75 = 0.60, F1 = 2 × 0.75 × 0.60 / 1.35 = 0.667. The 910 true negatives never appear.', hint: 'Precision is 0.75 and recall is 0.60. Take their harmonic mean.' }, complete); } },
];

const metricsLesson = {
  id: 'metrics', title: 'Classification metrics', tagline: 'A 98% accurate model can be completely useless. Learn what to measure instead.', time: '25 min',
  learn: `<p>A <b>classifier</b> answers a yes/no question: is this payment fraud, is this email spam. Most do not answer yes or no directly. They output a <b>score</b>, and you choose a <b>threshold</b> above which the case is flagged. Compare the flags with the truth and every case lands in one cell of the <b>confusion matrix</b>: true positive (TP), false positive (FP, a false alarm), false negative (FN, a miss) or true negative (TN).</p>
<ul>
<li><b>Accuracy</b> = (TP + TN) / all. Misleading when one class is rare.</li>
<li><b>Precision</b> = TP / (TP + FP): when it raises a flag, how often is it right?</li>
<li><b>Recall</b> = TP / (TP + FN): of the real positives, how many did it find? Also called true positive rate.</li>
<li><b>F1</b> = 2PR / (P + R), the harmonic mean of precision and recall. It is low if either one is low.</li>
<li><b>False positive rate</b> = FP / (FP + TN): the share of negatives that are wrongly flagged.</li>
</ul>
<p>Moving the threshold trades one error for the other. The <b>ROC curve</b> plots recall against false positive rate at every threshold. The <b>area under it (AUC)</b> is the probability that a random positive scores higher than a random negative: 0.5 is coin flipping, 1.0 is a perfect ranking. AUC judges the ranking only. It does not tell you which threshold to use.</p>
<p>When positives are rare, a small false positive rate can still mean mostly false alarms, so also read the <b>precision–recall curve</b>. Which error matters more is a business decision: a missed tumour and a wrongly filtered email do not cost the same.</p>`,
  example: `<p><b>1,000 card payments, 20 of them fraud.</b> At threshold 0.5 a model gives:</p>
<pre>                 flagged   not flagged
fraud (20)       TP = 14   FN =   6
honest (980)     FP = 30   TN = 950</pre>
<pre>accuracy  = (14 + 950) / 1000     = 0.964
precision = 14 / (14 + 30)        = 0.318
recall    = 14 / (14 + 6)         = 0.700
F1        = 2·14 / (2·14 + 30 + 6) = 0.438
FPR       = 30 / (30 + 950)       = 0.031</pre>
<p>A "model" that never flags anything scores accuracy 980/1000 = <b>0.980</b>, higher than ours, while catching nothing. And although only 3% of honest payments are flagged, two out of three flags are false alarms, because honest payments outnumber fraud 49 to 1.</p>
<p><b>AUC by counting pairs.</b> Two positives score 0.9 and 0.6; three negatives score 0.7, 0.3 and 0.2. Of the 2 × 3 = 6 positive–negative pairs, the positive scores higher in 5 (only 0.6 vs 0.7 is wrong), so AUC = 5/6 = <b>0.83</b>. A tie would count as half.</p>`,
  uses: [['Fraud and abuse detection', 'Pick a threshold that catches enough bad cases without exceeding what human reviewers can check.'], ['Medical screening', 'Recall comes first, because a miss is costly; a second, more precise test removes the false alarms.'], ['Spam and content filters', 'Precision comes first when blocking a legitimate message is worse than letting one bad one through.'], ['Judging LLM guardrails and graders', 'An injection detector or an LLM-as-judge is a classifier too: measure its precision and recall against human labels.']],
  play: {
    title: 'Move the threshold, watch every metric',
    desc: 'A toy model scores 2,000 examples. Try: set the share of positives to 2% and compare accuracy with the "always say no" model; slide the threshold from 0 to 1 and follow the red dot along both curves; set model quality to 0 and see AUC fall to about 0.5.',
    mount: metricsPlay,
  },
  tasks: metricsTasks,
  quiz: [
    { q: 'Only 1 in 1,000 transactions is fraud. A model reports 99.9% accuracy. What do you know?', o: ['It is excellent', 'Almost nothing: predicting "never fraud" scores the same', 'Its recall is 99.9%', 'Its precision is 99.9%'], a: 1, why: 'With rare positives, accuracy is dominated by the easy negatives. Look at precision and recall.' },
    { q: 'You raise the decision threshold. What normally happens?', o: ['Recall rises', 'Recall falls or stays the same, and fewer cases are flagged', 'ROC AUC rises', 'The number of false positives rises'], a: 1, why: 'A stricter threshold can only remove flags, so true positives cannot increase. AUC does not depend on the threshold.' },
    { q: 'A model has ROC AUC 0.80. This means…', o: ['80% of its predictions are correct', 'It should use threshold 0.8', 'A random positive outscores a random negative 80% of the time', '80% of flagged cases are real positives'], a: 2, why: 'AUC measures how well scores rank positives above negatives, across all thresholds.' },
  ],
  recap: ['The <b>confusion matrix</b> (TP, FP, FN, TN) is the source of every metric here.', '<b>Precision</b> asks how trustworthy a flag is; <b>recall</b> asks how much you caught; <b>F1</b> combines them.', 'The <b>threshold</b> is a product decision that trades false alarms against misses. Choose it on validation data using real costs.', '<b>ROC AUC</b> measures ranking quality over all thresholds; with rare positives, check the precision–recall curve too.'],
};

/* ===================================================================== */
/* Linear and logistic regression                                          */
/* ===================================================================== */
/* house sizes (square metres) and prices (thousands): price = 2·size + 50 + noise */
function makeHouses(seed) {
  const r = M.rng(seed);
  return Array.from({ length: 40 }, () => { const x = 40 + 100 * r(); return [x, 2 * x + 50 + 15 * M.randn(r)]; });
}
function exactLine(d) {
  const mx = M.mean(d.map(p => p[0])), my = M.mean(d.map(p => p[1]));
  let sxy = 0, sxx = 0; d.forEach(([x, y]) => { sxy += (x - mx) * (y - my); sxx += (x - mx) ** 2; });
  const m = sxy / sxx; return { m, b: my - m * mx };
}
const lineMse = (d, m, b) => M.mean(d.map(([x, y]) => (m * x + b - y) ** 2));
/* gradient descent on MSE; with std the feature is (x - mean) / sd while training */
function lineTrainer(d, std) {
  const xs = d.map(p => p[0]), mean = std ? M.mean(xs) : 0, sd = std ? Math.sqrt(M.mean(xs.map(x => (x - M.mean(xs)) ** 2))) : 1;
  const s = { w: 0, c: 0, steps: 0, hist: [] };
  s.line = () => ({ m: s.w / sd, b: s.c - s.w * mean / sd });
  s.loss = () => { const l = s.line(); return lineMse(d, l.m, l.b); };
  s.setLine = (m, b) => { s.w = m * sd; s.c = b + m * mean; s.hist = [s.loss()]; };
  s.hist.push(s.loss());
  s.run = (lr, n) => {
    for (let k = 0; k < n; k++) {
      if (!(s.hist[s.hist.length - 1] < 1e12)) return;
      let gw = 0, gc = 0; for (const [x, y] of d) { const f = (x - mean) / sd, e = s.w * f + s.c - y; gw += e * f; gc += e; }
      s.w -= lr * 2 * gw / d.length; s.c -= lr * 2 * gc / d.length; s.steps++; s.hist.push(s.loss());
    }
  };
  return s;
}
const bigFmt = v => (!Number.isFinite(v) || v > 1e6 ? 'huge' : v.toFixed(1));
const lrOf = v => Math.pow(10, v);
const lrFmt = v => { const x = lrOf(v); return x < .001 ? x.toExponential(1) : x.toFixed(x < .1 ? 4 : 2); };
function lineView(c, d, line) {
  const T = ui.theme(); ui.clear(c);
  const P = ui.plot(c.g, { x: 0, y: 0, w: c.w, h: c.h, xmin: 30, xmax: 150, ymin: 0, ymax: 400, xticks: 6, xlabel: 'size (square metres)', ylabel: 'price (thousands)' });
  const g = c.g; g.save(); g.beginPath(); g.rect(P.bx, P.by, P.bw, P.bh); g.clip();
  const ok = Number.isFinite(line.m) && Number.isFinite(line.b);
  if (ok) {
    g.strokeStyle = T.bad; g.globalAlpha = .5; d.forEach(([x, y]) => { g.beginPath(); g.moveTo(P.X(x), P.Y(y)); g.lineTo(P.X(x), P.Y(M.clamp(line.m * x + line.b, -1000, 1000))); g.stroke(); }); g.globalAlpha = 1;
    g.strokeStyle = T.accent; g.lineWidth = 2.5; g.beginPath(); g.moveTo(P.X(30), P.Y(M.clamp(line.m * 30 + line.b, -1e4, 1e4))); g.lineTo(P.X(150), P.Y(M.clamp(line.m * 150 + line.b, -1e4, 1e4))); g.stroke(); g.lineWidth = 1;
  }
  g.fillStyle = T.cat[2]; d.forEach(([x, y]) => { g.beginPath(); g.arc(P.X(x), P.Y(y), 4, 0, 7); g.fill(); }); g.restore();
}
function lossView(c, hist) {
  const pts = hist.map((v, i) => [i, Math.log10(Math.max(1, Math.min(v, 1e12)))]);
  ui.clear(c); ui.plot(c.g, { x: 0, y: 0, w: c.w, h: c.h, xmin: 0, xmax: Math.max(10, hist.length - 1), ymin: 0, ymax: Math.max(6, ...pts.map(p => p[1])), yticks: 3, xlabel: 'gradient descent step', ylabel: 'log10 of MSE', series: [{ pts, color: ui.theme().cat[1], width: 2.5 }] });
}

function linearTab(p) {
  const S = { lr: -5, std: false, out: false }; let d, tr, stop = null;
  const halt = () => { if (stop) stop(); stop = null; };
  const lr = ui.slider('learning rate', { min: -6, max: .2, step: .1, value: S.lr, fmt: lrFmt, onInput: v => { S.lr = v; } });
  const std = ui.toggle('Standardise the feature', S.std, v => { S.std = v; reset(); });
  const out = ui.toggle('Add one bad record (large house, tiny price)', S.out, v => { S.out = v; reset(); });
  const go = n => { tr.run(lrOf(S.lr), n); draw(); };
  p.append(lr, h('div', { class: 'row' }, std, out), h('div', { class: 'row' }, ui.btn('1 step', () => { halt(); go(1); }), ui.btn('50 steps', () => { halt(); go(50); }),
    ui.btn('Run', () => { halt(); let n = 0; stop = ui.every(() => { go(1); if (++n >= 80) halt(); }, 60); }, 'sec'), ui.btn('Reset', () => reset(), 'sec')));
  const c = ui.canvas(p, 260), st = ['slope', 'intercept', 'MSE', 'best possible MSE', 'R²', 'steps'].map(k => ui.stat(k, ''));
  const msg = h('div', { class: 'callout' }); p.append(h('div', {}, st), msg); const c2 = ui.canvas(p, 150);
  function reset() { halt(); d = makeHouses(2); if (S.out) d.push([138, 40]); tr = lineTrainer(d, S.std); draw(); }
  function draw() {
    const l = tr.line(), e = exactLine(d), loss = tr.loss(), best = lineMse(d, e.m, e.b), my = M.mean(d.map(q => q[1])), tot = M.mean(d.map(q => (q[1] - my) ** 2));
    lineView(c, d, l); lossView(c2, tr.hist);
    const show = (v, k) => (Math.abs(v) < 1e6 ? v.toFixed(k) : 'huge');
    [show(l.m, 2), show(l.b, 1), bigFmt(loss), best.toFixed(1), loss < 1e6 ? (1 - loss / tot).toFixed(3) : 'n/a', tr.steps].forEach((v, i) => st[i].set(v));
    say(msg, !(loss < 1e7) ? '<b class="bad">Diverged.</b> The steps overshoot and grow. Press Reset and lower the learning rate.'
      : loss <= best * 1.01 ? `<b class="good">Converged.</b> Each extra square metre adds about ${l.m.toFixed(2)} thousand to the predicted price.${S.out ? ' One bad record has pulled the whole line towards itself.' : ''}`
        : !tr.steps ? 'The model starts at price = 0. Press "50 steps".' : S.std ? 'Still improving. Take more steps or try a larger learning rate.' : 'Without standardising, the slope and intercept need very different step sizes, so the intercept crawls. Try the toggle.');
  }
  p.append(h('div', { class: 'row' }, ui.btn('Jump to the exact least-squares answer', () => { halt(); const e = exactLine(d); tr.setLine(e.m, e.b); draw(); }, 'sec sm')));
  c.redraw = c2.redraw = draw; reset();
}

/* two classes in a square from -3 to 3 */
function makePoints(kind, seed) {
  const r = M.rng(seed), d = [];
  for (let i = 0; i < 120; i++) {
    const y = i % 2;
    if (kind === 'ring') { const rad = y ? 1.1 * r() : 1.7 + .9 * r(), a = 2 * Math.PI * r(); d.push([rad * Math.cos(a), rad * Math.sin(a), y]); }
    else { const s = y ? 1 : -1; d.push([M.clamp(s * .9 + .8 * M.randn(r), -2.9, 2.9), M.clamp(s * .6 + .8 * M.randn(r), -2.9, 2.9), y]); }
  }
  return d;
}
const phi = (a, b, sq) => (sq ? [a, b, a * a, b * b] : [a, b]);
const logit = (m, a, b) => m.b + M.dot(m.w, phi(a, b, m.sq));
const newLogit = sq => ({ sq, w: sq ? [0, 0, 0, 0] : [0, 0], b: 0, steps: 0 });
function trainLogit(m, d, lr, l2, n) {
  for (let k = 0; k < n; k++) {
    const g = m.w.map(() => 0); let gb = 0;
    for (const [a, b, y] of d) { const f = phi(a, b, m.sq), e = M.sigmoid(m.b + M.dot(m.w, f)) - y; f.forEach((v, i) => { g[i] += e * v; }); gb += e; }
    m.w = m.w.map((w, i) => w - lr * (g[i] / d.length + l2 * w)); m.b -= lr * gb / d.length; m.steps++;
  }
}
function evalLogit(m, d) {
  let loss = 0, ok = 0;
  for (const [a, b, y] of d) { const z = logit(m, a, b); loss += Math.max(z, 0) - z * y + Math.log1p(Math.exp(-Math.abs(z))); if ((z >= 0 ? 1 : 0) === y) ok++; }
  return { loss: loss / d.length, acc: ok / d.length };
}
const equation = m => 'z = ' + m.b.toFixed(2) + m.w.map((w, i) => (w < 0 ? ' − ' : ' + ') + Math.abs(w).toFixed(2) + '·' + ['x₁', 'x₂', 'x₁²', 'x₂²'][i]).join('') + ',   p = sigmoid(z)';
/* shade = predicted probability; solid marks = the p = 0.5 boundary */
function logitView(c, d, m) {
  const T = ui.theme(), g = c.g; ui.clear(c);
  const bx = 44, by = 12, bw = c.w - 56, bh = c.h - 44, NX = 60, NY = 45, cw = bw / NX, ch = bh / NY, side = [];
  for (let i = 0; i < NX; i++) {
    side.push([]);
    for (let j = 0; j < NY; j++) {
      const p = M.sigmoid(logit(m, -3 + 6 * (i + .5) / NX, 3 - 6 * (j + .5) / NY)); side[i].push(p >= .5);
      g.globalAlpha = .06 + .38 * Math.abs(p - .5) * 2; g.fillStyle = T.cat[p >= .5 ? 1 : 0]; g.fillRect(bx + i * cw, by + j * ch, cw + .6, ch + .6);
    }
  }
  g.globalAlpha = 1; g.fillStyle = T.text;
  if (m.steps) for (let i = 0; i < NX; i++) for (let j = 0; j < NY; j++) {
    if (i && side[i][j] !== side[i - 1][j]) g.fillRect(bx + i * cw - 1, by + j * ch, 2, ch);
    if (j && side[i][j] !== side[i][j - 1]) g.fillRect(bx + i * cw, by + j * ch - 1, cw, 2);
  }
  ui.plot(g, { x: 0, y: 0, w: c.w, h: c.h, xmin: -3, xmax: 3, ymin: -3, ymax: 3, xticks: 6, yticks: 6, grid: false, xlabel: 'feature x₁', ylabel: 'feature x₂', dots: d.map(([x, y, k]) => ({ x, y, r: 4, color: T.cat[k ? 1 : 0], hollow: !k })) });
}

function logisticTab(p) {
  const S = { kind: 'blobs', sq: false, lr: .5, l2: 0 }; let d, m, stop = null;
  const halt = () => { if (stop) stop(); stop = null; };
  const kind = ui.seg([['blobs', 'Two clouds'], ['ring', 'Ring']], S.kind, v => { S.kind = v; reset(); });
  const sq = ui.toggle('Add squared features x₁², x₂²', S.sq, v => { S.sq = v; reset(); });
  const lr = ui.slider('learning rate', { min: .05, max: 1, step: .05, value: S.lr, fmt: v => v.toFixed(2), onInput: v => { S.lr = v; } });
  const l2 = ui.slider('L2 penalty λ', { min: 0, max: .5, step: .01, value: S.l2, fmt: v => v.toFixed(2), onInput: v => { S.l2 = v; } });
  const go = n => { trainLogit(m, d, S.lr, S.l2, n); draw(); };
  p.append(h('div', { class: 'row' }, kind, sq), lr, l2, h('div', { class: 'row' }, ui.btn('1 step', () => { halt(); go(1); }), ui.btn('100 steps', () => { halt(); go(100); }),
    ui.btn('Run', () => { halt(); let n = 0; stop = ui.every(() => { go(5); if (++n >= 60) halt(); }, 60); }, 'sec'), ui.btn('Reset', () => reset(), 'sec')));
  const c = ui.canvas(p, 300), sl = ui.stat('log loss', ''), sa = ui.stat('accuracy', ''), sw = ui.stat('weight size ‖w‖', ''), ss = ui.stat('steps', ''), eq = h('pre', { style: { whiteSpace: 'pre-wrap' } }), msg = h('div', { class: 'callout' });
  p.append(h('div', {}, sl, sa, sw, ss), eq, msg);
  function reset() { halt(); d = makePoints(S.kind, 5); m = newLogit(S.sq); draw(); }
  function draw() {
    const e = evalLogit(m, d); logitView(c, d, m); sl.set(e.loss.toFixed(3)); sa.set(pctS(e.acc)); sw.set(M.norm(m.w).toFixed(2)); ss.set(m.steps); eq.textContent = equation(m);
    say(msg, !m.steps ? 'All weights are zero, so every point gets probability 0.5. Press "100 steps".'
      : S.kind === 'ring' && !m.sq ? '<b class="warn">A straight boundary cannot separate a ring from its centre.</b> No amount of training fixes this; the features have to change.'
        : S.kind === 'ring' ? 'With squared features the model is still linear in its weights, but the boundary in the (x₁, x₂) plane is now a curve.' : 'The boundary is a straight line. Shading shows confidence: pale near the line, strong far from it. Raise λ to see smaller weights and softer probabilities.');
  }
  c.redraw = draw; reset();
}

const regressionTasks = [
  { title: 'Make gradient descent converge', desc: 'Same house data. Each click of <b>Train from zero (50 steps)</b> starts at price = 0. Get the <b>MSE within 1% of the best possible</b> in those 50 steps.',
    hint: 'No learning rate works on the raw feature: sizes around 90 make the slope far more sensitive than the intercept. Standardise first, then use a much larger rate.',
    mount(el, { complete }) {
      let done = false, std = false; const d = makeHouses(8), e = exactLine(d), best = lineMse(d, e.m, e.b), goal = best * 1.01;
      let last = lineTrainer(d, false);
      const lr = ui.slider('learning rate', { min: -6, max: .2, step: .1, value: -5, fmt: lrFmt });
      const tg = ui.toggle('Standardise the feature', false, v => { std = v; });
      const s = ui.stat('MSE after 50 steps', '—'), g = ui.stat('goal', '≤ ' + goal.toFixed(1)), msg = h('div', { class: 'callout' }, 'Set the controls, then train.');
      el.append(lr, h('div', { class: 'row' }, tg, ui.btn('Train from zero (50 steps)', () => {
        const t = lineTrainer(d, std); t.run(lrOf(lr.get()), 50); const l = t.loss(), ok = l <= goal; last = t; s.set(bigFmt(l)); draw();
        msg.className = 'callout ' + (ok ? 'good' : l > t.hist[0] ? 'bad' : 'warn');
        say(msg, ok ? '<b>Converged.</b>' : l > t.hist[0] ? '<b>Diverged:</b> the learning rate is too large.' : '<b>Not there yet:</b> the loss is still well above the best possible.');
        if (ok && !done) { done = true; complete(); }
      })), h('div', {}, s, g), msg);
      const c = ui.canvas(el, 230);
      const draw = () => lineView(c, d, last.line()); c.redraw = draw; draw();
    } },
  { title: 'Separate the ring', desc: 'One class sits inside a ring of the other. Train a <b>logistic regression</b> to at least <b>95% accuracy</b>.',
    hint: 'A linear boundary cannot do it. The distance from the centre depends on x₁² + x₂², so give the model those features, then train for a few hundred steps.',
    mount(el, { complete }) {
      let done = false; const d = makePoints('ring', 9); let m = newLogit(false);
      const sq = ui.toggle('Add squared features x₁², x₂²', false, v => { m = newLogit(v); draw(); });
      el.append(h('div', { class: 'row' }, sq, ui.btn('Train 100 steps', () => { trainLogit(m, d, .5, 0, 100); draw(); }), ui.btn('Reset', () => { m = newLogit(sq.get()); draw(); }, 'sec')));
      const c = ui.canvas(el, 280), sa = ui.stat('accuracy (need ≥ 95%)', ''), sl = ui.stat('log loss', ''), ss = ui.stat('steps', ''); el.append(h('div', {}, sa, sl, ss));
      function draw() { const e = evalLogit(m, d); logitView(c, d, m); sa.set(pctS(e.acc)); sl.set(e.loss.toFixed(3)); ss.set(m.steps); if (m.steps && e.acc >= .95 && !done) { done = true; complete(); } }
      c.redraw = draw; draw();
    } },
];

const regressionLesson = {
  id: 'regression', title: 'Linear & logistic regression', tagline: 'The two simplest models that learn from data, and still the first thing to try.', time: '30 min',
  learn: `<p><b>Regression</b> predicts from examples. <b>Linear regression</b> predicts a number, such as a price or a duration, as a weighted sum of input <b>features</b>:</p>
<pre>ŷ = w₁x₁ + w₂x₂ + … + b</pre>
<p>Training picks the weights that minimise the <b>mean squared error</b> between ŷ and the true y. There is an exact solution (<b>least squares</b>), and there is <b>gradient descent</b>, which nudges the weights downhill step by step. <b>R²</b> says what share of the variation in y the model explains: 1 is perfect, 0 is no better than always predicting the average.</p>
<p><b>Logistic regression</b> predicts a yes/no outcome. It computes the same weighted sum z, then squashes it into a probability with the <b>sigmoid</b>:</p>
<pre>p = 1 / (1 + e^(−z))</pre>
<p>It is trained with <b>log loss</b>, which punishes confident wrong answers heavily. The points where p = 0.5 form a straight <b>decision boundary</b>. Despite the name, it is used for classification; judge it with <a href="#/lesson/metrics">classification metrics</a>.</p>
<p>Why start here? Both are fast, cheap to serve and easy to explain: each weight says how the prediction moves when one feature changes and the others stay fixed. That is association, not proof of cause. Their limit is that they only add up features. Curves and interactions must be supplied as new features such as x² or x₁·x₂. Put features on comparable scales, and add a penalty on large weights (<b>regularisation</b>) when there are many features or little data.</p>`,
  example: `<p><b>Linear regression by hand.</b> Four points: (1, 2), (2, 3), (3, 5), (4, 6). The means are x̄ = 2.5 and ȳ = 4.</p>
<pre>slope     = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²
          = (3 + 0.5 + 0.5 + 3) / (2.25 + 0.25 + 0.25 + 2.25)
          = 7 / 5 = 1.4
intercept = ȳ − slope·x̄ = 4 − 1.4·2.5 = 0.5

predictions: 1.9  3.3  4.7  6.1
errors:      0.1 −0.3  0.3 −0.1   (y − ŷ)
MSE = 0.20 / 4 = 0.05
R²  = 1 − 0.20 / 10 = 0.98</pre>
<p><b>Logistic regression by hand.</b> A spam model learned z = −3 + 1.2·links + 2·urgent. An email with 2 links that says "urgent" gets z = −3 + 2.4 + 2 = 1.4, so p = sigmoid(1.4) = <b>0.80</b>. If it is spam the log loss is −ln 0.80 = 0.22; if it is not, −ln 0.20 = 1.62. Each extra link multiplies the <b>odds</b> p/(1−p) by e^1.2 ≈ 3.3.</p>`,
  uses: [['Forecasting a number', 'Delivery time, monthly cost or house price from a handful of measurable inputs.'], ['Risk scoring', 'Churn, credit default and fraud scores, where each weight has to be explained to a person.'], ['Baselines', 'Fit one before anything complex. If a large model barely beats it, the extra cost may not be worth it.'], ['On top of embeddings', 'A logistic regression over text embeddings is a cheap, fast classifier for routing or filtering LLM traffic.']],
  play: {
    title: 'Train both models yourself',
    desc: 'Linear tab: press "50 steps" on the raw feature, then tick "Standardise", raise the learning rate to about 0.1 and try again; add the bad record. Logistic tab: train on "Two clouds", then switch to "Ring" before and after adding squared features.',
    mount(el) { ui.tabs(el, [{ id: 'lin', label: 'Linear regression', mount: linearTab }, { id: 'log', label: 'Logistic regression', mount: logisticTab }]); },
  },
  tasks: regressionTasks,
  quiz: [
    { q: 'You need to predict whether a customer will cancel next month, with a probability. Which model fits?', o: ['Linear regression', 'Logistic regression', 'k-means clustering', 'A lookup table of past customers'], a: 1, why: 'The target is yes/no and the sigmoid keeps the output between 0 and 1. A straight line can leave that range.' },
    { q: 'In logistic regression, feature "support tickets" has weight 0.7. One extra ticket, other features unchanged…', o: ['adds 70 percentage points to the probability', 'multiplies the odds by about 2 (e^0.7)', 'adds 0.7 to the probability', 'proves tickets cause cancellation'], a: 1, why: 'Weights add to the log-odds, so the odds are multiplied by e^w. The change in probability depends on where you start.' },
    { q: 'The true relationship is U-shaped and your linear regression fits badly. What is the simplest fix?', o: ['Train for more steps', 'Lower the learning rate', 'Add x² as a feature', 'Remove the intercept'], a: 2, why: 'The model stays linear in its weights but can now draw a curve. More training cannot bend a straight line.' },
  ],
  recap: ['<b>Linear regression</b> predicts a number as a weighted sum; train it by minimising squared error.', '<b>Logistic regression</b> passes the weighted sum through a sigmoid to get a probability; train it with log loss.', 'Gradient descent behaves far better when features are <b>standardised</b>.', 'The boundary is linear in the features you supply: add transformed features for curves, and regularise to keep weights small.'],
};

const LESSONS = [regressionLesson, metricsLesson];
let mod = LML.byId['classic-ml'];
if (!mod) { LML.addModule({ id: 'classic-ml', num: 11, icon: '📈', title: 'Classic machine learning', blurb: 'The well-known methods behind most predictions.', lessons: [] }); mod = LML.byId['classic-ml']; }
LESSONS.forEach(l => { l.module = mod; l.idx = mod.lessons.length; l.num = mod.num + '.' + (l.idx + 1); mod.lessons.push(l); });
})();
