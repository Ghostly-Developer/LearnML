/* Module 1 — ML foundations: vectors, probability, learning types, loss, gradient descent, overfitting. */
(function () {
'use strict';
const { h, ui, M, Task, esc } = LML;

/* ===================================================================== */
/* PURE LOGIC (no DOM) — kept together so it can be unit-tested in node   */
/* ===================================================================== */
/*PURE-START*/
function vecInfo(a, b) {
  const na = M.norm(a), nb = M.norm(b), cos = M.cos(a, b);
  return { na, nb, dot: M.dot(a, b), cos, ang: Math.acos(M.clamp(cos, -1, 1)) * 180 / Math.PI };
}

/* ---- probability ---- */
function bayes(prior, sens, fpr, N = 1000) {
  const nSick = Math.round(prior * N), nTP = Math.round(nSick * sens), nFN = nSick - nTP;
  const nFP = Math.round((N - nSick) * fpr), nTN = N - nSick - nFP;
  const post = (prior * sens) / (prior * sens + (1 - prior) * fpr);
  return { nSick, nTP, nFN, nFP, nTN, post };
}
function entropyBits(p) { return -p.reduce((s, x) => s + (x > 0 ? x * Math.log2(x) : 0), 0); }

/* ---- kNN / k-means ---- */
function knnPredict(pts, k, x, y, skip) {
  const d = [];
  for (let i = 0; i < pts.length; i++) if (i !== skip) d.push([(pts[i].x - x) ** 2 + (pts[i].y - y) ** 2, pts[i].c]);
  d.sort((a, b) => a[0] - b[0]);
  const v = [0, 0, 0, 0, 0, 0], kk = Math.min(k, d.length);
  for (let j = 0; j < kk; j++) v[d[j][1]] += 1 + 0.001 * (kk - j); // tie-break: nearer neighbours win
  return d.length ? M.argmax(v) : 0;
}
function knnLOO(pts, k) {
  if (pts.length < 2) return NaN;
  let ok = 0; pts.forEach((p, i) => { if (knnPredict(pts, k, p.x, p.y, i) === p.c) ok++; });
  return ok / pts.length;
}
function kmInit(pts, k, seed) {
  const r = M.rng(seed); k = Math.min(k, pts.length);
  const cs = []; if (!pts.length) return cs;
  const p0 = pts[Math.floor(r() * pts.length)]; cs.push([p0.x, p0.y]);
  while (cs.length < k) {
    const d2 = pts.map(p => Math.min(...cs.map(c => (p.x - c[0]) ** 2 + (p.y - c[1]) ** 2)));
    const tot = M.sum(d2); let t = r() * tot, j = 0;
    for (; j < d2.length - 1; j++) { t -= d2[j]; if (t <= 0) break; }
    cs.push([pts[j].x, pts[j].y]);
  }
  return cs;
}
function nearestC(cs, x, y) { let b = 0, bd = Infinity; cs.forEach((c, i) => { const d = (x - c[0]) ** 2 + (y - c[1]) ** 2; if (d < bd) { bd = d; b = i; } }); return b; }
function kmStep(pts, cs) {
  const sums = cs.map(() => [0, 0, 0]); let inertia = 0;
  pts.forEach(p => { const j = nearestC(cs, p.x, p.y); sums[j][0] += p.x; sums[j][1] += p.y; sums[j][2]++; inertia += (p.x - cs[j][0]) ** 2 + (p.y - cs[j][1]) ** 2; });
  const next = cs.map((c, j) => (sums[j][2] ? [sums[j][0] / sums[j][2], sums[j][1] / sums[j][2]] : c.slice()));
  const moved = next.some((c, j) => Math.hypot(c[0] - cs[j][0], c[1] - cs[j][1]) > 1e-6);
  return { cs: next, moved, inertia };
}
function genPreset(name) {
  const r = M.rng(name.length * 97 + 5), pts = [], n = M.randn;
  const blob = (cx, cy, s, c, m) => { for (let i = 0; i < m; i++) pts.push({ x: cx + n(r) * s, y: cy + n(r) * s, c }); };
  if (name === 'Two blobs') { blob(.6, .5, .11, 0, 25); blob(1.4, .5, .11, 1, 25); }
  else if (name === 'Three blobs') { blob(.5, .3, .1, 0, 20); blob(1.0, .75, .1, 1, 20); blob(1.5, .3, .1, 2, 20); }
  else if (name === 'Two moons') {
    for (let i = 0; i < 30; i++) { const t = Math.PI * i / 29; pts.push({ x: .75 + .5 * Math.cos(t) + n(r) * .03, y: .62 - .4 * Math.sin(t) + n(r) * .03, c: 0 }); pts.push({ x: 1.25 - .5 * Math.cos(t) + n(r) * .03, y: .38 + .4 * Math.sin(t) + n(r) * .03, c: 1 }); }
  } else { blob(.85, .5, .2, 0, 30); blob(1.15, .5, .2, 1, 30); } // Overlapping
  return pts.map(p => ({ x: M.clamp(p.x, .02, 1.98), y: M.clamp(p.y, .02, .98), c: p.c }));
}

/* ---- linear regression / loss ---- */
function makeLineData() {
  const r = M.rng(11), pts = [], n = 18;
  for (let i = 0; i < n; i++) { const x = .5 + 9 * (i + r() * .8) / n; pts.push([x, 2 * x + 1 + 1.5 * M.randn(r)]); }
  return pts;
}
const OUTLIER = [8.5, -6];
function lineLoss(pts, m, b, kind) {
  let s = 0; for (const [x, y] of pts) { const e = m * x + b - y; s += kind === 'mae' ? Math.abs(e) : e * e; } return s / pts.length;
}
function wls(pts, w) {
  let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  pts.forEach(([x, y], i) => { sw += w[i]; sx += w[i] * x; sy += w[i] * y; sxx += w[i] * x * x; sxy += w[i] * x * y; });
  const m = (sw * sxy - sx * sy) / (sw * sxx - sx * sx); return [m, (sy - m * sx) / sw];
}
function bestLine(pts, kind) {
  let [m, b] = wls(pts, pts.map(() => 1));
  if (kind === 'mae') for (let it = 0; it < 80; it++) { [m, b] = wls(pts, pts.map(([x, y]) => 1 / Math.max(Math.abs(m * x + b - y), 1e-3))); }
  return [m, b];
}

/* ---- gradient descent ---- */
const f1 = x => 0.1 * x ** 4 - 0.8 * x * x + 0.3 * x;
const df1 = x => 0.4 * x ** 3 - 1.6 * x + 0.3;
function descend(lr, x0, maxSteps, tolGrad = 0.01) {
  const path = [x0]; let x = x0, diverged = false, steps = -1;
  if (Math.abs(df1(x)) < tolGrad) steps = 0;
  for (let i = 1; i <= maxSteps && steps < 0; i++) {
    x -= lr * df1(x); path.push(x);
    if (!Number.isFinite(x) || Math.abs(x) > 50) { diverged = true; break; }
    if (Math.abs(df1(x)) < tolGrad) steps = i;
  }
  return { path, diverged, converged: steps >= 0 && !diverged, steps, x, grad: df1(x) };
}
function backprop(x, w1, w2, t) {
  const z = w1 * x, hh = Math.max(0, z), yh = w2 * hh, L = (yh - t) ** 2;
  const dY = 2 * (yh - t), dW2 = dY * hh, dH = dY * w2, dZ = z > 0 ? dH : 0, dW1 = dZ * x;
  return { z, h: hh, yh, L, dY, dW2, dH, dZ, dW1 };
}

/* ---- polynomial regression (Chebyshev basis for numerical stability) ---- */
function basis(x, deg) { const f = [1, x]; for (let k = 2; k <= deg; k++) f.push(2 * x * f[k - 1] - f[k - 2]); return f.slice(0, deg + 1); }
function solve(A, b) {
  const n = b.length; A = A.map((r, i) => r.concat([b[i]]));
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    if (Math.abs(A[c][c]) < 1e-14) A[c][c] = 1e-14;
    for (let r = c + 1; r < n; r++) { const f = A[r][c] / A[c][c]; for (let k = c; k <= n; k++) A[r][k] -= f * A[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { let s = A[i][n]; for (let j = i + 1; j < n; j++) s -= A[i][j] * x[j]; x[i] = s / A[i][i]; }
  return x;
}
function polyFit(pts, deg, lam) {
  const n = deg + 1, A = Array.from({ length: n }, () => new Array(n).fill(0)), b = new Array(n).fill(0);
  for (const [x, y] of pts) { const f = basis(x, deg); for (let i = 0; i < n; i++) { b[i] += f[i] * y; for (let j = 0; j < n; j++) A[i][j] += f[i] * f[j]; } }
  for (let i = 0; i < n; i++) A[i][i] += 1e-8 + lam;
  return solve(A, b);
}
const polyEval = (w, x) => { const f = basis(x, w.length - 1); let s = 0; for (let i = 0; i < w.length; i++) s += w[i] * f[i]; return s; };
const rmse = (w, pts) => Math.sqrt(M.mean(pts.map(([x, y]) => (polyEval(w, x) - y) ** 2)));
const trueFn = x => Math.sin(3 * x);
function makeSplit(seed) {
  const r = M.rng(seed), mk = n => Array.from({ length: n }, () => { const x = r() * 2 - 1; return [x, trueFn(x) + 0.25 * M.randn(r)]; });
  return { train: mk(14), val: mk(10), test: mk(150) };
}
/*PURE-END*/

/* ===================================================================== */
/* UI helpers                                                              */
/* ===================================================================== */
const cat = i => ui.theme().cat[i % 6];
function arrow(g, x0, y0, x1, y1, color, w) {
  g.save(); g.strokeStyle = color; g.fillStyle = color; g.lineWidth = w || 2.5; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
  const a = Math.atan2(y1 - y0, x1 - x0), L = 10;
  if (Math.hypot(x1 - x0, y1 - y0) > 4) { g.beginPath(); g.moveTo(x1, y1); g.lineTo(x1 - L * Math.cos(a - .4), y1 - L * Math.sin(a - .4)); g.lineTo(x1 - L * Math.cos(a + .4), y1 - L * Math.sin(a + .4)); g.closePath(); g.fill(); }
  g.restore();
}
function seg(g, x0, y0, x1, y1, color, w, dash) { g.save(); g.strokeStyle = color; g.lineWidth = w || 1; g.setLineDash(dash || []); g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); g.restore(); }
function label(g, s, x, y, color, align, font) { g.save(); g.fillStyle = color; g.font = font || 'bold 13px system-ui,sans-serif'; g.textAlign = align || 'left'; g.fillText(s, x, y); g.restore(); }
function dot(g, x, y, r, fill, stroke) { g.beginPath(); g.arc(x, y, r, 0, 6.2832); if (fill) { g.fillStyle = fill; g.fill(); } if (stroke) { g.strokeStyle = stroke; g.lineWidth = 2; g.stroke(); } }
/* centred plane: world (x,y) with y up, +-R visible vertically */
function plane(c, R) { const s = Math.min(c.w, c.h) / (2 * R), cx = c.w / 2, cy = c.h / 2; return { s, cx, cy, X: x => cx + x * s, Y: y => cy - y * s, iX: p => (p - cx) / s, iY: p => (cy - p) / s }; }
function drawGrid(c, p, R, t) {
  const g = c.g; const xr = Math.ceil(c.w / 2 / p.s);
  for (let k = -xr; k <= xr; k++) seg(g, p.X(k), 0, p.X(k), c.h, t.border, k === 0 ? 2 : 1);
  for (let k = -Math.ceil(R); k <= Math.ceil(R); k++) seg(g, 0, p.Y(k), c.w, p.Y(k), t.border, k === 0 ? 2 : 1);
}
const say = (el, html) => { el.innerHTML = html; };
const chip = (ok, text) => `<span class="${ok ? 'good' : 'muted'}">${ok ? '✔' : '○'} ${text}</span>`;

/* ===================================================================== */
/* Lesson 1 — Vectors & matrices                                           */
/* ===================================================================== */
function vecPad(el, onChange) {
  const c = ui.canvas(el, 300), R = 5, st = { a: [3, 1], b: [1, 3] };
  function draw() {
    const g = c.g, t = ui.theme(), p = plane(c, R); ui.clear(c); drawGrid(c, p, R, t);
    if (M.norm(st.a) > .01 && M.norm(st.b) > .01) {
      const ta = Math.atan2(st.a[1], st.a[0]), tb = Math.atan2(st.b[1], st.b[0]); let d = tb - ta;
      while (d > Math.PI) d -= 2 * Math.PI; while (d <= -Math.PI) d += 2 * Math.PI;
      g.beginPath(); g.arc(p.X(0), p.Y(0), 28, -ta, -tb, d > 0); g.strokeStyle = t.warn; g.lineWidth = 2.5; g.stroke();
    }
    [['a', t.cat[0]], ['b', t.cat[2]]].forEach(([k, col]) => {
      const v = st[k]; arrow(g, p.X(0), p.Y(0), p.X(v[0]), p.Y(v[1]), col, 3);
      dot(g, p.X(v[0]), p.Y(v[1]), 7, t.panel, col); label(g, k, p.X(v[0]) + 10, p.Y(v[1]) - 10, col);
    });
  }
  const P = () => plane(c, R);
  ui.drag(c.cv, () => [[P().X(st.a[0]), P().Y(st.a[1])], [P().X(st.b[0]), P().Y(st.b[1])]], (i, x, y) => {
    const p = P(), v = [M.clamp(Math.round(p.iX(x) * 10) / 10, -R, R), M.clamp(Math.round(p.iY(y) * 10) / 10, -R, R)];
    if (i === 0) st.a = v; else st.b = v; draw(); onChange && onChange(st);
  });
  c.redraw = draw; draw();
  return { st, draw, c };
}

function matrixTab(p) {
  const A = [1, 0, 0, 1], v = [1, 1], R = 4; let c;
  const names = ['a (x→x)', 'b (y→x)', 'c (x→y)', 'd (y→y)'];
  const info = h('div', { class: 'small', style: { margin: '4px 0' } });
  const sl = names.map((n, i) => ui.slider(n, { min: -2, max: 2, step: .05, value: A[i], fmt: x => x.toFixed(2), onInput: x => { A[i] = x; draw(); } }));
  const presets = { Identity: [1, 0, 0, 1], 'Rotate 45°': [.71, -.71, .71, .71], 'Rotate 90°': [0, -1, 1, 0], 'Scale x2, y0.5': [2, 0, 0, .5], Shear: [1, 1, 0, 1], 'Flip x': [-1, 0, 0, 1], 'Squash (det=0)': [1, 1, .5, .5] };
  p.append(h('div', { class: 'row' }, Object.entries(presets).map(([n, m]) => ui.btn(n, () => { m.forEach((x, i) => { A[i] = x; sl[i].set(x); }); draw(); }, 'sec sm'))));
  sl.forEach(s => p.append(s));
  c = ui.canvas(p, 320); p.append(info);
  const Tm = (x, y) => [A[0] * x + A[1] * y, A[2] * x + A[3] * y];
  function draw() {
    const g = c.g, t = ui.theme(), P = plane(c, R); ui.clear(c);
    const xr = Math.ceil(c.w / 2 / P.s) + 1, L = 14;
    for (let k = -xr; k <= xr; k++) seg(g, P.X(k), 0, P.X(k), c.h, t.border, k === 0 ? 2 : 1);
    for (let k = -R - 1; k <= R + 1; k++) seg(g, 0, P.Y(k), c.w, P.Y(k), t.border, k === 0 ? 2 : 1);
    g.save(); g.globalAlpha = .55;
    for (let k = -L; k <= L; k++) {
      const a = Tm(k, -L), b = Tm(k, L), a2 = Tm(-L, k), b2 = Tm(L, k);
      seg(g, P.X(a[0]), P.Y(a[1]), P.X(b[0]), P.Y(b[1]), t.accent, 1.2); seg(g, P.X(a2[0]), P.Y(a2[1]), P.X(b2[0]), P.Y(b2[1]), t.accent, 1.2);
    }
    g.restore();
    const sq = [[0, 0], [1, 0], [1, 1], [0, 1]].map(q => Tm(q[0], q[1]));
    g.beginPath(); sq.forEach((q, i) => (i ? g.lineTo(P.X(q[0]), P.Y(q[1])) : g.moveTo(P.X(q[0]), P.Y(q[1])))); g.closePath();
    g.globalAlpha = .22; g.fillStyle = t.warn; g.fill(); g.globalAlpha = 1; g.strokeStyle = t.warn; g.lineWidth = 2; g.stroke();
    const i1 = Tm(1, 0), j1 = Tm(0, 1), av = Tm(v[0], v[1]);
    arrow(g, P.X(0), P.Y(0), P.X(i1[0]), P.Y(i1[1]), t.cat[0], 3); label(g, 'î', P.X(i1[0]) + 6, P.Y(i1[1]) - 6, t.cat[0]);
    arrow(g, P.X(0), P.Y(0), P.X(j1[0]), P.Y(j1[1]), t.cat[1], 3); label(g, 'ĵ', P.X(j1[0]) + 6, P.Y(j1[1]) - 6, t.cat[1]);
    seg(g, P.X(0), P.Y(0), P.X(v[0]), P.Y(v[1]), t.muted, 2, [4, 4]);
    arrow(g, P.X(0), P.Y(0), P.X(av[0]), P.Y(av[1]), t.cat[2], 3); dot(g, P.X(v[0]), P.Y(v[1]), 6, t.panel, t.muted); label(g, 'v', P.X(v[0]) + 8, P.Y(v[1]) - 8, t.muted);
    label(g, 'Av', P.X(av[0]) + 8, P.Y(av[1]) - 8, t.cat[2]);
    const det = A[0] * A[3] - A[1] * A[2];
    say(info, `A = [[${A[0].toFixed(2)}, ${A[1].toFixed(2)}], [${A[2].toFixed(2)}, ${A[3].toFixed(2)}]] &nbsp; v = (${v[0]}, ${v[1]}) → <b>Av = (${av[0].toFixed(2)}, ${av[1].toFixed(2)})</b><br>` +
      `det(A) = <b>${det.toFixed(2)}</b> — the yellow unit square's area is multiplied by |det|` + (det < -1e-9 ? ' and the plane is <b>flipped</b>' : '') + (Math.abs(det) < 0.02 ? '. <span class="bad">det≈0: everything collapses onto a line — information is destroyed.</span>' : '.'));
  }
  ui.drag(c.cv, () => { const P = plane(c, R); return [[P.X(v[0]), P.Y(v[1])]]; }, (i, x, y) => { const P = plane(c, R); v[0] = M.clamp(Math.round(P.iX(x) * 10) / 10, -R, R); v[1] = M.clamp(Math.round(P.iY(y) * 10) / 10, -R, R); draw(); });
  c.redraw = draw; draw();
}

const L1 = {
  id: 'vectors', title: 'Vectors & matrices', tagline: 'Everything a model touches — words, images, users — becomes a list of numbers.', time: '20 min',
  learn: `<p>A <b>vector</b> is just an ordered list of numbers: <code>[3, 1]</code> is an arrow from the origin to the point (3, 1); a 1,536-number embedding of a sentence is the same idea in 1,536 dimensions. Think of a database row with only numeric columns — each row is a point in space, and "similar rows" are points that sit close together or point the same way.</p>
<p>Two operations do most of the work:</p>
<ul>
<li><b>Dot product</b> <code>a·b = a₁b₁ + a₂b₂ + …</code> — multiply matching entries and add. Geometrically, <code>a·b = |a|·|b|·cos θ</code>, so it is large when the vectors point the same way, zero when they are perpendicular, negative when they oppose.</li>
<li><b>Cosine similarity</b> <code>cos θ = a·b / (|a||b|)</code> — the dot product with lengths divided out. It is always between −1 and 1 and measures <i>direction only</i>. This is the standard "how similar are these two embeddings?" score.</li>
</ul>
<p>A <b>matrix</b> is a grid of numbers that acts as a function on vectors: <code>y = A·x</code>. Every row of A is a dot product with x. Geometrically a 2×2 matrix stretches, rotates, shears or flips the whole plane — its columns are where the unit arrows î=(1,0) and ĵ=(0,1) land. The <b>determinant</b> says how much areas scale (0 means the matrix squashes the plane onto a line, so it cannot be undone).</p>
<p>A neural-network layer is exactly <code>output = W·input + b</code> followed by a non-linearity. A grayscale image is a matrix of pixel values. Matrix multiplication on GPUs is the single operation modern AI is built on.</p>`,
  example: `<p><b>Which document is closest to the query?</b> Use tiny 3-number "embeddings" of (sport, money, tech):</p>
<pre>query  q = [0.9, 0.1, 0.0]   ("football score")
doc A  a = [0.8, 0.2, 0.1]   ("match report")
doc B  b = [0.1, 0.9, 0.3]   ("stock news")</pre>
<p>q·a = 0.9·0.8 + 0.1·0.2 + 0 = <b>0.74</b>, |q| = √0.82 = 0.906, |a| = √0.69 = 0.831 → cos = 0.74 / (0.906·0.831) = <b>0.98</b> (nearly the same direction).<br>
q·b = 0.09 + 0.09 + 0 = <b>0.18</b>, |b| = √0.91 = 0.954 → cos = 0.18 / (0.906·0.954) = <b>0.21</b>.</p>
<p>Document A wins by a mile. A vector database does exactly this, just with 1,000+ dimensions and millions of rows. And the matrix step: if <code>A = [[0,−1],[1,0]]</code> then <code>A·(1,0) = (0,1)</code> and <code>A·(0,1) = (−1,0)</code> — a 90° rotation, read straight off the columns.</p>`,
  uses: [['Semantic search', 'Query and documents become embedding vectors; the nearest vectors by cosine similarity are the results.'], ['Images as matrices', 'A 28×28 digit is a matrix of 784 pixel values; a convolution or a dense layer is matrix arithmetic on it.'], ['Linear layers', 'Every layer of a transformer is mostly big matrix multiplications — a 70B-parameter model is ~70 billion matrix entries.'], ['Recommendations', 'Users and items are vectors; the dot product predicts "how much will this user like this item".']],
  play: {
    title: 'Vectors on a plane, and a matrix that warps it',
    desc: 'Tab 1: drag the tips of <b>a</b> and <b>b</b>. Make them point the same way and watch cosine → 1; make a right angle and cosine → 0 (dot product 0). Notice that stretching a vector changes the dot product but <i>not</i> the cosine. Tab 2: try the presets, then drag a slider so det = 0 and see the plane collapse.',
    mount(el) {
      ui.tabs(el, [
        { id: 'dot', label: 'Dot product & cosine', mount(p) {
          const sD = ui.stat('a · b', ''), sA = ui.stat('|a|', ''), sB = ui.stat('|b|', ''), sC = ui.stat('cosine', ''), sT = ui.stat('angle', '');
          p.append(h('div', { class: 'row' }, sD, sA, sB, sC, sT)); const note = h('div', { class: 'callout' });
          const update = st => {
            const i = vecInfo(st.a, st.b); sD.set(M.fmt(i.dot, 2)); sA.set(M.fmt(i.na, 2)); sB.set(M.fmt(i.nb, 2)); sC.set(M.fmt(i.cos, 3)); sT.set(M.fmt(i.ang, 1) + '°');
            say(note, i.na < .05 || i.nb < .05 ? 'A zero vector has no direction — cosine is undefined.' : i.cos > .95 ? '<b>Almost the same direction</b> — very similar (cosine ≈ 1).' : Math.abs(i.cos) < .05 ? '<b>Perpendicular (orthogonal)</b> — dot product 0, "unrelated" in embedding terms.' : i.cos < -.95 ? '<b>Opposite directions</b> — cosine ≈ −1.' : i.cos > 0 ? 'Pointing broadly the same way (positive dot product).' : 'Pointing broadly apart (negative dot product).');
          };
          const pad = vecPad(p, update); p.append(note); update(pad.st);
        } },
        { id: 'mat', label: 'Matrix as transformation', mount: matrixTab },
      ]);
    },
  },
  tasks: [{
    title: 'Steer the similarity', desc: 'Drag the vectors so that <b>both</b> goals are reached at some point: (1) cosine similarity <b>&gt; 0.95</b>, and (2) cosine <b>|cos| &lt; 0.05</b> (orthogonal). Keep both vectors at least 1 unit long (a zero vector would cheat).',
    hint: 'For goal 2, if a = (3, 1) then b = (−1, 3) has dot product −3 + 3 = 0. Swap the numbers and flip one sign.',
    mount(el, { complete }) {
      const g = { hi: false, ortho: false }, status = h('div', { class: 'small', style: { margin: '6px 0' } }), live = h('div', { class: 'small muted' });
      const upd = st => {
        const i = vecInfo(st.a, st.b), ok = i.na >= 1 && i.nb >= 1;
        if (ok && i.cos > .95) g.hi = true; if (ok && Math.abs(i.cos) < .05) g.ortho = true;
        say(status, chip(g.hi, 'Goal 1: cosine &gt; 0.95') + ' &nbsp; ' + chip(g.ortho, 'Goal 2: |cosine| &lt; 0.05'));
        say(live, `now: cos = <b>${M.fmt(i.cos, 3)}</b>, |a| = ${M.fmt(i.na, 2)}, |b| = ${M.fmt(i.nb, 2)}` + (ok ? '' : ' — <span class="bad">vectors too short</span>'));
        if (g.hi && g.ortho) complete();
      };
      el.append(status, live); const pad = vecPad(el, upd); upd(pad.st);
    },
  }],
  quiz: [
    { q: 'Two embeddings have cosine similarity 0.02. What does that most plausibly mean?', o: ['They are nearly identical', 'They point in almost perpendicular directions — essentially unrelated', 'They are exact opposites', 'One of them is a zero vector'], a: 1, why: 'cos ≈ 0 means near-orthogonal: the vectors share almost nothing; −1 would be opposite and +1 identical.' },
    { q: 'You double every number in vector a (so it is twice as long, same direction). What happens?', o: ['Dot product and cosine both double', 'Dot product doubles, cosine is unchanged', 'Cosine doubles, dot product is unchanged', 'Neither changes'], a: 1, why: 'a·b scales with length, but cosine divides the lengths out, which is why it is preferred for comparing embeddings.' },
    { q: 'A 2×2 matrix has determinant 0. What does it do to the plane?', o: ['Rotates it by 90°', 'Doubles all areas', 'Collapses it onto a line (or point), so the transformation cannot be undone', 'Leaves it unchanged'], a: 2, why: 'det = area scaling factor; zero means a dimension is lost and the matrix has no inverse.' },
  ],
  recap: ['A vector is a list of numbers = a point/arrow; embeddings are vectors with hundreds or thousands of entries.', 'Dot product measures alignment; <b>cosine similarity</b> = dot product with lengths removed (direction only, −1…1).', 'A matrix is a function on vectors: its columns show where the basis arrows land; det = area scaling.', 'Neural-network layers, images and embeddings are all just vectors and matrices.'],
};

/* ===================================================================== */
/* Lesson 2 — Probability basics                                           */
/* ===================================================================== */
function softmaxTab(p, opt) {
  const names = ['mat', 'sofa', 'roof', 'moon'], logits = [3, 2, 1, -1]; let T = 1, seed = 1;
  const sls = names.map((n, i) => ui.slider('logit "' + n + '"', { min: -5, max: 8, step: .1, value: logits[i], fmt: x => x.toFixed(1), onInput: x => { logits[i] = x; draw(true); } }));
  const tsl = ui.slider('temperature T', { min: .1, max: 3, step: .05, value: 1, fmt: x => x.toFixed(2), onInput: x => { T = x; draw(true); } });
  sls.forEach(s => p.append(s)); p.append(tsl);
  const sum = ui.stat('sum of probs', ''), ent = ui.stat('entropy (bits)', '');
  p.append(h('div', { class: 'small muted' }, 'Prompt: "The cat sat on the ___" — the model scores each candidate next word with a raw logit.'));
  p.append(h('div', { class: 'small', style: { fontWeight: 600, marginTop: '8px' } }, 'Theory: softmax(logits / T)'));
  const th = ui.bars(p, names); p.append(h('div', { class: 'small', style: { fontWeight: 600, marginTop: '8px' } }, 'Empirical: histogram of drawn samples'));
  const em = ui.bars(p, names); const info = h('div', { class: 'small muted' });
  p.append(h('div', { class: 'row' }, ui.btn('Draw 1000 samples', () => {
    const r = M.rng(seed++ * 7919), pr = M.softmax(logits, T), cnt = [0, 0, 0, 0]; for (let i = 0; i < 1000; i++) cnt[M.sample(pr, r)]++;
    em(cnt.map(c => c / 1000)); say(info, 'counts: ' + names.map((n, i) => `<b>${n}</b> ${cnt[i]}`).join(' · ') + ' — close to the theory bars, but not identical: sampling is random.');
  }), sum, ent), info);
  function draw(reset) { const pr = M.softmax(logits, T); th(pr, { hl: M.argmax(pr) }); sum.set(M.fmt(M.sum(pr), 3)); ent.set(M.fmt(entropyBits(pr), 2)); if (reset) { em([0, 0, 0, 0]); say(info, 'Press "Draw 1000 samples" to compare with theory.'); } }
  draw(true);
}
function bayesTab(p) {
  const S = { prior: 1, sens: 90, fpr: 5 };
  const sl = [['prior: % who have the disease', 'prior', .1, 50, .1], ['sensitivity: % of sick who test positive', 'sens', 50, 100, .5], ['false-positive rate: % of healthy testing positive', 'fpr', .5, 30, .5]]
    .map(([l, k, mn, mx, st]) => ui.slider(l, { min: mn, max: mx, step: st, value: S[k], fmt: x => x.toFixed(1) + '%', onInput: x => { S[k] = x; draw(); } }));
  sl.forEach(s => { s.querySelector('.lbl').style.flexBasis = '260px'; p.append(s); });
  const post = ui.stat('P(sick | positive test)', ''); const c = ui.canvas(p, 244); const txt = h('div', { class: 'callout' });
  const lg = (cls, s) => h('span', { class: cls }, '● ' + s);
  p.append(h('div', { class: 'small row' }, lg('good', 'true positive'), lg('warn', 'sick but missed'), lg('bad', 'false positive'), lg('muted', 'true negative')));
  p.append(h('div', { class: 'row' }, post), txt);
  function draw() {
    const b = bayes(S.prior / 100, S.sens / 100, S.fpr / 100), t = ui.theme(), g = c.g; ui.clear(c);
    const cols = 50, cell = Math.min(c.w / cols, 11.5), x0 = (c.w - cols * cell) / 2;
    const seq = [[b.nTP, t.good], [b.nFN, t.warn], [b.nFP, t.bad], [b.nTN, t.border]]; let i = 0;
    seq.forEach(([n, col]) => { for (let k = 0; k < n; k++, i++) dot(g, x0 + (i % cols + .5) * cell, 8 + (Math.floor(i / cols) + .5) * cell, cell * .36, col); });
    post.set((b.post * 100).toFixed(1) + '%');
    say(txt, `Imagine <b>1000 people</b>: <b>${b.nSick}</b> are sick → ${b.nTP} test positive (true), ${b.nFN} are missed. <b>${1000 - b.nSick}</b> are healthy → <b>${b.nFP}</b> test positive by mistake.<br>All <b>${b.nTP + b.nFP}</b> positives look the same, but only ${b.nTP} are really sick: <b>${b.nTP}/${b.nTP + b.nFP} ≈ ${(b.post * 100).toFixed(1)}%</b>. ${b.post < .5 ? 'Most positives are false alarms because the condition is rare.' : 'Here the condition is common enough that a positive is mostly real.'}`);
  }
  c.redraw = draw; draw();
}
const L2 = {
  id: 'probability', title: 'Probability basics', tagline: 'Models do not output answers — they output probability distributions.', time: '20 min',
  learn: `<p>A <b>probability</b> is a number in [0, 1] saying how likely something is; the probabilities of all possible outcomes add up to 1. A language model's final step is exactly that: a probability for every possible next token. Calling the model is closer to "run this query against a distribution" than "call a deterministic function".</p>
<p><b>Softmax</b> turns arbitrary scores (<b>logits</b>, any real numbers) into a distribution: <code>p_i = e^(z_i) / Σ e^(z_j)</code>. Larger logits get exponentially more mass; everything is positive and sums to 1. Dividing logits by a <b>temperature</b> T first sharpens (T&lt;1) or flattens (T&gt;1) the result — the "creativity" dial you will meet again in sampling.</p>
<p><b>Conditional probability</b> <code>P(A|B)</code> is the probability of A once you know B happened. Language models are literally <code>P(next token | previous tokens)</code>. <b>Bayes' rule</b> flips a conditional:</p>
<pre>P(sick | positive) = P(positive | sick) · P(sick) / P(positive)</pre>
<p>Its famous lesson is <b>base-rate neglect</b>: when the thing you test for is rare (a low <i>prior</i>), even an accurate test produces mostly false alarms. Fraud detectors, spam filters and "is this output toxic?" classifiers face exactly this problem: 99% accuracy is not 99% precision when 0.1% of traffic is actually bad.</p>
<p>A useful trick is <b>natural frequencies</b>: instead of fractions, imagine 1000 people and count them, as the second playground tab does.</p>`,
  example: `<p><b>Rare-disease test.</b> 1% of people have a condition. The test catches 90% of sick people (sensitivity) and wrongly flags 5% of healthy people (false-positive rate). You test positive — how worried should you be?</p>
<pre>Out of 1000 people:
  10 sick     → 9 test positive (90%), 1 missed
  990 healthy → 49.5 test positive (5%)
Positives: 9 + 49.5 = 58.5, of which really sick: 9
P(sick | positive) = 9 / 58.5 = 15.4%</pre>
<p>Only about 1 in 6 positives is real, even though the test is "90% accurate". With <b>softmax</b>, logits <code>[2, 1, 0]</code> give e² = 7.39, e¹ = 2.72, e⁰ = 1 → total 11.11 → probabilities <b>[0.665, 0.245, 0.090]</b>.</p>`,
  uses: [['Next-token prediction', 'An LLM outputs logits for ~100k tokens; softmax makes them a distribution that is sampled from.'], ['Classifier confidence', 'Image or intent classifiers end in softmax; the top probability is used (carefully) as a confidence score.'], ['Alert & fraud tuning', 'Base rates determine how many alerts are real — essential for fraud, abuse and anomaly detection.'], ['Spam filters', 'Classic naive-Bayes spam filters apply Bayes\' rule to word occurrences.']],
  play: {
    title: 'Softmax sampler & Bayes calculator',
    desc: 'Softmax: raise "mat" far above the others and watch it dominate; set T to 0.1 (near-greedy) vs 3 (flat), then draw 1000 samples and compare the histogram with theory. Bayes: keep sensitivity at 90% and drag the prior from 1% up to 30% — watch the posterior jump.',
    mount(el) { ui.tabs(el, [{ id: 'sm', label: 'Softmax & sampling', mount: softmaxTab }, { id: 'by', label: 'Bayes: natural frequencies', mount: bayesTab }]); },
  },
  tasks: [
    { title: 'Compute a posterior', desc: 'A disease affects <b>1%</b> of people. A test has <b>90% sensitivity</b> and a <b>5% false-positive rate</b>. Someone tests positive. What is the probability (in %) that they really have the disease?',
      hint: 'Imagine 1000 people. How many sick people test positive? How many healthy people test positive? Posterior = TP / (TP + FP).',
      mount(el, { complete }) { Task.numeric(el, { q: 'P(sick | positive) = ', answer: 15.4, tol: 1, unit: '%', why: '9 true positives out of ~58.5 positives = 15.4%.', hint: 'True positives = 1000·1%·90% = 9; false positives = 990·5% = 49.5.' }, complete); } },
    { title: 'Make the model sure', desc: 'Using only the three logit sliders (temperature fixed at 1), make class <b>B</b> get <b>at least 90%</b> of the probability mass.',
      hint: 'Softmax compares gaps between logits: for B to reach 90%, e^(z_B) must be ≥ 9× the other exponentials combined. A gap of about 3 above both others suffices.',
      mount(el, { complete }) {
        const z = [2, 1, .5], names = ['A', 'B', 'C'], status = h('div', { class: 'callout' }); let done = false;
        const sl = names.map((n, i) => ui.slider('logit ' + n, { min: -5, max: 5, step: .1, value: z[i], fmt: x => x.toFixed(1), onInput: x => { z[i] = x; upd(); } }));
        sl.forEach(s => el.append(s)); const bars = ui.bars(el, names); el.append(status);
        function upd() { const p = M.softmax(z); bars(p, { hl: 1 }); const ok = p[1] >= .9; say(status, `P(B) = <b>${(p[1] * 100).toFixed(1)}%</b> — goal ≥ 90% ` + (ok ? '<span class="good">✔ reached</span>' : '<span class="muted">(keep going)</span>')); if (ok && !done) { done = true; complete(); } }
        upd();
      } },
  ],
  quiz: [
    { q: 'What does softmax guarantee about its output?', o: ['The largest logit becomes exactly 1', 'All outputs are positive and sum to 1', 'Outputs are the same as the inputs, rescaled linearly', 'Negative logits are set to 0'], a: 1, why: 'Softmax exponentiates (so everything is positive) and divides by the total (so it sums to 1).' },
    { q: 'Raising the temperature from 0.5 to 2 makes the distribution…', o: ['more peaked on the top token', 'flatter — probabilities move closer together', 'unchanged, only the logits change', 'deterministic'], a: 1, why: 'Logits are divided by T before softmax; larger T shrinks the gaps between them, so the distribution flattens.' },
    { q: 'A fraud detector catches 99% of fraud and flags 1% of legitimate payments. Fraud is 0.1% of all payments. Roughly what share of flagged payments are truly fraud?', o: ['About 99%', 'About 50%', 'About 9%', 'About 1%'], a: 2, why: 'Per 100,000 payments: 99 true flags vs ~1,000 false flags → 99/1099 ≈ 9%. Rare events make even accurate detectors noisy.' },
  ],
  recap: ['Models output <b>distributions</b>; softmax converts logits into probabilities that sum to 1.', 'Temperature rescales logits: low T is near-greedy, high T is flat/random.', 'Conditional probability P(A|B) and Bayes\' rule let you update beliefs; language modelling is P(next token | context).', '<b>Base rates matter</b>: a rare condition makes even a good test produce mostly false positives.'],
};

/* ===================================================================== */
/* Lesson 3 — Supervised vs unsupervised                                   */
/* ===================================================================== */
function learningPlay(el) {
  const W = 2, S = { pts: genPreset('Two blobs'), cls: 0, mode: 'sup', k: 5, km: 3, seed: 1, cs: [], iter: 0, conv: false, inertia: NaN };
  const c = ui.canvas(el, 320);
  const geom = () => { const s = Math.min(c.w / W, c.h), ox = (c.w - W * s) / 2; return { s, ox, X: x => ox + x * s, Y: y => y * s, iX: px => (px - ox) / s, iY: py => py / s }; };
  const stA = ui.stat('LOO accuracy', ''), stB = ui.stat('inertia', ''), stC = ui.stat('iterations', ''), stN = ui.stat('points', '');
  const reinit = () => { S.cs = kmInit(S.pts, S.km, S.seed); S.iter = 0; S.conv = false; S.inertia = NaN; };
  reinit();
  function draw() {
    const g = c.g, t = ui.theme(), G = geom(); ui.clear(c);
    g.fillStyle = t.panel2; g.fillRect(G.ox, 0, W * G.s, G.s); g.strokeStyle = t.border; g.strokeRect(G.ox, 0, W * G.s, G.s);
    const cell = 10, sup = S.mode === 'sup';
    g.save(); g.beginPath(); g.rect(G.ox, 0, W * G.s, G.s); g.clip(); g.globalAlpha = .2;
    if ((sup && S.pts.length) || (!sup && S.cs.length)) for (let px = G.ox; px < G.ox + W * G.s; px += cell) for (let py = 0; py < G.s; py += cell) {
      const wx = G.iX(px + cell / 2), wy = G.iY(py + cell / 2);
      g.fillStyle = cat(sup ? knnPredict(S.pts, S.k, wx, wy, -1) : nearestC(S.cs, wx, wy)); g.fillRect(px, py, cell, cell);
    }
    g.restore();
    S.pts.forEach(p => dot(g, G.X(p.x), G.Y(p.y), 5, sup ? cat(p.c) : (S.cs.length ? cat(nearestC(S.cs, p.x, p.y)) : t.muted), t.bg));
    if (!sup) S.cs.forEach((q, i) => { const x = G.X(q[0]), y = G.Y(q[1]); g.save(); g.strokeStyle = t.text; g.fillStyle = cat(i); g.lineWidth = 2.5; g.beginPath(); g.rect(x - 8, y - 8, 16, 16); g.fill(); g.stroke(); g.restore(); });
    label(g, sup ? 'Supervised: every point has a colour label; regions = what k-NN would predict' : 'Unsupervised: labels are hidden — k-means invents its own groups', G.ox + 8, 16, t.muted, 'left', '12px system-ui');
    stN.set(S.pts.length); stA.set(M.pct(knnLOO(S.pts, S.k), 0)); stB.set(Number.isFinite(S.inertia) ? S.inertia.toFixed(2) : '—'); stC.set(S.iter + (S.conv ? ' ✔' : ''));
  }
  c.cv.addEventListener('pointerdown', e => {
    const [px, py] = c.pos(e), G = geom(), x = G.iX(px), y = G.iY(py);
    if (x < 0 || x > W || y < 0 || y > 1) return; S.pts.push({ x, y, c: S.cls }); S.conv = false; draw();
  });
  c.redraw = draw;
  const supCtl = h('div'), unCtl = h('div');
  supCtl.append(ui.slider('k (neighbours)', { min: 1, max: 15, step: 1, value: 5, onInput: v => { S.k = v; draw(); } }), h('div', { class: 'small muted' }, 'Small k = jagged boundary hugging every point (and noise); large k = smooth, may blur real structure. LOO = leave-one-out accuracy: each point is classified by the others.'));
  const stepFn = () => { if (!S.cs.length) return; const r = kmStep(S.pts, S.cs); S.inertia = r.inertia; S.iter++; S.conv = !r.moved; S.cs = r.cs; draw(); return r.moved; };
  let stop = null;
  unCtl.append(ui.slider('k (clusters)', { min: 1, max: 6, step: 1, value: 3, onInput: v => { S.km = v; reinit(); draw(); } }),
    h('div', { class: 'row' }, ui.btn('Step', () => stepFn(), 'sec'), ui.btn('Run to convergence', () => { if (stop) stop(); let n = 0; stop = ui.every(() => { if (!stepFn() || ++n > 60) { stop && stop(); stop = null; } }, 250); }), ui.btn('Re-initialise', () => { S.seed++; reinit(); draw(); }, 'sec')),
    h('div', { class: 'small muted' }, 'Each step: (1) assign every point to its nearest centroid, (2) move each centroid to the mean of its points. Different starts can give different answers — try Re-initialise on "Overlapping".'));
  const mode = ui.seg([['sup', 'Supervised (k-NN)'], ['unsup', 'Unsupervised (k-means)']], 'sup', v => { S.mode = v; supCtl.style.display = v === 'sup' ? '' : 'none'; unCtl.style.display = v === 'sup' ? 'none' : ''; stA.style.display = v === 'sup' ? '' : 'none'; stB.style.display = stC.style.display = v === 'sup' ? 'none' : ''; draw(); });
  const cls = ui.seg([[0, 'Add class A'], [1, 'Add class B'], [2, 'Add class C']], 0, v => { S.cls = +v; });
  const pre = ['Two blobs', 'Three blobs', 'Two moons', 'Overlapping'].map(n => ui.btn(n, () => { S.pts = genPreset(n); reinit(); draw(); }, 'sec sm'));
  el.insertBefore(h('div', { class: 'row' }, mode, cls, ui.btn('Clear', () => { S.pts = []; reinit(); draw(); }, 'sec sm')), c.wrap);
  el.insertBefore(h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'Datasets:'), pre), c.wrap);
  el.append(h('div', { class: 'row' }, stN, stA, stB, stC), supCtl, unCtl); unCtl.style.display = 'none'; stB.style.display = stC.style.display = 'none';
  el.append(h('div', { class: 'small muted', html: 'Click the canvas to add a point of the selected class. Tip: on "Two moons", k-NN separates the classes easily but k-means (k=2) cuts the plane with a straight line and gets it wrong — clustering finds <i>compact</i> groups, not necessarily the groups you care about.' }));
  draw();
}
const L3 = {
  id: 'learning-types', title: 'Supervised vs unsupervised', tagline: 'Learning with an answer key, learning without one — and the trick behind LLMs.', time: '20 min',
  learn: `<p>Machine learning is "learning a function from data instead of writing it by hand". How you do that depends on what the data looks like:</p>
<ul>
<li><b>Supervised learning</b> — every training example comes with the right answer (a <b>label</b>). The model learns the mapping input → label and is judged on new inputs. <i>Classification</i> predicts a category (spam / not spam); <i>regression</i> predicts a number (house price). It is like unit tests: you have inputs and expected outputs. It is the workhorse of production ML but needs labelled data, which costs time and money.</li>
<li><b>Unsupervised learning</b> — there are no labels; the algorithm looks for structure on its own: <i>clustering</i> (group similar customers), <i>dimensionality reduction</i>, <i>anomaly detection</i>. There is no single "correct" answer, so you judge the result by whether it is useful.</li>
<li><b>Self-supervised learning</b> — the labels are manufactured from the data itself. Hide the next word of a sentence and ask the model to predict it; mask part of an image and ask it to fill it in. Raw text becomes an almost unlimited labelled dataset. This is how large language models are <b>pre-trained</b>.</li>
<li><b>Reinforcement learning</b> — learn from rewards for actions rather than from labelled answers; used to align chat models with human preferences.</li>
</ul>
<p>Two algorithms in the playground make this concrete. <b>k-nearest neighbours</b> (supervised) classifies a point by a vote of its k closest labelled points. <b>k-means</b> (unsupervised) alternates "assign each point to the nearest centre" and "move each centre to the average of its points" until nothing moves. Neither needs a gradient, and both show the key difference: k-NN is graded against the labels; k-means has no labels to be wrong against.</p>`,
  example: `<p><b>Same data, two questions.</b> A shop has 50,000 customers with columns <code>age, orders_per_year, avg_basket</code>.</p>
<ul><li><b>Supervised:</b> add a column <code>churned (yes/no)</code> from past behaviour. Train a classifier on rows where you know the answer → predict churn for current customers. Evaluate by accuracy on held-out rows.</li>
<li><b>Unsupervised:</b> no churn column. Run k-means with k = 3 and you may discover "bargain hunters", "big-basket occasionals" and "loyal regulars". Nobody told the algorithm those names — a human inspects each cluster and interprets it.</li></ul>
<p>k-NN by hand: new point near a cluster where its 3 nearest labelled neighbours are A, A, B → vote 2:1 → predict A.</p>`,
  uses: [['Spam & fraud detection', 'Supervised: learn from emails/transactions humans have already labelled.'], ['Customer segmentation & topic discovery', 'Unsupervised: cluster customers or documents without predefined categories.'], ['LLM pre-training', 'Self-supervised: predict the next token of raw web text — the text itself is the label.'], ['Anomaly detection', 'Learn what "normal" looks like from unlabelled logs and flag what deviates.']],
  play: { title: 'Click to build a dataset, then learn from it', desc: 'Start in Supervised mode on "Two moons" and move k from 1 to 15 — watch the boundary go from jagged to smooth. Switch to Unsupervised, press "Run to convergence" and see the centroids settle; then try "Two moons" with k = 2 and notice k-means does not recover the moon shapes.', mount: learningPlay },
  tasks: [{
    title: 'Which kind of learning?', desc: 'Classify each real-world scenario.',
    mount(el, { complete }) {
      Task.classify(el, { cats: ['Supervised', 'Unsupervised', 'Self-supervised'], items: [
        ['Predict whether a loan applicant will default, trained on 10 years of loans with known outcomes.', 0, 'Labelled outcomes → supervised classification.'],
        ['Group customers into segments by purchase behaviour with no predefined segments.', 1, 'No labels; discovering structure = clustering.'],
        ['Pre-train a language model to predict the next token of raw web text.', 2, 'The label (next token) is produced from the data itself.'],
        ['Estimate a house\'s price from its size and location using past sale prices.', 0, 'Labelled numeric target → supervised regression.'],
        ['Flag unusual server metrics when you have no examples of failures.', 1, 'Anomaly detection from unlabelled data.'],
        ['Train a spam filter from emails that users have marked as spam.', 0, 'User-provided labels → supervised.'],
        ['Train an image model by hiding patches of unlabelled photos and asking it to reconstruct them.', 2, 'Masked prediction manufactures its own labels → self-supervised.'],
        ['Discover the main topics across 100,000 unlabelled support tickets.', 1, 'No labels; grouping similar documents → unsupervised.'],
      ] }, complete);
    },
  }],
  quiz: [
    { q: 'What is the key requirement of supervised learning?', o: ['A GPU', 'Labelled examples (inputs paired with the right answer)', 'At least a million rows', 'That the data has no noise'], a: 1, why: 'Supervised models learn input→label mappings, so the labels are the expensive ingredient.' },
    { q: 'In k-nearest-neighbours, what happens as k grows very large (say k = number of points)?', o: ['The model memorises the training set perfectly', 'It predicts the majority class everywhere — boundaries vanish', 'It becomes unsupervised', 'Accuracy always improves'], a: 1, why: 'With huge k every prediction is a vote over nearly everything → just the majority class; k=1 is the opposite extreme (overfits noise).' },
    { q: 'Why is next-token prediction called self-supervised?', o: ['Humans label every sentence by hand', 'It needs no data at all', 'The training labels (the next tokens) come from the text itself, so no human labelling is needed', 'The model supervises another model'], a: 2, why: 'Hiding part of the data and predicting it turns unlabelled text into a supervised task at huge scale.' },
  ],
  recap: ['Supervised = labelled examples (classification, regression); unsupervised = find structure without labels (clustering, anomaly detection).', 'Self-supervised learning creates labels from the data itself — the basis of LLM pre-training.', 'k-NN votes among labelled neighbours; k-means alternates assign / re-centre and is sensitive to initialisation.', 'Hyper-parameters like k trade off flexibility vs smoothness — a theme that returns in overfitting.'],
};

/* ===================================================================== */
/* Lesson 4 — Loss function                                                */
/* ===================================================================== */
const LINE = makeLineData();
const LINE_BEST = bestLine(LINE, 'mse'), LINE_MIN = lineLoss(LINE, LINE_BEST[0], LINE_BEST[1], 'mse');
const LINE_TARGET = Math.floor(LINE_MIN * 1.25 * 100) / 100;
function lineView(c, data, m, b, kind) {
  const g = c.g, t = ui.theme(); ui.clear(c);
  const pl = ui.plot(g, { x: 0, y: 0, w: c.w, h: c.h, xmin: 0, xmax: 10, ymin: -10, ymax: 25, xlabel: 'x', ylabel: 'y', yticks: 7,
    series: [{ pts: [[0, b], [10, 10 * m + b]], color: t.accent, width: 2.5 }], dots: data.map(([x, y]) => ({ x, y, color: t.cat[2], r: 4.5 })) });
  g.save(); g.beginPath(); g.rect(pl.bx, pl.by, pl.bw, pl.bh); g.clip();
  data.forEach(([x, y]) => {
    const yh = m * x + b, X = pl.X(x), Y1 = pl.Y(y), Y2 = pl.Y(yh);
    if (kind === 'mse') { const s = Math.abs(Y2 - Y1); g.globalAlpha = .13; g.fillStyle = t.bad; g.fillRect(X, Math.min(Y1, Y2), s, s); g.globalAlpha = 1; }
    seg(g, X, Y1, X, Y2, t.bad, 1.6);
  });
  g.restore();
}
function lossCurve(c, data, b, m, kind) {
  const g = c.g, t = ui.theme(); ui.clear(c); const pts = [];
  for (let mm = -1; mm <= 5.001; mm += .05) pts.push([mm, lineLoss(data, mm, b, kind)]);
  const lo = Math.min(...pts.map(p => p[1]));
  ui.plot(g, { x: 0, y: 0, w: c.w, h: c.h, xmin: -1, xmax: 5, ymin: 0, ymax: Math.max(10, lo * 4 + 6), xlabel: 'slope m (b fixed at its current value)', ylabel: kind.toUpperCase(), yticks: 3, series: [{ pts, color: t.cat[1], width: 2.2 }], dots: [{ x: m, y: lineLoss(data, m, b, kind), r: 6, color: t.accent }] });
}
const L4 = {
  id: 'loss', title: 'Loss function', tagline: 'How a model knows it is wrong — one number to minimise.', time: '20 min',
  learn: `<p>Training a model means finding parameters that make its predictions good. "Good" has to be a number a computer can improve, and that number is the <b>loss</b> (or cost): it is 0 when predictions are perfect and grows as they get worse. Everything in ML training — from a straight-line fit to a trillion-parameter LLM — is "reduce the loss on the training data".</p>
<p>Take the simplest model, a line <code>ŷ = m·x + b</code> with two parameters (slope m, intercept b). For each data point the <b>residual</b> is <code>ŷ − y</code>, the vertical gap between line and point. Two classic ways to combine residuals into one loss:</p>
<ul>
<li><b>MSE</b> (mean squared error) = average of residual². Squaring punishes big misses heavily and is smooth, which makes optimisation easy. The cost: a single outlier can drag the whole fit.</li>
<li><b>MAE</b> (mean absolute error) = average of |residual|. More robust to outliers, but has a kink at 0.</li>
</ul>
<p>For classification, models output probabilities and use <b>cross-entropy</b> loss <code>−log p(correct class)</code>: confident wrong answers are punished brutally, and it is exactly the loss used to train language models (the "next-token" loss).</p>
<p>Think of the loss as a landscape over the parameters: for MSE on a line it is a smooth <i>bowl</i> with one lowest point. Training is walking downhill — next lesson. For a line there is even a closed-form solution (the "normal equations"), but neural networks have no such shortcut, so we iterate. Choosing the loss is part of the problem definition: it encodes what you care about.</p>`,
  example: `<p><b>Three points, by hand.</b> Data (x, y): (1, 3), (2, 5), (3, 6). Try the line <code>ŷ = 2x</code>:</p>
<pre>x=1: ŷ=2, residual = 2−3 = −1   → squared 1, absolute 1
x=2: ŷ=4, residual = 4−5 = −1   → squared 1, absolute 1
x=3: ŷ=6, residual = 6−6 =  0   → squared 0, absolute 0
MSE = (1+1+0)/3 = 0.667    MAE = (1+1+0)/3 = 0.667</pre>
<p>Now try <code>ŷ = 1.5x + 1.5</code>: predictions 3, 4.5, 6 → residuals 0, −0.5, 0 → MSE = 0.25/3 = <b>0.083</b>. Much lower, so it is a better line. Now take five points lying exactly on <code>y = 2x + 1</code>, (1,3) to (5,11), and add an outlier (6, 30). The best MSE line tilts sharply upward to reduce that one huge squared error (its slope jumps from 2 to about 4.4), while the best MAE line stays at <code>y = 2x + 1</code>. Same data, different loss, different "best" model.</p>`,
  uses: [['Training any model', 'Every training run tracks a loss curve; if it is not going down, something is wrong with data, learning rate or code.'], ['LLM pre-training', 'Cross-entropy of the true next token — "loss 2.1" and perplexity are just this number.'], ['Choosing metrics', 'MAE vs MSE vs a custom loss decides whether the model cares about typical error or worst-case errors.'], ['Evaluating changes', 'Held-out loss is the objective yardstick when you compare models, data mixes or fine-tunes.']],
  play: {
    title: 'Fit a line by hand — and watch the loss',
    desc: 'Drag m and b until the red residual lines get short; the loss readout shows how well you are doing. Then press "Best fit" to see the minimum. Experiments: (1) switch MSE ↔ MAE; (2) tick "Add outlier" and watch the MSE best-fit lurch toward it while MAE barely moves; (3) the bottom chart shows loss as a function of m — a bowl, which gradient descent will slide down.',
    mount(el) {
      const S = { m: 1, b: 0, kind: 'mse', out: false };
      const data = () => (S.out ? LINE.concat([OUTLIER]) : LINE);
      const cur = ui.stat('current loss', ''), bestS = ui.stat('best possible', ''), other = ui.stat('other loss', '');
      const kindSeg = ui.seg([['mse', 'MSE (squared)'], ['mae', 'MAE (absolute)']], 'mse', v => { S.kind = v; draw(); });
      const out = ui.toggle('Add outlier at (8.5, −6)', false, v => { S.out = v; draw(); });
      const sm = ui.slider('slope m', { min: -1, max: 5, step: .05, value: S.m, fmt: v => v.toFixed(2), onInput: v => { S.m = v; draw(); } });
      const sb = ui.slider('intercept b', { min: -8, max: 12, step: .05, value: S.b, fmt: v => v.toFixed(2), onInput: v => { S.b = v; draw(); } });
      const c1 = ui.canvas(el, 280), c2 = ui.canvas(el, 170);
      el.insertBefore(h('div', { class: 'row' }, kindSeg, out, ui.btn('Best fit for this loss', () => { const [m, b] = bestLine(data(), S.kind); S.m = M.clamp(m, -1, 5); S.b = M.clamp(b, -8, 12); sm.set(S.m); sb.set(S.b); draw(); }), ui.btn('Reset', () => { S.m = 1; S.b = 0; sm.set(1); sb.set(0); draw(); }, 'sec')), c1.wrap);
      el.insertBefore(h('div', {}, sm, sb), c1.wrap); el.insertBefore(h('div', { class: 'row' }, cur, bestS, other), c1.wrap);
      function draw() {
        const d = data(), [bm, bb] = bestLine(d, S.kind), o = S.kind === 'mse' ? 'mae' : 'mse';
        cur.set(M.fmt(lineLoss(d, S.m, S.b, S.kind), 2)); bestS.set(M.fmt(lineLoss(d, bm, bb, S.kind), 2)); other.set(o.toUpperCase() + ' ' + M.fmt(lineLoss(d, S.m, S.b, o), 2));
        lineView(c1, d, S.m, S.b, S.kind); lossCurve(c2, d, S.b, S.m, S.kind);
      }
      c1.redraw = c2.redraw = draw; draw();
      el.append(h('div', { class: 'small muted' }, 'Red squares (MSE mode) show the squared residuals — a point twice as far off costs 4× as much. The MAE best fit is found by iteratively re-weighted least squares.'));
    },
  },
  tasks: [{
    title: 'Tune the line', desc: `Set the sliders so the <b>MSE is below ${LINE_TARGET.toFixed(2)}</b>. (A bad line is ~40; the true minimum is about ${LINE_MIN.toFixed(2)}.) Use the red residuals and the live number as your guide.`,
    hint: 'First fix the slope: the points rise about 19 units over 9 units of x, so m ≈ 2. Then slide b until the points sit evenly above and below the line.',
    mount(el, { complete }) {
      const S = { m: 1, b: 0 }, st = ui.stat('MSE', ''), tg = ui.stat('target', '< ' + LINE_TARGET.toFixed(2)), msg = h('div', { class: 'small' }); let done = false;
      const sm = ui.slider('slope m', { min: -1, max: 5, step: .05, value: 1, fmt: v => v.toFixed(2), onInput: v => { S.m = v; draw(); } });
      const sb = ui.slider('intercept b', { min: -8, max: 12, step: .05, value: 0, fmt: v => v.toFixed(2), onInput: v => { S.b = v; draw(); } });
      const c = ui.canvas(el, 240); el.insertBefore(h('div', {}, sm, sb, h('div', { class: 'row' }, st, tg, msg)), c.wrap);
      function draw() {
        const l = lineLoss(LINE, S.m, S.b, 'mse'), ok = l < LINE_TARGET; st.set(M.fmt(l, 2)); say(msg, ok ? '<span class="good">✔ Goal reached</span>' : l < LINE_TARGET * 2 ? '<span class="warn">Close — fine-tune</span>' : '<span class="muted">Keep adjusting…</span>');
        lineView(c, LINE, S.m, S.b, 'mse'); if (ok && !done) { done = true; complete(); }
      }
      c.redraw = draw; draw();
    },
  }],
  quiz: [
    { q: 'Why does MSE punish one far-off outlier much more than MAE does?', o: ['It ignores the sign of the error', 'It squares each residual, so a residual 5× bigger costs 25× more', 'It only looks at the largest error', 'It divides by the number of outliers'], a: 1, why: 'Squaring makes the penalty grow quadratically with the size of the miss, so outliers dominate the loss and drag the fit.' },
    { q: 'What does "training" try to do with the loss?', o: ['Maximise it', 'Make it exactly equal to 1', 'Find parameters that minimise it on the training data', 'Keep it constant'], a: 2, why: 'The loss measures wrongness, so we search for parameters that make it as small as possible.' },
    { q: 'A language model is trained with cross-entropy loss. If it gives the correct next token probability 0.01 instead of 0.9, the loss is…', o: ['much higher (−log 0.01 ≈ 4.6 vs −log 0.9 ≈ 0.1)', 'the same', 'lower, because it is less confident', 'undefined'], a: 0, why: 'Cross-entropy = −log p(correct); low probability on the right answer is heavily penalised.' },
  ],
  recap: ['A <b>loss</b> turns "how wrong is the model?" into one number that can be minimised.', 'MSE squares residuals (smooth, outlier-sensitive); MAE uses absolute values (robust); cross-entropy trains classifiers and LLMs.', 'The loss as a function of the parameters is a landscape; training means moving downhill.', 'Choosing the loss is choosing what the model is rewarded for.'],
};

/* ===================================================================== */
/* Lesson 5 — Gradient descent & backprop                                  */
/* ===================================================================== */
const f2 = v => (Number.isFinite(v) ? (Math.abs(v) >= 1e5 ? v.toExponential(1) : v.toFixed(2)) : '∞');
function curveView(c, path, cur, showTangent) {
  const t = ui.theme(), pts = []; ui.clear(c);
  for (let x = -4; x <= 4.001; x += .05) pts.push([x, f1(x)]);
  const series = [{ pts, color: t.accent, width: 2.5 }];
  if (path.length > 1) series.push({ pts: path.map(x => [x, f1(x)]), color: t.cat[2], width: 1.5, dash: [4, 3] });
  if (showTangent && Number.isFinite(cur) && Math.abs(cur) < 20) { const s = df1(cur); series.push({ pts: [[cur - 1.2, f1(cur) - 1.2 * s], [cur + 1.2, f1(cur) + 1.2 * s]], color: t.warn, width: 2 }); }
  const dots = path.slice(0, -1).map(x => ({ x, y: f1(x), r: 3.5, color: t.cat[2] }));
  if (Number.isFinite(cur)) dots.push({ x: cur, y: f1(cur), r: 7, color: t.bad });
  return ui.plot(c.g, { x: 0, y: 0, w: c.w, h: c.h, xmin: -4, xmax: 4, ymin: -4, ymax: 14, xlabel: 'parameter x', ylabel: 'loss f(x)', series, dots });
}
function gdTab(p) {
  const S = { x0: 3, lr: .1, path: [3], steps: 0 }; let map = null, stop = null;
  const c = ui.canvas(p, 290), sx = ui.stat('x', ''), sf = ui.stat('f(x)', ''), sg = ui.stat('gradient f′(x)', ''), ss = ui.stat('steps', ''); const status = h('div', { class: 'callout' });
  const lrs = ui.slider('learning rate', { min: .01, max: 1, step: .01, value: S.lr, fmt: v => v.toFixed(2), onInput: v => { S.lr = v; } });
  const x0s = ui.slider('start x (or click the curve)', { min: -4, max: 4, step: .1, value: 3, fmt: v => v.toFixed(1), onInput: v => { reset(v); } });
  const cur = () => S.path[S.path.length - 1];
  function step() { const x = cur(); if (!Number.isFinite(x) || Math.abs(x) > 1e6) return false; const n = x - S.lr * df1(x); S.path.push(n); S.steps++; draw(); return Math.abs(df1(n)) >= 1e-3 && Math.abs(n) < 1e6; }
  function reset(v) { if (stop) stop(); stop = null; S.x0 = v == null ? S.x0 : v; S.path = [S.x0]; S.steps = 0; draw(); }
  function draw() {
    const x = cur(), gr = df1(x), div = !Number.isFinite(x) || Math.abs(x) > 10;
    map = curveView(c, S.path.slice(-60), x, true); sx.set(f2(x)); sf.set(f2(f1(x))); sg.set(f2(gr)); ss.set(S.steps);
    say(status, div ? '<b class="bad">Diverged!</b> The step overshoots the valley and lands higher up each time, so the loss explodes. The learning rate is too large for this curve.' : Math.abs(gr) < .01 ? `<b class="good">Converged</b> in ${S.steps} steps: the slope is ≈ 0 at x = ${x.toFixed(2)}. ${x > 0 ? 'This is the <i>local</i> minimum on the right — the global one is on the left (x ≈ −2.1). Gradient descent only sees the slope under its feet.' : 'This is the deeper, global minimum.'}` : `Each step: x ← x − lr · f′(x) = ${x.toFixed(2)} − ${S.lr.toFixed(2)} · ${gr.toFixed(2)}. Click Step or Run.`);
  }
  c.cv.addEventListener('pointerdown', e => { if (!map) return; const [px] = c.pos(e), v = M.clamp(Math.round(map.iX(px) * 10) / 10, -4, 4); x0s.set(v); reset(v); });
  c.redraw = draw;
  p.append(lrs, x0s, h('div', { class: 'row' }, ui.btn('Step', () => step()), ui.btn('Run', () => { if (stop) stop(); let n = 0; stop = ui.every(() => { if (!step() || ++n > 300) { stop && stop(); stop = null; } }, 90); }), ui.btn('Reset', () => reset(), 'sec'), sx, sf, sg, ss), c.wrap, status,
    h('div', { class: 'small muted' }, 'Try: lr 0.05 (slow), 0.2 (fast), 0.5 (jumps to the other valley), 0.8 (diverges). Start at x = −3 and see which valley you land in.'));
  draw();
}
function backpropTab(p) {
  const S = { x: 2, t: 3, w1: .5, w2: .8, lr: .05 }; let hist = [];
  const sl = [['input x', 'x', -3, 3, .1], ['target t', 't', -4, 6, .1], ['weight w₁', 'w1', -2, 2, .05], ['weight w₂', 'w2', -2, 2, .05]].map(([l, k, mn, mx, st]) => ui.slider(l, { min: mn, max: mx, step: st, value: S[k], fmt: v => v.toFixed(2), onInput: v => { S[k] = v; hist = []; draw(); } }));
  const lrS = ui.slider('learning rate', { min: .01, max: .2, step: .01, value: .05, fmt: v => v.toFixed(2), onInput: v => { S.lr = v; } });
  const tbl = h('div'), c = ui.canvas(p, 170), note = h('div', { class: 'callout' });
  function train(n) { for (let i = 0; i < n; i++) { const r = backprop(S.x, S.w1, S.w2, S.t); S.w1 -= S.lr * r.dW1; S.w2 -= S.lr * r.dW2; if (!Number.isFinite(S.w1 + S.w2)) break; } sl[2].set(S.w1); sl[3].set(S.w2); draw(true); }
  function draw(keep) {
    const r = backprop(S.x, S.w1, S.w2, S.t); if (!hist.length || keep) hist.push(r.L);
    const n = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
    tbl.innerHTML = ''; tbl.append(
      ui.table(['Forward pass', 'Computation', 'Value'], [['z (pre-activation)', `w₁·x = ${n(S.w1)} × ${n(S.x)}`, '<b>' + n(r.z) + '</b>'], ['h (after ReLU)', `max(0, z) = max(0, ${n(r.z)})`, '<b>' + n(r.h) + '</b>'], ['ŷ (prediction)', `w₂·h = ${n(S.w2)} × ${n(r.h)}`, '<b>' + n(r.yh) + '</b>'], ['L (loss)', `(ŷ − t)² = (${n(r.yh)} − ${n(S.t)})²`, '<b>' + n(r.L) + '</b>']]),
      ui.table(['Backward pass (chain rule)', 'Computation', 'Gradient'], [['∂L/∂ŷ', `2(ŷ − t) = 2 × ${n(r.yh - S.t)}`, '<b>' + n(r.dY) + '</b>'], ['∂L/∂w₂', `∂L/∂ŷ · h = ${n(r.dY)} × ${n(r.h)}`, '<b>' + n(r.dW2) + '</b>'], ['∂L/∂h', `∂L/∂ŷ · w₂ = ${n(r.dY)} × ${n(S.w2)}`, '<b>' + n(r.dH) + '</b>'], ['∂L/∂z', r.z > 0 ? `∂L/∂h · 1 (ReLU on) = ${n(r.dH)}` : '∂L/∂h · 0 (ReLU off!) = 0', '<b>' + n(r.dZ) + '</b>'], ['∂L/∂w₁', `∂L/∂z · x = ${n(r.dZ)} × ${n(S.x)}`, '<b>' + n(r.dW1) + '</b>']]));
    say(note, r.z <= 0 ? '<b class="bad">Dead ReLU:</b> z ≤ 0, so no gradient reaches w₁ — it cannot learn from this input. (Push w₁ or x positive.)' : `Update rule: <b>w ← w − lr · ∂L/∂w</b>, e.g. w₂ ← ${n(S.w2)} − ${S.lr} × ${n(r.dW2)} = <b>${n(S.w2 - S.lr * r.dW2)}</b>. Press "Train step" repeatedly and watch the loss fall.`);
    ui.clear(c); const hh = hist.slice(-80); ui.plot(c.g, { x: 0, y: 0, w: c.w, h: c.h, xmin: 0, xmax: Math.max(10, hh.length - 1), ymin: 0, ymax: Math.max(1, ...hh) * 1.1, xlabel: 'training step', ylabel: 'loss', yticks: 3, series: [{ pts: hh.map((v, i) => [i, v]), color: ui.theme().cat[1], width: 2.5 }] });
  }
  c.redraw = () => draw(false);
  p.append(h('div', { class: 'small muted' }, 'Network: x →(× w₁)→ z →ReLU→ h →(× w₂)→ ŷ, loss L = (ŷ − t)². Gradients flow backwards, each multiplied by the local derivative.'), ...sl, lrS,
    h('div', { class: 'row' }, ui.btn('Train step', () => train(1)), ui.btn('Train 20 steps', () => train(20), 'sec'), ui.btn('Reset weights', () => { S.w1 = .5; S.w2 = .8; sl[2].set(.5); sl[3].set(.8); hist = []; draw(); }, 'sec')), tbl, note, c.wrap);
  draw();
}
const L5 = {
  id: 'gradient-descent', title: 'Gradient descent & backprop', tagline: 'How every neural network learns: feel the slope, step downhill, repeat.', time: '25 min',
  learn: `<p>Imagine standing on a foggy hillside and wanting to reach the valley. You cannot see the valley, but you can feel the slope under your feet. Walk a bit downhill, re-check the slope, repeat. That is <b>gradient descent</b>. The <b>gradient</b> is the slope of the loss with respect to each parameter; the update rule is</p>
<pre>w ← w − lr · ∂L/∂w</pre>
<p>where <b>lr</b> (the learning rate) is your step size. Too small: you crawl and may never arrive in time. Too large: you overshoot the valley and bounce higher and higher — the loss <b>diverges</b>. Because only the local slope is known, descent can end in a <b>local minimum</b> rather than the best one, and on flat regions it slows. In practice, large networks train fine with variants like SGD with momentum and <b>Adam</b>, which adapt step sizes.</p>
<p><b>Backpropagation</b> is just the chain rule, organised efficiently. A network is a chain of simple operations; the forward pass computes the loss, then the backward pass walks the chain in reverse, multiplying local derivatives: <code>∂L/∂w₁ = ∂L/∂ŷ · ∂ŷ/∂h · ∂h/∂z · ∂z/∂w₁</code>. Each intermediate value from the forward pass is reused, so the gradient for <i>all</i> billion parameters costs only about twice a forward pass. Frameworks (PyTorch, JAX) do this automatically — <b>autodiff</b> — but the idea is exactly what the playground shows with numbers.</p>
<p>Two practical lessons: a ReLU with a negative input has gradient 0 (a "dead" unit stops learning), and long chains of small derivatives shrink gradients (<i>vanishing</i>) while large ones blow up (<i>exploding</i>) — the reason for careful initialisation, normalisation and learning-rate schedules.</p>`,
  example: `<p><b>One gradient step by hand.</b> Minimise <code>f(x) = x²</code> starting at x = 3 with lr = 0.1. The gradient is f′(x) = 2x.</p>
<pre>step 0: x = 3.000, grad = 6.000 → x = 3 − 0.1·6     = 2.400
step 1: x = 2.400, grad = 4.800 → x = 2.4 − 0.48    = 1.920
step 2: x = 1.920, grad = 3.840 → x = 1.92 − 0.384  = 1.536</pre>
<p>Each step shrinks x by a factor (1 − 2·lr) = 0.8, so it converges. With lr = 1.1 the factor is −1.2: x flips sign and grows each step — divergence.</p>
<p><b>Backprop on a tiny net:</b> x = 2, w₁ = 0.5, w₂ = 1.5, target t = 4. Forward: z = 1, h = 1, ŷ = 1.5, L = 6.25. Backward: ∂L/∂ŷ = 2(1.5 − 4) = −5; ∂L/∂w₂ = −5·h = −5; ∂L/∂h = −5·w₂ = −7.5; ReLU is on so ∂L/∂z = −7.5; ∂L/∂w₁ = −7.5·x = <b>−15</b>. Both gradients are negative, so gradient descent increases both weights, pushing ŷ up toward 4.</p>`,
  uses: [['Training every neural network', 'LLMs, image models and recommenders are all trained by (variants of) gradient descent with backprop.'], ['Debugging training', 'Loss spikes = learning rate too high; flat loss = too low or dead units; NaN = divergence.'], ['Fine-tuning & LoRA', 'The same loop, but only a small set of adapter weights receives gradient updates.'], ['Hyper-parameter tuning', 'Learning rate is the single most important knob; schedulers warm it up then decay it.']],
  play: {
    title: 'Roll downhill — then see backprop with real numbers',
    desc: 'Tab 1: press Run at lr 0.1 from x = 3, then try lr 0.8 (diverges) and a start at x = −3 (different valley). Tab 2: press "Train step" and watch loss fall; then drag w₁ negative to kill the ReLU and see ∂L/∂w₁ become 0.',
    mount(el) { ui.tabs(el, [{ id: 'gd', label: '1-D gradient descent', mount: gdTab }, { id: 'bp', label: 'Backprop on a tiny network', mount: backpropTab }]); },
  },
  tasks: [
    { title: 'Pick a learning rate', desc: 'Starting at <b>x = 3</b> on the curve f(x) = 0.1x⁴ − 0.8x² + 0.3x, choose a learning rate so that gradient descent reaches <b>|f′(x)| &lt; 0.01 within 25 steps</b> without diverging.',
      hint: 'Too small (≤ 0.05) is still crawling after 25 steps. Too large (≥ 0.6) bounces around. The sweet spot is in between — watch the trajectory and the step count.',
      mount(el, { complete }) {
        const lr = ui.slider('learning rate', { min: .01, max: .8, step: .01, value: .01, fmt: v => v.toFixed(2), onInput: () => draw() }), c = ui.canvas(el, 230), msg = h('div', { class: 'callout' }); let done = false;
        el.insertBefore(lr, c.wrap); el.append(msg);
        function draw() {
          const r = descend(lr.get(), 3, 25), x = r.path[r.path.length - 1]; curveView(c, r.path, x, false);
          let flips = 0; for (let i = 2; i < r.path.length; i++) if ((r.path[i] - r.path[i - 1]) * (r.path[i - 1] - r.path[i - 2]) < 0) flips++;
          if (r.converged) { say(msg, `<b class="good">✔ Converged</b> after ${r.steps} steps (|f′| = ${Math.abs(r.grad).toFixed(4)}).`); if (!done) { done = true; complete(); } }
          else say(msg, `After 25 steps |f′(x)| = <b>${Math.abs(r.grad).toFixed(2)}</b> (need &lt; 0.01). ` + (r.diverged ? '<span class="bad">Diverged.</span>' : flips >= 6 ? '<span class="bad">Bouncing back and forth — step too big.</span>' : '<span class="warn">Still creeping — step too small.</span>'));
        }
        c.redraw = draw; draw();
      } },
    { title: 'Compute a gradient by hand', desc: 'Network: z = w₁·x, h = ReLU(z), ŷ = w₂·h, loss L = (ŷ − t)². With <b>x = 2, w₁ = 0.5, w₂ = 3, t = 4</b>, what is ∂L/∂w₁?',
      hint: 'Forward first: z, h, ŷ. Then chain: ∂L/∂ŷ · w₂ · (ReLU derivative) · x.',
      mount(el, { complete }) { Task.numeric(el, { q: '∂L/∂w₁ = ', answer: -12, tol: .05, why: '∂L/∂ŷ = 2(3−4) = −2; × w₂ (3) = −6; ReLU is on (z = 1 &gt; 0); × x (2) = −12.', hint: 'z = 1, h = 1, ŷ = 3. ∂L/∂ŷ = −2.' }, complete); } },
  ],
  quiz: [
    { q: 'During training the loss suddenly shoots up to huge values and then becomes NaN. The most likely cause is…', o: ['The learning rate is too high', 'The dataset is too small', 'The learning rate is too low', 'The model has too few layers'], a: 0, why: 'Steps that overshoot the valley grow each iteration: divergence. Lower the learning rate (or clip gradients).' },
    { q: 'Backpropagation is best described as…', o: ['A random search over weights', 'Applying the chain rule backwards through the network to get all gradients efficiently', 'A way to choose the learning rate', 'A type of data augmentation'], a: 1, why: 'The forward pass caches intermediate values; the backward pass multiplies local derivatives to get ∂L/∂(every weight).' },
    { q: 'Gradient descent from a given start converged to a point with zero slope, yet a lower valley exists elsewhere. This is…', o: ['A bug in the gradient', 'A local minimum — descent only follows the local slope', 'Overfitting', 'Proof the learning rate was optimal'], a: 1, why: 'Gradient descent finds a nearby minimum, not necessarily the global one; in high dimensions, good local minima are usually fine.' },
  ],
  recap: ['<b>Gradient descent</b>: w ← w − lr·∂L/∂w — repeatedly step against the slope of the loss.', 'Learning rate too small = slow; too large = overshoot / divergence. It is the most important hyper-parameter.', '<b>Backprop</b> = chain rule backwards through the forward computation; autodiff frameworks do it for you.', 'Only local slope is known: you can end in local minima; dead ReLUs and vanishing/exploding gradients are real failure modes.'],
};

/* ===================================================================== */
/* Lesson 6 — Overfitting & splits                                         */
/* ===================================================================== */
const lamOf = v => (v <= -5 ? 0 : Math.pow(10, v));
const lamFmt = v => (v <= -5 ? 'off' : '1e' + v.toFixed(1));
function overfitViews(parent, o = {}) {
  const c1 = ui.canvas(parent, o.h1 || 270), c2 = ui.canvas(parent, o.h2 || 160); let last = null;
  function draw(split, deg, lam) {
    last = [split, deg, lam]; const t = ui.theme(), w = polyFit(split.train, deg, lam), curve = [], tcurve = [];
    for (let x = -1; x <= 1.0001; x += .01) { curve.push([x, polyEval(w, x)]); tcurve.push([x, trueFn(x)]); }
    ui.clear(c1);
    ui.plot(c1.g, { x: 0, y: 0, w: c1.w, h: c1.h, xmin: -1, xmax: 1, ymin: -2, ymax: 2, xlabel: 'x', ylabel: 'y', series: [{ pts: tcurve, color: t.muted, width: 1.5, dash: [5, 4] }, { pts: curve, color: t.accent, width: 2.5 }],
      dots: split.train.map(([x, y]) => ({ x, y, color: t.cat[2], r: 5 })).concat(split.val.map(([x, y]) => ({ x, y, color: t.cat[1], r: 5, hollow: true }))) });
    const tr = [], va = []; for (let d = 1; d <= 12; d++) { const wd = polyFit(split.train, d, lam); tr.push([d, Math.min(rmse(wd, split.train), 1.5)]); va.push([d, Math.min(rmse(wd, split.val), 1.5)]); }
    ui.clear(c2);
    ui.plot(c2.g, { x: 0, y: 0, w: c2.w, h: c2.h, xmin: 1, xmax: 12, ymin: 0, ymax: 1.5, xticks: 11, yticks: 3, xlabel: 'polynomial degree  (orange = train, teal = validation)', ylabel: 'RMSE', series: [{ pts: tr, color: t.cat[2], width: 2 }, { pts: va, color: t.cat[1], width: 2 }], dots: [{ x: deg, y: tr[deg - 1][1], r: 5, color: t.cat[2] }, { x: deg, y: va[deg - 1][1], r: 5, color: t.cat[1] }] });
    return { w, train: rmse(w, split.train), val: rmse(w, split.val) };
  }
  c1.redraw = c2.redraw = () => last && draw(...last);
  return { draw };
}
const OF_SEEDS = [3, 7, 11, 10];
const L6 = {
  id: 'overfitting', title: 'Overfitting & splits', tagline: 'A model that memorises the past can still fail the future.', time: '25 min',
  learn: `<p>The goal of ML is not to fit the training data — it is to do well on data the model has <b>never seen</b>. A model with enough flexibility can memorise its training examples, noise included: near-zero training error, terrible performance on new data. That is <b>overfitting</b>. The opposite, a model too simple to capture the pattern, is <b>underfitting</b>: both errors high.</p>
<p>The standard defence is to <b>split the data</b>:</p>
<ul>
<li><b>Train</b> set — used to fit the parameters (weights).</li>
<li><b>Validation</b> set — used to make choices: model size, polynomial degree, learning rate, prompt version, when to stop. Because you choose by it, it gradually becomes "seen".</li>
<li><b>Test</b> set — locked away until the very end, used once to report the final estimate. Tuning on the test set quietly turns it into another validation set, and your reported score becomes optimistic. (This is <i>data leakage</i> — the same thing that happens when benchmark questions leak into an LLM's training data.)</li>
</ul>
<p>Plot error against model complexity and you get the classic picture: training error keeps falling, but validation error falls, bottoms out, then <b>rises</b> again. You want the bottom of the validation curve; the gap between train and validation error is your overfitting alarm.</p>
<p>Remedies: more (and more varied) data, a simpler model, <b>regularisation</b> (e.g. <b>ridge</b>/L2 adds <code>λ·Σw²</code> to the loss, shrinking weights and smoothing the fit; dropout and weight decay in neural nets), early stopping and data augmentation. For LLM apps the same discipline applies: keep an eval set separate from the examples you use to tweak prompts.</p>`,
  example: `<p><b>Reading the numbers.</b> You fit polynomials of increasing degree to 14 noisy points and measure RMSE (error in the units of y):</p>
<pre>degree   train   validation
   1     0.33      0.48     ← underfit: both high
   4     0.26      0.23     ← sweet spot
   9     0.18      1.91     ← overfit: train tiny, validation huge
  12     0.16    319.5      ← wildly overfit</pre>
<p>Training error just keeps shrinking with degree, so it can never tell you where to stop. The <b>validation</b> error is minimal around degree 4, so you choose 4 — then, and only then, evaluate once on the test set to report an honest number. The noise in the data is about 0.25, so test RMSE can never go much below that: expecting 0 error would itself be a sign of overfitting.</p>`,
  uses: [['Model selection', 'Compare models and hyper-parameters on validation data, never on training data.'], ['LLM prompt & RAG evals', 'Tuning prompts on your 20 favourite examples overfits them; keep a held-out eval set.'], ['Fine-tuning', 'Training for too many epochs on a small dataset makes the model parrot it — monitor validation loss and stop early.'], ['Benchmark contamination', 'If benchmark questions appear in training data, scores are inflated — a test-set leak at web scale.']],
  play: {
    title: 'Polynomial regression: underfit → fit → overfit',
    desc: 'Filled dots = training data, hollow = validation, dashed grey = the true curve (unknown in real life). Slide the degree from 1 to 12 and watch the train/validation bars and the bottom chart. At degree 9–12 raise ridge λ to see regularisation tame the wiggles. "Resample" draws a different random dataset.',
    mount(el) {
      let seed = 3; const S = { deg: 9, lamV: -5 }; let split = makeSplit(seed);
      const sd = ui.slider('polynomial degree', { min: 1, max: 12, step: 1, value: S.deg, onInput: x => { S.deg = x; draw(); } });
      const sl = ui.slider('ridge λ (regularisation)', { min: -5, max: 1, step: .5, value: -5, fmt: lamFmt, onInput: x => { S.lamV = x; draw(); } });
      el.append(sd, sl, h('div', { class: 'row' }, ui.btn('Resample data', () => { seed = seed % 40 + 1; split = makeSplit(seed); draw(); }, 'sec')));
      const v = overfitViews(el), bars = ui.bars(el, ['train RMSE', 'validation RMSE']), msg = h('div', { class: 'callout' }); el.append(msg);
      function draw() {
        const r = v.draw(split, S.deg, lamOf(S.lamV)); bars([r.train, r.val], { max: 1, fmt: x => x.toFixed(3) });
        say(msg, r.val > 2 * r.train + .1 ? `<b class="bad">Overfitting:</b> validation error (${r.val.toFixed(2)}) is far above training error (${r.train.toFixed(2)}).` : r.val > .4 && r.train > .3 ? '<b class="warn">Underfitting:</b> the model is too simple — both errors are high.' : '<b class="good">Good fit:</b> training and validation errors are close and low (noise ≈ 0.25 is unavoidable).');
      }
      draw();
    },
  },
  tasks: [{
    title: 'Choose the degree — and don\'t cheat', desc: 'Pick the polynomial degree using <b>only the train and validation errors</b> (the chart). When you are confident, press <b>Submit to test set</b> — you get one shot per dataset. You pass if your degree\'s test error is within <b>15%</b> of the best degree\'s test error. Failed? Try fresh data.',
    hint: 'Choose the degree where validation error is lowest (the bottom of the teal curve), not where training error is lowest — training error keeps falling forever.',
    mount(el, { complete }) {
      let si = 0, submitted = false, split = makeSplit(OF_SEEDS[0]); const S = { deg: 1 };
      const sd = ui.slider('polynomial degree', { min: 1, max: 12, step: 1, value: 1, onInput: x => { S.deg = x; draw(); } });
      const info = h('div', { class: 'small', style: { margin: '6px 0' } }), res = h('div', { class: 'callout', style: { display: 'none' } }); let done = false;
      const sub = ui.btn('Submit to test set (one shot)', () => {
        if (submitted) return; submitted = true; sub.disabled = true;
        const te = []; for (let d = 1; d <= 12; d++) te.push(rmse(polyFit(split.train, d, 0), split.test));
        const best = Math.min(...te), bd = te.indexOf(best) + 1, mine = te[S.deg - 1], ok = mine <= best * 1.15; res.style.display = '';
        res.className = 'callout ' + (ok ? 'good' : 'bad');
        say(res, `Test RMSE at your degree ${S.deg}: <b>${mine.toFixed(3)}</b>. Best possible: degree ${bd} with <b>${best.toFixed(3)}</b>. ` + (ok ? '<b>✔ Within 15% — you generalised well.</b>' : `<b>✘ ${((mine / best - 1) * 100).toFixed(0)}% worse.</b> Use "Fresh data" and pick by validation error this time.`));
        if (ok && !done) { done = true; complete(); }
      });
      const fresh = ui.btn('Fresh data', () => { si = (si + 1) % OF_SEEDS.length; split = makeSplit(OF_SEEDS[si]); submitted = false; sub.disabled = false; res.style.display = 'none'; S.deg = 1; sd.set(1); draw(); }, 'sec');
      el.append(sd, h('div', { class: 'row' }, sub, fresh)); const v = overfitViews(el, { h1: 230, h2: 150 }); el.append(info, res);
      function draw() { const r = v.draw(split, S.deg, 0); say(info, `degree ${S.deg}: train RMSE <b>${r.train.toFixed(3)}</b> · validation RMSE <b>${r.val.toFixed(3)}</b> <span class="muted">(the test set is hidden)</span>`); }
      draw();
    },
  }],
  quiz: [
    { q: 'Training error keeps falling as you add model complexity, but validation error starts rising. What is happening?', o: ['Underfitting', 'Overfitting — the model is memorising noise in the training set', 'The validation set is broken', 'The learning rate is too low'], a: 1, why: 'Diverging train/validation curves are the signature of overfitting.' },
    { q: 'Why must the test set be used only once, at the end?', o: ['It is too big to reuse', 'Tuning decisions made by looking at it leak information, making the final score optimistic', 'Models can only be tested one time', 'Test data is lower quality'], a: 1, why: 'Every time you pick a model based on test results, the test set effectively becomes a second validation set.' },
    { q: 'Which of these does NOT help reduce overfitting?', o: ['Adding L2 regularisation (ridge)', 'Collecting more training data', 'Using a simpler model', 'Evaluating on the training data and picking the lowest-error model'], a: 3, why: 'Training error rewards memorisation; picking the winner by it selects the most overfit model.' },
  ],
  recap: ['Overfitting = great on training data, poor on new data; underfitting = too simple to capture the pattern.', 'Split data into <b>train</b> (fit), <b>validation</b> (choose), <b>test</b> (final report, used once).', 'Validation error is U-shaped in model complexity; choose the bottom, and watch the train–validation gap.', 'Regularisation, more data, simpler models and early stopping all fight overfitting — and the same discipline applies to prompt evals.'],
};

LML.addModule({ id: 'foundations', num: 1, icon: '🧮', title: 'ML foundations', blurb: 'Vectors, probability, loss, gradients — just enough maths to reason about models.', lessons: [L1, L2, L3, L4, L5, L6] });

})();
