/* Module 11 - Classic machine learning: decision trees and random forests. */
(function () {
'use strict';
const { h, ui, M, Task } = LML;

/* ===================================================================== */
/* PURE LOGIC (no DOM): a real CART-style tree and random forest          */
/* ===================================================================== */
/*PURE-START*/
function makeData(shape, n, seed, flip) {
  const r = M.rng(seed), out = [];
  for (let i = 0; i < n; i++) {
    let x, y, c;
    if (shape === 'moons') {
      c = i % 2; const t = Math.PI * r();
      x = c ? 1 - Math.cos(t) : Math.cos(t); y = c ? 0.5 - Math.sin(t) : Math.sin(t);
      x = (x + 1.5) / 4 + 0.055 * M.randn(r); y = (y + 1) / 2.5 + 0.08 * M.randn(r);
    } else {
      x = r(); y = r();
      c = shape === 'diagonal' ? (y > x ? 1 : 0) : (Math.hypot(x - .5, y - .5) < .32 ? 1 : 0);
    }
    if (r() < flip) c = 1 - c; // label noise: a wrong label in the data
    out.push({ x: [x, y], c });
  }
  return out;
}
/* Gini impurity of a node with n1 examples of class 1 out of n */
const gini = (n1, n) => { if (!n) return 0; const p = n1 / n; return 2 * p * (1 - p); };
const splitScore = (l1, nl, r1, nr) => (nl * gini(l1, nl) + nr * gini(r1, nr)) / (nl + nr);
/* try every threshold of every allowed feature, keep the lowest weighted Gini */
function bestSplit(rows, feats, minLeaf) {
  const n = rows.length; let tot = 0; for (const r of rows) tot += r.c;
  let best = null;
  for (const f of feats) {
    const s = rows.slice().sort((a, b) => a.x[f] - b.x[f]); let l1 = 0;
    for (let i = 0; i < n - 1; i++) {
      l1 += s[i].c; const nl = i + 1, nr = n - nl;
      if (s[i].x[f] === s[i + 1].x[f] || nl < minLeaf || nr < minLeaf) continue;
      const score = splitScore(l1, nl, tot - l1, nr);
      if (!best || score < best.score - 1e-12) best = { f, t: (s[i].x[f] + s[i + 1].x[f]) / 2, score };
    }
  }
  return best;
}
/* o = {maxDepth, minLeaf, mtry, rand}; mtry 1 = look at one random feature per split */
function growTree(rows, o, depth = 0) {
  const n = rows.length; let n1 = 0; for (const r of rows) n1 += r.c;
  const node = { n, p: n1 / n };
  if (depth >= o.maxDepth || n1 === 0 || n1 === n || n < 2 * o.minLeaf) return node;
  const feats = o.mtry === 1 ? [Math.floor(o.rand() * 2)] : [0, 1];
  const s = bestSplit(rows, feats, o.minLeaf);
  if (!s) return node;
  node.f = s.f; node.t = s.t;
  node.l = growTree(rows.filter(r => r.x[s.f] <= s.t), o, depth + 1);
  node.r = growTree(rows.filter(r => r.x[s.f] > s.t), o, depth + 1);
  return node;
}
function treeProb(node, x) { while (node.l) node = x[node.f] <= node.t ? node.l : node.r; return node.p; }
const leafCount = n => (n.l ? leafCount(n.l) + leafCount(n.r) : 1);
const treeDepth = n => (n.l ? 1 + Math.max(treeDepth(n.l), treeDepth(n.r)) : 0);
function growForest(rows, o) {
  const rand = M.rng(o.seed || 5), trees = [], bags = [];
  for (let t = 0; t < o.trees; t++) {
    const inBag = new Array(rows.length).fill(false), sample = [];
    for (let i = 0; i < rows.length; i++) { const j = o.bootstrap ? Math.floor(rand() * rows.length) : i; inBag[j] = true; sample.push(rows[j]); }
    trees.push(growTree(sample, { maxDepth: o.maxDepth, minLeaf: o.minLeaf, mtry: o.mtry, rand }));
    bags.push(inBag);
  }
  return { trees, bags };
}
const forestProb = (f, x) => { let s = 0; for (const t of f.trees) s += treeProb(t, x); return s / f.trees.length; };
const accuracy = (prob, rows) => rows.filter(r => (prob(r.x) > .5 ? 1 : 0) === r.c).length / rows.length;
/* out-of-bag: score each training row using only the trees that never saw it */
function oobAccuracy(f, rows) {
  let ok = 0, n = 0;
  rows.forEach((r, i) => {
    let s = 0, k = 0; f.trees.forEach((t, j) => { if (!f.bags[j][i]) { s += treeProb(t, r.x); k++; } });
    if (k) { n++; if ((s / k > .5 ? 1 : 0) === r.c) ok++; }
  });
  return n ? ok / n : NaN;
}
/* accuracy of the first 1, 2, ... N trees voting together */
function accuracyCurve(f, rows) {
  const sum = rows.map(() => 0);
  return f.trees.map((t, k) => {
    let ok = 0; rows.forEach((r, i) => { sum[i] += treeProb(t, r.x); if ((sum[i] / (k + 1) > .5 ? 1 : 0) === r.c) ok++; });
    return ok / rows.length;
  });
}
const taskData = () => ({ train: makeData('moons', 200, 12, .08), val: makeData('moons', 300, 1012, .08), test: makeData('moons', 1000, 2012, .08) });
function splitData() {
  const r = M.rng(31);
  return Array.from({ length: 30 }, (_, i) => { const v = Math.round(100 * (i + r() * .9) / 30); return { x: [v, 0], c: r() < M.sigmoid((v - 62) / 7) ? 1 : 0 }; });
}
/*PURE-END*/

/* ===================================================================== */
/* UI helpers                                                              */
/* ===================================================================== */
const pc = v => (v * 100).toFixed(1) + '%';
function mark(g, x, y, cls, color, r) {
  g.fillStyle = color;
  if (cls) g.fillRect(x - r, y - r, 2 * r, 2 * r); else { g.beginPath(); g.arc(x, y, r + .4, 0, 6.2832); g.fill(); }
}
/* shade the plane by predicted probability of class 1 (squares), then draw the points */
function drawRegions(c, prob, rows) {
  const g = c.g, t = ui.theme(), nx = 72, ny = 48; ui.clear(c);
  const X = v => (v + .05) / 1.1 * c.w, Y = v => c.h - (v + .05) / 1.1 * c.h;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const p = prob([(i + .5) / nx * 1.1 - .05, (j + .5) / ny * 1.1 - .05]);
    g.globalAlpha = .06 + .3 * Math.abs(p - .5) * 2; g.fillStyle = t.cat[p > .5 ? 1 : 0];
    g.fillRect(i * c.w / nx, c.h - (j + 1) * c.h / ny, c.w / nx + .6, c.h / ny + .6);
  }
  g.globalAlpha = 1;
  rows.forEach(r => mark(g, X(r.x[0]), Y(r.x[1]), r.c, t.cat[r.c], 3));
}
function ruleText(node, depth, max, pad) {
  const leaf = `${pad}predict ${node.p > .5 ? 'square' : 'circle'}  (${node.n} rows, ${Math.round(node.p * 100)}% square)\n`;
  if (!node.l) return leaf;
  if (depth >= max) return `${pad}... ${leafCount(node)} more leaves below\n`;
  const nm = node.f ? 'y' : 'x';
  return `${pad}if ${nm} <= ${node.t.toFixed(2)}:\n` + ruleText(node.l, depth + 1, max, pad + '  ') + `${pad}else:\n` + ruleText(node.r, depth + 1, max, pad + '  ');
}
const SHAPES = [['moons', 'Two moons'], ['diagonal', 'Diagonal'], ['circle', 'Circle']];

/* ---------- playground tab 1: choose one split ---------- */
function splitTab(el) {
  const rows = splitData(); const st = { t: 30 };
  const info = at => {
    const L = rows.filter(r => r.x[0] <= at), R = rows.filter(r => r.x[0] > at);
    const l1 = L.filter(r => r.c).length, r1 = R.filter(r => r.c).length;
    return { nl: L.length, nr: R.length, l1, r1, score: splitScore(l1, L.length, r1, R.length) };
  };
  const base = gini(rows.filter(r => r.c).length, rows.length);
  const best = bestSplit(rows, [0], 1);
  el.append(h('p', { class: 'small muted' }, '30 customers, one number each (usage score 0-100). Squares bought the upgrade, circles did not. Where should the tree cut?'));
  const sl = ui.slider('Threshold', { min: 0, max: 100, step: 0.5, value: st.t, onInput: v => { st.t = v; draw(); } });
  el.append(sl);
  const c = ui.canvas(el, 230);
  const sL = ui.stat('left side', ''), sR = ui.stat('right side', ''), sW = ui.stat('weighted Gini', ''), sG = ui.stat('gain', '');
  const out = h('div', { class: 'small' });
  el.append(h('div', {}, sL, sR, sW, sG), h('div', { class: 'row' }, ui.btn('Jump to best split', () => { st.t = best.t; sl.set(best.t); draw(); })), out);
  function draw() {
    const g = c.g, t = ui.theme(); ui.clear(c);
    const pts = []; for (let v = 0; v <= 100; v += .5) pts.push([v, info(v).score]);
    const i = info(st.t);
    const p = ui.plot(g, { x: 0, y: 40, w: c.w, h: c.h - 40, xmin: 0, xmax: 100, ymin: 0, ymax: .55, series: [{ pts }, { pts: [[st.t, 0], [st.t, .55]], color: t.text, dash: [4, 3], width: 1.5 }], dots: [{ x: st.t, y: i.score, r: 5, color: t.accent2 }], xlabel: 'threshold', ylabel: 'weighted Gini' });
    rows.forEach((r, k) => mark(g, p.X(r.x[0]), 14 + (k % 3) * 9, r.c, t.cat[r.c], 3.5));
    g.strokeStyle = t.text; g.beginPath(); g.moveTo(p.X(st.t), 4); g.lineTo(p.X(st.t), 40); g.stroke();
    sL.set(`${i.l1} / ${i.nl}`); sR.set(`${i.r1} / ${i.nr}`); sW.set(i.score.toFixed(3)); sG.set((base - i.score).toFixed(3));
    out.innerHTML = `Left and right show <b>squares / rows</b>. Impurity before splitting: <b>${base.toFixed(3)}</b>. The training algorithm tries every threshold and keeps the lowest weighted Gini (best here: ${best.score.toFixed(3)} at ${best.t}).`;
  }
  c.redraw = draw; draw();
}

/* ---------- playground tab 2: one tree ---------- */
function treeTab(el) {
  const st = { shape: 'moons', depth: 5, leaf: 1, noise: 8, seed: 23 };
  el.append(h('div', { class: 'row' }, ui.seg(SHAPES, st.shape, v => { st.shape = v; draw(); }), ui.btn('New sample', () => { st.seed++; draw(); }, 'sec')));
  el.append(ui.slider('Max depth', { min: 1, max: 12, value: st.depth, onInput: v => { st.depth = v; draw(); } }),
    ui.slider('Min rows per leaf', { min: 1, max: 30, value: st.leaf, onInput: v => { st.leaf = v; draw(); } }),
    ui.slider('Wrong labels', { min: 0, max: 25, value: st.noise, fmt: v => v + '%', onInput: v => { st.noise = v; draw(); } }));
  const c = ui.canvas(el, 300);
  const a = ui.stat('train accuracy', ''), b = ui.stat('test accuracy', ''), n = ui.stat('leaves', ''), d = ui.stat('depth used', '');
  const pre = h('pre', { style: { maxHeight: '260px', overflow: 'auto' } });
  el.append(h('div', {}, a, b, n, d), h('div', { class: 'small muted' }, 'The first three levels of the tree, as code:'), pre);
  let tree, train;
  const paint = () => drawRegions(c, x => treeProb(tree, x), train);
  function draw() {
    train = makeData(st.shape, 200, st.seed, st.noise / 100); const test = makeData(st.shape, 600, st.seed + 1000, st.noise / 100);
    tree = growTree(train, { maxDepth: st.depth, minLeaf: st.leaf });
    const p = x => treeProb(tree, x);
    a.set(pc(accuracy(p, train))); b.set(pc(accuracy(p, test))); n.set(leafCount(tree)); d.set(treeDepth(tree));
    pre.textContent = ruleText(tree, 0, 3, ''); paint();
  }
  c.redraw = paint; draw();
}

/* ---------- playground tab 3: random forest ---------- */
function forestTab(el) {
  const st = { shape: 'moons', trees: 25, depth: 12, leaf: 1, mtry: 1, boot: true, seed: 23, forest: 5 };
  el.append(h('div', { class: 'row' }, ui.seg(SHAPES, st.shape, v => { st.shape = v; draw(); }), ui.btn('New sample', () => { st.seed++; draw(); }, 'sec'), ui.btn('Re-roll forest', () => { st.forest++; draw(); }, 'sec')));
  el.append(ui.slider('Trees', { min: 1, max: 101, value: st.trees, onInput: v => { st.trees = v; draw(); } }),
    ui.slider('Max depth', { min: 1, max: 12, value: st.depth, onInput: v => { st.depth = v; draw(); } }),
    ui.slider('Min rows per leaf', { min: 1, max: 30, value: st.leaf, onInput: v => { st.leaf = v; draw(); } }),
    h('div', { class: 'row' }, h('span', { class: 'small' }, 'Features tried per split'), ui.seg([[1, '1 random'], [2, 'both']], st.mtry, v => { st.mtry = v; draw(); }),
      ui.toggle('Bootstrap sampling', st.boot, v => { st.boot = v; draw(); })));
  const c = ui.canvas(el, 300);
  const a = ui.stat('train accuracy', ''), b = ui.stat('test accuracy', ''), o = ui.stat('out-of-bag', ''), m = ui.stat('average single tree (test)', '');
  el.append(h('div', {}, a, b, o, m), h('div', { class: 'small muted' }, 'Test accuracy as trees are added to the vote:'));
  const c2 = ui.canvas(el, 170);
  let forest, train, curve;
  function paint() { drawRegions(c, x => forestProb(forest, x), train); }
  function paintCurve() {
    ui.clear(c2); const lo = Math.max(0, Math.floor(Math.min(...curve) * 20) / 20);
    ui.plot(c2.g, { x: 0, y: 0, w: c2.w, h: c2.h, xmin: 0, xmax: Math.ceil(curve.length / 5) * 5, ymin: lo, ymax: 1, series: [{ pts: curve.map((v, i) => [i + 1, v]) }], dots: curve.length === 1 ? [{ x: 1, y: curve[0] }] : [], xlabel: 'number of trees' });
  }
  function draw() {
    train = makeData(st.shape, 200, st.seed, .08); const test = makeData(st.shape, 600, st.seed + 1000, .08);
    forest = growForest(train, { trees: st.trees, maxDepth: st.depth, minLeaf: st.leaf, mtry: st.mtry, bootstrap: st.boot, seed: st.forest });
    const p = x => forestProb(forest, x); curve = accuracyCurve(forest, test);
    a.set(pc(accuracy(p, train))); b.set(pc(accuracy(p, test)));
    const oob = st.boot ? oobAccuracy(forest, train) : NaN; o.set(Number.isFinite(oob) ? pc(oob) : 'n/a');
    m.set(pc(M.mean(forest.trees.map(t => accuracy(x => treeProb(t, x), test)))));
    paint(); paintCurve();
  }
  c.redraw = paint; c2.redraw = paintCurve; draw();
}

const play = {
  title: 'Grow a tree, then a forest',
  desc: 'All three tabs train real models in your browser. Try: (1) in <b>One tree</b>, push max depth to 12 and watch train accuracy hit 100% while test accuracy drops; (2) in <b>Random forest</b>, go from 1 tree to 101 and watch the jagged boundary smooth out; (3) turn bootstrap off and choose "both" features: every tree becomes identical, so voting does nothing.',
  mount(el) { ui.tabs(el, [{ id: 'split', label: 'One split', mount: splitTab }, { id: 'tree', label: 'One tree', mount: treeTab }, { id: 'forest', label: 'Random forest', mount: forestTab }]); },
};

/* ---------- tasks ---------- */
const pruneTask = {
  title: 'Stop the tree from memorising',
  desc: 'The tree below is fully grown. Change the two limits until <b>validation accuracy is at least 82%</b> and <b>train accuracy is no more than 6 points above it</b>.',
  hint: 'Raising "min rows per leaf" stops the tree from carving a box around a single mislabelled point. Try values between 5 and 15.',
  mount(el, { complete }) {
    const D = taskData(); const st = { depth: 12, leaf: 1 };
    el.append(ui.slider('Max depth', { min: 1, max: 12, value: st.depth, onInput: v => { st.depth = v; draw(); } }),
      ui.slider('Min rows per leaf', { min: 1, max: 30, value: st.leaf, onInput: v => { st.leaf = v; draw(); } }));
    const c = ui.canvas(el, 240);
    const a = ui.stat('train', ''), b = ui.stat('validation', ''), gp = ui.stat('gap (points)', ''), n = ui.stat('leaves', '');
    const fb = h('div', { class: 'fb' }); el.append(h('div', {}, a, b, gp, n), fb);
    let tree;
    const paint = () => drawRegions(c, x => treeProb(tree, x), D.train);
    function draw() {
      tree = growTree(D.train, { maxDepth: st.depth, minLeaf: st.leaf }); const p = x => treeProb(tree, x);
      const tr = accuracy(p, D.train), va = accuracy(p, D.val), gap = (tr - va) * 100;
      a.set(pc(tr)); b.set(pc(va)); gp.set(gap.toFixed(1)); n.set(leafCount(tree));
      const okV = va >= .82 - 1e-9, okG = gap <= 6 + 1e-9;
      if (okV && okG) { fb.innerHTML = `<span class="good">Solved.</span> A smaller tree generalises better. Only now look at the untouched test set: ${pc(accuracy(p, D.test))}.`; complete(); }
      else fb.innerHTML = `<span class="${okV ? 'good' : 'bad'}">validation ${okV ? 'ok' : 'below 82%'}</span> &middot; <span class="${okG ? 'good' : 'bad'}">gap ${okG ? 'ok' : 'above 6 points'}</span>`;
      paint();
    }
    c.redraw = paint; draw();
  },
};
const forestTask = {
  title: 'Beat the best single tree',
  desc: 'Same data as task 1. We tried every max depth (1-12) and minimum leaf size (1-30) for one tree: none gets above <b>85.0% validation accuracy</b>. Reach <b>86% or more</b> with a forest.',
  hint: 'One tree is not enough, whatever its limits. Add at least a couple of dozen trees, then try limiting each tree a little (for example depth 6, 3 rows per leaf).',
  mount(el, { complete }) {
    const D = taskData(); const st = { trees: 1, depth: 12, leaf: 1, mtry: 1 };
    el.append(ui.slider('Trees', { min: 1, max: 101, value: st.trees, onInput: v => { st.trees = v; draw(); } }),
      ui.slider('Max depth', { min: 1, max: 12, value: st.depth, onInput: v => { st.depth = v; draw(); } }),
      ui.slider('Min rows per leaf', { min: 1, max: 30, value: st.leaf, onInput: v => { st.leaf = v; draw(); } }),
      h('div', { class: 'row' }, h('span', { class: 'small' }, 'Features tried per split'), ui.seg([[1, '1 random'], [2, 'both']], st.mtry, v => { st.mtry = v; draw(); })));
    const c = ui.canvas(el, 240);
    const a = ui.stat('train', ''), b = ui.stat('validation', ''), o = ui.stat('out-of-bag', '');
    const fb = h('div', { class: 'fb' }); el.append(h('div', {}, a, b, o), fb);
    let forest;
    const paint = () => drawRegions(c, x => forestProb(forest, x), D.train);
    function draw() {
      forest = growForest(D.train, { trees: st.trees, maxDepth: st.depth, minLeaf: st.leaf, mtry: st.mtry, bootstrap: true, seed: 5 });
      const p = x => forestProb(forest, x), va = accuracy(p, D.val), oob = oobAccuracy(forest, D.train);
      a.set(pc(accuracy(p, D.train))); b.set(pc(va)); o.set(Number.isFinite(oob) ? pc(oob) : 'n/a');
      if (va >= .86 - 1e-9) { fb.innerHTML = `<span class="good">Solved.</span> Many imperfect trees, averaged, beat the best single one. Untouched test set: ${pc(accuracy(p, D.test))}.`; complete(); }
      else fb.innerHTML = `<span class="bad">validation ${pc(va)}</span>, goal 86.0%`;
      paint();
    }
    c.redraw = paint; draw();
  },
};

const LESSONS = [{
  id: 'decision-trees', title: 'Decision trees & random forests', tagline: 'A flowchart learned from data, then hundreds of them voting.', time: '25 min',
  learn: `<p>A <b>decision tree</b> is a flowchart of yes/no questions learned from examples: "usage score above 61?" then "account older than a year?" and finally a prediction. You can read it like nested <code>if</code> statements, except that nobody wrote the conditions by hand.</p>
<p><b>How it learns.</b> At each node the algorithm tries every feature and every threshold and keeps the split that leaves the two child groups purest. A common purity measure is <b>Gini impurity</b>, <code>2p(1&minus;p)</code> for two classes, where <code>p</code> is the share of one class: 0 means all alike, 0.5 means a 50/50 mix. The algorithm is greedy: it picks the best split now and never revisits it. Then it repeats inside each child.</p>
<p><b>The weakness.</b> Left alone, a tree keeps splitting until every leaf is pure, which means it memorises mislabelled rows too (see <a href="#/lesson/overfitting">overfitting</a>). You hold it back with <b>max depth</b>, <b>minimum rows per leaf</b>, or pruning. Trees are also unstable: change a few rows and the top split, and therefore everything below it, can change.</p>
<p><b>Random forests</b> turn that weakness into a strength. Train many trees, each on a <b>bootstrap sample</b> (rows drawn with replacement) and each allowed to consider only a random subset of features at every split. Then let them vote or average their probabilities. Each tree makes different mistakes, and averaging cancels much of them.</p>
<p>Forests and their sibling, <b>gradient-boosted trees</b> (trees added one at a time to fix earlier errors), are strong default choices for <b>tabular data</b>: rows and columns like your database. They need no feature scaling and little tuning, but a forest of hundreds of trees is much harder to read than one.</p>`,
  example: `<p><b>Picking the first split.</b> Ten past loans: 5 were repaid, 5 defaulted. Impurity before splitting: <code>2 &times; 0.5 &times; 0.5 = 0.500</code>.</p>
<table><tr><th>Candidate question</th><th>Yes branch (repaid / default)</th><th>No branch (repaid / default)</th><th>Weighted Gini</th></tr>
<tr><td>income below 40k?</td><td>1 / 3, Gini 0.375</td><td>4 / 2, Gini 0.444</td><td>0.4&times;0.375 + 0.6&times;0.444 = <b>0.417</b></td></tr>
<tr><td>never missed a payment?</td><td>5 / 1, Gini 0.278</td><td>0 / 4, Gini 0.000</td><td>0.6&times;0.278 + 0.4&times;0 = <b>0.167</b></td></tr></table>
<p>The gain is the drop in impurity: <code>0.500 &minus; 0.417 = 0.083</code> for income, <code>0.500 &minus; 0.167 = 0.333</code> for payment history. The tree asks about <b>payment history</b> first. The "no" branch is already pure, so it becomes a leaf: predict default. The "yes" branch (5 repaid, 1 default) can be split again, perhaps on income, or left as a leaf that predicts "repaid" with probability 5/6.</p>
<p><b>Then a forest.</b> Suppose 100 trees look at a new applicant and their leaves average to a default probability of 0.31. With a threshold of 0.5 the answer is "approve", but a cautious lender might refuse above 0.2. The score and the threshold are separate decisions.</p>`,
  uses: [
    ['Credit and risk scoring', 'Predict default from income, history and balances. A shallow tree can be shown to a reviewer line by line; a forest scores more accurately.'],
    ['Fraud and abuse flags', 'Mixed columns (amounts, counts, country codes once encoded) with odd thresholds suit trees well, and inference is just comparisons, so it is cheap.'],
    ['Churn and lead scoring', 'Rank customers from the tables you already have. A forest is a quick, hard-to-beat baseline before anything more elaborate.'],
    ['Finding what matters', 'Importance scores point to the columns the model relies on, and often expose a leaked column that is suspiciously predictive.'],
  ],
  play,
  tasks: [pruneTask, forestTask],
  quiz: [
    { q: 'A node holds 20 rows, all of the same class. What is its Gini impurity?', o: ['0', '0.5', '1', '20'], a: 0, why: 'With p = 1 (or 0), 2p(1 &minus; p) = 0: the node is pure and needs no further split.' },
    { q: 'A single tree scores 100% on training data and 72% on validation data. The most sensible next step is:', o: ['Limit depth or require more rows per leaf', 'Let the tree grow deeper', 'Delete the validation set', 'Standardise every feature to mean 0'], a: 0, why: 'The tree has memorised noise; limiting its size (or using a forest) reduces that. Scaling does not change which splits a tree can make.' },
    { q: 'Why does a random forest give each split only a random subset of the features?', o: ['So the trees differ more from each other and averaging helps more', 'So each tree reaches 100% test accuracy', 'Because trees cannot handle more than a few columns', 'So that no training data is needed'], a: 0, why: 'If every tree picked the same strong feature first, their errors would be highly correlated and averaging would remove little.' },
  ],
  recap: [
    'A tree is a learned set of nested if-statements; each split is chosen to make the child groups as pure as possible.',
    'Unlimited trees memorise noise. Depth limits, minimum leaf size and pruning control that.',
    'A random forest averages many trees trained on bootstrap samples with random feature subsets, which lowers variance.',
    'Out-of-bag rows give a built-in estimate of accuracy on unseen data.',
    'For tabular data, tree ensembles are a strong baseline that needs no feature scaling.',
  ],
}];

let mod = LML.byId['classic-ml'];
if (!mod) { LML.addModule({ id: 'classic-ml', num: 11, icon: '🌳', title: 'Classic machine learning', blurb: 'The well-known methods behind most predictions.', lessons: [] }); mod = LML.byId['classic-ml']; }
LESSONS.forEach(l => { l.module = mod; l.idx = mod.lessons.length; l.num = mod.num + '.' + (l.idx + 1); mod.lessons.push(l); });
})();
