/* Module 2 — Deep learning: neural nets, embeddings, tokenization, attention, CNN/RNN. Vanilla JS, no deps. */
(function () {
'use strict';
const { h, ui, M, Task, esc } = LML;
const row = (...k) => h('div', { class: 'row' }, ...k);
const dim = h2 => h('h4', { style: { margin: '14px 0 6px' } }, h2);
/* layered "heat" cell: background colour layer with opacity a (works with any theme colour format) */
const heat = (content, a, color, extra) => {
  const bg = h('span', { style: { position: 'absolute', inset: '0', background: color, opacity: String(M.clamp(a, 0, 1)), borderRadius: 'inherit' } });
  return h('span', { style: Object.assign({ position: 'relative', display: 'inline-block', borderRadius: '4px', padding: '2px 6px', margin: '2px' }, extra || {}) }, bg, h('span', { style: { position: 'relative' } }, content));
};

/* ================================================================
   Lesson 1 — Neural networks (real MLP trainer, hand-written backprop)
   ================================================================ */
const NN = (function () {
  const R = 1.15; // view range of the 2-D plane
  function dataset(name, n, seed) {
    const r = M.rng(seed), X = [], Y = [], g = s => M.randn(r) * s;
    for (let i = 0; i < n; i++) {
      if (name === 'blobs') { const c = i % 2; X.push([(c ? .5 : -.5) + g(.22), (c ? .4 : -.4) + g(.22)]); Y.push(c); }
      else if (name === 'xor') { const qx = (i & 1) ? 1 : -1, qy = (i & 2) ? 1 : -1; X.push([qx * .55 + g(.17), qy * .55 + g(.17)]); Y.push(qx * qy > 0 ? 1 : 0); }
      else if (name === 'circles') { const c = i % 2, a = r() * 2 * Math.PI, rad = (c ? .8 : .35) + g(.06); X.push([rad * Math.cos(a), rad * Math.sin(a)]); Y.push(c); }
      else { const c = i % 2, t = r(), rad = .08 + .88 * t, a = c * Math.PI + t * 3 * Math.PI; X.push([rad * Math.cos(a) + g(.03), rad * Math.sin(a) + g(.03)]); Y.push(c); }
    }
    return { X, Y };
  }
  function mkNet(hidden, act, seed) {
    const sizes = [2, ...hidden, 1], L = sizes.length - 1, r = M.rng(seed);
    const W = [], b = [], gW = [], gb = [];
    for (let l = 0; l < L; l++) {
      const ni = sizes[l], no = sizes[l + 1];
      const sc = (act === 'relu' && l < L - 1) ? Math.sqrt(2 / ni) : Math.sqrt(2 / (ni + no));
      const w = new Float64Array(ni * no); for (let k = 0; k < w.length; k++) w[k] = M.randn(r) * sc;
      W.push(w); b.push(new Float64Array(no)); gW.push(new Float64Array(ni * no)); gb.push(new Float64Array(no));
    }
    const P = [...W, ...b], G = [...gW, ...gb];
    return { sizes, L, act, W, b, gW, gb, P, G, t: 0, m: P.map(a => new Float64Array(a.length)), v: P.map(a => new Float64Array(a.length)),
      A: sizes.map(n => new Float64Array(n)), D: sizes.slice(1).map(n => new Float64Array(n)) };
  }
  function fwd(net, x0, x1) {
    const { L, sizes, W, b, A, act } = net; A[0][0] = x0; A[0][1] = x1;
    for (let l = 0; l < L; l++) {
      const ni = sizes[l], no = sizes[l + 1], w = W[l], a = A[l], o = A[l + 1], bb = b[l];
      for (let j = 0; j < no; j++) {
        let s = bb[j]; const off = j * ni; for (let i = 0; i < ni; i++) s += w[off + i] * a[i];
        o[j] = l === L - 1 ? 1 / (1 + Math.exp(-s)) : act === 'relu' ? (s > 0 ? s : 0) : Math.tanh(s);
      }
    }
    return A[L][0];
  }
  /* one full-batch gradient step (= one epoch); returns the loss BEFORE the update */
  function step(net, X, Y, opt, lr) {
    const { L, sizes, W, A, D, gW, gb, act } = net, n = X.length;
    net.G.forEach(g => g.fill(0)); let loss = 0;
    for (let s = 0; s < n; s++) {
      const p = fwd(net, X[s][0], X[s][1]), y = Y[s];
      loss -= y ? Math.log(p + 1e-12) : Math.log(1 - p + 1e-12);
      D[L - 1][0] = p - y;                                   // dLoss/dlogit for sigmoid + cross-entropy
      for (let l = L - 1; l >= 0; l--) {
        const ni = sizes[l], no = sizes[l + 1], d = D[l], a = A[l], w = W[l], gw = gW[l], g1 = gb[l];
        for (let j = 0; j < no; j++) { const dj = d[j]; g1[j] += dj; const off = j * ni; for (let i = 0; i < ni; i++) gw[off + i] += dj * a[i]; }
        if (l > 0) {                                          // chain rule into the previous layer
          const dp = D[l - 1];
          for (let i = 0; i < ni; i++) { let q = 0; for (let j = 0; j < no; j++) q += w[j * ni + i] * d[j]; dp[i] = q * (act === 'relu' ? (a[i] > 0 ? 1 : 0) : 1 - a[i] * a[i]); }
        }
      }
    }
    net.t++; const t = net.t, adam = opt === 'adam';
    const c1 = 1 - Math.pow(.9, t), c2 = 1 - Math.pow(.999, t);
    for (let k = 0; k < net.P.length; k++) {
      const p = net.P[k], g = net.G[k], m = net.m[k], v = net.v[k];
      for (let j = 0; j < p.length; j++) {
        const gj = g[j] / n;
        if (adam) { m[j] = .9 * m[j] + .1 * gj; v[j] = .999 * v[j] + .001 * gj * gj; p[j] -= lr * (m[j] / c1) / (Math.sqrt(v[j] / c2) + 1e-8); }
        else { m[j] = .9 * m[j] + gj; p[j] -= lr * m[j]; }
      }
    }
    return loss / n;
  }
  function acc(net, d) { let ok = 0; for (let i = 0; i < d.X.length; i++) ok += ((fwd(net, d.X[i][0], d.X[i][1]) > .5 ? 1 : 0) === d.Y[i]) ? 1 : 0; return ok / d.X.length; }
  return { R, dataset, mkNet, fwd, step, acc };
})();

/* trainer widget used by the playground and by the tasks */
function trainerUI(el, o) {
  const S = { ds: o.dataset || 'xor', nh: o.hidden == null ? 1 : o.hidden, nn: o.neurons || 4, act: o.act || 'tanh', opt: 'adam', lr: .03, run: false, seed: 1, epoch: 0 };
  let tr, te, net, hist = [], last = { loss: NaN, a: 0, b: 0 }, solved = false, diverged = false;
  const st = { ep: ui.stat('epoch', '0'), loss: ui.stat('loss', '–'), tr: ui.stat('train accuracy', '–'), te: ui.stat('test accuracy', '–') };
  const note = h('div', { class: 'small muted', style: { margin: '6px 0' } });
  const goalEl = o.goal ? h('div', { class: 'fb' }) : null;
  const runBtn = ui.btn('▶ Run', () => { S.run = !S.run; runBtn.textContent = S.run ? '⏸ Pause' : '▶ Run'; });
  const dsSeg = o.lock ? null : ui.seg([['blobs', 'Blobs'], ['circles', 'Circles'], ['xor', 'XOR'], ['spiral', 'Spiral']], S.ds, v => { S.ds = v; build(); });
  const slH = ui.slider('Hidden layers', { min: 0, max: 3, step: 1, value: S.nh, onInput: v => { S.nh = v; build(); } });
  const slN = ui.slider('Neurons / layer', { min: 1, max: 8, step: 1, value: S.nn, onInput: v => { S.nn = v; build(); } });
  const actSeg = ui.seg([['tanh', 'tanh'], ['relu', 'ReLU']], S.act, v => { S.act = v; build(); });
  const slLr = ui.slider('Learning rate', { min: .001, max: .3, step: .001, value: S.lr, fmt: v => v.toFixed(3), onInput: v => { S.lr = v; } });
  const optSeg = ui.seg([['adam', 'Adam'], ['sgd', 'SGD + momentum']], S.opt, v => { S.opt = v; S.lr = v === 'adam' ? .03 : .1; slLr.set(S.lr); net.m.forEach(a => a.fill(0)); net.v.forEach(a => a.fill(0)); net.t = 0; });
  if (dsSeg) el.append(row(dsSeg));
  el.append(row(slH, slN), row(actSeg, optSeg, slLr), row(runBtn, ui.btn('Step (1 epoch)', () => tick(1), 'sec'), ui.btn('Reset weights', () => { S.seed++; build(); }, 'sec')),
    row(st.ep, st.loss, st.tr, st.te));
  if (goalEl) el.append(goalEl);
  const c = ui.canvas(el, 300); el.append(note);
  c.redraw = draw;

  function build() {
    tr = NN.dataset(S.ds, 160, 11); te = NN.dataset(S.ds, 80, 12);
    net = NN.mkNet(Array(S.nh).fill(S.nn), S.act, 100 + S.seed);
    S.epoch = 0; hist = []; diverged = false; last.loss = NaN; evaluate(); draw();
  }
  function evaluate() {
    last.a = NN.acc(net, tr); last.b = NN.acc(net, te);
    st.ep.set(S.epoch); st.loss.set(Number.isFinite(last.loss) ? last.loss.toFixed(3) : '–'); st.tr.set(M.pct(last.a)); st.te.set(M.pct(last.b));
    if (o.goal && S.epoch > 0 && last.b >= o.goal && !solved) { solved = true; o.onGoal && o.onGoal(); }
    if (goalEl) goalEl.innerHTML = `Goal: test accuracy ≥ ${M.pct(o.goal)} — now <b>${M.pct(last.b)}</b> after ${S.epoch} epochs ${solved ? '<span class="good">✓ reached</span>' : ''}`;
    note.innerHTML = S.nh === 0 ? '<b>No hidden layer = logistic regression:</b> the decision boundary is always a straight line.' : diverged ? '<span class="bad">Training diverged (NaN). Lower the learning rate and press Reset weights.</span>' : 'Filled dots = training data, rings = held-out test data. Background = what the network predicts everywhere.';
  }
  function tick(n) {
    if (diverged) return;
    for (let k = 0; k < n; k++) {
      const l = NN.step(net, tr.X, tr.Y, S.opt, S.lr);
      if (!Number.isFinite(l)) { diverged = true; S.run = false; runBtn.textContent = '▶ Run'; break; }
      last.loss = l; S.epoch++; if (hist.length < 20000) hist.push(l);
    }
    evaluate(); draw();
  }
  function draw() {
    const g = c.g, T = ui.theme(), W = c.w, H = 300, S0 = Math.min(H, Math.floor(W * .5)), G = 30, cell = S0 / G, R = NN.R;
    g.clearRect(0, 0, W, H);
    for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) {
      const p = NN.fwd(net, -R + (gx + .5) / G * 2 * R, R - (gy + .5) / G * 2 * R);
      g.fillStyle = p > .5 ? T.cat[1] : T.cat[0]; g.globalAlpha = Number.isFinite(p) ? .1 + .4 * Math.abs(2 * p - 1) : 0; const x0 = Math.round(gx * cell), y0 = Math.round(gy * cell); g.fillRect(x0, y0, Math.round((gx + 1) * cell) - x0, Math.round((gy + 1) * cell) - y0);
    }
    g.globalAlpha = 1;
    const px = x => (x + R) / (2 * R) * S0, py = y => (R - y) / (2 * R) * S0;
    [[tr, false], [te, true]].forEach(([d, ring]) => d.X.forEach((p, i) => {
      g.beginPath(); g.arc(px(p[0]), py(p[1]), ring ? 3.5 : 3, 0, 7); g.strokeStyle = ring ? T.cat[d.Y[i] ? 1 : 0] : T.bg; g.lineWidth = ring ? 1.8 : 1;
      if (!ring) { g.fillStyle = T.cat[d.Y[i] ? 1 : 0]; g.fill(); } g.stroke();
    }));
    g.strokeStyle = T.muted; g.lineWidth = 1; g.strokeRect(.5, .5, S0 - 1, S0 - 1);
    const stp = Math.max(1, Math.ceil(hist.length / 250)), pts = []; for (let i = 0; i < hist.length; i += stp) pts.push([i, hist[i]]);
    ui.plot(g, { x: S0 + 8, y: 0, w: W - S0 - 8, h: H, xmin: 0, xmax: Math.max(100, S.epoch), ymin: 0, ymax: Math.max(.8, hist.length ? Math.min(2, hist[0]) : .8), series: [{ pts, color: T.accent }], xlabel: 'epoch', ylabel: 'training loss', xticks: 4 });
  }
  ui.every(() => { if (S.run) tick(8); }, 40);
  build();
  return { S, build, tick, get last() { return last; } };
}

const lessonNN = {
  id: 'neural-nets', title: 'Neural networks', tagline: 'Stacks of simple functions that learn by gradient descent', time: '30 min',
  learn: `<p>A neural network is a <b>pipeline of small functions</b> with tunable numbers inside. Each <b>layer</b> does one thing: <code>out = activation(W·in + b)</code> — multiply the inputs by a weight matrix, add a bias, then squash with a non-linear <b>activation</b> (ReLU: <code>max(0,x)</code>, or tanh). Think of middleware: every layer transforms the request and hands it on. A <b>neuron</b> is one row of <code>W</code>.</p>
<p><b>Why the non-linearity matters:</b> without it, two stacked linear layers collapse into one linear layer (<code>W2·(W1·x) = (W2·W1)·x</code>), so depth would add nothing. A network with <i>no</i> hidden layer is just logistic regression: it can only draw a straight line. Hidden layers with activations let the network bend the boundary, which is how it solves XOR, circles and spirals. The universal approximation theorem says even one wide hidden layer can fit any smooth function; in practice depth makes it far more efficient.</p>
<p><b>Training</b> = (1) forward pass: compute predictions; (2) loss: measure the error (here binary cross-entropy); (3) <b>backpropagation</b>: apply the chain rule backwards to get the gradient of the loss with respect to <i>every</i> weight; (4) optimiser step: nudge weights downhill. <b>SGD with momentum</b> keeps a running average of gradients; <b>Adam</b> additionally scales each weight's step by its recent gradient size, which usually trains faster with less tuning. One pass over all the data is an <b>epoch</b> (here, one full-batch step).</p>
<p>Every transformer layer in an LLM contains exactly this: a two-layer MLP (the "feed-forward" block), holding roughly two thirds of the model's parameters.</p>`,
  example: `<p>Forward and backward pass on one example, by hand. Network: 2 inputs → 1 tanh hidden neuron → 1 sigmoid output. Input <code>x = (1, 2)</code>, true label <code>y = 1</code>. Hidden weights <code>w = (0.5, −1)</code>, <code>b = 0.5</code>; output weight <code>v = 2</code>, output bias <code>0.1</code>.</p>
<pre>z  = 0.5·1 + (−1)·2 + 0.5   = −1.0
h  = tanh(−1.0)             = −0.762
logit = 2·(−0.762) + 0.1    = −1.424
p  = sigmoid(−1.424)        =  0.194      (network says "class 1" with 19%)
loss = −ln(0.194)           =  1.64       (it's wrong, so loss is high)

backward:
dLoss/dlogit = p − y        = −0.806      (neat identity for sigmoid + cross-entropy)
dLoss/dv     = (p−y)·h      = −0.806·(−0.762) = +0.614
dLoss/dh     = (p−y)·v      = −1.612
dLoss/dz     = dLoss/dh·(1−h²) = −1.612·0.419 ≈ −0.677 (unrounded)
dLoss/dw     = dLoss/dz·x   = (−0.677, −1.354)

update with lr = 0.1:  v ← 2 − 0.1·0.614 = 1.939,  w ← (0.5+0.0675, −1+0.135) = (0.568, −0.865)</pre>
<p>Repeat this over all data thousands of times and the loss shrinks. That is all "learning" is; the Playground page does exactly this with hand-written backprop in JavaScript.</p>`,
  uses: [['Tabular prediction', 'Fraud scores, churn and demand forecasts: small MLPs on engineered features, often beaten only by gradient-boosted trees.'],
    ['Inside every LLM', 'Each transformer block has an MLP (feed-forward) sub-layer; attention routes information, the MLP transforms it.'],
    ['Embedding heads', 'Classifiers, rerankers and reward models are usually a small MLP on top of a frozen model\'s vectors.'],
    ['Vision and speech', 'Convolutional and transformer networks are the same idea — stacked layers trained with backprop — on images and audio.']],
  play: { title: 'Train a neural network in your browser', desc: 'This is a real MLP with hand-written backprop (160 training + 80 test points). Try: (1) <b>XOR</b> with 0 hidden layers, then 1 layer of 4 neurons. (2) <b>Circles</b> with 1 layer of 3 vs 8 neurons. (3) <b>Spiral</b> needs 2+ layers and a few thousand epochs. (4) Crank the learning rate to 0.3 on SGD and watch it blow up.', mount(el) { trainerUI(el, { dataset: 'xor', hidden: 1, neurons: 4 }); } },
  tasks: [
    { title: 'Solve XOR', desc: 'XOR is the classic problem a single linear boundary cannot solve. The trainer starts with <b>0 hidden layers</b> — press Run and see it stall near 50%. Then pick an architecture that reaches <b>≥ 95% test accuracy</b>.', hint: 'Add at least one hidden layer with a few neurons (tanh is the most reliable here), press Reset weights, then Run. If it gets stuck at 75%, press Reset weights again — a bad random start can leave ReLU units dead.', mount(el, { complete }) { trainerUI(el, { dataset: 'xor', lock: true, hidden: 0, neurons: 4, goal: .95, onGoal: complete }); } },
    { title: 'Bonus: concentric circles', desc: 'Same trainer, a different dataset: one class is a disc, the other a ring around it. Reach <b>≥ 95% test accuracy</b>. Does the activation function or the neuron count matter here?', hint: 'A ring needs a curved boundary: 1 hidden layer with 6–8 neurons works; train a few hundred epochs.', mount(el, { complete }) { trainerUI(el, { dataset: 'circles', lock: true, hidden: 0, neurons: 4, goal: .95, onGoal: complete }); } }],
  quiz: [
    { q: 'Why can a network with <b>no hidden layer</b> never solve XOR?', o: ['It has too few weights to store the four points', 'Its output is a linear function of the inputs, so the boundary is a straight line', 'Backpropagation does not work without hidden layers', 'XOR needs a different loss function'], a: 1, why: 'No hidden layer means logistic regression: one straight decision line, and XOR is not linearly separable.' },
    { q: 'You remove all activation functions from a 5-layer network. What is it equivalent to?', o: ['A deeper, more powerful network', 'A single linear layer', 'A network with random weights', 'An ensemble of 5 models'], a: 1, why: 'Products of matrices are just another matrix, so stacked linear layers collapse into one.' },
    { q: 'What does backpropagation compute?', o: ['The next training batch', 'The gradient of the loss with respect to every weight, via the chain rule', 'The best learning rate', 'The final accuracy'], a: 1, why: 'Backprop efficiently reuses forward-pass values to get all gradients in one backward sweep.' }],
  recap: ['A layer is <code>activation(W·x + b)</code>; depth + non-linearity lets networks bend decision boundaries.', 'No hidden layer = a straight line (logistic regression); XOR and circles need hidden units.', 'Training = forward pass → loss → backprop (chain rule) → optimiser step, repeated for many epochs.', 'Adam adapts step size per weight; SGD + momentum needs more careful learning-rate tuning; too high a rate diverges.', 'Watch train vs test accuracy — a gap means the network memorised instead of generalised.']
};

/* ================================================================
   Lesson 2 — Embeddings (hand-authored semantic vectors + real PCA)
   ================================================================ */
const EMB = (function () {
  const dims = ['royalty', 'male', 'female', 'human', 'animal', 'food', 'vehicle', 'tech', 'young'];
  const groups = ['royalty', 'people', 'animals', 'food', 'vehicles', 'tech'];
  const raw = [
    ['king', 0, [1, 1, 0, 1, 0, 0, 0, 0, 0]], ['queen', 0, [1, 0, 1, 1, 0, 0, 0, 0, 0]], ['prince', 0, [.8, 1, 0, 1, 0, 0, 0, 0, .6]], ['princess', 0, [.8, 0, 1, 1, 0, 0, 0, 0, .6]], ['castle', 0, [.7, 0, 0, 0, 0, 0, 0, 0, 0]], ['crown', 0, [1, 0, 0, 0, 0, 0, 0, 0, 0]],
    ['man', 1, [0, 1, 0, 1, 0, 0, 0, 0, 0]], ['woman', 1, [0, 0, 1, 1, 0, 0, 0, 0, 0]], ['boy', 1, [0, 1, 0, 1, 0, 0, 0, 0, .9]], ['girl', 1, [0, 0, 1, 1, 0, 0, 0, 0, .9]], ['baby', 1, [0, 0, 0, 1, 0, 0, 0, 0, 1]], ['doctor', 1, [0, 0, 0, 1, 0, 0, 0, .15, 0]], ['teacher', 1, [0, 0, 0, 1, 0, 0, 0, 0, .05]],
    ['dog', 2, [0, 0, 0, 0, 1, 0, 0, 0, 0]], ['puppy', 2, [0, 0, 0, 0, 1, 0, 0, 0, .9]], ['cat', 2, [0, 0, 0, 0, .9, 0, 0, 0, 0]], ['horse', 2, [0, 0, 0, 0, 1, 0, .2, 0, 0]], ['lion', 2, [0, 1, 0, 0, 1, 0, 0, 0, 0]], ['lioness', 2, [0, 0, 1, 0, 1, 0, 0, 0, 0]],
    ['bread', 3, [0, 0, 0, 0, 0, 1, 0, 0, 0]], ['apple', 3, [0, 0, 0, 0, 0, .9, 0, 0, 0]], ['pizza', 3, [0, 0, 0, 0, .1, 1, 0, 0, 0]], ['cheese', 3, [0, 0, 0, 0, .25, 1, 0, 0, 0]], ['soup', 3, [0, 0, 0, 0, 0, .9, 0, 0, 0]],
    ['car', 4, [0, 0, 0, 0, 0, 0, 1, .2, 0]], ['bus', 4, [0, 0, 0, .15, 0, 0, 1, 0, 0]], ['bike', 4, [0, 0, 0, .1, 0, 0, .9, 0, 0]], ['train', 4, [0, 0, 0, .1, 0, 0, 1, 0, 0]], ['plane', 4, [0, 0, 0, 0, 0, 0, 1, .3, 0]], ['robotaxi', 4, [0, 0, 0, 0, 0, 0, 1, .8, 0]],
    ['computer', 5, [0, 0, 0, 0, 0, 0, 0, 1, 0]], ['phone', 5, [0, 0, 0, 0, 0, 0, .05, 1, 0]], ['laptop', 5, [0, 0, 0, 0, 0, 0, .05, 1, 0]], ['robot', 5, [0, 0, 0, .25, 0, 0, 0, 1, 0]], ['server', 5, [0, 0, 0, 0, 0, 0, 0, 1, 0]], ['drone', 5, [0, 0, 0, 0, 0, 0, .5, .9, 0]]];
  const rn = M.rng(5);
  const words = raw.map(r => r[0]), grp = raw.map(r => r[1]), vecs = raw.map(r => r[2].map(x => x + M.randn(rn) * .04));
  const idx = w => words.indexOf(w);
  const sub = (a, b) => a.map((x, i) => x - b[i]), add = (a, b) => a.map((x, i) => x + b[i]);
  function nearest(v, exclude, k) {
    return words.map((w, i) => ({ w, i, c: M.cos(v, vecs[i]) })).filter(o => !(exclude || []).includes(o.w)).sort((a, b) => b.c - a.c).slice(0, k || 5);
  }
  const analogy = (a, b, c) => add(sub(vecs[idx(a)], vecs[idx(b)]), vecs[idx(c)]);   // A − B + C
  const answer = (a, b, c) => nearest(analogy(a, b, c), [a, b, c], 1)[0].w;
  /* PCA by power iteration with deflation */
  function pca(X) {
    const n = X.length, d = X[0].length, mean = Array(d).fill(0).map((_, j) => M.mean(X.map(x => x[j])));
    const C = X.map(x => sub(x, mean));
    let cov = Array(d).fill(0).map((_, a) => Array(d).fill(0).map((__, b) => C.reduce((s, x) => s + x[a] * x[b], 0) / n));
    const total = cov.reduce((s, r, i) => s + r[i], 0), comps = [], vars = [];
    for (let k = 0; k < 2; k++) {
      let v = Array(d).fill(0).map((_, j) => 1 + j * .37 + k * .11);
      for (let it = 0; it < 300; it++) { const w = cov.map(r => M.dot(r, v)), nr = M.norm(w) || 1; v = w.map(x => x / nr); }
      const lam = M.dot(cov.map(r => M.dot(r, v)), v); comps.push(v); vars.push(lam);
      cov = cov.map((r, a) => r.map((x, b) => x - lam * v[a] * v[b]));
    }
    return { mean, comps, vars, total, proj: v => comps.map(c => M.dot(sub(v, mean), c)) };
  }
  const P = pca(vecs), pts = vecs.map(P.proj);
  return { dims, groups, words, grp, vecs, idx, nearest, analogy, answer, P, pts };
})();

const lessonEmb = {
  id: 'embeddings', title: 'Embeddings', tagline: 'Turn meaning into coordinates so "similar" becomes "close"', time: '25 min',
  learn: `<p>Computers cannot compare the <i>meaning</i> of "car" and "automobile" as strings, but they can compare two lists of numbers. An <b>embedding</b> is a list of numbers (a <b>vector</b>, typically 384–3072 long) produced by a model so that <b>things with similar meaning get nearby vectors</b>. Think of a primary key that, instead of identifying a row, encodes <i>what the row is about</i>. Nearness is usually measured with <b>cosine similarity</b>: the cosine of the angle between two vectors (1 = same direction, 0 = unrelated, −1 = opposite), which ignores vector length.</p>
<p>In a real model nobody assigns the dimensions; they are <b>learned</b> from vast amounts of text or image data, and no single dimension has a clean label. In the Playground page the 36 words have 9 <i>hand-authored</i> dimensions (royalty, male, female, human, animal, food, vehicle, tech, young) plus small noise, so you can see the geometry with your own eyes. The scatter plot is a <b>PCA</b> projection (computed live by power iteration) squashing 9 dimensions onto the 2 directions with the most variance — real embedding visualisations do the same (or use t-SNE/UMAP).</p>
<p><b>Direction = relation.</b> Because properties are encoded as directions, you can do arithmetic: <code>king − man + woman ≈ queen</code>. Subtracting "man" removes the male-human part; adding "woman" puts the female-human part back. That famous demo is exaggerated for real models, but the principle — relationships are consistent offsets — is why embeddings power search.</p>
<p><b>Rules of thumb:</b> always compare vectors from the <i>same</i> model; embed queries and documents with the same model; store vectors in a vector index (lesson 4.5); and remember that embeddings capture <i>topical similarity</i>, not truth — "the earth is flat" is very close to "the earth is round".</p>`,
  example: `<p>Cosine similarity by hand, using three words and just the dimensions (royalty, male, female, human):</p>
<pre>king  = (1, 1, 0, 1)      queen = (1, 0, 1, 1)      man = (0, 1, 0, 1)

king·queen = 1·1 + 1·0 + 0·1 + 1·1 = 2
|king| = √3 = 1.732    |queen| = √3 = 1.732
cos(king, queen) = 2 / (1.732·1.732) = 0.667

king·man = 0 + 1 + 0 + 1 = 2    |man| = √2 = 1.414
cos(king, man)   = 2 / (1.732·1.414) = 0.816   → "king" is closer to "man" than to "queen" here

analogy: king − man + woman = (1,1,0,1) − (0,1,0,1) + (0,0,1,1) = (1, 0, 1, 1) = queen   cos = 1.0</pre>
<p>Notice the nearest neighbour of the analogy vector is found with the same cosine formula over the whole vocabulary — exactly what a vector database does for millions of documents.</p>`,
  uses: [['Semantic search & RAG', 'Embed documents and the user question; the nearest vectors are the passages most likely to contain the answer.'],
    ['Recommendations & dedup', 'Similar products, support tickets or near-duplicate records are neighbours in embedding space.'],
    ['Classification with few labels', 'A logistic regression on top of embeddings often beats keyword rules with just dozens of examples.'],
    ['Clustering & anomaly detection', 'Group tickets by topic, or flag log lines/requests far from everything seen before.']],
  play: { title: 'Word-embedding explorer', desc: 'Click any dot to see its 9 dimensions and nearest neighbours (crowded labels are hidden until a word is selected or a neighbour). Then try the analogy calculator: <b>king − man + woman</b>, then <b>lion − man + woman</b>, then something odd like <b>car − bus + phone</b>. The dashed parallelogram shows the same offset applied to a new starting point.', mount(el) {
    const E = EMB, c = ui.canvas(el, 380); let sel = E.idx('king'), q = null;
    const info = h('div'), res = h('div', { style: { flex: '1', minWidth: '240px' } });
    const barsBox = h('div', { style: { flex: '1', minWidth: '240px' } });
    const opts = E.words.slice().sort();
    const mk = (v) => ui.select(opts, v, () => calc());
    const sa = mk('king'), sb = mk('man'), sc = mk('woman');
    const bars = ui.bars(barsBox, E.dims);
    el.append(row(h('div', { style: { flex: '1', minWidth: '240px' } }, info), barsBox), dim('Analogy calculator:  A − B + C'), row(sa, '−', sb, '+', sc), res);
    const px = p => { const xs = E.pts.map(a => a[0]), ys = E.pts.map(a => a[1]); const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys); return [28 + (p[0] - x0) / (x1 - x0) * (c.w - 56), 20 + (1 - (p[1] - y0) / (y1 - y0)) * (c.h - 40)]; };
    function calc() {
      const a = sa.value, b = sb.value, cc = sc.value, v = E.analogy(a, b, cc);
      const top = E.nearest(v, [a, b, cc], 3); q = { v, a, b, c: cc, res: top[0].w };
      res.innerHTML = '';
      res.append(h('div', { html: `<b>${esc(a)} − ${esc(b)} + ${esc(cc)}</b> ≈ ` }), ui.table(['rank', 'word', 'cosine'], top.map((o, i) => [i + 1, '<b>' + o.w + '</b>', o.c.toFixed(3)])));
      draw();
    }
    function show() {
      const w = E.words[sel], top = E.nearest(E.vecs[sel], [w], 5);
      info.innerHTML = ''; info.append(h('div', { html: `Selected: <b>${w}</b> <span class="muted small">(group: ${E.groups[E.grp[sel]]})</span>` }), ui.table(['nearest', 'cosine'], top.map(o => ['<b>' + o.w + '</b>', o.c.toFixed(3)])));
      bars(E.vecs[sel].map(x => Math.max(0, x)), { fmt: x => x.toFixed(2) });
    }
    function draw() {
      const g = c.g, T = ui.theme(); g.clearRect(0, 0, c.w, c.h);
      if (q) { // parallelogram: B -> A  and  C -> result
        const pa = px(E.P.proj(E.vecs[E.idx(q.a)])), pb = px(E.P.proj(E.vecs[E.idx(q.b)])), pc = px(E.P.proj(E.vecs[E.idx(q.c)])), pq = px(E.P.proj(q.v));
        g.save(); g.setLineDash([5, 4]); g.lineWidth = 1.5; g.strokeStyle = T.accent2;
        [[pb, pa], [pc, pq]].forEach(([s, e]) => { g.beginPath(); g.moveTo(s[0], s[1]); g.lineTo(e[0], e[1]); g.stroke(); });
        g.restore(); g.strokeStyle = T.accent2; g.lineWidth = 2; g.strokeRect(pq[0] - 6, pq[1] - 6, 12, 12);
        g.fillStyle = T.accent2; g.font = '11px system-ui'; g.textAlign = 'left'; g.fillText('A−B+C', pq[0] + 9, pq[1] - 9);
      }
      g.font = '11px system-ui,sans-serif'; g.textAlign = 'left';
      const order = E.words.map((_, i) => i), pri = new Set([sel, ...E.nearest(E.vecs[sel], [E.words[sel]], 5).map(o => o.i)]);
      if (q) [q.a, q.b, q.c, q.res].forEach(w => pri.add(E.idx(w)));
      order.sort((a, b) => (pri.has(b) ? 1 : 0) - (pri.has(a) ? 1 : 0));
      const placed = [];
      E.words.forEach((w, i) => { const [x, y] = px(E.pts[i]); g.beginPath(); g.arc(x, y, i === sel ? 7 : 5, 0, 7); g.fillStyle = T.cat[E.grp[i]]; g.fill(); if (i === sel) { g.strokeStyle = T.text; g.lineWidth = 2; g.stroke(); } });
      order.forEach(i => {
        const [x, y] = px(E.pts[i]), w = E.words[i], tw = g.measureText(w).width, lx = x + 9 + tw > c.w - 4 ? x - 9 - tw : x + 9, r = [lx, y - 6, lx + tw, y + 6];
        if (!pri.has(i) && placed.some(o => r[0] < o[2] + 3 && r[2] > o[0] - 3 && r[1] < o[3] + 1 && r[3] > o[1] - 1)) return;
        placed.push(r); g.fillStyle = i === sel ? T.text : T.muted; g.fillText(w, lx, y + 4);
      });
      g.fillStyle = T.muted; g.fillText(`PCA of 9 dims → 2 (PC1 ${(E.P.vars[0] / E.P.total * 100).toFixed(0)}%, PC2 ${(E.P.vars[1] / E.P.total * 100).toFixed(0)}% of variance)`, 8, c.h - 6);
      E.groups.forEach((n, i) => { g.fillStyle = T.cat[i]; g.fillText('● ' + n, c.w - 90, 14 + i * 14); });
    }
    c.redraw = draw;
    c.cv.addEventListener('pointerdown', e => {
      const [mx, my] = c.pos(e); let best = -1, bd = 22;
      E.pts.forEach((p, i) => { const [x, y] = px(p), d = Math.hypot(x - mx, y - my); if (d < bd) { bd = d; best = i; } });
      if (best >= 0) { sel = best; show(); draw(); }
    });
    show(); calc();
  } },
  tasks: [{ title: 'Solve three analogies', desc: 'Answer each analogy <code>A − B + C = ?</code> with the word whose vector is nearest (by cosine) to the result — excluding A, B and C themselves. The answers are checked against the vectors in the playground, so use the analogy calculator on the Playground page.', hint: 'Plug each triple into the analogy calculator and read the top result. Think about which direction each subtraction removes (gender? age? species?).',
    mount(el, { complete }) {
      const qs = [['king', 'man', 'woman'], ['prince', 'boy', 'girl'], ['boy', 'man', 'dog']]; let ok = 0;
      qs.forEach(([a, b, c]) => {
        const inp = h('input', { type: 'text', placeholder: 'answer' }), fb = h('span', { class: 'fb small' }); let done = false;
        const check = () => {
          if (done) return; const v = inp.value.trim().toLowerCase();
          if (v === EMB.answer(a, b, c)) { done = true; fb.innerHTML = '<span class="good">✓ correct</span>'; inp.disabled = true; if (++ok === qs.length) complete(); }
          else fb.innerHTML = '<span class="bad">✗ not the nearest word</span>';
        };
        inp.addEventListener('keydown', e => { if (e.key === 'Enter') check(); });
        el.append(row(h('code', {}, `${a} − ${b} + ${c} =`), inp, ui.btn('Check', check, 'sm'), fb));
      });
    } }],
  quiz: [
    { q: 'Two embeddings have cosine similarity ≈ 0. What does that mean?', o: ['They are identical', 'The texts are unrelated (the vectors are roughly perpendicular)', 'They are exact opposites', 'One text is longer than the other'], a: 1, why: 'Cosine 1 = same direction, 0 = unrelated/perpendicular, −1 = opposite direction.' },
    { q: 'You embedded your documents with model A. At query time, can you embed the question with model B?', o: ['Yes, any model gives comparable vectors', 'Only if both have the same number of dimensions', 'No — each model has its own vector space, so similarity between them is meaningless', 'Yes, as long as you normalise the vectors'], a: 2, why: 'Dimensions are learned per model; even equal-length vectors from different models live in unrelated spaces.' },
    { q: 'In a real embedding model, what does dimension #17 mean?', o: ['Nothing individually interpretable — meaning is spread across many dimensions', 'The "royalty" score', 'The word frequency', 'The position of the word in the sentence'], a: 0, why: 'Real dimensions are learned and entangled; our labelled dimensions are a teaching simplification.' }],
  recap: ['An embedding maps text/images to a vector so that similar meaning ⇒ nearby vectors.', 'Cosine similarity compares direction and ignores length; 1 = similar, 0 = unrelated.', 'Relations are directions, which is why <code>king − man + woman ≈ queen</code> works.', 'Always embed queries and documents with the same model; vectors from different models are incomparable.', 'PCA/t-SNE squash many dimensions to 2 just for viewing — distances in the plot are approximate.']
};

/* ================================================================
   Lesson 3 — Tokenization (real byte-pair-encoding trainer)
   ================================================================ */
const BPE = (function () {
  const PRE = / ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+/g;     // GPT-2 style pre-tokenisation (leading space stays attached)
  const pretok = s => s.match(PRE) || [];
  /* learn up to maxMerges merges; returns [[a, b, count], ...] */
  function train(corpus, maxMerges) {
    const freq = new Map(); pretok(corpus).forEach(w => freq.set(w, (freq.get(w) || 0) + 1));
    const words = [...freq].map(([w, c]) => ({ s: [...w], c })), merges = [];
    for (let m = 0; m < maxMerges; m++) {
      const pc = new Map();
      for (const { s, c } of words) for (let i = 0; i < s.length - 1; i++) { const k = s[i] + '\u0001' + s[i + 1]; pc.set(k, (pc.get(k) || 0) + c); }
      let best = null, bc = 1; for (const [k, c] of pc) if (c > bc) { best = k; bc = c; }
      if (!best) break;                                           // nothing left that occurs at least twice
      const [a, b] = best.split('\u0001'); merges.push([a, b, bc]);
      for (const w of words) { const out = []; for (let i = 0; i < w.s.length; i++) { if (i < w.s.length - 1 && w.s[i] === a && w.s[i + 1] === b) { out.push(a + b); i++; } else out.push(w.s[i]); } w.s = out; }
    }
    return merges;
  }
  function encode(text, merges, k) {
    const cache = new Map(), out = [];
    for (const w of pretok(text)) {
      if (!cache.has(w)) {
        let s = [...w];
        for (let m = 0; m < Math.min(k, merges.length); m++) {
          const [a, b] = merges[m], o = [];
          for (let i = 0; i < s.length; i++) { if (i < s.length - 1 && s[i] === a && s[i + 1] === b) { o.push(a + b); i++; } else o.push(s[i]); }
          s = o;
        }
        cache.set(w, s);
      }
      out.push(...cache.get(w));
    }
    return out;
  }
  return { train, encode, pretok };
})();

const lessonTok = {
  id: 'tokenization', title: 'Tokenization', tagline: 'LLMs read tokens, not words — and you pay per token', time: '25 min',
  learn: `<p>A language model never sees letters or words. A <b>tokenizer</b> first cuts text into <b>tokens</b> — chunks of characters from a fixed <b>vocabulary</b> — and each token is a number (an ID) that indexes into the model's embedding table. "Unbelievably" might become <code>["Un","believ","ably"]</code>; a common word like " the" is one token; rare words, code and non-English text shatter into many pieces.</p>
<p>Most modern tokenizers use <b>byte-pair encoding (BPE)</b>. Training is a greedy compression loop: (1) start with single characters (real systems start with raw bytes, so any text can be encoded); (2) count which <i>adjacent pair</i> occurs most often in the corpus; (3) <b>merge</b> that pair into a new symbol and add it to the vocabulary; (4) repeat until you reach the target vocabulary size (typically 32k–200k). To encode new text, replay the merges in the same order. The Playground page runs exactly this algorithm on a corpus you can edit.</p>
<p><b>Why you must care as an engineer:</b></p>
<ul><li><b>Cost and limits are in tokens</b>, not characters. English averages ≈ 4 characters (≈ ¾ word) per token; code and non-Latin scripts are often 2–3× more expensive.</li>
<li>The <b>context window</b> (input + output) is a token budget, so long prompts, retrieved chunks and chat history all compete for it.</li>
<li>Tokenization explains classic failures: models miscount letters in "strawberry" (they see 2–3 tokens, not 10 letters), do arithmetic badly on long numbers (split arbitrarily), and treat " cat" and "cat" as different tokens (leading spaces matter).</li>
<li>Token counts differ <b>per model family</b> — always count with the tokenizer of the model you call (or the provider's token-count endpoint).</li></ul>`,
  example: `<p>Real BPE (this is the exact output of the trainer in the playground) on the corpus <code>"the cat sat on the mat the cat"</code>. Pre-tokenisation keeps the leading space with each word: <code>the, ␣cat, ␣sat, ␣on, ␣the, ␣mat, ␣the, ␣cat</code>. Start: every character is a token.</p>
<pre>pair counts:  (a,t)=4   (t,h)=3   (h,e)=3   (␣,c)=2   (␣,t)=2   (c,a)=2 …
merge 1: a+t  → "at"    (4×)     "␣cat" = ␣ c at ,  "␣sat" = ␣ s at
merge 2: t+h  → "th"    (3×; tie with (h,e), first seen wins)
merge 3: th+e → "the"   (3×)
merge 4: ␣+c  → "␣c"    (2×)
merge 5: ␣c+at → "␣cat" (2×)
merge 6: ␣+the → "␣the" (2×)

encode " the cat sat":  0 merges → 12 tokens   3 merges → [␣, the, ␣, c, at, ␣, s, at] = 8   6 merges → [␣the, ␣cat, ␣, s, at] = 5</pre>
<p>Frequent words become single tokens; rare words stay in pieces ("␣sat" is still ␣ + s + at because it appeared only once). Real tokenizers do this on terabytes of text with ~100k merges.</p>
<p>Cost arithmetic you will do constantly: a call with <b>1,000 input</b> and <b>500 output</b> tokens at <b>$3 / $15 per million</b> tokens costs <code>1000·3/1e6 + 500·15/1e6 = $0.003 + $0.0075 = $0.0105</code>. Output tokens are typically 3–5× pricier than input, so a long verbose answer costs more than a long prompt.</p>`,
  uses: [['Budgeting & pricing', 'Every API bill is tokens in × price + tokens out × price. Estimating tokens per request is step one of any cost model.'],
    ['Chunking for RAG', 'Chunk sizes are chosen in tokens so retrieved passages fit the prompt budget.'],
    ['Debugging odd model behaviour', 'Letter counting, rhymes, exact-length outputs and number handling all trace back to how text was split.'],
    ['Multilingual products', 'The same sentence can cost 3–5× more tokens in some languages, affecting latency and cost.']],
  play: { title: 'Train a BPE tokenizer', desc: 'Edit the corpus, then slide <b>merges</b> from 0 (character level) up to 80 and watch the test text collapse into fewer, longer tokens. Try: a corpus full of one repeated word; a test text with unseen words ("antidisestablishment"); numbers like 1234567. Then use the estimator below to see what token counts mean in dollars and context.', mount(el) {
    const T0 = 'Tokenization splits text into tokens. A tokenizer learns common pieces of text. The tokenizer merges frequent pairs of characters again and again. Common words such as the, and, token become single tokens, while rare words split into many pieces. Tokens, tokens, tokens: every token costs money and uses up the context window of the model.';
    const ta = h('textarea', { rows: 5, style: { width: '100%' } }); ta.value = T0;
    const tt = h('input', { type: 'text', style: { width: '100%' } }); tt.value = 'The tokenizer tokenizes unusual tokens: 1234567.';
    const chips = h('div', { style: { lineHeight: '2.1', margin: '8px 0' } }), mlist = h('div', { class: 'small', style: { maxHeight: '130px', overflow: 'auto', fontFamily: 'monospace' } });
    const sTok = ui.stat('tokens', '–'), sCpt = ui.stat('chars / token', '–'), sVoc = ui.stat('vocab size', '–'), sMer = ui.stat('merges used', '–');
    let cache = { corpus: null, merges: [] }, k = 30, ratio = 3;
    const vis = s => s.replace(/ /g, '␣').replace(/\n/g, '↵');
    const sl = ui.slider('Merges (vocab growth)', { min: 0, max: 80, step: 1, value: k, onInput: v => { k = v; render(); } });
    function render() {
      if (cache.corpus !== ta.value) cache = { corpus: ta.value, merges: BPE.train(ta.value, 80) };
      const toks = BPE.encode(tt.value, cache.merges, k), T = ui.theme(), used = Math.min(k, cache.merges.length);
      chips.innerHTML = ''; toks.forEach((t, i) => chips.append(h('span', { style: { display: 'inline-block', padding: '1px 5px', margin: '2px 1px', borderRadius: '4px', background: T.panel2, borderBottom: '3px solid ' + T.cat[i % 6], fontFamily: 'monospace', fontSize: '13px', color: T.text } }, vis(t))));
      const base = new Set([...ta.value, ...tt.value]).size;
      ratio = toks.length ? tt.value.length / toks.length : 1;
      sTok.set(toks.length); sCpt.set(ratio.toFixed(2)); sVoc.set(base + used); sMer.set(used + ' / ' + k);
      mlist.innerHTML = cache.merges.slice(0, k).map((m, i) => `${i + 1}. "${esc(vis(m[0]))}" + "${esc(vis(m[1]))}" → "${esc(vis(m[0] + m[1]))}" <span class="muted">(×${m[2]})</span>`).join('<br>') || '<span class="muted">0 merges: every character is its own token.</span>';
      cost();
    }
    ta.addEventListener('input', render); tt.addEventListener('input', render);
    el.append(h('label', { class: 'small' }, 'Training corpus'), ta, h('label', { class: 'small' }, 'Text to tokenize'), tt, sl, row(sTok, sCpt, sVoc, sMer), chips, h('div', { class: 'small muted' }, 'Merges learned so far (most frequent pair first):'), mlist);
    el.append(dim('Cost & context estimator'));
    const rates = { bpe: ['my BPE above', 0], en: ['English prose ≈ 4 chars/token', 4], code: ['source code ≈ 3', 3], non: ['non-Latin script ≈ 1.5', 1.5] };
    let lang = 'en', lg = 5, price = 3, ctx = 128000;
    const out = h('div'), barFill = h('div', { style: { height: '100%', width: '0%', background: 'var(--accent)' } });
    const bar = h('div', { style: { height: '14px', background: 'var(--panel2)', border: '1px solid var(--border)', borderRadius: '7px', overflow: 'hidden', margin: '6px 0' } }, barFill);
    const docSl = ui.slider('Document size', { min: 3, max: 7, step: .05, value: lg, fmt: v => { const n = Math.pow(10, v); return n >= 1e6 ? (n / 1e6).toFixed(1) + 'M ch' : Math.round(n / 1000) >= 1 ? Math.round(n / 1000) + 'k ch' : Math.round(n) + ' ch'; }, onInput: v => { lg = v; cost(); } });
    const lSeg = ui.seg(Object.entries(rates).map(([key, v]) => [key, v[0]]), lang, v => { lang = v; cost(); });
    const pIn = ui.num(price, { step: .5, min: 0 }, v => { price = v || 0; cost(); });
    const cSel = ui.select([[8000, '8k'], [32000, '32k'], [128000, '128k'], [200000, '200k'], [1000000, '1M']], ctx, v => { ctx = +v; cost(); });
    function cost() {
      const chars = Math.pow(10, lg), cpt = lang === 'bpe' ? Math.max(ratio, .1) : rates[lang][1], tokens = chars / cpt, usd = tokens * price / 1e6, pct = tokens / ctx;
      barFill.style.width = Math.min(100, pct * 100) + '%'; barFill.style.background = pct > 1 ? 'var(--bad)' : 'var(--accent)';
      out.innerHTML = `≈ <b>${Math.round(tokens).toLocaleString()}</b> tokens (${cpt.toFixed(2)} chars/token) · input cost <b>${M.money(usd, usd < .01 ? 5 : 3)}</b> per call at $${price}/M · uses <b>${(pct * 100).toFixed(1)}%</b> of a ${(ctx / 1000)}k context window ${pct > 1 ? '<span class="bad">— does not fit!</span>' : ''}`;
    }
    el.append(row(lSeg), row(docSl), row(h('span', { class: 'small' }, 'Input price $ / 1M tokens'), pIn, h('span', { class: 'small' }, 'Context window'), cSel), bar, out);
    render();
  } },
  tasks: [{ title: 'Monthly API bill', desc: 'Your support bot handles <b>2,000 requests per day</b> for <b>30 days</b>. Each request sends <b>1,500 input tokens</b> and receives <b>400 output tokens</b>. Pricing: <b>$3 per million input tokens</b>, <b>$15 per million output tokens</b>. What is the monthly cost in dollars?', hint: 'Requests = 2000 × 30 = 60,000. Cost per request = 1500·3/1,000,000 + 400·15/1,000,000. Multiply by 60,000.',
    mount(el, { complete }) { Task.numeric(el, { q: 'Monthly cost (USD):', answer: 630, tolRel: .01, unit: '$', why: '60,000 requests × ($0.0045 input + $0.0060 output) = $630. Note output is 400 tokens but 57% of the bill.', hint: '60,000 requests × (1500×3/1e6 + 400×15/1e6).' }, complete); } }],
  quiz: [
    { q: 'Roughly how many tokens is a 2,000-character English paragraph?', o: ['≈ 20', '≈ 500', '≈ 2,000', '≈ 8,000'], a: 1, why: 'About 4 characters per token for English, so 2000 / 4 ≈ 500 tokens.' },
    { q: 'Why do LLMs often miscount the letters in "strawberry"?', o: ['They cannot do arithmetic at all', 'They see a few multi-letter tokens, not individual letters', 'Their vocabulary has no letter "r"', 'The word is too long for the context window'], a: 1, why: 'The model operates on token IDs; the letter-level spelling is not directly visible to it.' },
    { q: 'In BPE training, what does each merge step do?', o: ['Deletes the rarest token', 'Replaces the most frequent adjacent pair of symbols with one new symbol', 'Sorts the vocabulary alphabetically', 'Translates the corpus into bytes'], a: 1, why: 'Greedy merging of the most frequent pair builds common words/subwords into single tokens.' }],
  recap: ['Models consume token IDs from a fixed vocabulary, not characters or words.', 'BPE repeatedly merges the most frequent adjacent pair; more merges = bigger vocab, fewer tokens per text.', 'English ≈ 4 chars/token; code and non-English text need more tokens, so they cost more and fill the context faster.', 'Bill = input tokens × input price + output tokens × output price; output is usually several times pricier.', 'Count tokens with the tokenizer of the model you actually call.']
};

/* ================================================================
   Lesson 4 — Transformers & attention
   ================================================================ */
const ATT = (function () {
  const words = ['river', 'money', 'boat', 'the'];
  const K0 = [[1.2, 1.0], [-1.2, .9], [.9, -1.0], [-.3, -1.2]];       // key vectors (2-D "address" space)
  const V = [[.1, .9], [.95, .05], [.2, .7], [.03, .03]];             // value vectors: [finance sense, riverbank sense]
  /* attention weights of query q over keys: softmax(q·k / (√d · temp)) */
  function attend(q, K, scaled, temp) {
    const sc = (scaled ? 1 / Math.sqrt(2) : 1) / (temp || 1);
    return M.softmax(K.map(k => M.dot(q, k) * sc));
  }
  const mix = a => [0, 1].map(j => M.sum(a.map((w, i) => w * V[i][j])));
  const toks = ['The', 'animal', "didn't", 'cross', 'the', 'street', 'because', 'it', 'was', 'too', 'tired'];
  /* hand-authored (illustrative) self-attention rows */
  function row_(i, tired) {
    const n = toks.length, w = Array.from({ length: n }, (_, j) => .03 + (j === i ? .18 : 0) + .12 / Math.pow(1 + Math.abs(i - j), 1.5)), ex = (j, v) => { w[j] += v; };
    if (i === 7) { ex(1, tired ? 1.6 : .05); ex(5, tired ? .05 : 1.6); ex(10, .15); }
    if (i === 10) { ex(7, .3); ex(tired ? 1 : 5, .5); }
    if (i === 3) { ex(1, .35); ex(5, .3); }
    if (i === 2) { ex(1, .4); ex(3, .3); }
    if (i === 5) { ex(4, .4); ex(3, .2); }
    if (i === 1) ex(0, .4);
    const s = M.sum(w); return w.map(x => x / s);
  }
  return { words, K0, V, attend, mix, toks, row_ };
})();

/* mechanism widget: draggable query (and keys, unless fixedKeys). o.onAttn(attn) is called on every change */
function attnMech(el, o) {
  const S = { q: [.3, .2], K: ATT.K0.map(k => k.slice()), scaled: true, temp: 1 }, R = 2.5;
  const c = ui.canvas(el, 320), bars = ui.bars(el, ATT.words.map(w => 'attention to "' + w + '"'));
  const mixEl = ui.bars(el, ['finance sense', 'river-bank sense']);
  const info = h('div', { class: 'small muted', style: { margin: '6px 0' } });
  let attn = [];
  const geo = () => { const s = Math.min(c.h - 8, c.w - 8); return { s, ox: (c.w - s) / 2, oy: 4 }; };
  const toPx = p => { const { s, ox, oy } = geo(); return [ox + (p[0] + R) / (2 * R) * s, oy + (R - p[1]) / (2 * R) * s]; };
  const fromPx = (x, y) => { const { s, ox, oy } = geo(); return [M.clamp((x - ox) / s * 2 * R - R, -R, R), M.clamp(R - (y - oy) / s * 2 * R, -R, R)]; };
  function draw() {
    const g = c.g, T = ui.theme(), { s, ox, oy } = geo(); g.clearRect(0, 0, c.w, c.h);
    g.strokeStyle = T.border; g.lineWidth = 1; g.strokeRect(ox, oy, s, s);
    [[-R, 0, R, 0], [0, -R, 0, R]].forEach(([a, b, c2, d]) => { const p = toPx([a, b]), q = toPx([c2, d]); g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); });
    const q = toPx(S.q), o0 = toPx([0, 0]);
    ATT.words.forEach((w, i) => { const k = toPx(S.K[i]); g.globalAlpha = .15 + .6 * attn[i]; g.strokeStyle = T.accent; g.lineWidth = 1 + 9 * attn[i]; g.beginPath(); g.moveTo(q[0], q[1]); g.lineTo(k[0], k[1]); g.stroke(); });
    g.globalAlpha = 1; g.lineWidth = 2; g.strokeStyle = T.accent2; g.beginPath(); g.moveTo(o0[0], o0[1]); g.lineTo(q[0], q[1]); g.stroke();
    g.fillStyle = T.accent2; g.beginPath(); g.arc(q[0], q[1], 9, 0, 7); g.fill(); g.fillStyle = T.bg; g.font = 'bold 10px system-ui'; g.textAlign = 'center'; g.fillText('Q', q[0], q[1] + 3.5);
    g.font = '12px system-ui'; g.textAlign = 'left';
    ATT.words.forEach((w, i) => { const k = toPx(S.K[i]); g.fillStyle = T.cat[i]; g.beginPath(); g.arc(k[0], k[1], 5 + 12 * attn[i], 0, 7); g.fill(); g.fillStyle = T.text; g.fillText(`${w} ${(attn[i] * 100).toFixed(0)}%`, k[0] + 12 + 10 * attn[i], k[1] + 4); });
    g.fillStyle = T.muted; g.fillText('query "bank" (drag me)' + (o.fixedKeys ? '' : ' — keys are draggable too'), ox + 6, oy + s - 8);
  }
  function update() {
    attn = ATT.attend(S.q, S.K, S.scaled, S.temp); bars(attn, { colors: attn.map((_, i) => ui.color(i)) });
    const m = ATT.mix(attn); mixEl(m, { fmt: x => x.toFixed(2) });
    const fin = m[0] / (m[0] + m[1] + 1e-9);
    info.innerHTML = `Output = Σ attention × value = (${m[0].toFixed(2)}, ${m[1].toFixed(2)}) → "bank" is read as <b>${fin > .6 ? 'a financial institution' : fin < .4 ? 'the side of a river' : 'ambiguous'}</b> (${(fin * 100).toFixed(0)}% finance).`;
    draw(); o.onAttn && o.onAttn(attn);
  }
  c.redraw = draw;
  ui.drag(c.cv, () => [toPx(S.q), ...(o.fixedKeys ? [] : S.K.map(toPx))], (i, x, y) => { const p = fromPx(x, y); if (i === 0) S.q = p; else S.K[i - 1] = p; update(); });
  if (!o.fixedKeys) el.append(row(ui.toggle('divide by √d (scaled dot-product)', true, v => { S.scaled = v; update(); }), ui.slider('Temperature', { min: .3, max: 3, step: .1, value: 1, onInput: v => { S.temp = v; update(); } }), ui.btn('Reset', () => { S.q = [.3, .2]; S.K = ATT.K0.map(k => k.slice()); update(); }, 'sec sm')));
  el.append(info); update();
  return S;
}

const lessonAtt = {
  id: 'attention', title: 'Transformers & attention', tagline: 'How every token decides which other tokens to look at', time: '30 min',
  learn: `<p>Before 2017 sequence models read text one token at a time (RNNs, next lesson). The <b>transformer</b> instead lets <i>every token look at every other token in parallel</i> through <b>attention</b>. Analogy: a soft database lookup. Each token emits a <b>query</b> ("what am I looking for?"), a <b>key</b> ("what do I contain?") and a <b>value</b> ("what I will hand over if you pick me"). Instead of returning the single best match, attention returns a <i>weighted blend</i> of all values, weighted by how well each key matches the query.</p>
<p>Formula: <code>Attention(Q,K,V) = softmax(Q·Kᵀ / √d) · V</code>. Dot product = similarity score; <b>softmax</b> turns scores into weights that sum to 1; <code>/√d</code> keeps the scores from growing with vector size (otherwise softmax saturates and gradients vanish). Q, K, V are just the token's vector multiplied by three learned matrices. <b>Multi-head attention</b> runs many such lookups in parallel (one head may track grammar, another coreference) and concatenates the results.</p>
<p>A <b>transformer block</b> = attention (tokens exchange information) + an MLP (each token transforms it), each wrapped in a residual connection and normalisation; models stack dozens of blocks. Since attention itself ignores order, <b>positional information</b> is added. In a decoder-only LLM a <b>causal mask</b> hides future tokens, so token <i>t</i> only attends to tokens ≤ <i>t</i>; that is what lets the model be trained to predict the next token everywhere at once.</p>
<p><b>Costs you will meet:</b> every token attends to every other, so compute and memory grow with <b>n²</b> in context length — the reason long contexts are expensive. At inference the keys and values of past tokens are cached (<b>KV cache</b>), which is why generating each new token is fast but memory-hungry (module 6).</p>`,
  example: `<p>One attention head, computed by hand. The query is <code>q = (1, 0)</code>, with <code>d = 2</code>. Three tokens have keys and values:</p>
<pre>keys   k1=(2,0)  k2=(0,2)  k3=(−1,0)        values v1=(1,0)  v2=(0,1)  v3=(1,1)

scores  q·k / √2 :  (2)/1.414 = 1.414   (0)/1.414 = 0   (−1)/1.414 = −0.707
softmax: e^1.414=4.113   e^0=1   e^−0.707=0.493   sum = 5.606
weights: 0.734   0.178   0.088

output = 0.734·(1,0) + 0.178·(0,1) + 0.088·(1,1) = (0.822, 0.266)</pre>
<p>The query matched key 1 best, so the output is mostly value 1. Change <code>q</code> to (0, 1) and attention swings to token 2. In the sentence "The animal didn't cross the street because it was too tired", the token "it" learns a query whose best-matching key belongs to "animal"; change "tired" to "wide" and the right referent becomes "street" — this context-dependent routing is what attention buys you.</p>`,
  uses: [['Every LLM', 'GPT-, Claude-, Llama-style models are stacks of causal self-attention blocks over your prompt.'],
    ['Context-length limits & cost', 'The n² attention cost and the KV cache are why long prompts cost more and why providers cap context windows.'],
    ['RAG & citation behaviour', 'Models attend more reliably to relevant text near the start/end of the prompt — one reason prompt layout matters.'],
    ['Beyond text', 'Vision transformers, speech models and diffusion models use the same attention mechanism.']],
  play: { title: 'Attention, two ways', desc: 'Tab 1 is <b>illustrative</b> (hand-authored weights, not a trained model): click a token to see where it looks, and flip tired/wide to watch "it" change referent. Tab 2 is the <b>real mechanism</b>: drag the query "bank" (and the keys) and see softmax(q·k/√d) recomputed live; toggle √d, change temperature, and watch the meaning of "bank" flip.', mount(el) {
    ui.tabs(el, [
      { id: 'ill', label: 'Which word does "it" refer to? (illustrative)', mount(p) {
        let tired = true, sel = 7; const line = h('div', { style: { margin: '8px 0', lineHeight: '2.2' } });
        const bars = ui.bars(p, ATT.toks.map(t => t));
        const t = () => ATT.toks.map((w, i) => (i === 10 ? (tired ? 'tired' : 'wide') : w));
        function render() {
          const T = ui.theme(), r = ATT.row_(sel, tired), mx = Math.max(...r);
          line.innerHTML = ''; t().forEach((w, i) => { const b = heat(w, r[i] / mx * .85, T.accent, { cursor: 'pointer', border: i === sel ? '2px solid ' + T.text : '2px solid transparent', fontSize: '15px' }); b.onclick = () => { sel = i; render(); }; line.append(b); });
          bars(r, { hl: sel }); p.querySelectorAll('.brow .bl').forEach((e, i) => { e.textContent = t()[i]; });
        }
        p.prepend(row(ui.seg([[true, '… too tired'], [false, '… too wide']], true, v => { tired = v === true || v === 'true'; render(); }), h('span', { class: 'small muted' }, 'Click a word: its row of attention weights is shown (darker = attends more). Illustrative values.')), line);
        render();
      } },
      { id: 'mech', label: 'The mechanism (real)', mount(p) { attnMech(p, {}); } }]);
  } },
  tasks: [{ title: 'Make "bank" mean river, then money', desc: 'The query vector for "bank" decides which words it attends to. The keys are fixed here. First drag the <b>Q</b> point so that attention to <b>river is ≥ 70%</b> (riverbank sense), then move it so attention to <b>money is ≥ 70%</b> (financial sense). Both goals must be reached at some point — context (which neighbours are salient) decides the meaning.', hint: 'The dot product is largest when the query points in the same direction as the key: drag Q far out toward the river dot (upper right), then far toward the money dot (upper left).',
    mount(el, { complete }) {
      const st = { r: false, m: false }, badge = h('div', { class: 'fb' });
      const show = () => { badge.innerHTML = `River ≥ 70%: ${st.r ? '<span class="good">✓ done</span>' : '<span class="muted">not yet</span>'} · Money ≥ 70%: ${st.m ? '<span class="good">✓ done</span>' : '<span class="muted">not yet</span>'}`; };
      el.append(badge); show();
      attnMech(el, { fixedKeys: true, onAttn(a) { if (a[0] >= .7) st.r = true; if (a[1] >= .7) st.m = true; show(); if (st.r && st.m) complete(); } });
    } }],
  quiz: [
    { q: 'Why is the dot product divided by √d in scaled dot-product attention?', o: ['To make the output a probability', 'To stop large dot products from saturating the softmax (and its gradients)', 'To save memory', 'To remove position information'], a: 1, why: 'Dot products grow with dimension; without scaling the softmax becomes nearly one-hot and learning stalls.' },
    { q: 'What does the causal mask in a decoder-only LLM do?', o: ['Hides future tokens so each token only attends to earlier ones', 'Hides padding tokens', 'Removes stop-words', 'Masks private data'], a: 0, why: 'It makes training on "predict the next token" valid at every position at once.' },
    { q: 'If you double the context length, what happens to the cost of full self-attention?', o: ['It doubles', 'It roughly quadruples', 'It stays the same', 'It halves'], a: 1, why: 'Each of n tokens attends to n tokens, so compute and memory scale with n².' }],
  recap: ['Attention = softmax(Q·Kᵀ/√d)·V: a soft, differentiable lookup that blends values by query–key match.', 'Q, K, V come from the same token vectors via learned matrices; many heads run in parallel.', 'A transformer block = attention + MLP + residuals/normalisation; LLMs stack dozens of them.', 'Causal masking lets models learn next-token prediction; positional info restores word order.', 'Full attention costs O(n²); the KV cache trades memory for speed at inference.']
};

/* ================================================================
   Lesson 5 — CNNs & RNNs (convolution on an 8x8 image, recurrent memory)
   ================================================================ */
const CNN = (function () {
  const N = 8, mk = f => { const a = []; for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) a.push(f(r, c) ? 1 : 0); return a; };
  const rn = M.rng(3);
  const images = {
    vertical: mk((r, c) => c >= 4), horizontal: mk((r, c) => r >= 4), square: mk((r, c) => r >= 2 && r <= 5 && c >= 2 && c <= 5),
    diagonal: mk((r, c) => r === c || r === c + 1), cross: mk((r, c) => r === 3 || r === 4 || c === 3 || c === 4), noise: mk(() => rn() < .4), blank: mk(() => 0)
  };
  const kernels = {
    identity: [0, 0, 0, 0, 1, 0, 0, 0, 0], vertical: [-1, 0, 1, -1, 0, 1, -1, 0, 1], horizontal: [-1, -1, -1, 0, 0, 0, 1, 1, 1],
    blur: Array(9).fill(+(1 / 9).toFixed(3)), sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0]
  };
  /* valid convolution (cross-correlation, as in deep-learning libraries): 8x8 * 3x3 -> 6x6 */
  function conv(img, k) {
    const o = [];
    for (let r = 0; r < N - 2; r++) for (let c = 0; c < N - 2; c++) { let s = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += img[(r + i) * N + c + j] * k[i * 3 + j]; o.push(s); }
    return o;
  }
  /* RNN: h_t = tanh(w*h_{t-1} + x_t) with x_1 = x1 and x_t = 0 afterwards. Returns log10 |d h_t / d x_1| (true Jacobian, tanh) and the linear w^(t-1) reference. */
  function rnnInfluence(w, x1, T) {
    const tanhS = [], lin = []; let hPrev = Math.tanh(x1), J = 1 - hPrev * hPrev;
    for (let t = 1; t <= T; t++) {
      if (t > 1) { const hh = Math.tanh(w * hPrev); J *= w * (1 - hh * hh); hPrev = hh; }
      tanhS.push([t, Math.log10(Math.max(Math.abs(J), 1e-12))]); lin.push([t, Math.max((t - 1) * Math.log10(Math.abs(w) || 1e-12), -12)]);
    }
    return { tanhS, lin };
  }
  return { N, images, kernels, conv, rnnInfluence };
})();

/* small 8x8 pixel grid used for the paintable image and the fixed task images */
function pixelGrid(img, o) {
  const T = ui.theme(), cells = [], size = o.size || 28;
  const grid = h('div', { style: { display: 'grid', gridTemplateColumns: `repeat(${CNN.N},${size}px)`, gap: '1px', userSelect: 'none', touchAction: 'none' } });
  let down = false, mode = 1;
  for (let i = 0; i < CNN.N * CNN.N; i++) {
    const d = h('div', { style: { width: size + 'px', height: size + 'px', cursor: o.edit ? 'pointer' : 'default', boxSizing: 'border-box' } });
    if (o.edit) {
      d.addEventListener('pointerdown', e => { down = true; mode = img[i] ? 0 : 1; img[i] = mode; paint(); o.onChange && o.onChange(); e.preventDefault(); });
      d.addEventListener('pointerenter', () => { if (down && img[i] !== mode) { img[i] = mode; paint(); o.onChange && o.onChange(); } });
    }
    cells.push(d); grid.append(d);
  }
  if (o.edit) { const up = () => { down = false; }; window.addEventListener('pointerup', up); LML.onCleanup(() => window.removeEventListener('pointerup', up)); }
  let win = null;
  function paint() {
    cells.forEach((d, i) => { d.style.background = img[i] ? T.text : T.panel2; d.style.boxShadow = win && win.has(i) ? 'inset 0 0 0 3px ' + T.accent2 : 'none'; });
  }
  grid.highlight = (r, c) => { win = r == null ? null : new Set([0, 1, 2].flatMap(i => [0, 1, 2].map(j => (r + i) * CNN.N + c + j))); paint(); };
  grid.paint = paint; paint(); return grid;
}
/* feature-map grid: numbers with colour intensity (green positive, red negative) */
function mapGrid(vals, relu, onHover) {
  const T = ui.theme(), n = CNN.N - 2, mx = Math.max(1, ...vals.map(v => Math.abs(v)));
  const grid = h('div', { style: { display: 'grid', gridTemplateColumns: `repeat(${n},42px)`, gap: '1px' } });
  vals.forEach((v0, i) => {
    const v = relu ? Math.max(0, v0) : v0;
    const bg = h('span', { style: { position: 'absolute', inset: '0', background: v >= 0 ? T.good : T.bad, opacity: String(Math.min(.9, Math.abs(v) / mx)) } });
    const cell = h('div', { style: { position: 'relative', width: '42px', height: '34px', border: '1px solid ' + T.border, textAlign: 'center', lineHeight: '34px', fontSize: '12px', fontFamily: 'monospace', color: T.text } }, bg, h('span', { style: { position: 'relative' } }, Math.abs(v) < 1e-9 ? '0' : (+v.toFixed(2)).toString()));
    if (onHover) { cell.onpointerenter = () => onHover(Math.floor(i / n), i % n); cell.onpointerleave = () => onHover(null); }
    grid.append(cell);
  });
  return grid;
}
/* 3x3 kernel editor */
function kernelEditor(k, onChange) {
  const g = h('div', { style: { display: 'grid', gridTemplateColumns: 'repeat(3,56px)', gap: '4px' } }), ins = [];
  for (let i = 0; i < 9; i++) { const inp = h('input', { type: 'number', step: .5, style: { width: '56px' } }); inp.value = k[i]; inp.addEventListener('input', () => { k[i] = parseFloat(inp.value) || 0; onChange(); }); ins.push(inp); g.append(inp); }
  g.set = arr => arr.forEach((v, i) => { k[i] = v; ins[i].value = v; }); return g;
}

const lessonCnn = {
  id: 'cnn-rnn', title: 'CNNs & RNNs', tagline: 'The architectures that came before transformers — and what they taught us', time: '25 min',
  learn: `<p>A plain neural network treats an image as a flat list of pixels, ignoring that nearby pixels belong together and that a cat is a cat wherever it appears. A <b>convolutional neural network (CNN)</b> bakes that in: a small grid of weights called a <b>kernel</b> (or filter), e.g. 3×3, slides across the image; at each position it multiplies and sums the pixels under it, producing a <b>feature map</b> that lights up wherever the local pattern occurs. Weights are <b>shared</b> across all positions, so the network needs few parameters and detects a pattern anywhere (translation equivariance). Early kernels learn edges, later layers combine them into textures, parts and objects; <b>pooling</b> shrinks feature maps; a final dense layer classifies.</p>
<p>A <b>recurrent neural network (RNN)</b> reads sequences one step at a time while carrying a <b>hidden state</b> as memory: <code>h<sub>t</sub> = tanh(W·h<sub>t−1</sub> + x<sub>t</sub>)</code>. Training uses backprop through time, which multiplies the same factor again and again: if it is below 1 the gradient from early inputs <b>vanishes</b> (the network forgets), above 1 it <b>explodes</b>. <b>LSTM</b> and <b>GRU</b> cells add gates that let information bypass the multiplication, extending memory to hundreds of steps — but not thousands, and processing is inherently sequential (slow to train).</p>
<p><b>Where this leaves us:</b> transformers replaced RNNs for language because attention gives every token a <i>direct</i> path to every other token (no vanishing chain) and trains in parallel on GPUs. CNNs are still everywhere in vision (and vision transformers borrow their patch idea), and the lesson they taught — build the right structure into the model, share weights — remains central. New "state-space" models (Mamba etc.) revisit recurrent memory with better maths.</p>`,
  example: `<p>One convolution step by hand. A 3×3 patch of the image and a vertical-edge kernel:</p>
<pre>patch (0 = dark, 1 = bright)     kernel (vertical edge)
 0 0 1                           −1 0 1
 0 0 1                           −1 0 1
 0 0 1                           −1 0 1

sum of products = (0·−1 + 0·0 + 1·1) × 3 rows = 3        ← strong response: dark→bright edge
same kernel on a flat bright patch (all 1s): (−1+0+1) × 3 = 0   ← no edge, no response
same kernel on a horizontal edge (rows 0,0,0 / 0,0,0 / 1,1,1): each row sums to 0 → 0</pre>
<p>RNN memory by hand: with <code>w = 0.5</code> and no tanh, the first input's influence on step t is <code>0.5^(t−1)</code>: after 10 steps it is 0.002 — effectively forgotten. With <code>w = 1.5</code> it is <code>1.5^9 = 38</code> — exploding. Gated cells exist to keep that factor near 1.</p>`,
  uses: [['Computer vision', 'Defect detection, medical imaging, OCR and face recognition use CNNs or hybrids; image encoders in multimodal LLMs are descendants.'],
    ['Audio & time series', '1-D convolutions and recurrent nets still power keyword spotting, sensor anomaly detection and forecasting at the edge.'],
    ['Reading papers & legacy systems', 'LSTM/GRU models are everywhere in older production NLP; knowing why they forget helps you migrate them.'],
    ['Understanding long-context research', 'State-space models and "linear attention" are attempts to regain RNN-like cost with transformer-like quality.']],
  play: { title: 'Convolution and recurrent memory', desc: 'Tab 1: paint pixels (click/drag) or load a preset, pick or edit the 3×3 kernel, and hover over a feature-map cell to see the exact 3×3 window it summarises. Try the vertical-edge kernel on the "vertical" image vs the "horizontal" image, and "blur" on "noise". Tab 2: slide the recurrent weight w and watch how the first input\'s influence fades or blows up.', mount(el) {
    ui.tabs(el, [
      { id: 'cnn', label: 'CNN: convolution', mount(p) {
        const img = CNN.images.vertical.slice(), k = CNN.kernels.vertical.slice(); let relu = false;
        const box = h('div', { style: { display: 'flex', gap: '28px', flexWrap: 'wrap', alignItems: 'flex-start', margin: '10px 0' } });
        const label = t => h('div', { class: 'small muted', style: { marginBottom: '4px' } }, t);
        const info = h('div', { class: 'small', style: { margin: '4px 0' } }), mapHolder = h('div');
        const ig = pixelGrid(img, { edit: true, onChange: () => render() });
        const kinp = kernelEditor(k, () => render());
        function render() {
          const m = CNN.conv(img, k);
          mapHolder.innerHTML = ''; mapHolder.append(mapGrid(m, relu, (r, c) => ig.highlight(r, c)));
          info.innerHTML = `max response <b>${Math.max(...m).toFixed(2)}</b> · min <b>${Math.min(...m).toFixed(2)}</b>`;
        }
        box.append(h('div', {}, label('Input image 8×8 (click/drag to paint)'), ig), h('div', {}, label('Kernel 3×3 (editable)'), kinp), h('div', {}, label('Feature map 6×6 (green + / red −); hover a cell'), mapHolder));
        p.append(row(h('span', { class: 'small' }, 'Image:'), ...Object.keys(CNN.images).map(n => ui.btn(n, () => { img.splice(0, 64, ...CNN.images[n]); ig.paint(); render(); }, 'sec sm'))),
          row(h('span', { class: 'small' }, 'Kernel:'), ...Object.keys(CNN.kernels).map(n => ui.btn(n === 'vertical' ? 'vertical edge' : n === 'horizontal' ? 'horizontal edge' : n, () => { kinp.set(CNN.kernels[n]); render(); }, 'sec sm')), ui.toggle('apply ReLU', false, v => { relu = v; render(); })), box, info);
        render();
      } },
      { id: 'rnn', label: 'RNN: memory', mount(p) {
        const c = ui.canvas(p, 280), info = h('div', { class: 'small', style: { margin: '6px 0' } }); let w = .6, x1 = .5;
        function draw() {
          const T = ui.theme(), r = CNN.rnnInfluence(w, x1, 30); c.g.clearRect(0, 0, c.w, c.h);
          ui.plot(c.g, { x: 0, y: 0, w: c.w, h: c.h, xmin: 1, xmax: 30, ymin: -9, ymax: 6, yticks: 5, xlabel: 'time step t', ylabel: 'log10 |∂h_t/∂x_1|', series: [{ pts: [[1, -2], [30, -2]], color: T.warn, dash: [4, 4], width: 1 }, { pts: r.lin, color: T.muted, dash: [5, 4], width: 1.5 }, { pts: r.tanhS, color: T.accent, width: 2.5 }] });
          const first = (s) => { const f = s.find(q => q[1] < -2); return f ? 'step ' + f[0] : 'never within 30 steps'; };
          const last = r.tanhS[29][1], peak = Math.max(...r.tanhS.map(q => q[1]));
          info.innerHTML = `<span style="color:${T.accent}">■</span> real RNN with tanh · <span class="muted">■</span> linear w^(t−1) reference · <span style="color:${T.warn}">- -</span> 1% line.<br>Influence of the first input falls below 1% at: <b>${first(r.tanhS)}</b>. After 30 steps it is ×10<sup>${last.toFixed(1)}</sup> — <b>${w < .95 ? 'vanishing: the network forgets' : w > 1.05 ? (peak > .3 ? 'exploding at first (peak ×10^' + peak.toFixed(1) + '), then tanh saturates and it collapses' : 'tanh saturates, so the gradient still vanishes') : 'borderline: stable memory only for w ≈ 1'}</b>.`;
        }
        c.redraw = draw;
        p.append(row(ui.slider('Recurrent weight w', { min: .2, max: 2, step: .05, value: w, onInput: v => { w = v; draw(); } }), ui.slider('First input x₁', { min: .05, max: 2, step: .05, value: x1, onInput: v => { x1 = v; draw(); } })), info);
        draw();
      } }]);
  } },
  tasks: [{ title: 'Design a vertical-edge detector', desc: 'Edit the 3×3 kernel (all zeros except the centre is the starting point) so that it <b>responds strongly (≥ 3)</b> somewhere on the <b>vertical-edge</b> image, yet gives <b>|response| ≤ 0.5 everywhere</b> on the <b>horizontal-edge</b> image. In other words: a feature detector that sees one orientation and ignores the other.', hint: 'You want weights that differ left-to-right but cancel along each row: try columns of −1, 0, +1 repeated on all three rows.',
    mount(el, { complete }) {
      const k = CNN.kernels.identity.slice(), vimg = CNN.images.vertical, himg = CNN.images.horizontal;
      const st = h('div', { class: 'fb' }); let done = false;
      const ke = kernelEditor(k, check);
      el.append(row(h('div', {}, h('div', { class: 'small muted' }, 'Kernel'), ke), h('div', {}, h('div', { class: 'small muted' }, 'Vertical-edge image'), pixelGrid(vimg, { size: 18 })), h('div', {}, h('div', { class: 'small muted' }, 'Horizontal-edge image'), pixelGrid(himg, { size: 18 }))), st);
      function check() {
        const a = Math.max(...CNN.conv(vimg, k)), b = Math.max(...CNN.conv(himg, k).map(Math.abs)), okA = a >= 3 - 1e-9, okB = b <= .5 + 1e-9;
        st.innerHTML = `Vertical image max response: <b>${a.toFixed(2)}</b> (need ≥ 3) ${okA ? '<span class="good">✓</span>' : ''} · Horizontal image max |response|: <b>${b.toFixed(2)}</b> (need ≤ 0.5) ${okB ? '<span class="good">✓</span>' : ''}`;
        if (okA && okB && !done) { done = true; complete(); }
      }
      check();
    } }],
  quiz: [
    { q: 'Why do CNNs share the same kernel weights across all image positions?', o: ['To make training slower but more accurate', 'It needs far fewer parameters and detects a pattern wherever it appears', 'Because images are always square', 'It makes the image sharper'], a: 1, why: 'Weight sharing = translation equivariance and a tiny parameter count compared with a dense layer over all pixels.' },
    { q: 'In an RNN, why does information from early inputs tend to disappear over long sequences?', o: ['The hidden state has too many dimensions', 'Backprop through time multiplies by a factor often below 1 at each step, so the gradient shrinks exponentially', 'RNNs cannot store numbers', 'The tokenizer drops early tokens'], a: 1, why: 'Repeated multiplication by |w·tanh′| < 1 makes the influence decay like w^t; gating (LSTM/GRU) mitigates this.' },
    { q: 'Why did transformers largely replace RNNs for language modelling?', o: ['They are smaller', 'Attention gives direct paths between any two tokens and trains in parallel across the sequence', 'They do not need training data', 'They use no matrix multiplication'], a: 1, why: 'Direct connections avoid the vanishing chain, and parallelism makes scaling to huge corpora feasible.' }],
  recap: ['A convolution slides a small shared-weight kernel over the input, producing a feature map of where a pattern occurs.', 'Early CNN layers learn edges; deeper layers compose them into objects.', 'An RNN carries a hidden state; backprop through time makes old inputs\' influence shrink (or blow up) exponentially.', 'LSTM/GRU gates help memory, but transformers won by connecting all tokens directly and training in parallel.', 'Structure matched to the data (locality, weight sharing, sequence order) is a powerful inductive bias.']
};

LML.addModule({ id: 'deep-learning', num: 2, icon: '🧠', title: 'Deep learning', blurb: 'Neural networks, embeddings, tokens and the transformer.',
  lessons: [lessonNN, lessonEmb, lessonTok, lessonAtt, lessonCnn],
  _t: { NN, EMB, BPE, ATT, CNN } });
})();
