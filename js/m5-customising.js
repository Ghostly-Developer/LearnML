/* Module 5 — Customising models: choosing prompting/RAG/fine-tuning, LoRA, quantization, distillation. */
(function () {
const { h, ui, M, Task, esc } = LML;
const { slider, seg, btn, toggle, callout, stat, table } = ui;

/*PURE*/
/* ---- lesson 1: choice heuristic ---- */
const CH_KEYS = ['fresh', 'style', 'volume', 'data', 'tol', 'change'];
const CH_W = {
  P: { b: 5.5, fresh: -.30, style: -.28, volume: -.10, data: -.05, tol: .10, change: 0 },
  R: { b: 1.0, fresh: .55, style: -.05, volume: -.05, data: 0, tol: .20, change: .40 },
  F: { b: 0, fresh: -.15, style: .50, volume: .30, data: .45, tol: -.25, change: -.35 },
};
function choiceScores(v) {
  const out = {};
  for (const k of ['P', 'R', 'F']) {
    let s = CH_W[k].b; for (const q of CH_KEYS) s += CH_W[k][q] * v[q];
    if (k === 'F' && v.data < 3) s *= 0.5 + v.data / 6; // no labelled data -> fine-tuning is mostly off the table
    out[k] = M.clamp(s, 0, 10);
  }
  return out;
}

/* ---- lesson 2: low-rank matrix + SVD by deflated power iteration ---- */
const LR_N = 24;
function loraMatrix() {
  const n = LR_N, r = M.rng(11), A = [];
  const comp = [
    [6.0, i => Math.sin(Math.PI * (i + .5) / n), j => Math.cos(2 * Math.PI * (j + .5) / n)],
    [3.5, i => Math.cos(3 * Math.PI * (i + .5) / n), j => Math.sin(2 * Math.PI * (j + .5) / n * 1.5)],
    [2.0, i => ((i % 6) < 3 ? 1 : -1), j => Math.sin(Math.PI * (j + .5) / n * 4)],
  ];
  for (let i = 0; i < n; i++) { A.push([]); for (let j = 0; j < n; j++) { let v = 0; comp.forEach(c => { v += c[0] * c[1](i) * c[2](j) / 2; }); A[i].push(v + 0.28 * M.randn(r)); } }
  return A;
}
function topSVD(A, k) {
  const m = A.length, n = A[0].length, R = A.map(r => r.slice()), rg = M.rng(3), out = [];
  for (let c = 0; c < k; c++) {
    let v = Array.from({ length: n }, () => rg() - .5), nv = M.norm(v); v = v.map(x => x / nv);
    for (let it = 0; it < 300; it++) {
      const u = R.map(row => M.dot(row, v)); // R v
      const w = Array(n).fill(0); for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) w[j] += R[i][j] * u[i]; // R^T R v
      const nw = M.norm(w); if (nw < 1e-12) break; v = w.map(x => x / nw);
    }
    const Rv = R.map(row => M.dot(row, v)), s = M.norm(Rv), u = Rv.map(x => x / (s || 1));
    out.push({ s, u, v });
    for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) R[i][j] -= s * u[i] * v[j];
  }
  return out;
}
function lowRank(svd, r, m, n) {
  const B = Array.from({ length: m }, () => Array(n).fill(0));
  for (let c = 0; c < r; c++) { const { s, u, v } = svd[c]; for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) B[i][j] += s * u[i] * v[j]; }
  return B;
}
function frob(A, B) { let s = 0; for (let i = 0; i < A.length; i++) for (let j = 0; j < A[0].length; j++) s += (A[i][j] - (B ? B[i][j] : 0)) ** 2; return Math.sqrt(s); }
const MOD_SETS = { qv: 'q, v', attn: 'q, k, v, o', all: 'all linear layers' };
function loraParams(d, r, layers, mods) {
  const attn = 2 * d * r, mlp = 3 * (d + 2.7 * d) * r; // LLaMA-style MLP: ffn width ~2.7d, 3 matrices
  const perLayer = mods === 'qv' ? 2 * attn : mods === 'attn' ? 4 * attn : 4 * attn + mlp;
  const full = layers * 12 * d * d; // ~12 d^2 weights per transformer block
  return { trainable: Math.round(layers * perLayer), full };
}

/* ---- lesson 3: quantization ---- */
function weightTensor(outliers) {
  const r = M.rng(5), w = []; for (let i = 0; i < 256; i++) w.push(M.randn(r));
  if (outliers) { w[37] = 9; w[201] = -7.5; }
  return w;
}
function quantize(w, bits, group) {
  const n = w.length, g = group || n, qmax = Math.pow(2, bits - 1) - 1, out = new Array(n);
  for (let s = 0; s < n; s += g) {
    const e = Math.min(n, s + g); let am = 0; for (let i = s; i < e; i++) am = Math.max(am, Math.abs(w[i]));
    const sc = am / qmax || 1; for (let i = s; i < e; i++) out[i] = M.clamp(Math.round(w[i] / sc), -qmax, qmax) * sc;
  }
  return out;
}
function snrDb(w, q) { let s = 0, e = 0; for (let i = 0; i < w.length; i++) { s += w[i] * w[i]; e += (w[i] - q[i]) ** 2; } return e < 1e-12 ? 120 : 10 * Math.log10(s / e); }
function modelGB(paramsB, bits, group) { return paramsB * (bits + (group ? 16 / group : 0)) / 8; }

/* ---- lesson 4: distillation ---- */
const DIG = ['1', '2', '4', '7', '9'], TLOG = [3.2, 0.4, 1.6, 6.0, 3.4], TGT = 3;
function klDiv(p, q) { let s = 0; for (let i = 0; i < p.length; i++) if (p[i] > 1e-12) s += p[i] * Math.log(p[i] / Math.max(q[i], 1e-12)); return s; }
function distillStep(z, mode, o) {
  const pT = M.softmax(TLOG, o.T), p1 = M.softmax(z, 1), pS = M.softmax(z, o.T);
  const grad = z.map((_, i) => {
    const hard = p1[i] - (i === TGT ? 1 : 0);
    if (mode === 'hard') return hard;
    return o.alpha * hard + (1 - o.alpha) * o.T * (pS[i] - pT[i]);
  });
  return z.map((x, i) => x - o.lr * grad[i]);
}
/*ENDPURE*/

const hdr = (t) => h('div', { class: 'small muted', style: { margin: '10px 0 2px', fontWeight: 600 } }, t);

/* ===================================================== LESSON 1 */
const L1 = {
  id: 'customize-choice', title: 'Fine-tuning vs prompting vs RAG', tagline: 'Three ways to change what a model does — and a decision order that saves months.', time: '20 min',
  learn: `<p>A base model is a general-purpose function. To make it do <i>your</i> job you have three levers, and they change different things:</p>
<ul>
<li><b>Prompting</b> — change the <i>input</i>: instructions, examples (few-shot), format spec. Zero training, instant iteration, you pay for the extra tokens on every call.</li>
<li><b>RAG</b> (retrieval-augmented generation) — change the <i>knowledge in the input</i>: look up relevant documents at request time and paste them into the prompt. Fixes missing, private or fast-changing facts; supports citations and per-user access control.</li>
<li><b>Fine-tuning</b> — change the <i>weights</i> using example input/output pairs. Fixes <i>behaviour</i>: consistent tone, strict formats, domain-specific skills, or making a small cheap model good at one narrow task.</li>
</ul>
<p>The key distinction: <b>RAG is for knowledge, fine-tuning is for behaviour.</b> Fine-tuning is a poor way to teach facts (models memorise unreliably, and you must retrain whenever facts change), while prompting and RAG cannot easily make a model reliably produce a style or syntax it has never seen.</p>
<p>The practical order is <b>prompting → RAG → fine-tuning</b>, moving right only when you can show the previous step is not enough on an eval set (Module 4, evals). Each step costs more engineering: a prompt is a text file, RAG is a retrieval service with an index to keep fresh, and fine-tuning is a data pipeline, a training job, a model version to host and re-validate at every base-model upgrade.</p>
<p>They also <b>combine</b>. A common production stack: a fine-tuned small model (for format and tone) + RAG (for facts) + a short prompt (for per-request instructions). Think of it like a backend: prompt = request parameters, RAG = a database lookup, fine-tuning = compiling behaviour into the binary.</p>`,
  example: `<p><b>Case: support assistant for a SaaS product.</b></p>
<ol>
<li><b>Day 1 — prompting.</b> System prompt with tone rules and 3 example replies. Works for 70% of tickets, but it invents plan limits and pricing.</li>
<li><b>Week 1 — add RAG.</b> Index 400 help-centre pages; retrieve top 4 chunks per question. Hallucinated limits drop sharply, and when pricing changes you just re-index — no retraining. Problem: replies are still sometimes too chatty and the JSON <code>{"reply":..., "escalate":...}</code> breaks 3% of the time.</li>
<li><b>Month 2 — fine-tune.</b> You now have 9,000 approved replies. Fine-tune a small model on them: format errors go to ~0%, tone matches the brand, and the shorter prompt cuts input tokens by 60% at 2M requests/month.</li>
</ol>
<p>Notice what each step fixed: <i>instructions</i> → prompt, <i>missing facts</i> → RAG, <i>consistent behaviour at scale</i> → fine-tune. Skipping straight to fine-tuning on day 1 would have baked stale pricing into the weights.</p>`,
  uses: [
    ['Enterprise Q&amp;A', 'Internal wikis, contracts and tickets change daily — RAG keeps answers fresh and cites sources; nobody retrains weekly.'],
    ['Brand-voice generation', 'Marketing copy in a fixed voice and layout, from thousands of approved examples: a fine-tune beats a 2,000-token style guide on every request.'],
    ['Cheap classifiers at scale', 'Route 50M tickets/month with a fine-tuned small model instead of a frontier model with a long few-shot prompt.'],
    ['Rapid prototypes', 'A well-written prompt with a few examples validates the product idea in an afternoon, before any data pipeline exists.'],
  ],
  play: {
    title: 'Which lever should you pull?',
    desc: 'Describe your project with the sliders. Try: (1) <i>high</i> "fresh/private knowledge" and "rate of change" — RAG should dominate; (2) zero out "labelled data" while maxing "consistent style" — fine-tuning is penalised because you cannot train without examples; (3) everything low — plain prompting wins. This is a transparent heuristic (weights shown below), not an oracle.',
    mount(el) {
      const v = { fresh: 8, style: 3, volume: 4, data: 2, tol: 6, change: 7 };
      const defs = [['fresh', 'Needs fresh / private knowledge'], ['style', 'Needs consistent style / format'], ['volume', 'Request volume'], ['data', 'Labelled examples available'], ['tol', 'Tolerance for latency / cost'], ['change', 'How fast knowledge changes']];
      const sl = {};
      const presets = { 'Support bot over changing docs': { fresh: 8, style: 3, volume: 4, data: 2, tol: 6, change: 7 }, 'High-volume brand-voice writer': { fresh: 1, style: 9, volume: 9, data: 9, tol: 2, change: 1 }, 'Weekend prototype': { fresh: 1, style: 3, volume: 3, data: 2, tol: 6, change: 2 } };
      el.append(h('div', { class: 'row' }, Object.keys(presets).map(k => btn(k, () => { Object.assign(v, presets[k]); defs.forEach(([key]) => sl[key].set(v[key])); redraw(); }, 'sec sm'))));
      defs.forEach(([key, label]) => { sl[key] = slider(label, { min: 0, max: 10, step: 1, value: v[key], onInput: x => { v[key] = x; redraw(); } }); el.append(sl[key]); });
      const names = { P: 'Prompting', R: 'RAG', F: 'Fine-tuning' };
      const bars = ui.bars(el, ['Prompting', 'RAG', 'Fine-tuning']); const out = h('div'); el.append(out);
      function redraw() {
        const s = choiceScores(v); const keys = ['P', 'R', 'F']; const vals = keys.map(k => s[k]);
        const best = M.argmax(vals);
        bars(vals, { max: 10, fmt: x => x.toFixed(1), hl: best, colors: keys.map((_, i) => i === best ? ui.theme().good : '') });
        const k = keys[best];
        const drivers = CH_KEYS.map((q, i) => [defs[i][1], CH_W[k][q] * (v[q] - 5)]).sort((a, b) => b[1] - a[1]);
        const pos = drivers.filter(d => d[1] > 0.4).slice(0, 2).map(d => d[0].toLowerCase()), neg = drivers.filter(d => d[1] < -0.4).slice(-1).map(d => d[0].toLowerCase());
        const advice = { P: 'Start with a strong prompt + a few examples and an eval set. Only escalate if the eval shows a gap.', R: 'Index your documents and retrieve at request time. Keep the prompt short; re-index when content changes.', F: 'You have the data, volume and need for consistency that justify training. Fine-tune (LoRA) a smaller model, then still evaluate against a prompted baseline.' }[k];
        out.innerHTML = '';
        out.append(callout(`<b>Suggested first lever: ${names[k]}.</b> ${advice}<br><span class="muted">Pushing it up: ${pos.length ? pos.join(', ') : 'nothing strongly'}. ${neg.length ? 'Holding it back: ' + neg.join(', ') + '.' : ''}</span>`, 'good'));
        if (v.data < 3 && s.F < s.R) out.append(callout('Fine-tuning needs hundreds to thousands of good examples. With few labels, get them first (even from a prompted model + human review) before training.', 'warn'));
        const sorted = keys.slice().sort((a, b) => s[b] - s[a]);
        if (s[sorted[1]] > s[sorted[0]] - 1.2) out.append(callout(`Close call: <b>${names[sorted[0]]}</b> and <b>${names[sorted[1]]}</b> score similarly — in practice you would combine them.`, 'warn'));
      }
      el.append(hdr('Weights used (per slider point; "—" means no effect)'));
      const wl = k => CH_KEYS.map(q => CH_W[k][q] ? (CH_W[k][q] > 0 ? '+' : '') + CH_W[k][q].toFixed(2) : '—');
      el.append(table(['', 'base', ...defs.map(d => d[1].replace('Needs ', '').replace('Labelled examples available', 'Labelled data'))], ['P', 'R', 'F'].map(k => [names[k], CH_W[k].b, ...wl(k)])));
      redraw();
    },
  },
  tasks: [{
    title: 'Pick the right lever',
    desc: 'For each scenario choose the <b>first</b> lever you would reach for.',
    hint: 'Missing or changing <i>facts</i> → RAG. Consistent <i>behaviour/format</i> with lots of examples or cost pressure → fine-tuning. Few examples, low volume, just instructions → prompting.',
    mount(el, { complete }) {
      Task.classify(el, {
        cats: ['Prompting', 'RAG', 'Fine-tuning'],
        items: [
          ['A chatbot must answer from 3,000 internal wiki pages that change every week.', 1, 'Changing private knowledge → retrieve it, do not bake it into weights.'],
          ['Prototype a ticket classifier (5 labels) this weekend with 20 labelled examples.', 0, 'Few-shot prompting is enough to validate the idea.'],
          ['Replies must match your brand voice exactly; you have 8,000 approved replies and 2M requests/month.', 2, 'Style at scale with plentiful examples: fine-tune and drop the long style prompt.'],
          ['Answer questions about one customer\'s uploaded contracts, citing the clause.', 1, 'Per-user documents + citations is the textbook RAG case.'],
          ['Extract invoice fields to strict JSON; the big model works but is too slow and costly for 50M docs/month; you own 100k labelled invoices.', 2, 'Narrow, high-volume task with labels: fine-tune a small model.'],
          ['Summarise meeting notes as bullet points for a small team (a few hundred a month).', 0, 'Low volume, simple instructions — a prompt is enough.'],
          ['The assistant must know about last night\'s release notes by morning.', 1, 'Fresh facts: re-index, do not retrain.'],
          ['Make a small model reliably emit your proprietary DSL, which has no public docs; you have 20k examples.', 2, 'A new syntax is a behaviour the base model has not seen: fine-tune.'],
        ],
      }, complete);
    },
  }],
  quiz: [
    { q: 'Your assistant keeps quoting last quarter\'s pricing. What is the best fix?', o: ['Fine-tune on the new price list', 'Retrieve the current price list at request time (RAG)', 'Raise the temperature', 'Switch to a bigger model'], a: 1, why: 'Facts that change belong in a retrievable store; weights are slow and costly to update.' },
    { q: 'Which statement is most accurate?', o: ['Fine-tuning is the best way to add new facts', 'RAG is for knowledge, fine-tuning is for behaviour', 'Prompting cannot use examples', 'RAG requires retraining the model'], a: 1, why: 'Knowledge → context (prompt/RAG); behaviour/format/skills → weights (fine-tuning).' },
    { q: 'Why is "prompting first" the default recommendation?', o: ['It always gives the best quality', 'It is cheapest to try and gives you a baseline to beat', 'Fine-tuning is unsupported by APIs', 'Models ignore training data otherwise'], a: 1, why: 'It costs an afternoon, and you need that baseline (and an eval set) to justify heavier options.' },
  ],
  recap: ['Prompting changes the input, RAG changes the knowledge in the input, fine-tuning changes the weights.', 'RAG = knowledge; fine-tuning = behaviour. Do not fine-tune to teach changing facts.', 'Order of escalation: prompting → RAG → fine-tuning, justified by evals.', 'Production systems often combine all three.'],
};

/* ===================================================== LESSON 2 */
function heat(g, T, mat, x, y, cell, scale) {
  const n = mat.length, m = mat[0].length;
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    g.globalAlpha = 1; g.fillStyle = T.panel2; g.fillRect(x + j * cell, y + i * cell, cell, cell);
    const val = M.clamp(mat[i][j] / scale, -1, 1); g.globalAlpha = Math.abs(val); g.fillStyle = val >= 0 ? T.accent : T.bad; g.fillRect(x + j * cell, y + i * cell, cell, cell);
  }
  g.globalAlpha = 1; g.strokeStyle = T.border; g.strokeRect(x, y, m * cell, n * cell);
}
const fmtInt = x => Math.round(x).toLocaleString('en-US');
const L2 = {
  id: 'lora', title: 'LoRA / parameter-efficient fine-tuning', tagline: 'Train 0.1% of the weights, keep 99% of the quality.', time: '25 min',
  learn: `<p>Full fine-tuning updates every weight, so you need the weights <i>plus</i> gradients <i>plus</i> optimizer state (Adam keeps two extra numbers per weight) — roughly 3–4× the model's memory — and you ship a whole new multi-GB copy per task. <b>Parameter-efficient fine-tuning (PEFT)</b> freezes the base model and trains a tiny add-on.</p>
<p><b>LoRA</b> (Low-Rank Adaptation) rests on one empirical observation: the <i>change</i> a task needs, ΔW, has low "intrinsic rank". So instead of learning a full d×d matrix ΔW, learn two thin matrices:</p>
<pre>W' = W + (α/r) · B·A      A: r×d,  B: d×r,   r ≪ d  (typically 4–64)</pre>
<p>A full d×d update has d² numbers; the LoRA pair has <b>2·d·r</b>. For d = 4096, r = 8 that is 65,536 instead of 16.8M — a 256× reduction per matrix. B starts at zero so training begins exactly at the base model. <b>α</b> is a scaling constant (often 2r) that sets how strongly the adapter speaks.</p>
<p>Why low rank works: a matrix that is "mostly structure plus noise" is well approximated by a few rank-1 layers (its top <b>singular values</b>). The playground makes this literal with SVD: keep the top r components and watch the error collapse long before r reaches the matrix size.</p>
<ul>
<li><b>Which matrices?</b> Usually attention projections (q, v — or all of q,k,v,o); adding the MLP layers improves quality at higher cost.</li>
<li><b>Serving:</b> merge B·A into W for zero extra latency, or keep adapters separate and hot-swap hundreds of them over one base model (multi-tenant serving).</li>
<li><b>QLoRA:</b> keep the frozen base in 4-bit (next lesson) and train LoRA adapters on top — fine-tune a 65B model on a single 48 GB GPU.</li>
<li><b>Trade-off:</b> small r can under-fit hard tasks; r above ~64 rarely helps and approaches full fine-tuning cost.</li>
</ul>`,
  example: `<p><b>Sizing an adapter for a 7B model</b> (d = 4096, 32 layers), LoRA on q and v with r = 16:</p>
<pre>per matrix:  A = 16×4096, B = 4096×16  → 2·4096·16 = 131,072 params
per layer :  2 matrices (q, v)         → 262,144
whole model: 32 layers                 → 8,388,608 ≈ 8.4M trainable
base model : 12·d²·layers ≈ 6.4B   → 0.13% of the weights
file size  : 8.4M × 2 bytes (fp16)  ≈ 17 MB   (vs ~13 GB base)</pre>
<p>Doubling r doubles the adapter. You could store 700 such task adapters in the space of one extra copy of the model — which is why inference providers that offer "your fine-tune" often serve it as an adapter on a shared base.</p>`,
  uses: [
    ['Per-customer models', 'One shared base model in GPU memory plus a ~20 MB adapter per tenant, swapped per request.'],
    ['Single-GPU fine-tuning', 'QLoRA lets a 7–13B model be adapted on a consumer 24 GB card.'],
    ['Image-model styles', 'Diffusion-model LoRAs (a character, an art style) are shared as small files.'],
    ['Fast experiments', 'Training only adapters is quick and cheap, so you can try 10 data mixes in a day.'],
  ],
  play: {
    title: 'Low-rank structure & adapter size',
    desc: 'Tab 1 is real maths: a 24×24 matrix built from 3 structured layers + noise, decomposed with SVD (power iteration). Slide rank r from 0 up: the error should plunge by r = 3 and then flatten (the elbow). Tab 2: change d, r and which matrices get adapters and watch trainable parameters stay a tiny % of the model.',
    mount(el) {
      ui.tabs(el, [
        { id: 'svd', label: 'Low-rank approximation', mount(p) {
          const A = loraMatrix(), K = 12, svd = topSVD(A, K), n = LR_N; let r = 2;
          const c = ui.canvas(p, 230);
          const sSl = slider('Rank r', { min: 0, max: K, step: 1, value: r, onInput: x => { r = x; draw(); } });
          const stats = h('div', { class: 'row' }); const sA = stat('Relative error', ''), sB = stat('Params (rank-r)', ''), sC = stat('Params (full)', n * n), sD = stat('Energy captured', '');
          stats.append(sA, sB, sC, sD);
          p.append(sSl, stats, hdr('Singular values — the "importance" of each rank-1 layer (dimmed = discarded)'));
          const bars = ui.bars(p, svd.map((_, i) => 'σ' + (i + 1)));
          const normA = frob(A);
          function draw() {
            const T = ui.theme(), g = c.g; ui.clear(c);
            const approx = lowRank(svd, r, n, n), res = A.map((row, i) => row.map((x, j) => x - approx[i][j]));
            const cell = Math.max(3, Math.floor(Math.min((c.w - 40) / 3 / n, 190 / n))), gap = Math.floor((c.w - 3 * n * cell) / 4), sc = Math.max(...A.flat().map(Math.abs));
            [['Original W', A], ['Rank-' + r + ' approx', approx], ['Residual (W − approx)', res]].forEach(([t, m], k) => {
              const x = gap + k * (n * cell + gap); g.fillStyle = T.text; g.font = '12px system-ui,sans-serif'; g.textAlign = 'left'; g.fillText(t, x, 16);
              heat(g, T, m, x, 24, cell, sc);
            });
            const err = frob(A, approx) / normA;
            sA.set((err * 100).toFixed(1) + '%'); sB.set(fmtInt(r * 2 * n)); sD.set((100 * (1 - err * err)).toFixed(1) + '%');
            bars(svd.map(s => s.s), { max: svd[0].s, fmt: x => x.toFixed(1), dim: svd.map((_, i) => i >= r) });
          }
          c.redraw = draw; draw();
          p.append(callout('Blue = positive, red = negative entries (same colour scale in all three panels). Notice the residual at r = 3 looks like pure noise — that is the part LoRA assumes the task does not need.'));
        } },
        { id: 'size', label: 'Adapter size calculator', mount(p) {
          const s = { d: 4096, r: 8, layers: 32, mods: 'qv' };
          const out = h('div'); const bar = ui.bars(p, ['Trainable (LoRA)'], { fmt: x => (x * 100).toFixed(3) + '%' });
          const sels = h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'Adapt:'), ui.select(Object.entries(MOD_SETS), s.mods, v => { s.mods = v; upd(); }));
          const sl = [['d', 'Hidden size d', 512, 8192, 512], ['r', 'LoRA rank r', 1, 128, 1], ['layers', 'Layers', 8, 96, 1]].map(([k, l, a, b, st]) => slider(l, { min: a, max: b, step: st, value: s[k], fmt: x => String(x), onInput: x => { s[k] = x; upd(); } }));
          p.append(...sl, sels, out);
          function upd() {
            const q = loraParams(s.d, s.r, s.layers, s.mods), pct = q.trainable / q.full;
            bar([pct], { max: Math.max(0.05, pct * 1.2) });
            out.innerHTML = '';
            out.append(h('div', { class: 'row' }, stat('Trainable params', fmtInt(q.trainable)), stat('Base model ≈', (q.full / 1e9).toFixed(2) + ' B'), stat('% of base', (pct * 100).toFixed(3) + '%'), stat('Adapter file (fp16)', (q.trainable * 2 / 1e6).toFixed(1) + ' MB')));
            out.append(h('div', { class: 'small muted', html: `Per attention matrix: 2·d·r = <b>${fmtInt(2 * s.d * s.r)}</b> params (vs d² = ${fmtInt(s.d * s.d)} for a full update). Base size uses ≈ 12·d² weights per layer; the "all linear" row assumes a LLaMA-style MLP (3 matrices, hidden ≈ 2.7d).` }));
          }
          upd();
        } },
      ]);
    },
  },
  tasks: [{
    title: 'Count the trainable parameters',
    desc: 'A 32-layer model with hidden size d = 4096. You add LoRA adapters (rank r = 8) to the <b>q</b> and <b>v</b> projections of every layer (each is a d×d matrix). How many trainable parameters is that in total?',
    hint: 'Per adapted matrix: A is r×d and B is d×r, so 2·d·r. Multiply by 2 matrices per layer and by 32 layers.',
    mount(el, { complete }) {
      Task.numeric(el, { q: 'Total trainable LoRA parameters:', answer: 4194304, tolRel: 0.01, unit: 'params', why: '2·4096·8 = 65,536 per matrix × 2 matrices × 32 layers = 4,194,304 (≈0.07% of a ~6.4B-parameter base).', hint: 'd·r + r·d = 2·d·r per matrix; 2 matrices × 32 layers.' }, complete);
    },
  }],
  quiz: [
    { q: 'Why does LoRA need much less GPU memory to train than full fine-tuning?', o: ['It trains in 1-bit precision', 'Gradients and optimizer states exist only for the small adapter matrices', 'It skips the backward pass', 'It deletes half the layers'], a: 1, why: 'The base is frozen, so no gradients/Adam state for it — that is the bulk of training memory.' },
    { q: 'You raise LoRA rank r from 8 to 16 (everything else equal). Trainable parameters…', o: ['stay the same', 'double', 'quadruple', 'halve'], a: 1, why: 'Parameters = 2·d·r per matrix, linear in r.' },
    { q: 'How does a LoRA adapter add zero inference latency?', o: ['It is cached on disk', 'B·A can be merged into W once, giving a normal weight matrix', 'It only runs on CPU', 'It skips the attention layers'], a: 1, why: 'W + (α/r)·BA is just another d×d matrix, so merged serving costs the same as the base.' },
  ],
  recap: ['LoRA freezes W and learns a low-rank update B·A with 2·d·r parameters per matrix.', 'It works because task-specific changes are approximately low-rank — SVD makes this visible.', 'Adapters are tiny (MBs), swappable, and train in a fraction of the memory.', 'QLoRA = 4-bit frozen base + LoRA adapters.'],
};

/* ===================================================== LESSON 3 */
const GROUPS = [[0, 'per-tensor'], [128, 'group 128'], [64, 'group 64'], [32, 'group 32'], [16, 'group 16']];
const L3 = {
  id: 'quantization', title: 'Quantization', tagline: 'Store weights in 4 bits instead of 16 and run a 13B model on a laptop.', time: '25 min',
  learn: `<p>Model weights are usually trained in 16-bit floats. <b>Quantization</b> stores them as small integers plus a <b>scale</b>, so the model needs 2–4× less memory and — because decoding is limited by memory bandwidth, not arithmetic — often runs faster too.</p>
<p>The simplest scheme is <b>symmetric absmax</b>: for a block of weights, find the largest magnitude, set <code>scale = absmax / (2<sup>bits−1</sup> − 1)</code>, then store <code>q = round(w / scale)</code> clipped to the integer range. To use the weight you compute <code>q × scale</code>. With 4 bits there are only 15 levels (−7…+7).</p>
<p>The catch is <b>outliers</b>. If one weight is 9× larger than typical, absmax is huge, the scale is coarse, and all the ordinary weights collapse onto a few levels. The fix is <b>group-wise quantization</b>: give each group of 32–128 consecutive weights its own scale, so an outlier only damages its own group. The price is storing one 16-bit scale per group — <code>16/group</code> extra bits per weight (0.125 bits at group 128; 0.5 bits at group 32).</p>
<p>We measure damage with <b>SNR</b> in decibels: 10·log10(signal power / error power). Higher is better; every extra bit buys about 6 dB.</p>
<ul>
<li><b>Post-training quantization (PTQ)</b>: quantize a finished model (GPTQ, AWQ, GGUF "Q4_K_M"). Cheap, usually −1–2% quality at 4-bit, noticeable below 4.</li>
<li><b>Quantization-aware training (QAT)</b>: train with quantization in the loop for better low-bit quality.</li>
<li><b>What gets quantized</b>: weights most often; the KV cache and activations too (next module).</li>
</ul>
<p>Rule of thumb for memory: <b>GB ≈ params(B) × bits / 8</b>, plus scale overhead. 70B at 4-bit ≈ 35 GB; at 16-bit ≈ 140 GB.</p>`,
  example: `<p><b>Quantize 4 weights to 3 bits</b> (qmax = 2<sup>2</sup>−1 = 3), one group: <code>w = [0.30, −0.82, 0.05, 0.61]</code>.</p>
<pre>absmax = 0.82  →  scale = 0.82 / 3 = 0.273
q      = round(w/scale) = [ 1, −3, 0, 2 ]
w'     = q × scale      = [ 0.273, −0.82, 0, 0.547 ]
error  = [ 0.027, 0.0, 0.05, 0.063 ]</pre>
<p>Now add an outlier: <code>w = [0.30, −0.82, 0.05, 6.1]</code>. absmax = 6.1 → scale = 2.03 → q = [0, 0, 0, 3]: <b>three of four weights become zero</b>. That is exactly why per-group scales (or keeping outlier channels in higher precision) matter.</p>
<p>Memory for a 13B model at 4-bit, group 128: 13 × (4 + 16/128)/8 = <b>6.7 GB</b>, versus 26 GB in fp16.</p>`,
  uses: [
    ['Local LLMs', 'llama.cpp / Ollama run 4-bit GGUF models on laptops and phones.'],
    ['Cheaper GPU serving', 'FP8/INT4 weights halve or quarter the GPUs needed per replica.'],
    ['QLoRA fine-tuning', '4-bit frozen base + LoRA adapters lets one GPU fine-tune a large model.'],
    ['Edge deployment', 'Keyword spotting or vision models in int8 on microcontrollers and cameras.'],
  ],
  play: {
    title: 'Quantize a weight tensor',
    desc: 'A 256-weight tensor (Gaussian, σ=1). Toggle <b>outliers</b> on, set 4 bits, and compare per-tensor vs group 32: the SNR gap is the cost of one big outlier. Then lower the bits to 2–3 to see the staircase. The memory panel uses the real formula bits + 16/group.',
    mount(el) {
      const s = { bits: 4, group: 0, out: true, params: 13 };
      const c = ui.canvas(el, 300);
      const bSl = slider('Bits', { min: 2, max: 16, step: 1, value: s.bits, onInput: x => { s.bits = x; draw(); } });
      const gSel = ui.select(GROUPS.map(([v, l]) => [String(v), l]), String(s.group), v => { s.group = +v; draw(); });
      const oT = toggle('Add 2 outlier weights', s.out, v => { s.out = v; draw(); });
      const pSl = slider('Model size (B params)', { min: 1, max: 70, step: 1, value: s.params, fmt: x => x + 'B', onInput: x => { s.params = x; draw(); } });
      el.append(bSl, h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'Scale granularity'), gSel, oT), pSl);
      const stats = h('div', { class: 'row' }); const sSnr = stat('SNR', ''), sMax = stat('Max error', ''), sLv = stat('Levels used', ''), sMem = stat('Memory', ''), sBpw = stat('Bits / weight', ''), sCmp = stat('vs fp16', '');
      stats.append(sSnr, sMax, sLv, sMem, sBpw, sCmp); el.append(stats);
      const fit = h('div'); el.append(fit);
      function draw() {
        const T = ui.theme(), g = c.g; ui.clear(c);
        const w = weightTensor(s.out), q = quantize(w, s.bits, s.group), n = w.length, snr = snrDb(w, q);
        const ymax = Math.max(3.5, ...w.map(Math.abs)) * 1.05;
        const top = ui.plot(g, { x: 0, y: 0, w: c.w, h: 200, xmin: 0, xmax: n, ymin: -ymax, ymax, ylabel: 'weight', xticks: 8, yticks: 4,
          series: [{ pts: q.map((v, i) => [i, v]), color: T.accent, width: 1.5 }],
          dots: w.map((v, i) => ({ x: i, y: v, r: 1.8, color: T.muted })) });
        if (s.group) { g.save(); g.strokeStyle = T.border; g.setLineDash([3, 4]); for (let i = s.group; i < n; i += s.group) { g.beginPath(); g.moveTo(top.X(i), top.by); g.lineTo(top.X(i), top.by + top.bh); g.stroke(); } g.restore(); }
        const err = w.map((v, i) => Math.abs(v - q[i])), em = Math.max(...err, 1e-9);
        ui.plot(g, { x: 0, y: 200, w: c.w, h: 100, xmin: 0, xmax: n, ymin: 0, ymax: Math.max(em, 0.05) * 1.1, ylabel: '|error|', xticks: 8, yticks: 2, series: [{ pts: err.map((v, i) => [i, v]), color: T.bad, width: 1.2, fill: true }] });
        g.fillStyle = T.muted; g.font = '11px system-ui,sans-serif'; g.textAlign = 'right'; g.fillText('grey dots = original, blue line = dequantized' + (s.group ? ', dashed = group boundaries' : ''), c.w - 14, 22);
        sSnr.set(snr >= 100 ? '∞' : snr.toFixed(1) + ' dB'); sMax.set(em.toFixed(2)); sLv.set(new Set(q.map(v => v.toFixed(6))).size);
        const bpw = s.bits + (s.group ? 16 / s.group : 0), gb = modelGB(s.params, s.bits, s.group);
        sBpw.set(bpw.toFixed(2)); sMem.set(gb.toFixed(1) + ' GB'); sCmp.set((16 / bpw).toFixed(1) + '× smaller');
        fit.innerHTML = ''; fit.append(h('div', { class: 'small muted' }, `A ${s.params}B model: fp16 = ${(s.params * 2).toFixed(0)} GB → this setting = ${gb.toFixed(1)} GB. Fits in: ` + [[8, 'laptop 8 GB'], [16, '16 GB'], [24, 'RTX 24 GB'], [80, 'A100/H100 80 GB']].map(([cap, nm]) => (gb <= cap ? '✓ ' : '✗ ') + nm).join(' · ') + ' (weights only).'));
      }
      c.redraw = draw; draw();
    },
  },
  tasks: [{
    title: 'Fit 13B into 8 GB without wrecking the outliers',
    desc: 'You must serve a <b>13B-parameter</b> model in <b>≤ 8 GB</b> (count the scale overhead: 16 bits per group), while keeping SNR <b>≥ 13 dB</b> on the tensor that has outlier weights. Choose bits and group size.',
    hint: '8 bits and 5 bits are too big (13B × 5/8 = 8.1 GB). So 4 bits — but per-tensor scales get wrecked by the outliers. Try a small group. Careful: group 16 adds a full extra bit per weight.',
    mount(el, { complete }) {
      const s = { bits: 8, group: 0 }, w = weightTensor(true); let done = false;
      const out = h('div');
      const bSl = slider('Bits', { min: 2, max: 8, step: 1, value: s.bits, onInput: x => { s.bits = x; upd(); } });
      const gSel = ui.select(GROUPS.map(([v, l]) => [String(v), l]), '0', v => { s.group = +v; upd(); });
      el.append(bSl, h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'Scale granularity'), gSel), out);
      function upd() {
        const gb = modelGB(13, s.bits, s.group), snr = snrDb(w, quantize(w, s.bits, s.group));
        const okM = gb <= 8, okS = snr >= 13;
        out.innerHTML = '';
        out.append(h('div', { class: 'row' },
          stat('13B memory', gb.toFixed(2) + ' GB ' + (okM ? '✓' : '✗ (need ≤ 8)')),
          stat('SNR (outlier tensor)', snr.toFixed(1) + ' dB ' + (okS ? '✓' : '✗ (need ≥ 13)'))));
        if (okM && okS && !done) { done = true; out.append(callout('Both constraints met: fewer bits saved the memory, per-group scales saved the quality.', 'good')); complete(); }
      }
      upd();
    },
  }],
  quiz: [
    { q: 'Why does a single large outlier hurt per-tensor quantization so much?', o: ['It makes the model larger', 'absmax sets one coarse scale, so ordinary weights collapse onto few levels', 'Outliers are always rounded to zero', 'It disables the scale factor'], a: 1, why: 'Step size = absmax/qmax; one huge weight inflates the step for everyone.' },
    { q: 'What does choosing a smaller group size trade?', o: ['Accuracy for nothing', 'Better accuracy for more scale storage (16/group extra bits per weight)', 'Speed for correctness bugs', 'Memory for GPU count'], a: 1, why: 'Group 32 costs 0.5 extra bits per weight, group 128 only 0.125.' },
    { q: 'Approximate memory of a 70B model with 4-bit weights (ignore overhead)?', o: ['17.5 GB', '35 GB', '70 GB', '140 GB'], a: 1, why: '70B × 4 bits / 8 = 35 GB.' },
  ],
  recap: ['Quantization = integers + a scale; absmax symmetric is the baseline scheme.', 'Memory ≈ params × (bits + 16/group) / 8.', 'Outliers force a coarse scale — group-wise scales isolate the damage.', '4-bit PTQ is usually a good default; below that, quality falls quickly. Always check on your own evals.'],
};

/* ===================================================== LESSON 4 */
const L4 = {
  id: 'distillation', title: 'Distillation', tagline: 'Teach a small model to imitate a big one — including what the big one "knows" about the wrong answers.', time: '20 min',
  learn: `<p><b>Knowledge distillation</b> trains a small <i>student</i> to reproduce the outputs of a large <i>teacher</i>. It is how many cheap, fast models get surprisingly close to frontier quality on a given task.</p>
<p>Why not just train the student on the original labels? A hard label ("this digit is a 7") is one bit of information per example. The teacher's output distribution carries much more: "70% seven, 20% nine, 8% one, almost never a two". The probabilities on the <i>wrong</i> classes are called <b>dark knowledge</b> — they encode which classes are similar, and a student trained on them learns the structure of the problem faster and from fewer examples.</p>
<p>Because teachers are usually very confident, the soft probabilities are nearly one-hot. Dividing logits by a <b>temperature T</b> before the softmax flattens the distribution and exposes the similarities: <code>p<sub>i</sub> = softmax(z<sub>i</sub> / T)</code>. The standard loss mixes two terms:</p>
<pre>L = α · CE(student, hard label)  +  (1−α) · T² · KL(teacher_T ‖ student_T)</pre>
<p>(T² keeps gradient sizes comparable as T changes.)</p>
<p><b>For LLMs</b> there are two flavours. <i>Logit distillation</i> matches token distributions (needs access to teacher logits, usually only possible with open models). <i>Sequence-level / synthetic-data distillation</i> — the common API-era recipe — has the teacher <i>generate</i> answers (often with reasoning traces) to many prompts, then fine-tunes the student on that text. Check the teacher provider's terms: some forbid training competing models on their outputs.</p>
<p>Distillation, quantization and LoRA stack: distil a small model, quantize it, adapt it per customer.</p>`,
  example: `<p><b>Ambiguous digit</b> — a sloppy handwritten "7" that could be a 1 or a 9. Teacher logits over classes (1, 2, 4, 7, 9) = [3.2, 0.4, 1.6, 6.0, 3.4].</p>
<pre>T = 1 : softmax → 1: 0.05  2: 0.00  4: 0.01  7: 0.87  9: 0.06
T = 4 : z/4 = [0.8, 0.1, 0.4, 1.5, 0.85] → 1: 0.19  2: 0.10  4: 0.13  7: 0.38  9: 0.20</pre>
<p>A student trained on the hard label "7" learns only "push 7 up"; it treats 1, 2, 4, 9 as equally wrong. A student trained on the T=4 soft label also learns "7 resembles 9 and 1, and nothing like 2" — information that helps on the <i>next</i> ambiguous image. On the Playground page the hard student's wrong-class probabilities stay <b>exactly equal</b>, by symmetry.</p>`,
  uses: [
    ['Small task models', 'A frontier model labels 1M support tickets; a 1B model trained on them classifies at 1/50th the cost.'],
    ['On-device assistants', 'Compressing a large model to run in a phone with acceptable quality.'],
    ['Reasoning transfer', 'Training compact models on a larger model\'s step-by-step solutions to inherit its reasoning style.'],
    ['Eval and labelling pipelines', 'Use a strong model as the labeller, then ship a cheaper one as the production judge/classifier.'],
  ],
  play: {
    title: 'Hard labels vs soft labels',
    desc: 'Two identical students start from zero logits and are trained by real gradient descent on this one ambiguous example. <b>Student A</b> sees only the hard label; <b>Student B</b> sees the teacher\'s softened distribution. Press <b>Train</b>, then compare the wrong-class ranking. Try T = 1 (soft ≈ hard, little dark knowledge) vs T = 6, and α = 1 (B degenerates into A).',
    mount(el) {
      const s = { T: 4, alpha: 0.1, lr: 0.5 }; let zA, zB, hist, steps, stopRun = null;
      const reset = () => { zA = Array(5).fill(0); zB = Array(5).fill(0); hist = []; steps = 0; if (stopRun) { stopRun(); stopRun = null; } };
      reset();
      const lab = DIG.map(d => 'digit ' + d);
      el.append(slider('Temperature T', { min: 1, max: 10, step: 0.5, value: s.T, fmt: x => x.toFixed(1), onInput: x => { s.T = x; draw(); } }),
        slider('α (weight on hard label)', { min: 0, max: 1, step: 0.05, value: s.alpha, fmt: x => x.toFixed(2), onInput: x => { s.alpha = x; } }),
        slider('Learning rate', { min: 0.1, max: 2, step: 0.1, value: s.lr, fmt: x => x.toFixed(1), onInput: x => { s.lr = x; } }));
      const row = h('div', { class: 'row' }, btn('Train 200 steps', () => run(200)), btn('Step', () => { tick(1); draw(); }, 'sec'), btn('Reset', () => { reset(); draw(); }, 'sec'));
      el.append(row);
      const stSteps = stat('Steps', 0), stA = stat('A: KL to teacher', ''), stB = stat('B: KL to teacher', ''); el.append(h('div', { class: 'row' }, stSteps, stA, stB));
      el.append(hdr('Teacher (softened at T) — the soft label')); const bT = ui.bars(el, lab);
      el.append(hdr('Student A — trained on the hard label only (output at T=1)')); const bA = ui.bars(el, lab);
      el.append(hdr('Student B — trained on teacher soft labels (output at T=1)')); const bB = ui.bars(el, lab);
      const rankEl = h('div', { class: 'small' }); el.append(rankEl);
      const c = ui.canvas(el, 170);
      function tick(n) {
        for (let i = 0; i < n; i++) {
          zA = distillStep(zA, 'hard', s); zB = distillStep(zB, 'soft', s); steps++;
          const t1 = M.softmax(TLOG, 1); hist.push([steps, klDiv(t1, M.softmax(zA, 1)), klDiv(t1, M.softmax(zB, 1))]);
        }
      }
      function run(n) { if (stopRun) stopRun(); let left = n; stopRun = ui.raf(() => { tick(Math.min(10, left)); left -= 10; draw(); if (left <= 0) { stopRun = null; return false; } }); }
      const rank = p => { const w = [0, 1, 2, 3, 4].filter(i => i !== TGT); const vals = w.map(i => p[i]); if (Math.max(...vals) - Math.min(...vals) < 1e-9) return '<span class="bad">all tied — no similarity info</span>'; return w.slice().sort((a, b) => p[b] - p[a]).map(i => DIG[i]).join(' &gt; '); };
      function draw() {
        const T = ui.theme(), g = c.g; ui.clear(c);
        const pT = M.softmax(TLOG, s.T), pA = M.softmax(zA, 1), pB = M.softmax(zB, 1);
        bT(pT, { hl: TGT }); bA(pA, { hl: TGT, colors: pA.map(() => T.warn) }); bB(pB, { hl: TGT, colors: pB.map(() => T.good) });
        const t1 = M.softmax(TLOG, 1); stSteps.set(steps); stA.set(klDiv(t1, pA).toFixed(3)); stB.set(klDiv(t1, pB).toFixed(3));
        rankEl.innerHTML = `Wrong-class ranking — teacher: <b>${rank(M.softmax(TLOG, 1))}</b> · A: <b>${rank(pA)}</b> · B: <b>${rank(pB)}</b>`;
        const mx = Math.max(0.5, ...hist.map(x => x[1]));
        ui.plot(g, { x: 0, y: 0, w: c.w, h: 170, xmin: 0, xmax: Math.max(50, steps), ymin: 0, ymax: mx, xlabel: 'training step', ylabel: 'KL to teacher', xticks: 5, yticks: 3,
          series: [{ pts: hist.map(x => [x[0], x[1]]), color: T.warn }, { pts: hist.map(x => [x[0], x[2]]), color: T.good }] });
        g.fillStyle = T.warn; g.fillText('A (hard)', c.w - 110, 26); g.fillStyle = T.good; g.fillText('B (soft)', c.w - 55, 26);
      }
      c.redraw = draw; run(200);
    },
  },
  tasks: [{
    title: 'Order the distillation pipeline',
    desc: 'Put the steps of a typical teacher → student distillation project in the correct order.',
    hint: 'You need a teacher and an input set before you can label; you need labels before training; and you evaluate before you ship.',
    mount(el, { complete }) {
      Task.order(el, { items: [
        'Choose a strong teacher model and a smaller student architecture',
        'Collect a large pool of representative inputs (prompts, documents, images)',
        'Run the teacher on every input to record soft labels (logits at temperature T) or generated answers',
        'Train the student on the teacher outputs, optionally mixed with real hard labels',
        'Evaluate the student against the teacher on held-out data and your task metrics',
        'Deploy the student (often quantized) and monitor it in production',
      ], why: 'Teacher outputs are the training set, so everything upstream of the labelling pass must exist first.' }, complete);
    },
  }],
  quiz: [
    { q: 'What is "dark knowledge"?', o: ['Data hidden from the model for privacy', 'The probabilities a teacher assigns to wrong classes, revealing which classes are similar', 'Weights that were pruned away', 'Training examples with noisy labels'], a: 1, why: 'The soft distribution encodes similarity structure that a one-hot label throws away.' },
    { q: 'What does raising the temperature T do to the teacher\'s softmax?', o: ['Makes it more peaked', 'Flattens it, so smaller probabilities become visible', 'Changes the arg-max class', 'Removes the wrong classes'], a: 1, why: 'Dividing logits by T > 1 reduces gaps between them; the argmax is unchanged.' },
    { q: 'You only have API access to a closed teacher (no logits). What is the practical distillation approach?', o: ['Logit matching', 'Have the teacher generate answers and fine-tune the student on them', 'Prune the teacher', 'Copy the API key into the student'], a: 1, why: 'Sequence-level (synthetic data) distillation needs only text outputs — but check the provider\'s terms of use.' },
  ],
  recap: ['The student learns from the teacher\'s full output distribution, not just the argmax.', 'Temperature exposes dark knowledge; the T² factor keeps gradients balanced.', 'With APIs the usual route is synthetic-data distillation: teacher generates, student fine-tunes.', 'Distil → quantize → (LoRA per customer) is a common cost-reduction stack.'],
};

LML.addModule({ id: 'customising', num: 5, icon: '🎛️', title: 'Customising models', blurb: 'Choose between prompting, RAG and fine-tuning — and make models smaller and cheaper.', lessons: [L1, L2, L3, L4] });
})();
