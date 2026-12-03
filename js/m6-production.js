/* Module 6 — Production / LLMOps: inference optimisation, routing, observability, serving, drift. */
(function () {
const { h, ui, M, Task, esc } = LML;
const { slider, seg, btn, toggle, callout, stat, table } = ui;
const hdr = (t) => h('div', { class: 'small muted', style: { margin: '10px 0 2px', fontWeight: 600 } }, t);
const fi = x => Math.round(x).toLocaleString('en-US');

/*PURE*/
/* ---- lesson 1 ---- */
const KV_BYTES_PER_TOKEN_8B = 2 * 32 * 8 * 128 * 2; // 2 (K,V) x layers x kv heads x head dim x fp16 bytes
function kvWork(P, N) { // token-forward computations (positions pushed through the network)
  let noCache = 0; for (let t = 1; t <= N; t++) noCache += P + t; // each step re-processes the whole sequence so far (P + t tokens)
  return { noCache, cache: P + N };
}
const BATCH_A = 25, BATCH_B = 0.45; // ms: fixed weight-read cost per decode step + per-sequence cost (illustrative)
function batchStep(B) { return BATCH_A + BATCH_B * B; }
function cacheCost(o) { // o: {prefix, suffix, out, reqs, hit, pin, pout, wm, rm}
  const misses = Math.min(o.reqs, Math.max(1, Math.round(o.reqs * (1 - o.hit)))), hits = o.reqs - misses;
  const none = o.reqs * ((o.prefix + o.suffix) * o.pin + o.out * o.pout) / 1e6;
  const withC = (misses * o.prefix * o.wm * o.pin + hits * o.prefix * o.rm * o.pin + o.reqs * (o.suffix * o.pin + o.out * o.pout)) / 1e6;
  return { none, withC, misses, hits };
}

/* ---- lesson 2: routing ---- */
const R_S = 1, R_L = 15;
const pSmall = d => M.clamp(0.99 - 1.5 * Math.max(0, d - 0.3), 0.05, 0.99);
const pLarge = d => M.clamp(0.995 - 0.22 * d * d, 0.05, 0.995);
function routeQueries() { const r = M.rng(21), Q = []; for (let i = 0; i < 300; i++) { const d = Math.pow(r(), 1.5); Q.push({ d, u: r(), e: M.randn(r) }); } return Q; }
function routeEval(Q, sigma, thr) {
  let ok = 0, cost = 0, big = 0; const rows = Q.map(q => {
    const dh = q.d + sigma * q.e, useBig = dh > thr, correct = q.u < (useBig ? pLarge(q.d) : pSmall(q.d));
    if (correct) ok++; cost += useBig ? R_L : R_S; if (useBig) big++; return { dh, useBig, correct };
  });
  return { acc: ok / Q.length, costFrac: cost / (Q.length * R_L), cost, big, rows };
}

/* ---- lesson 3: traces ---- */
const PRICE_IN = 3, PRICE_OUT = 15; // $ per 1M tokens for the LLM spans
const spanCost = s => (s.kind === 'llm' ? (s.tin * PRICE_IN + s.tout * PRICE_OUT) / 1e6 : s.kind === 'embed' ? s.tin * 0.02 / 1e6 : 0);
const TRACES = [
  { id: 'rag', title: 'RAG request', desc: 'User asks: "How do I rotate my API key?"', spans: [
    { id: 'root', name: 'rag.request', kind: 'chain', depth: 0, start: 0, dur: 2840, status: 'ok', tin: 0, tout: 0, input: '{"question":"How do I rotate my API key?"}', output: '"Go to Settings → API keys → Rotate. The old key stays valid for 24 h. [docs/api-keys.md]"', attrs: { 'user.tier': 'pro', 'env': 'prod' } },
    { id: 'g1', name: 'guardrail.input', kind: 'guard', depth: 1, start: 5, dur: 40, status: 'ok', tin: 0, tout: 0, input: 'question', output: '{"pii":false,"injection":false}', attrs: { 'checks': 'pii, injection, topic' } },
    { id: 'emb', name: 'embed.query', kind: 'embed', depth: 1, start: 50, dur: 120, status: 'ok', tin: 9, tout: 0, input: '"How do I rotate my API key?"', output: 'vector[1024]', attrs: { 'model': 'embed-small', 'dims': 1024 } },
    { id: 'vs', name: 'vector.search', kind: 'retrieval', depth: 1, start: 170, dur: 180, status: 'ok', tin: 0, tout: 0, input: 'vector[1024], top_k=20', output: '20 chunks (best score 0.81)', attrs: { 'index': 'docs-v12', 'top_k': 20, 'filter': 'product=api' } },
    { id: 'rr', name: 'rerank.cross_encoder', kind: 'retrieval', depth: 1, start: 350, dur: 1550, status: 'ok', tin: 0, tout: 0, input: '20 chunks x ~512 tokens + query', output: 'top 4 chunks', attrs: { 'model': 'cross-enc-large', 'device': 'CPU (no GPU in this pod)', 'pairs scored': 20, 'ms / pair': 77 } },
    { id: 'llm', name: 'llm.generate', kind: 'llm', depth: 1, start: 1900, dur: 880, status: 'ok', tin: 2150, tout: 190, input: 'system prompt + 4 chunks + question (2,150 tokens)', output: '"Go to Settings → API keys → Rotate. The old key stays valid for 24 h. [docs/api-keys.md]"', attrs: { 'model': 'large-model', 'temperature': 0.2, 'finish_reason': 'stop', 'ttft_ms': 310 } },
    { id: 'g2', name: 'guardrail.output', kind: 'guard', depth: 1, start: 2785, dur: 50, status: 'ok', tin: 0, tout: 0, input: 'answer', output: '{"groundedness":0.96}', attrs: { 'checks': 'groundedness, pii' } },
  ] },
  { id: 'agent', title: 'Agent run', desc: 'Goal: "Book the cheapest flight to Berlin under 300 EUR and add it to my calendar."', spans: [
    { id: 'root', name: 'agent.run', kind: 'chain', depth: 0, start: 0, dur: 9150, status: 'ok', tin: 0, tout: 0, input: '"Book the cheapest flight to Berlin under 300 EUR and add it to my calendar."', output: '"Booked LH123 for 212 EUR; calendar event created."', attrs: { 'max_steps': 8, 'steps used': 7 } },
    { id: 'l1', name: 'llm.plan', kind: 'llm', depth: 1, start: 20, dur: 900, status: 'ok', tin: 1200, tout: 80, input: 'system + goal + tool schemas', output: 'tool_use: search_flights(dest="BER", max_price=300)', attrs: { 'model': 'large-model', 'step': 1 } },
    { id: 't1', name: 'tool.search_flights', kind: 'tool', depth: 1, start: 930, dur: 3000, status: 'error', tin: 0, tout: 0, input: '{"dest":"BER","max_price":300}', output: 'Error: upstream timeout after 3000 ms', attrs: { 'attempt': 1, 'http.status': 504 } },
    { id: 't2', name: 'tool.search_flights', kind: 'tool', depth: 1, start: 3940, dur: 420, status: 'ok', tin: 0, tout: 0, input: '{"dest":"BER","max_price":300}', output: '[{"id":"LH123","price":212},{"id":"FR9","price":248}]', attrs: { 'attempt': 2, 'http.status': 200 } },
    { id: 'l2', name: 'llm.choose', kind: 'llm', depth: 1, start: 4370, dur: 760, status: 'ok', tin: 1500, tout: 60, input: 'history + search results', output: 'tool_use: book(flight_id="LH123")', attrs: { 'model': 'large-model', 'step': 2 } },
    { id: 't3', name: 'tool.book', kind: 'tool', depth: 1, start: 5140, dur: 380, status: 'ok', tin: 0, tout: 0, input: '{"flight_id":"LH123"}', output: '{"confirmation":"K7F2QX","price":212}', attrs: { 'requires_approval': true, 'approved_by': 'user' } },
    { id: 'l3', name: 'llm.finish', kind: 'llm', depth: 1, start: 5530, dur: 1500, status: 'ok', tin: 1900, tout: 220, input: 'history + booking result', output: 'tool_use: add_calendar(title="Flight LH123", ...)', attrs: { 'model': 'large-model', 'step': 3 } },
    { id: 't4', name: 'tool.add_calendar', kind: 'tool', depth: 1, start: 7040, dur: 150, status: 'ok', tin: 0, tout: 0, input: '{"title":"Flight LH123"}', output: '{"event_id":"ev_881"}', attrs: { 'http.status': 200 } },
    { id: 'l4', name: 'respond.stream', kind: 'chain', depth: 1, start: 7200, dur: 1900, status: 'ok', tin: 0, tout: 0, input: 'final message', output: '"Booked LH123 for 212 EUR; calendar event created."', attrs: { 'note': 'streamed to the user; no extra LLM call' } },
  ] },
  { id: 'fail', title: 'Wrong answer (no errors!)', desc: 'User asks: "What is your refund window?" The bot answers "14 days" — the real policy is 30 days. Every span is green.', spans: [
    { id: 'root', name: 'chat.request', kind: 'chain', depth: 0, start: 0, dur: 1650, status: 'ok', tin: 0, tout: 0, input: '"What is your refund window?"', output: '"You can request a refund within 14 days of purchase. [refund-policy-v1.md]"', attrs: { 'user.feedback': 'thumbs_down', 'user.comment': '"That is wrong, support told me 30 days"' } },
    { id: 'g1', name: 'guardrail.input', kind: 'guard', depth: 1, start: 5, dur: 35, status: 'ok', tin: 0, tout: 0, input: 'question', output: '{"pii":false}', attrs: {} },
    { id: 'emb', name: 'embed.query', kind: 'embed', depth: 1, start: 45, dur: 110, status: 'ok', tin: 7, tout: 0, input: '"What is your refund window?"', output: 'vector[1024]', attrs: { 'model': 'embed-small' } },
    { id: 'vs', name: 'vector.search', kind: 'retrieval', depth: 1, start: 155, dur: 160, status: 'ok', tin: 0, tout: 0, input: 'vector[1024], top_k=3', output: '3 chunks', attrs: { 'index': 'kb-prod', 'index.last_rebuild': '2025-02-03 (148 days ago)', 'hit[0]': 'refund-policy-v1.md · updated 2022-03-14 · score 0.84 · "Refunds within 14 days…"', 'hit[1]': 'shipping-faq.md · updated 2025-01-20 · score 0.61', 'hit[2]': 'terms.md · updated 2024-11-02 · score 0.58', 'corpus.newer_docs_not_in_index': 'refund-policy-v3.md (updated 2025-06-30)' } },
    { id: 'llm', name: 'llm.generate', kind: 'llm', depth: 1, start: 320, dur: 1250, status: 'ok', tin: 1100, tout: 60, input: 'system prompt + 3 chunks + question', output: '"You can request a refund within 14 days of purchase. [refund-policy-v1.md]"', attrs: { 'model': 'large-model', 'temperature': 0, 'faithfulness_vs_context': 'answer is fully supported by the provided context', 'finish_reason': 'stop' } },
    { id: 'g2', name: 'guardrail.output', kind: 'guard', depth: 1, start: 1575, dur: 60, status: 'ok', tin: 0, tout: 0, input: 'answer + context', output: '{"groundedness":0.98}', attrs: { 'note': 'checks the answer against the retrieved context only' } },
  ] },
];
/*ENDPURE*/

/*PURE2*/
/* ---- lesson 4: serving ---- */
const MODELS = { '8B': { params: 8, layers: 32, kvHeads: 8, headDim: 128 }, '70B': { params: 70, layers: 80, kvHeads: 8, headDim: 128 } };
function gpuMem(m, wBits, kvBits, ctx, conc) {
  const w = m.params * wBits / 8, kv = 2 * m.layers * m.kvHeads * m.headDim * kvBits / 8 * ctx * conc / 1e9, over = 2 + 0.05 * (w + kv);
  return { w, kv, over, total: w + kv + over };
}
function breakEven(o) { // o: {rate, gpus, ops, price, tps, util}
  const selfMonthly = o.gpus * o.rate * 730 + o.ops, capM = o.gpus * o.tps * o.util * 2.63e6 / 1e6;
  return { selfMonthly, capM, breakM: selfMonthly / o.price };
}

/* ---- lesson 5: drift ---- */
const DAYS = 60, BASE = 20, NS = 40;
function driftData(seed, onset, shift) {
  const r = M.rng(seed), X = [], q = [];
  for (let t = 0; t < DAYS; t++) {
    const mu = (t >= onset ? shift : 0) + 0.06 * Math.sin(2 * Math.PI * t / 7), row = [];
    for (let k = 0; k < NS; k++) row.push(mu + M.randn(r)); X.push(row);
    const ramp = t >= onset ? Math.min(1, (t - onset + 1) / 6) : 0; q.push(0.9 - 0.14 * ramp * Math.min(1, shift / 0.5) + 0.012 * M.randn(r));
  }
  return { X, q, onset };
}
function driftDetect(D, mode, win, thr) {
  const { X, onset } = D, m = X.map(r => M.mean(r)), base = m.slice(0, BASE), mu0 = M.mean(base), sd0 = Math.sqrt(M.mean(base.map(v => (v - mu0) ** 2)) * BASE / (BASE - 1));
  const bs = [].concat(...X.slice(0, BASE)).sort((a, b) => a - b), edges = []; for (let i = 1; i < 10; i++) edges.push(bs[Math.floor(bs.length * i / 10)]);
  const sc = [], al = [];
  for (let t = 0; t < DAYS; t++) {
    if (t < win - 1) { sc.push(0); al.push(false); continue; }
    let s;
    if (mode === 'z') s = Math.abs(M.mean(m.slice(t - win + 1, t + 1)) - mu0) / (sd0 / Math.sqrt(win));
    else { const xs = [].concat(...X.slice(t - win + 1, t + 1)), c = Array(10).fill(0); xs.forEach(v => { let b = 0; while (b < 9 && v > edges[b]) b++; c[b]++; }); s = 0; for (let b = 0; b < 10; b++) { const a = Math.max(c[b] / xs.length, 1e-4); s += (a - 0.1) * Math.log(a / 0.1); } }
    sc.push(s); al.push(t >= BASE && s > thr);
  }
  let det = -1, fa = 0; for (let t = BASE; t < DAYS; t++) if (al[t]) { if (t < onset) fa++; else if (det < 0) det = t; }
  return { m, mu0, sd0, sc, al, det, delay: det < 0 ? null : det - onset, fa };
}
/*ENDPURE2*/

/* ===================================================== LESSON 1 */
const L1 = {
  id: 'inference-opt', title: 'Inference optimisation', tagline: 'KV cache, batching, prompt caching and streaming: where latency and money actually go.', time: '30 min',
  learn: `<p>An LLM generates text one token at a time. A request has two phases: <b>prefill</b> (process the whole prompt in parallel — compute-bound, sets the time to first token) and <b>decode</b> (emit tokens one by one — memory-bandwidth-bound, since every step must read all the weights). Most production tricks attack one of these.</p>
<ul>
<li><b>KV cache.</b> Attention needs the Keys and Values of every earlier token. Without a cache you would recompute them for the whole sequence at <i>every</i> step (quadratic work). Instead each layer stores K and V for past tokens and only computes the new token. This is always on in real serving; its cost is memory (≈130 KB per token for an 8B model), which is what ultimately limits context length and concurrency.</li>
<li><b>Batching.</b> Reading the weights once and serving 32 sequences costs barely more than serving one, so throughput rises almost linearly with batch size while each request gets a bit slower. <i>Continuous batching</i> (vLLM, TGI) lets requests join and leave a running batch every step, so the GPU never idles waiting for the slowest request.</li>
<li><b>Prompt caching.</b> If many requests share a long identical <i>prefix</i> (system prompt, tool schemas, a big document) the provider can keep its KV state. Anthropic-style pricing: writing the cache costs about <b>1.25×</b> the normal input price, reading it about <b>0.1×</b> (some newer models are cheaper still, so check current pricing), with a short time-to-live. So put stable content <i>first</i> and variable content (user message) <i>last</i>; any change in the prefix invalidates what follows.</li>
<li><b>Streaming.</b> Total generation time is fixed, but sending tokens as they are produced makes the first words appear after the TTFT (time to first token) instead of after the full response. For chat UX this is the single cheapest win.</li>
<li><b>Others:</b> speculative decoding (a small draft model proposes tokens, the big model verifies several at once), quantization (previous module), shorter outputs (output tokens are 3–5× pricier and sequential), and choosing a smaller model (next lesson).</li>
</ul>`,
  example: `<p><b>Prompt caching, by hand.</b> Your assistant sends a 6,000-token prefix (instructions + docs) on each of 2,000 requests, plus 300 new tokens per request. Input price $3 per 1M tokens.</p>
<pre>No cache : 2,000 × 6,300 tokens × $3/M            = $37.80
Prefix   : write once  6,000 × 1.25 × $3/M          = $0.0225
           1,999 reads 1,999 × 6,000 × 0.1 × $3/M   = $3.5982
Suffix   : 2,000 × 300 × $3/M                       = $1.80
With cache total (input)                           ≈ $5.42   (−86%)</pre>
<p>It pays off from the <b>second</b> request: one write at 1.25× plus one read at 0.1× = 1.35× versus 2× without caching. If your prefix changes on every request (e.g. a timestamp at the top!) you pay the 25% write premium every time and never get a read — caching makes things <i>worse</i>.</p>`,
  uses: [
    ['Chat assistants', 'Stream tokens so the answer starts in under a second; cache the long system prompt and tool list.'],
    ['Document Q&amp;A', 'Cache the big document once, then ask 50 questions about it at ~10% of the input price.'],
    ['Batch jobs', 'Offline classification of millions of items: huge batches maximise throughput; latency does not matter.'],
    ['Agent loops', 'Each agent step re-sends the growing history — the prefix is identical, so caching cuts cost and latency dramatically.'],
  ],
  play: {
    title: 'Four levers on inference',
    desc: 'Explore the tabs. <b>KV cache:</b> raise output length and watch the no-cache work explode. <b>Batching:</b> drag the batch size — throughput climbs while per-request latency creeps up (illustrative model, constants shown). <b>Prompt caching:</b> set hit rate to 0% and see caching cost <i>more</i> than none. <b>Streaming:</b> press Replay and compare when the user first sees text.',
    mount(el) {
      ui.tabs(el, [
        { id: 'kv', label: 'KV cache', mount(p) {
          const s = { P: 200, N: 300 }; const c = ui.canvas(p, 220); const out = h('div', { class: 'row' });
          const sP = stat('No-cache forwards', ''), sC = stat('With cache', ''), sR = stat('Work saved', ''), sM = stat('KV memory (8B)', ''); out.append(sP, sC, sR, sM);
          p.append(slider('Prompt tokens', { min: 0, max: 2000, step: 50, value: s.P, fmt: x => String(x), onInput: x => { s.P = x; draw(); } }), slider('Output tokens', { min: 1, max: 1000, step: 1, value: s.N, fmt: x => String(x), onInput: x => { s.N = x; draw(); } }), out);
          p.append(callout('Each point on the chart is a decode step. <b>Without a cache</b> step t must push the whole sequence (prompt + t tokens) through the network again; <b>with a cache</b> it pushes exactly one new token. "Forwards" = token positions processed, the part that costs FLOPs.'));
          function draw() {
            const T = ui.theme(); ui.clear(c); const w = kvWork(s.P, s.N);
            const pts = []; for (let t = 1; t <= s.N; t += Math.max(1, Math.floor(s.N / 120))) pts.push([t, s.P + t]);
            ui.plot(c.g, { x: 0, y: 0, w: c.w, h: 220, xmin: 0, xmax: s.N, ymin: 0, ymax: s.P + s.N, xlabel: 'decode step', ylabel: 'tokens processed this step', series: [{ pts, color: T.bad }, { pts: [[1, 1], [s.N, 1]], color: T.good, width: 3 }] });
            c.g.fillStyle = T.bad; c.g.font = '12px system-ui,sans-serif'; c.g.fillText('no cache', 60, 30); c.g.fillStyle = T.good; c.g.fillText('with KV cache (1 per step)', 60, 46);
            sP.set(fi(w.noCache)); sC.set(fi(w.cache)); sR.set((w.noCache / w.cache).toFixed(0) + '×'); sM.set(((s.P + s.N) * KV_BYTES_PER_TOKEN_8B / 1e6).toFixed(0) + ' MB');
          }
          c.redraw = draw; draw();
        } },
        { id: 'batch', label: 'Batching', mount(p) {
          const s = { B: 8, N: 200 }; const c = ui.canvas(p, 260); const out = h('div', { class: 'row' });
          const sT = stat('System throughput', ''), sL = stat('Per-request time', ''), sS = stat('Step time', ''); out.append(sT, sL, sS);
          p.append(slider('Batch size', { min: 1, max: 128, step: 1, value: s.B, onInput: x => { s.B = x; draw(); } }), slider('Output tokens / request', { min: 20, max: 1000, step: 10, value: s.N, onInput: x => { s.N = x; draw(); } }), out);
          p.append(callout(`Illustrative model: one decode step takes <code>${BATCH_A} ms + ${BATCH_B} ms × batch</code> — a fixed cost to stream the weights from memory plus a small per-sequence cost. Real numbers vary by GPU and model, but the shape (throughput ↑, latency ↑ slowly) is what you see in production.`));
          function draw() {
            const T = ui.theme(), g = c.g; ui.clear(c);
            const th = [], lat = []; for (let b = 1; b <= 128; b++) { th.push([b, b * 1000 / batchStep(b)]); lat.push([b, s.N * batchStep(b) / 1000]); }
            const a = ui.plot(g, { x: 0, y: 0, w: c.w, h: 130, xmin: 1, xmax: 128, ymin: 0, ymax: 2000, ylabel: 'tokens/s (system)', series: [{ pts: th, color: T.good }], dots: [{ x: s.B, y: s.B * 1000 / batchStep(s.B), r: 5, color: T.accent }] });
            ui.plot(g, { x: 0, y: 130, w: c.w, h: 130, xmin: 1, xmax: 128, ymin: 0, ymax: Math.max(5, s.N * batchStep(128) / 1000), xlabel: 'batch size', ylabel: 'sec / request', series: [{ pts: lat, color: T.bad }], dots: [{ x: s.B, y: s.N * batchStep(s.B) / 1000, r: 5, color: T.accent }] });
            sT.set(fi(s.B * 1000 / batchStep(s.B)) + ' tok/s'); sL.set((s.N * batchStep(s.B) / 1000).toFixed(1) + ' s'); sS.set(batchStep(s.B).toFixed(0) + ' ms');
          }
          c.redraw = draw; draw();
        } },
        { id: 'cache', label: 'Prompt caching', mount(p) {
          const s = { prefix: 6000, suffix: 300, out: 400, reqs: 2000, hit: 0.95, pin: 3, pout: 15, wm: 1.25, rm: 0.1 };
          const out = h('div');
          const sl = (l, k, a, b, st, fmt) => slider(l, { min: a, max: b, step: st, value: s[k], fmt, onInput: x => { s[k] = x; upd(); } });
          p.append(sl('Cached prefix tokens', 'prefix', 0, 50000, 500, x => fi(x)), sl('New tokens / request', 'suffix', 0, 5000, 50, x => fi(x)), sl('Output tokens / request', 'out', 0, 4000, 50, x => fi(x)), sl('Requests', 'reqs', 1, 20000, 1, x => fi(x)),
            sl('Cache hit rate', 'hit', 0, 1, 0.01, x => (x * 100).toFixed(0) + '%'), sl('Input $ / 1M tokens', 'pin', 0.25, 15, 0.25, x => '$' + x.toFixed(2)), sl('Output $ / 1M tokens', 'pout', 1, 75, 1, x => '$' + x), out);
          const bars = ui.bars(p, ['No caching', 'With caching'], { fmt: x => M.money(x) });
          function upd() {
            const r = cacheCost(s); out.innerHTML = '';
            out.append(h('div', { class: 'row' }, stat('Cost, no cache', M.money(r.none)), stat('Cost, cached', M.money(r.withC)), stat('Savings', ((1 - r.withC / Math.max(r.none, 1e-9)) * 100).toFixed(0) + '%'), stat('Cache writes / reads', fi(r.misses) + ' / ' + fi(r.hits))));
            bars([r.none, r.withC], { max: Math.max(r.none, r.withC, 1e-9), colors: ['', r.withC > r.none ? ui.theme().bad : ui.theme().good] });
            if (r.withC > r.none) out.append(callout('Caching is <b>more expensive</b> here: too few hits to repay the 25% write premium. Stabilise the prefix or skip caching.', 'warn'));
          }
          upd();
          p.append(h('div', { class: 'small muted' }, 'Pricing assumed: cache write 1.25× and cache read 0.1× of the input price (typical for Anthropic prompt caching); a miss re-writes the cache.'));
        } },
        { id: 'stream', label: 'Streaming', mount(p) {
          const s = { ttft: 700, tps: 40, n: 160 }; let stop = null;
          const words = ('Inference optimisation is mostly about moving fewer bytes and doing less repeated work: cache what you can, batch what you must, and show the user something as soon as you have it. ').repeat(8).split(' ');
          const A = h('div', { class: 'callout', style: { minHeight: '90px', whiteSpace: 'pre-wrap' } }), B = h('div', { class: 'callout good', style: { minHeight: '90px' } });
          const tm = h('div', { class: 'small muted' });
          p.append(slider('TTFT (time to first token)', { min: 100, max: 3000, step: 50, value: s.ttft, fmt: x => x + ' ms', onInput: x => { s.ttft = x; } }), slider('Generation speed', { min: 10, max: 150, step: 5, value: s.tps, fmt: x => x + ' tok/s', onInput: x => { s.tps = x; } }), slider('Output tokens', { min: 20, max: 400, step: 10, value: s.n, onInput: x => { s.n = x; } }),
            h('div', { class: 'row' }, btn('▶ Replay', replay)), hdr('Without streaming — the user stares at a spinner'), A, hdr('With streaming — text appears as it is generated'), B, tm);
          function replay() {
            if (stop) stop(); const t0 = performance.now(), total = s.ttft + s.n / s.tps * 1000;
            stop = ui.raf(() => {
              const t = performance.now() - t0, k = Math.floor(Math.max(0, (t - s.ttft) / 1000 * s.tps));
              A.textContent = t < total ? '⏳ waiting… ' + (t / 1000).toFixed(1) + ' s' : words.slice(0, s.n).join(' ');
              B.textContent = t < s.ttft ? '⏳ ' + (t / 1000).toFixed(1) + ' s' : words.slice(0, Math.min(s.n, k)).join(' ') + (k < s.n ? ' ▍' : '');
              tm.textContent = `First visible text: streaming ${(s.ttft / 1000).toFixed(1)} s vs ${(total / 1000).toFixed(1)} s without. Total time is identical (${(total / 1000).toFixed(1)} s) — streaming only changes when the user starts reading.`;
              return t < total + 100;
            });
          }
          replay();
        } },
      ]);
    },
  },
  tasks: [{
    title: 'Price a cached prefix',
    desc: 'Your app sends the same <b>6,000-token</b> prefix with each of <b>10,000 requests</b>. Input price is <b>$3 per 1M tokens</b>; cache writes cost <b>1.25×</b> the input price and cache reads <b>0.1×</b>. The cache is written once by the first request and every other request hits it. Counting <b>only the prefix tokens</b> (ignore suffix and output), what does the prefix cost <i>with</i> caching, in dollars? (Without caching it would be $180.)',
    hint: 'One write: 6,000 × 1.25 × $3/M. Then 9,999 reads: 9,999 × 6,000 × 0.1 × $3/M. Add them.',
    mount(el, { complete }) {
      Task.numeric(el, { q: 'Prefix cost with caching ($):', answer: 18.02, tol: 1, unit: '$', why: 'Write: $0.0225. Reads: 9,999 × 6,000 × 0.1 × $3/1M = $17.998. Total ≈ $18.02 — a 90% saving on the prefix.', hint: 'Do not forget the single write at 1.25×; reads are 9,999 × 600 effective tokens each.' }, complete);
    },
  }],
  quiz: [
    { q: 'Why does the KV cache make decoding faster?', o: ['It compresses the weights', 'It avoids recomputing keys/values for all earlier tokens at every step', 'It lets the model skip layers', 'It reduces the vocabulary'], a: 1, why: 'Without it each step reprocesses the whole sequence; with it each step processes one new token.' },
    { q: 'Where should the user\'s changing question go in a prompt, to benefit from prompt caching?', o: ['At the very start', 'After the stable, shared prefix', 'Anywhere; order does not matter', 'Inside the system prompt'], a: 1, why: 'Caching matches an exact prefix; anything varying early invalidates everything after it.' },
    { q: 'Increasing batch size on a GPU server typically…', o: ['Raises total throughput but slightly raises each request\'s latency', 'Lowers throughput and latency', 'Only changes cost, not speed', 'Makes outputs more random'], a: 0, why: 'You amortise weight reads over more sequences; each step takes a little longer.' },
  ],
  recap: ['Prefill is compute-bound (TTFT); decode is memory-bound (tokens/s).', 'KV cache trades memory for avoiding quadratic recomputation; it limits context × concurrency.', 'Batching ↑ throughput, ↑ per-request latency; continuous batching keeps GPUs busy.', 'Prompt caching: stable prefix first; write 1.25×, read 0.1×; pays off from the second reuse.', 'Stream responses — it changes perceived latency for free.'],
};

/* ===================================================== LESSON 2 */
const L2 = {
  id: 'routing', title: 'Cost & latency: model routing', tagline: 'Send easy queries to a cheap model and only the hard ones to the expensive one.', time: '25 min',
  learn: `<p>Frontier models cost 10–50× more per token than small ones and answer slower. But <b>most traffic is easy</b>: FAQ lookups, short classifications, rewrites. A small model gets those right too. <b>Routing</b> sends each request to the cheapest model likely to answer it well.</p>
<p>Common patterns:</p>
<ul>
<li><b>Router in front:</b> a cheap classifier (rules, embeddings, or a small LLM) predicts difficulty or task type and picks a model. Adds a few ms, costs almost nothing.</li>
<li><b>Cascade:</b> try the small model first; escalate when a confidence signal says "unsure" (low logprob, failed validation, the model said it cannot answer). Costs extra latency on escalated requests, because you paid for the small attempt too.</li>
<li><b>Static split:</b> different features use different models (autocomplete → small, deep analysis → large).</li>
</ul>
<p>The router is itself an imperfect model. It predicts difficulty with <b>noise</b>: some hard queries look easy (they go to the small model and fail) and some easy ones look hard (they waste money). The better the router, the closer you get to the ideal — high accuracy at a fraction of the cost. Always measure on a labelled eval set, and track the <b>cost-accuracy frontier</b>: each threshold gives one (cost, accuracy) point.</p>
<p>Also consider <b>latency</b>, not only price: a small model might answer in 300 ms versus 2 s, which matters for interactive UX. And remember hidden costs: a router needs monitoring (traffic mix changes — see drift) and a fallback when it is wrong.</p>
<p>The playground simulates 300 queries with a hidden difficulty <code>d</code> ∈ [0,1]. The small model is accurate on easy queries and degrades past <code>d≈0.3</code>; the large model stays strong. The router sees a noisy estimate <code>d + N(0,σ)</code> and sends the query to the large model if the estimate exceeds the threshold.</p>`,
  example: `<p><b>Cost arithmetic.</b> Small = 1 unit per query, large = 15 units. 100,000 queries.</p>
<pre>All large : 100,000 × 15            = 1,500,000 units (100%)
Router sends 35% to large:
            35,000×15 + 65,000×1    =   590,000 units (39%)
Accuracy: all-large 96.7%  →  routed ≈ 93%  (−3.7 points for −61% cost)</pre>
<p>Is a 3.7-point drop acceptable? It depends: for a support chatbot with human escalation, probably yes; for medical or legal answers, probably not. The point of the frontier chart is to make that trade-off explicit and measurable rather than a gut feeling.</p>`,
  uses: [
    ['Customer-support bots', 'FAQ-like questions go to a small model; ambiguous, multi-step or angry-customer cases escalate to a large one.'],
    ['Coding assistants', 'Autocomplete uses a tiny fast model; "refactor this module" uses a frontier model.'],
    ['LLM gateways', 'Gateways pick the model per request based on task tags, budget and current provider latency/outages.'],
    ['Cascades with verification', 'Run the cheap model, validate the JSON/tests, and escalate only on failure.'],
  ],
  play: {
    title: 'Route 300 queries',
    desc: 'Each dot is a query: x = true difficulty, y = what the router <i>thinks</i> (true + noise). Dots above the line go to the large model. Green = answered correctly, red ring = wrong. Try: (1) σ = 0 — a perfect router, then raise σ and watch accuracy fall at the same cost; (2) slide the threshold to trace the frontier; (3) find a setting that beats "all large" on cost while staying within ~4 points of its accuracy.',
    mount(el) {
      const s = { sigma: 0.3, thr: 0.5 }, Q = routeQueries();
      const c1 = ui.canvas(el, 250), c2 = ui.canvas(el, 220);
      const stats = h('div'); const tbl = h('div');
      el.prepend(slider('Router noise σ', { min: 0, max: 0.5, step: 0.01, value: s.sigma, fmt: x => x.toFixed(2), onInput: x => { s.sigma = x; draw(); } }), slider('Threshold (send to large above)', { min: 0, max: 1, step: 0.01, value: s.thr, fmt: x => x.toFixed(2), onInput: x => { s.thr = x; draw(); } }));
      el.append(stats, tbl);
      function draw() {
        const T = ui.theme(), g1 = c1.g; ui.clear(c1); ui.clear(c2);
        const r = routeEval(Q, s.sigma, s.thr);
        const geo = ui.plot(g1, { x: 0, y: 0, w: c1.w, h: 250, xmin: 0, xmax: 1, ymin: -0.5, ymax: 1.5, xlabel: 'true difficulty', ylabel: 'router estimate', series: [{ pts: [[0, s.thr], [1, s.thr]], color: T.warn, dash: [6, 4] }] });
        g1.save(); g1.beginPath(); g1.rect(geo.bx, geo.by, geo.bw, geo.bh); g1.clip();
        Q.forEach((q, i) => { const row = r.rows[i]; g1.beginPath(); g1.arc(geo.X(q.d), geo.Y(row.dh), row.useBig ? 3.6 : 2.6, 0, 7); if (row.correct) { g1.fillStyle = row.useBig ? T.accent : T.good; g1.globalAlpha = .75; g1.fill(); g1.globalAlpha = 1; } else { g1.strokeStyle = T.bad; g1.lineWidth = 1.6; g1.stroke(); } });
        g1.restore(); g1.fillStyle = T.muted; g1.font = '11px system-ui,sans-serif'; g1.textAlign = 'left'; g1.fillText('green = small model right · blue = large model right · red ring = wrong', geo.bx + 6, geo.by + 12);
        const front = []; for (let t = 0; t <= 1.0001; t += 0.02) { const e = routeEval(Q, s.sigma, t); front.push([e.costFrac * 100, e.acc * 100]); }
        front.sort((a, b) => a[0] - b[0]);
        const sm = routeEval(Q, 0, 9), lg = routeEval(Q, 0, -9);
        const g2 = ui.plot(c2.g, { x: 0, y: 0, w: c2.w, h: 220, xmin: 0, xmax: 100, ymin: 60, ymax: 100, xlabel: 'cost (% of all-large)', ylabel: 'accuracy %', series: [{ pts: front, color: T.muted, width: 1.5 }], dots: [{ x: sm.costFrac * 100, y: sm.acc * 100, color: T.warn, r: 6 }, { x: lg.costFrac * 100, y: lg.acc * 100, color: T.accent2, r: 6 }, { x: r.costFrac * 100, y: r.acc * 100, color: T.good, r: 7 }] });
        c2.g.fillStyle = T.muted; c2.g.font = '11px system-ui,sans-serif'; c2.g.textAlign = 'left';
        c2.g.fillText('all small', g2.X(sm.costFrac * 100) + 8, g2.Y(sm.acc * 100) + 4); c2.g.fillText('all large', g2.X(lg.costFrac * 100) - 52, g2.Y(lg.acc * 100) + 16); c2.g.fillText('your router', g2.X(r.costFrac * 100) + 10, g2.Y(r.acc * 100) - 8);
        tbl.innerHTML = ''; tbl.append(table(['Strategy', 'Accuracy', 'Cost (units)', 'Cost vs all-large', 'Sent to large'], [['All small', M.pct(sm.acc, 1), fi(sm.cost), M.pct(sm.costFrac, 0), '0%'], ['All large', M.pct(lg.acc, 1), fi(lg.cost), '100%', '100%'], ['<b>Your router</b>', '<b>' + M.pct(r.acc, 1) + '</b>', fi(r.cost), M.pct(r.costFrac, 0), M.pct(r.big / Q.length, 0)]]));
      }
      c1.redraw = c2.redraw = draw; draw();
    },
  },
  tasks: [{
    title: 'Hit 92% accuracy at ≤ 40% of the all-large cost',
    desc: 'Tune the router (noise σ models router quality — a better classifier means lower σ) and the threshold so that accuracy is <b>≥ 92%</b> while cost is <b>≤ 40%</b> of sending everything to the large model (300 queries, small = 1 unit, large = 15 units).',
    hint: 'With σ = 0.30 there is no good threshold. Improve the router first (σ ≈ 0.1), then look for a threshold around 0.5–0.6: too low wastes money, too high lets hard queries fail.',
    mount(el, { complete }) {
      const s = { sigma: 0.3, thr: 0.5 }, Q = routeQueries(); let done = false; const out = h('div');
      el.append(slider('Router noise σ', { min: 0, max: 0.5, step: 0.01, value: s.sigma, fmt: x => x.toFixed(2), onInput: x => { s.sigma = x; upd(); } }), slider('Threshold', { min: 0, max: 1, step: 0.01, value: s.thr, fmt: x => x.toFixed(2), onInput: x => { s.thr = x; upd(); } }), out);
      function upd() {
        const r = routeEval(Q, s.sigma, s.thr), okA = r.acc >= 0.92, okC = r.costFrac <= 0.4; out.innerHTML = '';
        out.append(h('div', { class: 'row' }, stat('Accuracy', M.pct(r.acc, 1) + (okA ? ' ✓' : ' (need ≥ 92%)')), stat('Cost vs all-large', M.pct(r.costFrac, 1) + (okC ? ' ✓' : ' (need ≤ 40%)'))));
        if (okA && okC && !done) { done = true; out.append(callout('Goal met: a decent router + a well-placed threshold keeps quality while cutting cost by more than half.', 'good')); complete(); }
      }
      upd();
    },
  }],
  quiz: [
    { q: 'A cascade tries the small model first and escalates on low confidence. Its main extra cost is…', o: ['Training a router', 'Paying for the small attempt plus the large call on escalated requests (more latency)', 'Higher token prices', 'Needing two API keys'], a: 1, why: 'Escalated requests pay for both calls and wait for both.' },
    { q: 'Your router gets noisier (σ ↑) at the same threshold. What happens?', o: ['Accuracy and cost both improve', 'Some hard queries are sent to the small model (wrong) and some easy ones to the large (waste)', 'Nothing; threshold decides everything', 'The small model gets better'], a: 1, why: 'Misrouted queries either fail or burn money; the frontier shifts outward.' },
    { q: 'What should decide the operating point on the cost–accuracy frontier?', o: ['The cheapest option always', 'Your product\'s tolerance for errors, measured on an eval set', 'The model vendor', 'Average prompt length'], a: 1, why: 'Acceptable error depends on the use case; measure it rather than guess.' },
  ],
  recap: ['Most traffic is easy — don\'t pay frontier prices for it.', 'Router in front or cascade; the router is a noisy model and needs evals and monitoring.', 'Plot the cost–accuracy frontier and pick the operating point deliberately.', 'Also route for latency and availability (fallback providers).'],
};

/* ===================================================== LESSON 3 */
const KIND_COL = { llm: 0, tool: 2, retrieval: 1, embed: 4, guard: 5, chain: 3 };
function traceView(p, tr) {
  const total = tr.spans[0].dur; let sel = null; const rows = [];
  const detail = h('div', { class: 'callout', style: { minHeight: '60px' } }, 'Click a span to inspect its input, output and attributes.');
  const sum = h('div', { class: 'row' });
  const tokens = tr.spans.reduce((a, s) => a + s.tin + s.tout, 0), cost = tr.spans.reduce((a, s) => a + spanCost(s), 0), errs = tr.spans.filter(s => s.status === 'error').length;
  sum.append(stat('Total latency', (total / 1000).toFixed(2) + ' s'), stat('Spans', tr.spans.length), stat('Tokens', fi(tokens)), stat('Cost', '$' + cost.toFixed(4)), stat('Errors', errs));
  p.append(h('div', { class: 'small muted', html: tr.desc }), sum);
  const T = ui.theme();
  const wf = h('div', { style: { margin: '8px 0' } });
  tr.spans.forEach(s => {
    const col = s.status === 'error' ? T.bad : T.cat[KIND_COL[s.kind] || 0];
    const bar = h('div', { style: { position: 'absolute', left: (s.start / total * 100) + '%', width: Math.max(0.8, s.dur / total * 100) + '%', top: '3px', bottom: '3px', background: col, borderRadius: '4px', opacity: s.depth ? 1 : .35 } });
    const row = h('div', { style: { display: 'grid', gridTemplateColumns: '170px 1fr 70px', gap: '8px', alignItems: 'center', cursor: 'pointer', padding: '1px 4px', borderRadius: '6px', border: '1px solid transparent' }, onclick: () => pick(s, row) },
      h('div', { style: { paddingLeft: (s.depth * 12) + 'px', fontSize: '.82rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }, title: s.name }, s.name),
      h('div', { style: { position: 'relative', height: '22px', background: T.panel2, borderRadius: '4px' } }, bar),
      h('div', { class: 'small muted', style: { textAlign: 'right' } }, s.dur + ' ms'));
    rows.push(row); wf.append(row);
  });
  function pick(s, row) {
    rows.forEach(r => { r.style.borderColor = 'transparent'; }); row.style.borderColor = ui.theme().accent; sel = s;
    const attrs = Object.entries(s.attrs || {}).map(([k, v]) => `<tr><td><code>${esc(k)}</code></td><td>${esc(String(v))}</td></tr>`).join('');
    detail.innerHTML = `<b>${esc(s.name)}</b> <span class="chip">${s.kind}</span> <span class="chip" style="color:${s.status === 'ok' ? 'var(--good)' : 'var(--bad)'}">${s.status}</span><br>
<span class="small">start ${s.start} ms · duration ${s.dur} ms${s.tin || s.tout ? ` · tokens in/out ${fi(s.tin)}/${fi(s.tout)}` : ''}${spanCost(s) ? ` · cost $${spanCost(s).toFixed(5)}` : ''}</span>
<div class="small" style="margin-top:6px"><b>input</b></div><pre style="margin:2px 0 6px">${esc(s.input)}</pre><div class="small"><b>output</b></div><pre style="margin:2px 0 6px">${esc(s.output)}</pre>
${attrs ? `<div class="small"><b>attributes</b></div><table><tbody>${attrs}</tbody></table>` : ''}`;
  }
  p.append(wf, detail);
}
const L3 = {
  id: 'observability', title: 'Observability & tracing', tagline: 'When the answer is wrong and nothing threw an exception, traces are how you find out why.', time: '25 min',
  learn: `<p>Traditional services fail loudly: exceptions, 500s, timeouts. LLM applications often fail <i>silently</i> — the request succeeds, latency is normal, and the answer is simply wrong. You cannot debug that from logs of "request received / response sent". You need <b>traces</b>.</p>
<p>A <b>trace</b> is the full record of one request, made of nested <b>spans</b> — one per step: guardrail, embedding call, vector search, reranker, each LLM call, each tool call. Each span records start and duration, status, <b>inputs and outputs</b> (the actual prompt and completion), token counts, cost and attributes (model, index version, retrieved document ids). This is the same model as distributed tracing (OpenTelemetry); LLM tools (Langfuse, LangSmith, Arize Phoenix, Helicone, or plain OpenTelemetry with the GenAI semantic conventions) add the prompt/response and token fields.</p>
<p>What to capture and why:</p>
<ul>
<li><b>Latency per span</b> — in RAG pipelines the LLM is often <i>not</i> the slowest step; a CPU reranker or a cold vector index frequently is.</li>
<li><b>Tokens &amp; cost per span</b> — find the agent step that re-sends 30k tokens of history every turn.</li>
<li><b>Retrieved documents with ids, versions and scores</b> — most "hallucinations" in RAG are retrieval failures: wrong, stale or missing context.</li>
<li><b>Prompt and model versions</b> — so you can correlate a quality drop with a deployment.</li>
<li><b>User feedback</b> (thumbs, edits, escalations) attached to the trace — your best source of eval cases.</li>
</ul>
<p>Debugging recipe: start from a bad trace, walk the spans in order, and ask at each step <i>"was the input good, and was the output right given that input?"</i> The first step where good input produced a bad output — or where the input was already wrong — is the root cause. Mind privacy: traces contain user data, so redact PII and set retention limits (see Module 7).</p>`,
  example: `<p><b>A silent failure.</b> A user complains: "your bot says refunds take 14 days; it's 30". Walk the trace:</p>
<ol>
<li><code>guardrail.input</code> — fine. <code>embed.query</code> — fine.</li>
<li><code>vector.search</code> returned <code>refund-policy-v1.md</code> (updated 2022) as the top hit.</li>
<li><code>llm.generate</code> — the model quoted the context <b>faithfully</b>. Output guardrail: groundedness 0.98, pass.</li>
</ol>
<p>The LLM did nothing wrong — it was given wrong input. Root cause: the search index is stale (the v3 policy was never indexed). The fix is in the ingestion pipeline (rebuild on document change), not in the prompt. Without the trace you would have spent a week tweaking the prompt. The playground has this exact trace as the third tab.</p>`,
  uses: [
    ['Debugging RAG', 'See exactly which chunks were retrieved, with scores, before the model answered.'],
    ['Cost control', 'Spot the agent step or prompt that burns most tokens and optimise it.'],
    ['Regression hunting', 'Compare traces before/after a prompt or model change for the same input.'],
    ['Building eval sets', 'Turn thumbs-down traces into test cases that stop the bug from returning.'],
  ],
  play: {
    title: 'Trace explorer',
    desc: 'Three authored traces. Click any span to see its input, output and attributes. Try: in the RAG trace find which span takes the most time and <i>why</i> (see its attributes). In the third trace every span is green — find where the wrong answer actually came from.',
    mount(el) { ui.tabs(el, TRACES.map(tr => ({ id: tr.id, label: tr.title, mount(p) { traceView(p, tr); } }))); el.append(h('div', { class: 'small muted', html: `LLM span cost = tokens × ($${PRICE_IN}/M input, $${PRICE_OUT}/M output); embeddings $0.02/M.` })); },
  },
  tasks: [
    { title: 'Latency hunt (RAG trace)', desc: 'In the <b>RAG request</b> trace, which single child span contributes the most to end-to-end latency?', hint: 'Compare durations in the waterfall; the answer might not be the LLM.',
      mount(el, { complete }) { const sp = TRACES[0].spans.slice(1); const best = sp.reduce((a, b) => (b.dur > a.dur ? b : a)); Task.multi(el, { q: 'Select the one span that dominates latency:', options: sp.map(s => esc(s.name) + ' <span class="muted">(' + s.kind + ')</span>'), correct: [sp.indexOf(best)], why: 'The cross-encoder reranker takes 1.55 s of 2.84 s — it runs on CPU (see its attributes). Moving it to GPU or reranking fewer candidates would help more than a faster LLM.' }, complete); } },
    { title: 'Root cause (silent failure)', desc: 'In the <b>Wrong answer</b> trace nothing errored, but the bot gave the outdated refund window. Which span is the <b>root cause</b>? Open the span details to find out.', hint: 'The LLM span says its answer is fully supported by its context. Where did that context come from, and how fresh was it?',
      mount(el, { complete }) { const sp = TRACES[2].spans.slice(1); const idx = sp.findIndex(s => s.id === 'vs'); Task.multi(el, { q: 'Select the root-cause span:', options: sp.map(s => esc(s.name)), correct: [idx], why: 'vector.search returned a 2022 policy from an index last rebuilt 148 days ago; the newer document was never indexed. The model and the guardrail behaved correctly given that context.' }, complete); } },
    { title: 'Agent run cost', desc: 'In the <b>Agent run</b> trace, what is the total cost of all LLM spans in dollars? Use the token counts in the span details ($3/M input, $15/M output).', hint: 'Sum input and output tokens over the llm.* spans separately, then price each.',
      mount(el, { complete }) { const cost = TRACES[1].spans.reduce((a, s) => a + spanCost(s), 0); Task.numeric(el, { q: 'Total LLM cost ($):', answer: cost, tolRel: 0.03, unit: '$', why: 'Input 1,200+1,500+1,900 = 4,600 tokens × $3/M = $0.0138; output 80+60+220 = 360 × $15/M = $0.0054; total $0.0192.', hint: 'Open llm.plan, llm.choose, llm.finish (the other spans make no LLM call).' }, complete); } },
  ],
  quiz: [
    { q: 'A trace is made of…', o: ['A single log line per request', 'Nested spans, one per step, each with timing, inputs/outputs and attributes', 'Only token counts', 'Model weights'], a: 1, why: 'Spans give you the structure of the request, like distributed tracing.' },
    { q: 'The LLM answered faithfully but the answer is wrong. Where do you look first?', o: ['The temperature', 'The context it was given (retrieval step)', 'The GPU driver', 'The tokenizer'], a: 1, why: 'Wrong or stale context is the most common cause of "hallucinations" in RAG.' },
    { q: 'Why attach user thumbs-down feedback to the trace?', o: ['To bill the user', 'It turns real failures into eval cases and lets you find the failing step', 'It speeds up the model', 'It is required by OpenTelemetry'], a: 1, why: 'Feedback + trace = a ready-made, reproducible test case.' },
  ],
  recap: ['LLM apps fail silently — you need traces, not just logs.', 'Record per-span latency, tokens, cost, inputs/outputs and retrieved document ids/versions.', 'Debug by walking spans: first bad input or bad output-given-good-input is the root cause.', 'Redact PII in traces; turn bad traces into evals.'],
};

/* ===================================================== LESSON 4 */
const GPU_CARDS = [['24 GB (consumer)', 24], ['48 GB (workstation)', 48], ['80 GB (A100/H100)', 80]];
const L4 = {
  id: 'serving', title: 'Model serving & GPU memory', tagline: 'Will it fit? Weights + KV cache + overhead — and when self-hosting beats an API.', time: '30 min',
  learn: `<p>If you serve an open-weight model yourself, the first question is always <b>"does it fit in GPU memory?"</b> Three things compete for it:</p>
<ol>
<li><b>Weights</b> = parameters × bytes per parameter. 70B at 16-bit = 140 GB; at 8-bit 70 GB; at 4-bit 35 GB.</li>
<li><b>KV cache</b> = 2 (K and V) × layers × KV-heads × head-dim × bytes × <i>tokens in flight</i>. Tokens in flight = context length × concurrent requests. It grows with traffic; weights do not.</li>
<li><b>Overhead</b> — CUDA context, activations, fragmentation (a couple of GB plus a few percent).</li>
</ol>
<p>Modern models use <b>grouped-query attention (GQA)</b>: many query heads share a few KV heads (e.g. 64 query heads but only 8 KV heads), cutting KV memory 8×. For a 70B model with 80 layers, 8 KV heads and head-dim 128, one token costs 2·80·8·128·2 bytes = 320 KB in fp16, so a single 8k-token request holds ~2.7 GB of KV cache. Serving engines such as <b>vLLM</b> use <i>PagedAttention</i> (allocate KV in small blocks like virtual memory) to avoid wasting memory on fragmentation, plus continuous batching.</p>
<p>When a model doesn't fit one GPU you can <b>quantize</b> the weights (and the KV cache to 8-bit), <b>shorten</b> the context or concurrency, or <b>shard</b> across GPUs with tensor parallelism (needs fast interconnect like NVLink and adds cost).</p>
<p><b>API vs self-host.</b> An API charges per token and scales to zero. A GPU charges per hour whether busy or idle, but at high, steady utilisation its effective price per token is far lower. Self-hosting also buys data control and custom models, but adds ops work (monitoring, upgrades, on-call, capacity planning). Break-even = monthly self-host cost ÷ API price per token. Below it, use the API; also remember capacity: a GPU fleet has a throughput ceiling.</p>`,
  example: `<p><b>Serve a 70B model to 8 concurrent users with 8k context on one 80 GB GPU?</b></p>
<pre>fp16 weights: 70 × 2         = 140 GB   → impossible on one GPU
4-bit weights: 70 × 0.5      =  35 GB
KV cache: 320 KB × 8,192 × 8 =  21.5 GB  (fp16 KV)
overhead: 2 GB + 5% × 56.5   ≈   4.8 GB
total                        ≈  61 GB    → fits in 80 GB ✓</pre>
<p>With 8-bit weights it is 70 + 21.5 + overhead ≈ 98 GB — not even close — and with 16 concurrent users at 4-bit the KV cache doubles to 43 GB (total ≈ 84 GB ✗). KV cache, not weights, is what bites as traffic grows.</p>`,
  uses: [
    ['Private deployments', 'Hospitals, banks and governments that cannot send data to third-party APIs run open models on their own GPUs.'],
    ['High-volume workloads', 'Millions of tokens per hour with predictable load make dedicated GPUs cheaper than per-token pricing.'],
    ['Capacity planning', 'Estimate how many concurrent 32k-context sessions one GPU can carry before launching.'],
    ['Edge / on-device', 'Pick the quantization and context that fit a laptop or phone memory budget.'],
  ],
  play: {
    title: 'GPU memory & break-even calculator',
    desc: 'Tab 1: pick a model, weight and KV precision, context and concurrency — see weights / KV / overhead stack up against 24, 48 and 80 GB cards. Try 70B at 4-bit, then crank concurrency until it stops fitting. Tab 2: find how many tokens per month you need before renting GPUs beats an API.',
    mount(el) {
      ui.tabs(el, [
        { id: 'mem', label: 'Will it fit?', mount(p) {
          const s = { m: '70B', wb: 4, kb: 16, ctx: 8192, conc: 8 }; const out = h('div');
          const mSeg = seg(['8B', '70B'], s.m, v => { s.m = v; upd(); });
          const wSel = ui.select([[16, '16-bit'], [8, '8-bit'], [6, '6-bit'], [4, '4-bit'], [3, '3-bit']], s.wb, v => { s.wb = +v; upd(); });
          const kSel = ui.select([[16, 'KV 16-bit'], [8, 'KV 8-bit']], s.kb, v => { s.kb = +v; upd(); });
          p.append(h('div', { class: 'row' }, mSeg, h('span', { class: 'small muted' }, 'weights'), wSel, kSel),
            slider('Context per request', { min: 1024, max: 65536, step: 1024, value: s.ctx, fmt: x => (x / 1024) + 'k', onInput: x => { s.ctx = x; upd(); } }),
            slider('Concurrent requests', { min: 1, max: 64, step: 1, value: s.conc, onInput: x => { s.conc = x; upd(); } }), out);
          const c = ui.canvas(p, 130);
          function upd() {
            const r = gpuMem(MODELS[s.m], s.wb, s.kb, s.ctx, s.conc); out.innerHTML = '';
            out.append(h('div', { class: 'row' }, stat('Weights', r.w.toFixed(1) + ' GB'), stat('KV cache', r.kv.toFixed(1) + ' GB'), stat('Overhead', r.over.toFixed(1) + ' GB'), stat('Total', r.total.toFixed(1) + ' GB'), stat('KV / token', (2 * MODELS[s.m].layers * MODELS[s.m].kvHeads * MODELS[s.m].headDim * s.kb / 8 / 1024).toFixed(0) + ' KB')));
            draw(r);
          }
          function draw(r) {
            const T = ui.theme(), g = c.g; ui.clear(c); r = r || gpuMem(MODELS[s.m], s.wb, s.kb, s.ctx, s.conc);
            const maxCap = 96, x0 = 150, W = c.w - x0 - 70; g.font = '12px system-ui,sans-serif';
            GPU_CARDS.forEach(([name, cap], i) => {
              const y = 10 + i * 38, fits = r.total <= cap; g.fillStyle = T.text; g.textAlign = 'left'; g.fillText(name, 6, y + 17);
              g.fillStyle = T.panel2; g.fillRect(x0, y, cap / maxCap * W, 26); g.strokeStyle = T.border; g.strokeRect(x0, y, cap / maxCap * W, 26);
              let x = x0; [[r.w, T.cat[0]], [r.kv, T.cat[2]], [r.over, T.muted]].forEach(([v, col]) => { const w = Math.min(v / maxCap * W, x0 + cap / maxCap * W - x); if (w > 0) { g.fillStyle = col; g.fillRect(x, y, w, 26); } x += v / maxCap * W; });
              if (!fits) { g.fillStyle = T.bad; g.fillRect(x0 + cap / maxCap * W - 3, y - 2, 3, 30); }
              g.fillStyle = fits ? T.good : T.bad; g.fillText(fits ? '✓ fits' : '✗ ' + (r.total / cap * 100).toFixed(0) + '%', x0 + cap / maxCap * W + 8, y + 17);
            });
            g.fillStyle = T.cat[0]; g.fillRect(x0, 124, 10, 6); g.fillStyle = T.text; g.fillText('weights', x0 + 14, 131); g.fillStyle = T.cat[2]; g.fillRect(x0 + 80, 124, 10, 6); g.fillStyle = T.text; g.fillText('KV cache', x0 + 94, 131); g.fillStyle = T.muted; g.fillRect(x0 + 170, 124, 10, 6); g.fillStyle = T.text; g.fillText('overhead', x0 + 184, 131);
          }
          c.redraw = () => draw(); upd();
        } },
        { id: 'be', label: 'API vs self-host', mount(p) {
          const s = { vol: 800, price: 5, rate: 2.5, gpus: 2, tps: 1500, util: 0.5, ops: 2000 }; const out = h('div'); const c = ui.canvas(p, 220);
          const sl = (l, k, a, b, st, fmt) => slider(l, { min: a, max: b, step: st, value: s[k], fmt, onInput: x => { s[k] = x; upd(); } });
          p.append(sl('Tokens per month', 'vol', 10, 6000, 10, x => fi(x) + 'M'), sl('API price (blended)', 'price', 0.5, 30, 0.5, x => '$' + x.toFixed(1) + '/M'), sl('GPU rental', 'rate', 0.5, 8, 0.1, x => '$' + x.toFixed(1) + '/h'), sl('GPUs', 'gpus', 1, 16, 1, String),
            sl('Throughput per GPU', 'tps', 200, 4000, 100, x => fi(x) + ' tok/s'), sl('Average utilisation', 'util', 0.1, 1, 0.05, x => (x * 100).toFixed(0) + '%'), sl('Ops / engineering overhead', 'ops', 0, 20000, 500, x => '$' + fi(x) + '/mo'), out);
          function upd() {
            const r = breakEven(s), api = s.vol * s.price, over = s.vol > r.capM; out.innerHTML = '';
            out.append(h('div', { class: 'row' }, stat('API / month', M.money(api, 0)), stat('Self-host / month', M.money(r.selfMonthly, 0)), stat('Break-even volume', fi(r.breakM) + 'M tok'), stat('Fleet capacity', fi(r.capM) + 'M tok')));
            out.append(callout(over ? 'Your volume exceeds what this fleet can serve at the chosen utilisation — add GPUs (cost rises in steps).' : api > r.selfMonthly ? 'At this volume <b>self-hosting is cheaper</b> — if you can staff the operations.' : 'At this volume the <b>API is cheaper</b> (and has no ops burden).', over ? 'warn' : api > r.selfMonthly ? 'good' : ''));
            const T = ui.theme(); ui.clear(c); const xm = 6000, ym = Math.max(s.price * xm, r.selfMonthly) * 1.02;
            const g = ui.plot(c.g, { x: 0, y: 0, w: c.w, h: 220, xmin: 0, xmax: xm, ymin: 0, ymax: ym, xlabel: 'tokens per month (millions)', ylabel: '$ / month', series: [{ pts: [[0, 0], [xm, s.price * xm]], color: T.accent }, { pts: [[0, r.selfMonthly], [Math.min(xm, r.capM), r.selfMonthly]], color: T.good }, { pts: [[r.capM, 0], [r.capM, ym]], color: T.warn, dash: [5, 4] }], dots: [{ x: s.vol, y: api, color: T.accent, r: 5 }] });
            c.g.fillStyle = T.accent; c.g.font = '12px system-ui,sans-serif'; c.g.fillText('API', g.X(xm * .7), g.Y(s.price * xm * .7) - 6); c.g.fillStyle = T.good; c.g.fillText('self-host (fixed)', g.X(40), g.Y(r.selfMonthly) - 6); c.g.fillStyle = T.warn; c.g.fillText('capacity', g.X(r.capM) + 4, g.Y(ym) + 24);
          }
          c.redraw = upd; upd();
          p.append(h('div', { class: 'small muted' }, 'Illustrative economics: self-host = GPUs × hourly rate × 730 h + ops overhead. Throughput and prices are assumptions — benchmark your own model, and compare with a discounted/batch API tier.'));
        } },
      ]);
    },
  },
  tasks: [{
    title: '70B on one 80 GB GPU',
    desc: 'Configure the deployment so a <b>70B</b> model serves <b>≥ 8 concurrent requests</b> with <b>≥ 8k context</b> on <b>ONE 80 GB GPU</b> (weights + KV cache + overhead ≤ 80 GB). Keep weights at <b>≥ 4-bit</b> — below that, quality usually collapses.',
    hint: 'fp16/8-bit weights alone are 140/70 GB. Quantize weights to 4-6 bit. Then check the KV cache: 8 × 8k tokens × 320 KB ≈ 21 GB at fp16; an 8-bit KV cache halves it.',
    mount(el, { complete }) {
      const s = { wb: 16, kb: 16, ctx: 8192, conc: 4 }; let done = false; const out = h('div');
      el.append(h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'Weights'), ui.select([[16, '16-bit'], [8, '8-bit'], [6, '6-bit'], [4, '4-bit'], [3, '3-bit']], 16, v => { s.wb = +v; upd(); }), ui.select([[16, 'KV 16-bit'], [8, 'KV 8-bit']], 16, v => { s.kb = +v; upd(); })),
        slider('Context per request', { min: 1024, max: 32768, step: 1024, value: s.ctx, fmt: x => (x / 1024) + 'k', onInput: x => { s.ctx = x; upd(); } }),
        slider('Concurrent requests', { min: 1, max: 32, step: 1, value: s.conc, onInput: x => { s.conc = x; upd(); } }), out);
      function upd() {
        const r = gpuMem(MODELS['70B'], s.wb, s.kb, s.ctx, s.conc), okF = r.total <= 80, okC = s.conc >= 8, okX = s.ctx >= 8192, okW = s.wb >= 4; out.innerHTML = '';
        out.append(h('div', { class: 'row' }, stat('Weights', r.w.toFixed(1) + ' GB'), stat('KV cache', r.kv.toFixed(1) + ' GB'), stat('Total', r.total.toFixed(1) + ' GB ' + (okF ? '✓' : '✗ (≤ 80)'))));
        out.append(h('div', { class: 'small' }, `${okC ? '✓' : '✗'} concurrency ≥ 8 · ${okX ? '✓' : '✗'} context ≥ 8k · ${okW ? '✓' : '✗'} weights ≥ 4-bit · ${okF ? '✓' : '✗'} fits in 80 GB`));
        if (okF && okC && okX && okW && !done) { done = true; out.append(callout('It fits: quantized weights freed the budget for the KV cache, which scales with concurrency × context.', 'good')); complete(); }
      }
      upd();
    },
  }],
  quiz: [
    { q: 'What grows with the number of concurrent users but not the model size?', o: ['Weights', 'KV cache', 'Vocabulary', 'Number of layers'], a: 1, why: 'KV cache = per-token bytes × context × concurrent sequences.' },
    { q: 'Grouped-query attention (GQA) helps serving mainly because…', o: ['It makes weights smaller', 'It uses fewer KV heads, shrinking KV cache per token', 'It removes the softmax', 'It increases context length for free'], a: 1, why: 'Fewer KV heads → proportionally less K/V to store per token.' },
    { q: 'Self-hosting an LLM is most likely cheaper than an API when…', o: ['Traffic is tiny and spiky', 'Traffic is high and steady so GPUs stay busy', 'You have no ops team', 'You use only short prompts occasionally'], a: 1, why: 'GPUs are billed by the hour, so utilisation determines the effective per-token price.' },
  ],
  recap: ['GPU memory = weights + KV cache + overhead.', 'KV per token = 2 × layers × KV-heads × head-dim × bytes; multiply by context × concurrency.', 'Quantize weights/KV, cut context, or shard to make a model fit.', 'Self-host only when volume × utilisation (or data control) justifies the ops cost; compute the break-even.'],
};

/* ===================================================== LESSON 5 */
function driftPanel(el, o) { // o: {fixed:true -> task mode (seed 3, onset 35, shift .35, z-score, win 3), onGoal}
  const s = o.fixed ? { seed: 3, onset: 35, shift: 0.35, win: 3, mode: 'z', thr: 2 } : { seed: 3, onset: 35, shift: 0.35, win: 3, mode: 'z', thr: 3 };
  const c = ui.canvas(el, o.fixed ? 300 : 360); const out = h('div'); let thrBox = h('div'), done = false;
  const upd = () => draw();
  function buildThr() {
    thrBox.innerHTML = ''; const z = s.mode === 'z'; if (!z && s.thr > 1) s.thr = 0.2; if (z && s.thr < 0.9) s.thr = 3;
    thrBox.append(slider(z ? 'Alert threshold (|z|)' : 'Alert threshold (PSI)', { min: z ? 1 : 0.02, max: z ? 8 : 0.6, step: z ? 0.1 : 0.01, value: s.thr, fmt: x => x.toFixed(2), onInput: x => { s.thr = x; upd(); } }));
  }
  if (!o.fixed) {
    el.append(slider('Drift onset (day)', { min: 24, max: 50, step: 1, value: s.onset, onInput: x => { s.onset = x; upd(); } }), slider('Drift size (σ units)', { min: 0, max: 1, step: 0.05, value: s.shift, fmt: x => x.toFixed(2), onInput: x => { s.shift = x; upd(); } }), slider('Rolling window (days)', { min: 1, max: 7, step: 1, value: s.win, onInput: x => { s.win = x; upd(); } }),
      h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'Detector'), seg([['z', 'rolling z-score'], ['psi', 'PSI']], s.mode, v => { s.mode = v; buildThr(); upd(); }), btn('New random seed', () => { s.seed = 1 + Math.floor(Math.random() * 1000); upd(); }, 'sec'), btn('Reset seed', () => { s.seed = 3; upd(); }, 'sec')));
  }
  buildThr(); el.append(thrBox, out);
  function draw() {
    const T = ui.theme(), g = c.g; ui.clear(c); const D = driftData(s.seed, s.onset, s.shift), r = driftDetect(D, s.mode, s.win, s.thr);
    const H = o.fixed ? 150 : 120, days = [...Array(DAYS).keys()];
    const vline = (a, x, col, dash) => { g.save(); g.strokeStyle = col; g.setLineDash(dash || [5, 4]); g.beginPath(); g.moveTo(a.X(x), a.by); g.lineTo(a.X(x), a.by + a.bh); g.stroke(); g.restore(); };
    const lo = Math.min(...r.m) - 0.05, hi = Math.max(...r.m) + 0.05;
    const a1 = ui.plot(g, { x: 0, y: 0, w: c.w, h: H, xmin: 0, xmax: DAYS, ymin: lo, ymax: hi, ylabel: 'feature mean', series: [{ pts: days.map(t => [t, r.m[t]]), color: T.accent }, { pts: [[0, r.mu0], [DAYS - 1, r.mu0]], color: T.muted, dash: [3, 3], width: 1 }] });
    vline(a1, s.onset, T.warn); vline(a1, BASE, T.border, [2, 3]);
    const smax = Math.max(s.mode === 'z' ? 6 : 0.4, s.thr * 1.15, ...r.sc.map(x => x * 1.05));
    const a2 = ui.plot(g, { x: 0, y: H, w: c.w, h: H, xmin: 0, xmax: DAYS, ymin: 0, ymax: smax, ylabel: s.mode === 'z' ? '|z| score' : 'PSI', xlabel: o.fixed ? 'day' : null, series: [{ pts: days.slice(BASE).map(t => [t, r.sc[t]]), color: T.accent2 }, { pts: [[0, s.thr], [DAYS - 1, s.thr]], color: T.bad, dash: [6, 4], width: 1.5 }], dots: days.filter(t => r.al[t]).map(t => ({ x: t, y: r.sc[t], color: t < s.onset ? T.bad : T.good, r: 4 })) });
    vline(a2, s.onset, T.warn);
    if (!o.fixed) { const a3 = ui.plot(g, { x: 0, y: 2 * H, w: c.w, h: H, xmin: 0, xmax: DAYS, ymin: 0.7, ymax: 0.95, ylabel: 'quality score', xlabel: 'day', series: [{ pts: days.map(t => [t, D.q[t]]), color: T.cat[2] }] }); vline(a3, s.onset, T.warn); }
    g.fillStyle = T.warn; g.font = '11px system-ui,sans-serif'; g.textAlign = 'left'; g.fillText('drift onset', a1.X(s.onset) + 4, a1.by + 12); g.fillStyle = T.muted; g.fillText('baseline ends (day ' + BASE + ')', a1.X(BASE) + 4, a1.by + a1.bh - 6);
    out.innerHTML = '';
    const okD = r.det >= 0 && r.delay <= 3, okF = r.fa === 0;
    out.append(h('div', { class: 'row' }, stat('Detected', r.det < 0 ? 'never' : 'day ' + r.det), stat('Delay', r.det < 0 ? '—' : r.delay + ' d' + (o.fixed ? (okD ? ' ✓' : ' (need ≤ 3)') : '')), stat('False alarms', r.fa + (o.fixed ? (okF ? ' ✓' : ' (need 0)') : '')), stat('Alert days', r.al.filter(Boolean).length)));
    if (!o.fixed) out.append(callout(r.fa ? `${r.fa} false alarm(s) before the drift started — on-call would be paged for nothing. Raise the threshold or widen the window.` : r.det < 0 ? 'The drift was never detected — lower the threshold, or increase the drift size.' : `Drift caught ${r.delay} day(s) after onset with no false alarms. Quality had already dipped for ~${Math.max(0, Math.min(r.delay + 1, 6))} day(s) by then.`, r.fa || r.det < 0 ? 'warn' : 'good'));
    if (o.fixed && okD && okF && !done) { done = true; out.append(callout('Both goals met: alert fires within 3 days of onset and never before.', 'good')); o.onGoal(); }
  }
  c.redraw = draw; draw();
}
const L5 = {
  id: 'drift', title: 'Drift & monitoring', tagline: 'Models don\'t crash when the world changes — they just get quietly worse.', time: '25 min',
  learn: `<p>A deployed model is evaluated once, then runs for months while the world moves. <b>Drift</b> is any change that erodes quality after launch:</p>
<ul>
<li><b>Data (input) drift</b> — the distribution of inputs changes: new product launched, users switch language, a new document format appears, an upstream team changes a field.</li>
<li><b>Concept drift</b> — the right answer for the same input changes: refund policy updated, new fraud tactics, prices change.</li>
<li><b>Model drift</b> — the model itself changes: the provider updates or retires the model version behind an alias, or you swap prompts.</li>
</ul>
<p>For LLM apps, "inputs" are prompts, so monitor things you can measure cheaply: prompt length, language mix, topic/embedding clusters, tool-call rates, refusal rate, retrieval scores, output length, latency/cost — plus <b>quality proxies</b>: user thumbs-down, escalation to a human, groundedness or judge scores on a sampled slice of traffic.</p>
<p>To detect input drift you compare a recent window against a <b>baseline</b>:</p>
<ul>
<li><b>Rolling z-score</b> — how many standard errors the recent mean is from the baseline mean. Simple, good for one numeric feature.</li>
<li><b>PSI (population stability index)</b> — bin the baseline into deciles, then Σ (a−e)·ln(a/e) over bins, with e the expected share (10%) and a the recent share. Rule of thumb: &lt;0.1 stable, 0.1–0.25 moderate, &gt;0.25 major shift. Also KS test, Jensen-Shannon distance, embedding-centroid distance.</li>
</ul>
<p>The central design tension is <b>sensitivity vs alert fatigue</b>. A low threshold detects drift fast but fires on normal weekly seasonality (false alarms) until the team ignores the pager; a high threshold is quiet but late. Tune the threshold on historical data, use a window long enough to average out noise but short enough to react, and alert on <i>sustained</i> deviation. When an alert fires the runbook is: confirm with quality metrics, inspect examples, then fix (update retrieval index, add eval cases, adjust prompt, re-fine-tune, or roll back a model version).</p>`,
  example: `<p><b>Rolling z-score by hand.</b> Baseline daily mean of the "prompt length" feature: μ = 0.00, σ = 0.16 (computed over 20 normal days). A 3-day window averages out noise: its standard error is σ/√3 = 0.092.</p>
<pre>after a launch the 3 latest daily means are 0.31, 0.38, 0.36 → window mean 0.35
z = (0.35 − 0.00) / 0.092 = 3.8</pre>
<p>With threshold 3.0 this alerts. In the baseline period a normal 3-day window has |z| above 2 about 5% of the time — so with a threshold of 2 you would expect roughly one false alarm every 20 days. Raising the threshold to 3.5+ removes them, at the cost of detecting small drifts a day or two later. The playground uses this exact computation on simulated data (with a mild weekly cycle).</p>`,
  uses: [
    ['RAG freshness', 'Alert when average retrieval score or "no relevant document" rate shifts — usually means the corpus or user questions changed.'],
    ['Provider model updates', 'Run a fixed canary eval daily; a score drop flags silent changes behind a model alias.'],
    ['Fraud & risk models', 'Feature drift monitors trigger retraining when attacker behaviour changes.'],
    ['Cost anomalies', 'Token-per-request drift reveals a prompt bug or a runaway agent loop before the invoice does.'],
  ],
  play: {
    title: 'Drift detector lab',
    desc: 'A feature (top) shifts at the onset day; quality (bottom) then degrades. The detector (middle) scores a rolling window against the first 20 days. Try: (1) threshold 1.5 — fast but lots of false alarms (red dots before onset); (2) threshold 6 — silent until late or never; (3) switch to PSI; (4) shrink drift size to 0.15 and see how a small shift hides; (5) "New random seed" to check your threshold isn\'t overfit to one dataset.',
    mount(el) { driftPanel(el, { fixed: false }); },
  },
  tasks: [{
    title: 'Tune the alert threshold',
    desc: 'Drift starts on <b>day 35</b> (size 0.35σ, 3-day rolling z-score, baseline = days 0–19). Choose the threshold so drift is detected <b>within 3 days of onset</b> with <b>zero false alarms</b> on days 20–34.',
    hint: 'The default threshold is far too sensitive — it fires on normal noise. Raise it until the red dots before day 35 disappear, but not so far that the alert is late.',
    mount(el, { complete }) { driftPanel(el, { fixed: true, onGoal: complete }); },
  }],
  quiz: [
    { q: 'The provider silently updates the model behind your alias and answers change style. Which drift is this?', o: ['Data drift', 'Concept drift', 'Model drift', 'No drift'], a: 2, why: 'The model changed, not your inputs; pin versions and run a daily canary eval.' },
    { q: 'You lower the alert threshold. What do you expect?', o: ['Faster detection and more false alarms', 'Slower detection and fewer false alarms', 'No change', 'Better model quality'], a: 0, why: 'Sensitivity and false-alarm rate rise together; pick the point your on-call can live with.' },
    { q: 'Which is the best early-warning signal for a RAG chatbot\'s quality?', o: ['GPU temperature', 'Rising "no relevant chunk" rate and falling thumbs-up rate', 'Number of layers', 'Training loss'], a: 1, why: 'Retrieval quality and user feedback track the real user outcome.' },
  ],
  recap: ['Drift = the world or the model changes after launch; models degrade silently.', 'Monitor inputs (length, language, topic, retrieval scores), outputs and quality proxies.', 'Compare a rolling window with a baseline: z-score, PSI, KS.', 'Threshold trades detection delay against false alarms — tune on history and review regularly.'],
};

LML.addModule({ id: 'production', num: 6, icon: '🚀', title: 'Production / LLMOps', blurb: 'Make it fast, cheap, observable and reliable.', lessons: [L1, L2, L3, L4, L5] });
})();
