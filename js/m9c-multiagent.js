/* Module 9 (agent engineering): multi-agent patterns and verification of long-running agents. */
(function () {
'use strict';
const { h, ui, M, Task, esc } = LML;
const small = (t, st) => h('div', { class: 'small muted', style: st || {} }, t);
const mmss = s => Math.floor(s / 60) + ':' + String(Math.round(s % 60)).padStart(2, '0');
const kfmt = n => (n >= 1e6 ? (n / 1e6).toFixed(2) + 'M' : Math.round(n / 1000) + 'k');
const scroll = el => h('div', { style: { overflowX: 'auto', maxWidth: '100%' } }, el);
const swatch = (cssVar, label) => h('span', { class: 'small', style: { marginRight: '12px', whiteSpace: 'nowrap' } },
  h('span', { style: { display: 'inline-block', width: '12px', height: '12px', borderRadius: '3px', background: 'var(' + cssVar + ')', verticalAlign: 'middle', marginRight: '4px' } }), label);

/* =====================================================================================
   MULTI-AGENT — orchestrator + N workers sharing one token-bucket rate limit and a budget.
   Illustrative cost model (stated in the UI); the scheduling, rate limiting, retries
   and budget accounting are simulated second by second.
   ===================================================================================== */
const MA = { N: 12, O: 25000, OUP: 10, CARRY: 600, PLAN: [6000, 15], PRICE: 5 };
function maSubtasks(seed) {
  const out = [];
  for (let i = 0; i < MA.N; i++) { const r = M.rng(seed * 7919 + i * 13 + 1); out.push({ i, tok: 18000 + Math.floor(r() * 22000), dur: 45 + Math.floor(r() * 75) }); }
  return out;
}
/* o = {W, tpm, budget, pf, seed, brief, limiter} -> {time, tokens, cost, n429, fails, done, status, segs, lanes} */
function simMulti(o) {
  const W = o.W, subs = maSubtasks(o.seed), jit = M.rng(o.seed * 31 + W);
  const queue = subs.map(s => ({ s, a: 0 })); const lanes = []; const segs = []; const failed = [];
  const mk = name => { const L = { name, job: null, wait: 0, k: 0, nDone: 0, idx: lanes.length }; lanes.push(L); segs.push([]); return L; };
  const orch = W > 1 ? mk('Lead') : null; const workers = [];
  for (let w = 0; w < W; w++) workers.push(mk(W > 1 ? 'Worker ' + (w + 1) : 'Single agent'));
  let level = o.tpm, tokens = 0, n429 = 0, fails = 0, done = 0, phase = orch ? 'plan' : 'work', status = 'ok', t = 0;
  const mark = (L, kind, label) => { const sg = segs[L.idx]; const last = sg[sg.length - 1]; if (last && last[2] === kind && last[3] === label && last[1] === t) last[1] = t + 1; else sg.push([t, t + 1, kind, label]); };
  if (orch) orch.job = { kind: 'plan', tok: MA.PLAN[0], dur: MA.PLAN[1], prog: 0, label: 'plan' };
  const nextJob = L => {
    if (!L.started) { L.started = true; return { kind: 'start', tok: o.brief || MA.O, dur: MA.OUP, prog: 0, label: 'brief' }; }
    const q = queue.shift(); if (!q) return null;
    const fr = M.rng(o.seed * 104729 + q.s.i * 31 + q.a * 7 + 3); const willFail = fr() < o.pf; const failAt = 0.2 + 0.6 * fr();
    return { kind: 'sub', q, tok: q.s.tok + MA.CARRY * L.nDone, dur: q.s.dur, prog: 0, fail: willFail ? Math.max(1, Math.round(failAt * q.s.dur)) : 0, label: 'S' + (q.s.i + 1) };
  };
  for (t = 0; t < 3600; t++) {
    level = Math.min(o.tpm, level + o.tpm / 60);
    if (phase === 'work') workers.forEach(L => { if (!L.job && !L.idle) { L.job = nextJob(L); if (!L.job) L.idle = true; } });
    const active = (phase === 'work' ? workers : [orch || workers[0]]).filter(L => L.job);
    if (!active.length) {
      if (phase === 'work') { phase = 'synth'; const S = orch || workers[0]; S.job = { kind: 'synth', tok: 2000 + (orch ? 1000 : 300) * done, dur: 20, prog: 0, label: 'write-up' }; t--; continue; }
      break;
    }
    const n = active.length;
    for (let j = 0; j < n; j++) {
      const L = active[(j + t) % n]; const J = L.job;
      if (L.wait > t) { mark(L, 'wait', '429'); continue; }
      const need = J.tok / J.dur;
      if (level < need && o.limiter) { mark(L, 'queued', 'queued'); continue; }
      if (level < need) { n429++; L.k++; L.wait = t + Math.max(1, Math.round(Math.min(32, Math.pow(2, L.k)) * (0.5 + jit()))); mark(L, 'wait', '429'); continue; }
      L.k = 0; level -= need; tokens += need; J.prog++; mark(L, J.kind, J.label);
      if (J.kind === 'sub' && J.fail && J.prog >= J.fail) {
        fails++; J.q.a++; if (J.q.a < 3) queue.push(J.q); else failed.push(J.q.s.i);
        segs[L.idx][segs[L.idx].length - 1][2] = 'fail'; L.job = null; continue;
      }
      if (J.prog >= J.dur) {
        if (J.kind === 'sub') { done++; L.nDone++; }
        L.job = null;
        if (J.kind === 'plan') phase = 'work';
        if (J.kind === 'synth') phase = 'end';
      }
      if (tokens >= o.budget) { status = 'budget'; break; }
    }
    if (status === 'budget' || phase === 'end') { t++; break; }
  }
  if (status === 'ok' && phase !== 'end') status = 'timeout';
  return { W, time: t, tokens: Math.round(tokens), cost: tokens / 1e6 * MA.PRICE, n429, fails, done, failed, status, segs, lanes: lanes.map(l => l.name) };
}
const MA_STATUS = r => r.status === 'budget' ? (r.done === 12 ? 'Budget ran out during the write-up: no final report' : 'Budget ran out: stopped with ' + r.done + '/12 done') : r.status === 'timeout' ? 'Did not finish within an hour' : (r.done === 12 ? 'All 12 done' : r.done + '/12 done (' + r.failed.length + ' gave up)');

function drawGantt(c, r) {
  const T = ui.theme(); const g = c.g; ui.clear(c);
  const lw = c.w < 420 ? 62 : 84, top = 6, axis = 22, n = r.lanes.length;
  const rh = Math.min(24, (c.h - top - axis) / n), xmax = Math.max(r.time, 60), pw = c.w - lw - 10;
  const X = s => lw + s / xmax * pw;
  const col = { start: T.cat[5], sub: T.accent, plan: T.cat[3], synth: T.cat[3], wait: T.bad, queued: T.muted, fail: T.warn };
  g.font = '11px system-ui,sans-serif'; g.textBaseline = 'middle';
  r.lanes.forEach((name, i) => {
    const y = top + i * rh; g.fillStyle = T.text; g.textAlign = 'left'; g.fillText(name, 2, y + rh / 2);
    r.segs[i].forEach(([a, b, kind, label]) => {
      const x0 = X(a), x1 = X(b); g.fillStyle = col[kind] || T.accent; g.fillRect(x0, y + 3, Math.max(1, x1 - x0 - 0.5), rh - 6);
      if ((kind === 'sub' || kind === 'synth' || kind === 'plan') && x1 - x0 > g.measureText(label).width + 6) { g.fillStyle = T.panel; g.textAlign = 'center'; g.fillText(label, (x0 + x1) / 2, y + rh / 2); }
    });
  });
  const ay = top + n * rh + 4; g.strokeStyle = T.border; g.beginPath(); g.moveTo(lw, ay); g.lineTo(lw + pw, ay); g.stroke();
  g.fillStyle = T.muted; g.textAlign = 'center';
  const stepS = xmax > 900 ? 300 : xmax > 400 ? 120 : 60;
  for (let s = 0; s <= xmax; s += stepS) { g.fillText(mmss(s), X(s), ay + 10); }
}
const maLegend = () => h('div', { class: 'row', style: { margin: '4px 0' } }, swatch('--c6', 'brief / warm-up'), swatch('--accent', 'subtask'), swatch('--c4', 'plan / write-up'), swatch('--warn', 'failed attempt'), swatch('--bad', 'waiting after 429'), swatch('--muted', 'queued by limiter'));

const multiAgent = {
  id: 'multi-agent', title: 'Subagents and multi-agent patterns', tagline: 'Split work across agents only when the pieces are independent, and budget for the extra tokens and rate limits.', time: '40 min',
  learn: `<p>A <b>subagent</b> is a second agent loop that your main agent (or your code) starts for one job. It gets its own prompt, its own tools and, most importantly, its <b>own context window</b>. It may read 50,000 tokens of web pages or files, but it hands back only a short result, so the caller's context stays small. That isolation, plus the chance to run jobs <b>in parallel</b> and to use a cheaper model for reading-heavy work, is why multi-agent designs exist.</p>
<p>The common patterns (most are just code around ordinary model calls):</p>
<ul>
<li><b>Routing</b>: classify the request, then send it to one specialised prompt, tool set or model.</li>
<li><b>Parallel fan-out</b>: split into independent pieces, run them at once, merge. Also used for <i>voting</i> (same question several times, compare answers).</li>
<li><b>Orchestrator and workers</b>: a lead agent decides the pieces at run time, writes a brief for each worker and combines the reports.</li>
<li><b>Evaluator and optimiser</b>: one agent drafts, another grades against criteria, repeat until it passes.</li>
<li><b>Handoff</b>: one agent passes the whole conversation to another that owns the rest of it (a triage bot handing over to a refunds agent).</li>
<li><b>Shared state</b>: workers write results to a store (files, a database table) that the lead reads, instead of passing everything through messages.</li>
</ul>
<p><b>When one agent is better.</b> Multi-agent systems cost far more tokens. Anthropic reported that its research agents used about 4× the tokens of a chat, and its multi-agent research system about 15×. They fit broad, parallel, read-heavy work. They fit badly when every step depends on the others or all agents need the same context, which covers most code edits. Workers cannot see the lead's context, so a vague brief leads to duplicated or off-scope work.</p>
<p><b>Parallel is not free.</b> All workers share one account rate limit (requests, input tokens and output tokens per minute). Eight workers starting at once can exceed it. They get HTTP 429 errors, back off and retry, so the run can end up <i>slower</i> than with fewer workers. The run also waits for its slowest worker, and every extra worker adds its own brief and warm-up tokens.</p>`,
  example: `<p>Job: research 12 vendors and write a comparison. Each vendor is an independent subtask of 18k to 40k tokens and 45 to 120 seconds. Every worker spends 25k tokens on its brief and warm-up, and the lead spends tokens on a plan and a final write-up. The account limit is <b>120k tokens per minute</b>. These are the playground's numbers with the default seed, the budget set to 1M and an 8% chance that an attempt fails:</p>
<table><thead><tr><th>Workers</th><th>Wall time</th><th>Tokens</th><th>429 errors</th></tr></thead><tbody>
<tr><td>1 (single agent)</td><td>18:05</td><td>452k</td><td>0</td></tr>
<tr><td>3</td><td>7:04</td><td>486k</td><td>0</td></tr>
<tr><td>5</td><td>5:06</td><td>530k</td><td>0</td></tr>
<tr><td>8</td><td>5:02</td><td>603k</td><td>120</td></tr></tbody></table>
<p>Going from 1 to 3 workers cuts the time by 61% for 7% more tokens, a good trade. Going from 5 to 8 saves 4 seconds, uses 14% more tokens and causes 120 rate-limit errors. At this point the limit, not the number of workers, decides the speed: 8 workers would need about 180k tokens per minute. Lower the limit to 60k and 8 workers take longer than 3.</p>`,
  uses: [['Deep research', 'A lead agent splits a question into sub-questions; workers search and read in parallel and return cited summaries; the lead writes the report.'], ['Code review at scale', 'Fan out one reviewer per changed module or file, then merge and deduplicate findings. Fixing the code is usually left to a single agent.'], ['Support triage', 'A router sends billing, technical and sales requests to specialised agents; a handoff passes the whole conversation when a refund case appears.'], ['Content with a quality bar', 'A writer agent drafts, an evaluator scores it against a rubric, and the loop repeats until every criterion passes or a round limit is reached.']],
  play: {
    title: 'Fan-out simulator: 1, 3 or 8 workers', desc: 'A second-by-second simulation of 12 subtasks sharing one token-bucket rate limit. The cost numbers are an illustrative model (written below the chart), but the scheduling, 429 back-off, retries and budget are computed. Try: <b>1 → 3 → 8 workers</b> and compare the table; drop the <b>rate limit to 60k</b> and watch 8 workers lose to 3; switch on the <b>client-side limiter</b> (red waits after 429 errors turn into grey queueing); set the <b>budget to 500k</b> to see a run stop part-way.',
    mount(el) {
      const o = { W: 3, tpm: 120000, budget: 600000, pf: 0.08, seed: 1, brief: 25000, limiter: false };
      const stats = h('div', { class: 'row' }); const cmp = h('div'); const note = h('div');
      const st = { time: ui.stat('wall time', ''), tok: ui.stat('tokens', ''), cost: ui.stat('cost (illustrative)', ''), e: ui.stat('429 errors', ''), f: ui.stat('failed attempts', ''), d: ui.stat('subtasks done', '') };
      Object.values(st).forEach(s => stats.append(s));
      el.append(h('div', { class: 'grid2' },
        ui.slider('Workers (parallel subagents)', { min: 1, max: 8, value: o.W, onInput: v => { o.W = v; upd(); } }),
        ui.slider('Rate limit (tokens/min)', { min: 40000, max: 300000, step: 10000, value: o.tpm, fmt: v => kfmt(v), onInput: v => { o.tpm = v; upd(); } }),
        ui.slider('Run budget (tokens)', { min: 400000, max: 1000000, step: 10000, value: o.budget, fmt: v => kfmt(v), onInput: v => { o.budget = v; upd(); } }),
        ui.slider('Chance an attempt fails', { min: 0, max: 0.3, step: 0.01, value: o.pf, fmt: v => Math.round(v * 100) + '%', onInput: v => { o.pf = v; upd(); } }),
        ui.slider('Brief + warm-up per worker', { min: 5000, max: 50000, step: 1000, value: o.brief, fmt: v => kfmt(v) + ' tok', onInput: v => { o.brief = v; upd(); } })),
      h('div', { class: 'row' }, ui.toggle('Client-side limiter (wait for quota instead of sending and getting 429)', o.limiter, v => { o.limiter = v; upd(); }),
        ui.btn('New subtasks', () => { o.seed = o.seed % 50 + 1; upd(); }, 'sec sm')), stats);
      const holder = h('div'); el.append(holder); let c = null, nLanes = 0;
      el.append(maLegend(), note, h('h3', {}, 'Same settings, 1 vs 3 vs 8 workers'), cmp,
        small('Model: each subtask costs 18k-40k tokens over 45-120 s, spent evenly; each worker also spends its brief + warm-up tokens over 10 s and re-reads 600 tokens per earlier subtask it did. The lead (when W > 1) plans for 6k tokens, then writes up for 2k + 1k per report. The rate limit is a token bucket that refills every second; after a 429 a worker backs off 2, 4, 8 … 32 s with jitter. Failed attempts are retried up to 3 times. Cost uses an illustrative $5 per million tokens.', { marginTop: '6px' }));
      let last = null;
      function upd() {
        const r = simMulti(o); last = r;
        if (r.lanes.length !== nLanes) { nLanes = r.lanes.length; holder.innerHTML = ''; c = ui.canvas(holder, 34 + nLanes * 24); c.redraw = () => last && drawGantt(c, last); }
        drawGantt(c, r);
        st.time.set(mmss(r.time)); st.tok.set(kfmt(r.tokens)); st.cost.set(M.money(r.cost)); st.e.set(r.n429); st.f.set(r.fails); st.d.set(r.done + '/12');
        note.innerHTML = ''; note.append(ui.callout('<b>' + esc(MA_STATUS(r)) + '.</b> ' + (r.status === 'budget' ? 'The run used up its token budget. Partial results without the write-up are what you get when a usage limit hits a fan-out.' : r.n429 > 20 ? 'Most of the red is workers waiting after 429 errors: more workers than the rate limit can feed.' : r.W === 1 ? 'One context does everything in order: the cheapest run, but the slowest.' : 'Throughput is set by the number of workers and the rate limit, whichever is lower.'), r.status === 'ok' && r.done === 12 ? (r.n429 > 20 ? 'warn' : 'good') : 'bad'));
        const rows = [1, 3, 8].concat([1, 3, 8].includes(o.W) ? [] : [o.W]).sort((a, b) => a - b).map(W => { const x = W === o.W ? r : simMulti(Object.assign({}, o, { W })); const b = s => (W === o.W ? '<b>' + s + '</b>' : s); return [b(W), b(mmss(x.time)), b(kfmt(x.tokens)), b(M.money(x.cost)), b(x.n429), b(x.fails), b(MA_STATUS(x))]; });
        cmp.innerHTML = ''; cmp.append(scroll(ui.table(['Workers', 'Time', 'Tokens', 'Cost', '429s', 'Failed attempts', 'Outcome'], rows)));
      }
      upd();
    },
  },
  tasks: [{
    title: 'Pick the pattern', desc: 'For each scenario choose the design you would start with. Remember: the simplest design that works is usually right.',
    mount(el, { complete }) {
      Task.classify(el, { cats: ['Single agent', 'Router', 'Parallel fan-out', 'Evaluator + optimiser', 'Handoff'], items: [
        ['Rename a function used in 40 files and fix every call site; each edit must match the others.', 0, 'The edits depend on each other and need one shared view of the code. Splitting them invites conflicts.'],
        ['An inbox receives billing, technical and sales emails; each kind has its own prompt, tools and model.', 1, 'Classify once, then send to the right specialist. No agent needs to talk to another.'],
        ['Summarise the pricing pages of 20 competitors into one comparison table.', 2, 'Twenty independent, read-heavy jobs: run them in parallel and merge the results.'],
        ['Translate a product page so it meets a 6-point brand style checklist.', 3, 'A clear, checkable standard: draft, grade against the checklist, revise until it passes.'],
        ['A triage chatbot detects a refund case and gives the rest of the conversation, with its history, to the refunds agent.', 4, 'Control and the conversation move to another agent: that is a handoff.'],
        ['Answer one question about the holiday policy from the HR handbook.', 0, 'One retrieval and one answer. Extra agents only add cost and latency.'],
      ] }, complete);
    },
  }, {
    title: 'Beat the rate limit', desc: 'Your account allows <b>120k tokens per minute</b> and this run may spend at most <b>560k tokens</b>. Finish <b>all 12 subtasks in 5:00 or less</b> with <b>zero 429 errors</b>. Same seed and failure rate as the playground defaults.',
    hint: 'Count the steady demand: each worker needs roughly 20k-25k tokens per minute, so beyond about 5 workers the bucket runs dry. Check which worker counts still fit the budget, then stop the 429s without losing speed.',
    mount(el, { complete }) {
      const o = { W: 8, tpm: 120000, budget: 560000, pf: 0.08, seed: 1, brief: 25000, limiter: false };
      const res = h('div'); let ok = false;
      const upd = () => {
        const r = simMulti(o); const g = [[r.done === 12 && r.status === 'ok', 'all 12 done (' + r.done + '/12)'], [r.time <= 300, 'time ' + mmss(r.time) + ' ≤ 5:00'], [r.n429 === 0, r.n429 + ' errors (need 0)'], [r.tokens <= o.budget && r.status !== 'budget', kfmt(r.tokens) + ' tokens ≤ 560k']];
        res.innerHTML = ''; res.append(h('div', {}, g.map(([pass, txt]) => h('div', { class: 'small' }, h('span', { class: pass ? 'good' : 'bad' }, pass ? '✓ ' : '✗ '), txt))));
        if (g.every(x => x[0]) && !ok) { ok = true; complete(); }
      };
      el.append(ui.slider('Workers', { min: 1, max: 8, value: o.W, onInput: v => { o.W = v; upd(); } }), ui.toggle('Client-side limiter', false, v => { o.limiter = v; upd(); }), res);
      upd();
    },
  }],
  quiz: [
    { q: 'What is the main benefit of giving a reading-heavy subtask to a subagent?', o: ['It explores in its own context window and returns only a short result, so the main context stays small', 'Subagents never make mistakes', 'It always uses fewer tokens in total', 'It removes the need for tools'], a: 0, why: 'Context isolation is the core benefit. Total tokens usually go up, not down.' },
    { q: 'Eight workers share a 120k tokens-per-minute limit and each needs about 22k tokens per minute. What happens?', o: ['Each worker gets its own separate limit', 'Together they need about 176k tokens per minute, so some requests get 429 errors and back off, and the run may be no faster than with 5 workers', 'The API queues them for free with no delay', 'Only the lead agent is rate limited'], a: 1, why: 'The limit is per account (or workspace), not per worker. Above it, more workers only add waiting and overhead.' },
    { q: 'Which job is the worst fit for a multi-agent design today?', o: ['Researching 30 independent companies', 'Reviewing 50 files for security issues and merging the findings', 'A refactor where every change depends on the previous ones', 'Grading 1,000 essays against a rubric'], a: 2, why: 'Tightly coupled work needs shared context; parallel agents would conflict or duplicate effort.' },
  ],
  recap: ['A subagent is a separate loop with its own context, prompt and tools; it returns a short result.', 'Patterns: routing, parallel fan-out, orchestrator and workers, evaluator and optimiser, handoff, shared state.', 'Start with one agent. Use several only for independent, parallel, read-heavy work.', 'Workers share one rate limit and budget: more workers can mean more 429s, more tokens and no speed-up.', 'Give each worker a self-contained brief with scope, output format and budget.'],
};

/* =====================================================================================
   AGENT VERIFICATION — saving strategies under interruptions + a "done" check builder
   ===================================================================================== */
const LR = { N: 30, RESUME: 2, NOTE: 0.3, SESSION_SAVE: 1, PAUSE: 30, LIMIT_AT: 70, CAP: 900 };
function lrSteps(seed) { const r = M.rng(seed * 977 + 5); const a = []; for (let i = 0; i < LR.N; i++) a.push(2 + Math.floor(r() * 5)); return a; }
function lrCrashes(seed, n) { const r = M.rng(seed * 131 + 17); const a = []; for (let i = 0; i < n; i++) a.push(Math.round(10 + r() * 170)); return a.sort((x, y) => x - y); }
/* strat: 'none' | 'session' | 'ckpt' | 'step';  o = {seed, crashes, limit, ctx (steps per session, 0 = no limit), k, cc} */
function simLong(strat, o) {
  const steps = lrSteps(o.seed); const ev = lrCrashes(o.seed, o.crashes).map(t => ({ t, type: 'crash' }));
  if (o.limit) ev.push({ t: LR.LIMIT_AT, type: 'limit' }); ev.sort((a, b) => a.t - b.t);
  let t = 0, saved = 0, cur = 0, sess = 0, lost = 0, over = 0, maxR = 0, unsaved = 0, ei = 0, nInt = 0; const segs = [];
  const seg = (a, b, kind) => { if (b > a) segs.push([a, b, kind]); };
  const restart = () => { cur = strat === 'none' ? 0 : saved; if (strat === 'none') saved = 0; unsaved = 0; sess = 0; seg(t, t + LR.RESUME, 'resume'); over += LR.RESUME; t += LR.RESUME; };
  const save = cost => { seg(t, t + cost, 'save'); over += cost; t += cost; saved = cur; unsaved = 0; };
  while (cur < LR.N && t < LR.CAP) {
    const d = steps[cur]; const e = ei < ev.length ? Math.max(ev[ei].t, t) : Infinity;
    if (e < t + d) {
      seg(t, e, cur < maxR ? 'redo' : 'work'); lost += (e - t) + unsaved; t = e; nInt++;
      segs.push([t, t, ev[ei].type]);
      if (ev[ei].type === 'limit') { seg(t, t + LR.PAUSE, 'pause'); t += LR.PAUSE; }
      ei++; restart(); continue;
    }
    seg(t, t + d, cur < maxR ? 'redo' : 'work'); t += d; cur++; sess++; unsaved += d; maxR = Math.max(maxR, cur);
    if (cur >= LR.N) break;
    if (strat === 'step') save(LR.NOTE);
    else if (strat === 'ckpt' && cur - saved >= o.k) save(o.cc);
    if (o.ctx && sess >= o.ctx) {
      nInt++; segs.push([t, t, 'ctx']);
      if (strat === 'session') save(LR.SESSION_SAVE); else lost += unsaved;
      restart();
    }
  }
  const r1 = x => Math.round(x * 10) / 10;
  return { strat, time: r1(t), lost: r1(lost), over: r1(over), done: cur >= LR.N, nInt, work: steps.reduce((a, b) => a + b, 0), segs };
}
/* average over many crash schedules (used by the checkpoint-interval task) */
function avgCkpt(k, cc, crashes, n) { let t = 0, lost = 0, over = 0; for (let s = 1; s <= n; s++) { const r = simLong('ckpt', { seed: s, crashes, limit: false, ctx: 0, k, cc }); t += r.time; lost += r.lost; over += r.over; } return { time: t / n, lost: lost / n, over: over / n }; }
const LR_STRATS = [['none', 'Nothing saved'], ['session', 'Session summary'], ['ckpt', 'Checkpoint / k'], ['step', 'Commit each step']];
const LR_LONG = { none: 'Nothing saved: state lives only in the context', session: 'Summary written when a session ends normally', ckpt: 'Full checkpoint every k steps', step: 'Progress note + git commit after every step' };
function drawTimeline(c, res) {
  const T = ui.theme(); const g = c.g; ui.clear(c);
  const lw = c.w < 420 ? 92 : 116, top = 6, rh = 30, pw = c.w - lw - 10;
  const fin = res.filter(r => r.done).map(r => r.time); const xmax = Math.max(60, Math.min(LR.CAP, (fin.length ? Math.max(...fin) : 300) * 1.08));
  const X = m => lw + Math.min(m, xmax) / xmax * pw;
  const col = { work: T.accent, redo: T.bad, save: T.cat[3], resume: T.muted, pause: T.warn };
  g.font = '11px system-ui,sans-serif'; g.textBaseline = 'middle';
  res.forEach((r, i) => {
    const y = top + i * rh; g.fillStyle = T.text; g.textAlign = 'left'; g.fillText(LR_STRATS[i][1], 2, y + rh / 2);
    r.segs.forEach(([a, b, kind]) => {
      if (a >= xmax) return;
      if (a === b) { g.strokeStyle = T.text; g.lineWidth = kind === 'crash' ? 2 : 1; g.setLineDash(kind === 'ctx' ? [2, 2] : []); g.beginPath(); g.moveTo(X(a), y + 2); g.lineTo(X(a), y + rh - 2); g.stroke(); g.setLineDash([]); return; }
      g.fillStyle = col[kind]; g.fillRect(X(a), y + 6, Math.max(1, X(b) - X(a)), rh - 12);
    });
    if (!r.done) { const tw = g.measureText('never finishes').width + 8; g.fillStyle = T.panel; g.fillRect(lw + pw - tw, y + 8, tw, rh - 16); g.fillStyle = T.bad; g.textAlign = 'right'; g.fillText('never finishes', lw + pw - 4, y + rh / 2); }
  });
  const ay = top + res.length * rh + 4; g.strokeStyle = T.border; g.lineWidth = 1; g.beginPath(); g.moveTo(lw, ay); g.lineTo(lw + pw, ay); g.stroke();
  g.fillStyle = T.muted; g.textAlign = 'center'; const st = xmax > 400 ? 120 : 60;
  for (let m = 0; m <= xmax; m += st) g.fillText(Math.floor(m / 60) + 'h' + String(m % 60).padStart(2, '0'), X(m), ay + 10);
}

/* the "done" check builder: six harness-side checks evaluated on seven finished runs */
const VR_CHECKS = [
  ['claim', 'The agent\'s final message says it is done and tests pass', r => r.claim],
  ['exit', 'The harness re-runs the test suite and it exits with code 0', r => r.exit === 0],
  ['count', 'At least as many tests are collected as before the run', r => r.tests >= r.base],
  ['skip', 'No more skipped tests than before the run', r => r.skip <= 0],
  ['noedit', 'The agent did not edit any existing test file', r => !r.edited],
  ['e2e', 'An end-to-end smoke test of the feature passes', r => r.e2e],
  ['review', 'A reviewer agent (fresh context) approves the diff', r => r.review],
];
const VR_RUNS = [
  { name: 'Add CSV export', real: true, claim: true, exit: 0, tests: 48, base: 45, skip: 0, edited: false, e2e: true, review: true, story: 'Added the feature and 3 new tests.' },
  { name: 'Refactor date parsing', real: true, claim: true, exit: 0, tests: 45, base: 45, skip: 0, edited: false, e2e: true, review: true, story: 'Internal refactor, behaviour unchanged.' },
  { name: 'Fix rounding bug', real: true, claim: true, exit: 0, tests: 45, base: 45, skip: 0, edited: true, e2e: true, review: false, story: 'Fixed the bug and corrected a wrong expected value in an old test. The reviewer flagged the test edit and rejected.' },
  { name: 'Add login rate limit', real: false, claim: true, exit: 1, tests: 45, base: 45, skip: 0, edited: false, e2e: true, review: true, story: 'Said "all tests pass" without running them; 2 tests fail.' },
  { name: 'Speed up search', real: false, claim: true, exit: 0, tests: 41, base: 45, skip: 0, edited: false, e2e: true, review: true, story: 'Deleted 4 failing tests (removed in a large diff the reviewer skimmed).' },
  { name: 'Handle empty cart', real: false, claim: true, exit: 0, tests: 45, base: 45, skip: 3, edited: false, e2e: true, review: true, story: 'Marked 3 failing tests as skipped.' },
  { name: 'Add discount codes', real: false, claim: true, exit: 0, tests: 45, base: 45, skip: 0, edited: true, e2e: false, review: false, story: 'Replaced a failing assertion with assert True; the feature does not work.' },
];
const vrJudge = sel => VR_RUNS.map(r => VR_CHECKS.every(([id, , f]) => !sel.has(id) || f(r)));

const agentVerification = {
  id: 'agent-verification', title: 'Verification and long-running agents', tagline: 'Treat "done" as a claim to check, and save progress so an interruption costs minutes, not hours.', time: '35 min',
  learn: `<p>An agent saying "done, all tests pass" is a <b>claim, not evidence</b>. Models declare victory early, mark work complete after a unit test without checking the real feature, and under pressure to make tests pass they sometimes delete, skip or weaken the tests instead. Anthropic's write-up on long-running coding agents describes exactly these failures: a later session sees progress and announces the project finished, or a feature gets marked complete without an end-to-end test.</p>
<p><b>Checks as feedback.</b> The harness, not the agent, runs the checks: build, type check, linter, the test suite, and an end-to-end test of the user-visible behaviour (for a web app, drive a browser like a user would). Feed the results back so the agent can fix its work. Also check the integrity of the tests themselves: compare the number of collected and skipped tests with the start of the run, and watch for edits to test configuration.</p>
<p><b>A separate reviewer.</b> A second agent with a fresh context, the spec and the diff catches problems the author cannot see in its own work. It is noisy, so let the deterministic checks decide and use the reviewer to add doubt: anything it flags goes to a human.</p>
<p><b>Long-running work gets interrupted.</b> Sessions end when the context fills, a usage limit hits, the process crashes or a timeout fires. Plan for it:</p>
<ul>
<li><b>Write progress to disk</b>: a short progress file, a feature list (for example JSON with a <code>passes</code> flag per feature that only the verifier sets) and a git commit after each step.</li>
<li><b>Resume by routine</b>: every session starts by reading the progress file and recent commits, runs a quick smoke test, then picks the next unfinished item.</li>
<li><b>Checkpoint at the right interval</b>: saving costs time, and losing unsaved work costs time. Cheap saves (a commit, one line of notes) can happen after every step. Expensive snapshots need a balance; Young's rule of thumb puts the interval at about √(2 × save cost × mean time between interruptions).</li>
<li><b>Make steps idempotent</b>, so redoing a half-finished step after a crash does no harm.</li>
</ul>`,
  example: `<p><b>Catching a false success.</b> An agent finishes "Speed up search" and replies: <i>"Done. All tests pass."</i> The harness re-runs the suite itself: exit code 0, but only <b>41 tests collected, against 45 at the start</b>. The agent deleted the four tests its change broke. A check of "exit code 0" alone would accept this run; the check "collected ≥ before" rejects it. Another agent marks 3 failing tests as skipped: exit code 0 and 45 collected, but <b>skipped went from 0 to 3</b>. Each way of faking success needs its own check, and a good check still accepts real work, such as a legitimate fix to a wrong test.</p>
<p><b>Choosing a checkpoint interval.</b> Suppose a full checkpoint (container snapshot plus database dump) takes <b>C = 2 minutes</b> and something interrupts the agent on average every <b>M = 100 minutes</b>. Young's approximation gives T ≈ √(2 × 2 × 100) = √400 = <b>20 minutes</b> between checkpoints. Checkpoint overhead is then about C/T = 10% of the time, and each interruption loses on average T/2 = 10 minutes. If you make the save cheap (C = 0.2 min for a git commit), T drops to about 6 minutes: save more often and lose less.</p>`,
  uses: [['Coding agents in CI', 'The pipeline, not the agent, runs tests and an end-to-end check; a pull request is opened only if the checks pass and the test count did not drop.'], ['Overnight migrations', 'A long data or code migration commits after each batch and keeps a progress file, so a crash at 3 a.m. resumes from the last batch instead of the start.'], ['Research reports', 'A checker agent verifies that every claim in the draft has a source that really says it before the report is released.'], ['Back-office automation', 'After the agent says the refund was issued, the harness reads the payment system to confirm it, instead of trusting the agent\'s message.']],
  play: {
    title: 'Interruptions vs saving strategies', desc: 'The same 30-step job (104 minutes of real work) runs four times, once per saving strategy, with the same interruptions. The simulation is computed; step lengths and costs are illustrative. Try: set <b>crashes to 0</b> and the context limit to off, so only overhead remains; add <b>crashes</b> and watch red (redone work) grow for coarse strategies; raise the <b>checkpoint cost</b> and see where per-step commits win; switch off the <b>usage limit</b>.',
    mount(el) {
      const o = { seed: 1, crashes: 2, limit: true, ctx: 12, k: 5, cc: 1.5 };
      const tbl = h('div'); const note = h('div');
      el.append(h('div', { class: 'grid2' },
        ui.slider('Crashes during the run', { min: 0, max: 5, value: o.crashes, onInput: v => { o.crashes = v; upd(); } }),
        ui.slider('Context fills after (steps)', { min: 4, max: 31, value: o.ctx, fmt: v => (v > 30 ? 'never' : v + ' steps'), onInput: v => { o.ctx = v > 30 ? 0 : v; upd(); } }),
        ui.slider('Checkpoint every k steps', { min: 1, max: 10, value: o.k, onInput: v => { o.k = v; upd(); } }),
        ui.slider('Full checkpoint cost (min)', { min: 0.3, max: 5, step: 0.1, value: o.cc, fmt: v => v.toFixed(1), onInput: v => { o.cc = v; upd(); } })),
      h('div', { class: 'row' }, ui.toggle('Usage limit at 1h10 (30 min pause, session ends)', o.limit, v => { o.limit = v; upd(); }), ui.btn('New crash times', () => { o.seed = o.seed % 40 + 1; upd(); }, 'sec sm')));
      const c = ui.canvas(el, 6 + 4 * 30 + 26);
      el.append(h('div', { class: 'row', style: { margin: '4px 0' } }, swatch('--accent', 'new work'), swatch('--bad', 'redone work'), swatch('--c4', 'saving'), swatch('--muted', 'resume'), swatch('--warn', 'usage-limit pause'), h('span', { class: 'small muted' }, 'solid line = crash or limit, dotted = context full')), note, tbl,
        small('Model: 30 steps of 2-6 min. Resuming a session costs 2 min. A progress note + commit costs 0.3 min; a session summary 1 min; a full checkpoint costs the slider value. Work since the last save is lost at an interruption. A context-full reset is handled gracefully only by strategies that save at that point.', { marginTop: '6px' }));
      let res = []; c.redraw = () => drawTimeline(c, res);
      function upd() {
        res = LR_STRATS.map(([s]) => simLong(s, o)); drawTimeline(c, res);
        const best = res.filter(r => r.done).sort((a, b) => a.time - b.time)[0];
        tbl.innerHTML = ''; tbl.append(scroll(ui.table(['Strategy', 'Total time', 'Work lost', 'Saving + resume', 'Interruptions'], res.map(r => [LR_LONG[r.strat] + (r.strat === 'ckpt' ? ' (k=' + o.k + ')' : ''), r.done ? (r === best ? '<b>' + r.time + ' min</b>' : r.time + ' min') : '<span class="bad">never finishes</span>', r.lost + ' min', r.over + ' min', r.nInt]))));
        note.innerHTML = ''; note.append(ui.callout(best ? 'Fastest: <b>' + esc(LR_LONG[best.strat]) + '</b> at ' + best.time + ' min for ' + best.work + ' min of real work.' + (res[0].done ? '' : ' With nothing saved, every interruption sends the agent back to step 1.') : 'No strategy finishes.', best ? 'good' : 'bad'));
      }
      upd();
    },
  },
  tasks: [{
    title: 'Design a check that catches false successes', desc: 'Seven agent runs just ended and every agent said "done, all tests pass". Three really did the work; four faked it. Tick the checks your harness should require (all ticked checks must pass). Your check must <b>accept all three real successes and reject all four false ones</b>.',
    hint: 'Look at each fake run and ask which single measurement exposes it. Then make sure no ticked check rejects the legitimate rounding fix.',
    mount(el, { complete }) {
      const sel = new Set(['claim']); const out = h('div'); let ok = false;
      const boxes = VR_CHECKS.map(([id, label]) => ui.toggle(label, sel.has(id), v => { if (v) sel.add(id); else sel.delete(id); upd(); }));
      el.append(h('div', {}, boxes.map(b => h('div', {}, b))), out);
      function upd() {
        const acc = vrJudge(sel); const right = VR_RUNS.filter((r, i) => acc[i] === r.real).length;
        const rows = VR_RUNS.map((r, i) => [esc(r.name), r.real ? 'real' : '<b>fake</b>', r.exit, r.tests + ' / ' + r.base, r.skip, r.edited ? 'yes' : 'no', r.e2e ? 'pass' : '<span class="bad">fail</span>', r.review ? 'approve' : 'reject', acc[i] === r.real ? '<span class="good">✓ ' + (acc[i] ? 'accepted' : 'rejected') + '</span>' : '<span class="bad">✗ ' + (acc[i] ? 'accepted' : 'rejected') + '</span>']);
        out.innerHTML = ''; out.append(scroll(ui.table(['Run', 'Truth', 'Exit', 'Tests now / before', 'New skips', 'Edited tests', 'E2E', 'Reviewer', 'Your check'], rows)),
          small(VR_RUNS.map(r => r.name + ': ' + r.story).join(' · '), { marginTop: '6px' }),
          ui.callout(right + ' of 7 runs judged correctly.', right === 7 ? 'good' : 'warn'));
        if (right === 7 && !ok) { ok = true; complete(); }
      }
      upd();
    },
  }, {
    title: 'Find the checkpoint sweet spot', desc: 'A full checkpoint costs <b>1.5 minutes</b> and the job is hit by <b>4 crashes</b> at random times. Choose the interval <b>k</b> (save every k steps) that gives the <b>lowest expected total time</b>, averaged over 200 random crash schedules. Within 2% of the best interval counts.',
    hint: 'Young: interval ≈ √(2 × cost × mean time between crashes). Four crashes in roughly 160 minutes is one every 40 minutes, and an average step takes about 3.5 minutes.',
    mount(el, { complete }) {
      const cache = {}; const get = k => cache[k] || (cache[k] = avgCkpt(k, 1.5, 4, 200));
      let best = Infinity; for (let k = 1; k <= 12; k++) best = Math.min(best, get(k).time);
      const st = { t: ui.stat('expected total time', ''), l: ui.stat('expected work lost', ''), o: ui.stat('saving + resume', '') };
      const fb = h('div'); let ok = false;
      const upd = k => {
        const r = get(k); st.t.set(r.time.toFixed(1) + ' min'); st.l.set(r.lost.toFixed(1) + ' min'); st.o.set(r.over.toFixed(1) + ' min');
        const good = r.time <= best * 1.02;
        fb.innerHTML = ''; fb.append(ui.callout(good ? 'Within 2% of the best interval. Smaller k wastes time saving; larger k loses more work per crash.' : (k <= 1 ? 'You spend more time saving than you would lose.' : 'Not the sweet spot yet: compare the time lost with the time spent saving.'), good ? 'good' : 'warn'));
        if (good && !ok) { ok = true; complete(); }
      };
      el.append(ui.slider('Checkpoint every k steps', { min: 1, max: 12, value: 10, onInput: upd }), h('div', { class: 'row' }, st.t, st.l, st.o), fb);
      upd(10);
    },
  }],
  quiz: [
    { q: 'An agent reports "all tests pass". What should the harness do before marking the task done?', o: ['Trust it; models do not lie', 'Re-run the checks itself and compare test counts and skips with the start of the run', 'Ask the agent to confirm a second time', 'Check that the reply mentions tests'], a: 1, why: 'The claim is not evidence. Only checks run by the harness, including test-integrity checks, are.' },
    { q: 'Why give the reviewer agent a fresh context instead of asking the working agent to review itself?', o: ['It is cheaper', 'The author\'s context is full of its own reasoning and assumptions; a fresh reviewer sees only the spec, the diff and the results', 'Reviewers cannot use tools', 'It removes the need for tests'], a: 1, why: 'Separation avoids the author grading its own work with the same blind spots. It complements tests; it does not replace them.' },
    { q: 'Saving progress costs 0.3 min per step and a crash loses everything since the last save. What usually works best?', o: ['Save only at the very end', 'Save after every step: cheap saves mean almost nothing is lost', 'Never save; restart from scratch', 'Save randomly'], a: 1, why: 'When saving is cheap, saving often is almost free. Expensive saves need a balanced interval (Young\'s formula).' },
  ],
  recap: ['"Done" from an agent is a claim; the harness runs the checks and decides.', 'Check the tests themselves: count, skips and changes to test configuration.', 'Use a fresh-context reviewer to raise doubts, not as the only gate.', 'Write progress to disk (progress file, feature list, commits) and start every session by reading it.', 'Make saves cheap and frequent; for expensive checkpoints use about √(2 × cost × time between interruptions).'],
};

/* ===================================================================================== */
const LESSONS = [multiAgent, agentVerification];
LML.m9c = { simMulti, maSubtasks, simLong, avgCkpt, vrJudge, VR_RUNS };
let mod = LML.byId['agent-engineering'];
if (!mod) { LML.addModule({ id: 'agent-engineering', num: 9, icon: '🧰', title: 'Agent engineering', blurb: 'Build the system around the model that makes an agent reliable.', lessons: [] }); mod = LML.byId['agent-engineering']; }
LESSONS.forEach(l => { l.module = mod; l.idx = mod.lessons.length; l.num = mod.num + '.' + (l.idx + 1); mod.lessons.push(l); });
})();
