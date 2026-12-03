/* Module 4 (part A) — Building AI applications: prompting, structured outputs, tool calling, RAG, vector DBs.
   Part B (hybrid-search, agents, mcp, evals, guardrails) lives in m4b-building.js and is merged into LML.byId['building'].lessons.
   This file also exposes the shared search toolkit as LML.search (see doc block below). */
(function () {
'use strict';
const { h, ui, M, Task, esc } = LML;

/* =====================================================================================
   SHARED SEARCH TOOLKIT  —  LML.search
   Pure functions, no DOM. Safe to use from any lesson file.

   tokenize(text, {stem=true, stop=true, compound=true}) -> string[]
        lowercases, splits on non-alphanumerics but keeps compounds like "err-4012", "v2.1.3", "sign_in"
        (emitted whole AND as parts when compound=true), drops stopwords, light stemming.
   stem(word) -> string            tiny suffix stripper (refunds/refunded/refunding -> "refund")
   STOP: Set<string>               stopword list (mutable)
   bm25Index(docs:string[], {k1=1.5, b=0.75}) -> { score(query)->number[], explain(query, i)->[{term,tf,idf,score}], idf(term), N, avgLen, tokens:string[][] }
   tfidfIndex(docs:string[])      -> { score(query)->number[] (cosine), vec(text)->sparse, vecs }
   embed(text) -> sparse vector {key: weight} ("dense-ish": synonym-group concept dims "c<id>" + small bag-of-words dims "w:<stem>", L2-normalised)
   denseIndex(docs:string[])      -> { score(query)->number[] (cosine of concept vectors), embed, vecs }
   cosine(a, b) -> number          a,b = sparse objects OR equal-length arrays
   addSynonyms('word word word' | string[])   register one more synonym group (call before building indexes)
   rank(scores:number[]) -> number[]           doc indices, best first (stable)
   rrf(scoreLists:number[][], {k=60, weights=[1,1,..]}) -> number[]   Reciprocal Rank Fusion; entries with score<=0 are treated as "not retrieved"
   chunkWords(text, size, overlap) -> string[] sliding word-window chunks
   highlight(text, query) -> html string       escapes text and wraps words whose stem occurs in the query in <mark>
   ===================================================================================== */
const S = {};
S.STOP = new Set(('a an the and or but if then else of at by for with about against between into through during before after above below to from ' +
  'in on over under again further once here there when where why how all any both each few more most other some such only own same so than too very ' +
  'can will just should now is are was were be been being am do does did doing have has had having i me my we our you your he him his she her it its ' +
  'they them their what which who whom this that these those would could may might shall must also get got us let please').split(' '));

S.stem = w => {
  if (w.length < 4 || /[0-9_.\-]/.test(w)) return w;
  if (/ies$/.test(w) && w.length > 4) w = w.slice(0, -3) + 'y';
  else if (/sses$/.test(w)) w = w.slice(0, -2);
  else if (/(ss|us|is)$/.test(w)) { /* keep */ }
  else if (/s$/.test(w)) w = w.slice(0, -1);
  if (/ied$/.test(w) && w.length > 4) w = w.slice(0, -3) + 'y';
  else {
    const m = w.match(/^(.{3,}?)(ing|ed)$/);
    if (m && /[aeiouy]/.test(m[1])) { w = m[1]; if (/([^aeioulsz])\1$/.test(w)) w = w.slice(0, -1); }
  }
  if (w.length > 3 && w.endsWith('e')) w = w.slice(0, -1);
  return w;
};

S.tokenize = (text, o = {}) => {
  const doStem = o.stem !== false, doStop = o.stop !== false, compound = o.compound !== false;
  const out = []; const src = String(text).toLowerCase().replace(/[’']/g, '');
  const re = /[a-z0-9]+(?:[_.\-][a-z0-9]+)*/g; let m;
  const push = w => { if (doStop && S.STOP.has(w)) return; out.push(doStem ? S.stem(w) : w); };
  while ((m = re.exec(src))) {
    const t = m[0];
    if (/[_.\-]/.test(t)) { if (compound) out.push(t); t.split(/[_.\-]/).forEach(push); } else push(t);
  }
  return out;
};

const _sum = a => a.reduce((p, c) => p + c, 0);
const _counts = toks => { const m = new Map(); toks.forEach(w => m.set(w, (m.get(w) || 0) + 1)); return m; };

S.bm25Index = (docs, o = {}) => {
  const k1 = o.k1 != null ? o.k1 : 1.5, b = o.b != null ? o.b : 0.75;
  const tokens = docs.map(d => S.tokenize(d)); const N = docs.length;
  const tf = tokens.map(_counts); const len = tokens.map(t => t.length);
  const df = new Map(); tf.forEach(m => m.forEach((_, w) => df.set(w, (df.get(w) || 0) + 1)));
  const avgLen = (_sum(len) / (N || 1)) || 1;
  const idf = w => { const n = df.get(w) || 0; return Math.log(1 + (N - n + 0.5) / (n + 0.5)); };
  const part = (f, i) => f * (k1 + 1) / (f + k1 * (1 - b + b * len[i] / avgLen));
  const terms = q => [...new Set(S.tokenize(q))];
  const score = q => { const qt = terms(q); return tf.map((m, i) => { let s = 0; for (const w of qt) { const f = m.get(w); if (f) s += idf(w) * part(f, i); } return s; }); };
  const explain = (q, i) => terms(q).map(w => { const f = tf[i].get(w) || 0; return { term: w, tf: f, idf: idf(w), score: f ? idf(w) * part(f, i) : 0 }; });
  return { score, explain, idf, N, avgLen, tokens, df, k1, b };
};

S.cosine = (a, b) => {
  if (Array.isArray(a)) { let d = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return na && nb ? d / Math.sqrt(na * nb) : 0; }
  let d = 0, na = 0, nb = 0;
  for (const k in a) { na += a[k] * a[k]; if (k in b) d += a[k] * b[k]; }
  for (const k in b) nb += b[k] * b[k];
  return na && nb ? d / Math.sqrt(na * nb) : 0;
};

S.tfidfIndex = docs => {
  const tokens = docs.map(d => S.tokenize(d)); const N = docs.length; const df = new Map();
  tokens.forEach(t => new Set(t).forEach(w => df.set(w, (df.get(w) || 0) + 1)));
  const idf = w => Math.log((1 + N) / (1 + (df.get(w) || 0))) + 1;
  const vecOf = toks => { const v = {}; _counts(toks).forEach((f, w) => { if (df.has(w)) v[w] = (1 + Math.log(f)) * idf(w); }); return v; };
  const vec = text => vecOf(S.tokenize(text)); const vecs = tokens.map(vecOf);
  return { vec, vecs, idf, score: q => { const qv = vec(q); return vecs.map(v => S.cosine(qv, v)); } };
};

/* synonym groups -> concept dims. Words are stemmed on registration, so inflections are covered automatically. */
S.groups = [];
S._concept = new Map();
S.addSynonyms = words => {
  const list = Array.isArray(words) ? words : String(words).split(/\s+/).filter(Boolean); const id = S.groups.length;
  S.groups.push(list);
  list.forEach(w => { const s = S.stem(w.toLowerCase()); const a = S._concept.get(s) || []; if (!a.includes(id)) a.push(id); S._concept.set(s, a); });
  return id;
};
[
  'refund reimburse reimbursement repay payback chargeback credit money-back', 'reimburse reimbursement expense expenses receipt claim spend',
  'pay payment payroll salary wage paycheck compensation', 'bill billing invoice charge fee price pricing cost subscription plan',
  'cancel cancellation terminate discontinue unsubscribe stop close', 'password passcode credential login log-in signin sign-in authenticate authentication',
  'reset recover recovery restore forgot forgotten lost regain', 'vacation holiday leave pto time-off off day-off absence break',
  'sick illness ill medical health doctor unwell', 'parental maternity paternity parent baby newborn childbirth adoption',
  'remote wfh telework home hybrid anywhere', 'office onsite workplace building desk headquarters hq',
  'laptop computer notebook macbook device hardware equipment monitor keyboard', 'security secure protect encrypt encryption safe safety',
  'vpn tunnel network wifi internet connection', 'travel trip flight airfare hotel lodging accommodation fly',
  'meal food lunch dinner restaurant snack diem', 'approve approval authorize authorization permission signoff sign-off consent',
  'manager supervisor boss lead superior', 'employee staff worker personnel colleague teammate coworker hire',
  'onboard onboarding orientation newcomer newhire join', 'training course learning education tuition workshop class certification conference',
  'benefit perk insurance healthcare dental vision 401k pension retirement', 'bonus incentive raise promotion reward equity stock',
  'performance review appraisal evaluation feedback rating', 'harassment discrimination misconduct complaint grievance whistleblower',
  'dress attire clothing uniform', 'ship shipping deliver delivery dispatch courier parcel package shipment carrier',
  'order purchase buy bought checkout cart', 'return exchange rma send-back', 'track tracking trace locate whereabouts',
  'error failure fail exception crash bug fault broken issue problem', 'timeout slow latency delay lag sluggish hang',
  'api endpoint rest webhook integration sdk', 'key token secret apikey credential', 'throttle quota limit cap threshold ratelimit',
  'account profile user member username', 'delete remove erase wipe purge deletion destroy', 'data record information dataset file document',
  'export download backup extract dump', 'upload import attach', 'email mail inbox message notification alert',
  'phone call telephone mobile cell hotline', 'contact reach support helpdesk help assistance service agent', 'hours schedule availability opening shift flex flexible',
  'install setup configure configuration deploy provision installation', 'update upgrade patch release version changelog',
  'discount coupon promo voucher sale deal offer', 'warranty guarantee coverage repair fix defective faulty',
  'privacy gdpr personal confidential pii', 'app application ios android', 'fast quick rapid speedy speed faster',
  'cheap affordable inexpensive budget economical save', 'large big huge maximum max biggest', 'small minimal minimum tiny little min',
  'carryover rollover accrue accrual unused expire expiry expiration', 'policy rule regulation guideline compliance agreement terms',
  'license licence seat entitlement', 'mfa 2fa two-factor otp authenticator verification verify', 'outage downtime unavailable offline incident down',
  'share invite collaborate collaborator', 'role access permission privilege admin administrator', 'database sql postgres db',
  'cloud server host hosting aws instance', 'commute parking transit transport bus train bike shuttle', 'wellness gym fitness mental counseling therapy',
  'fraud scam phishing suspicious malicious spam', 'breach leak compromise hack hacked', 'visitor guest badge', 'overtime extra additional',
  'resign resignation quit notice offboarding departure', 'ticket case request', 'slow lag latency sluggish', 'secure encrypt encryption tls ssl https certificate',
].forEach(g => S.addSynonyms(g));

S.embed = text => {
  const toks = S.tokenize(text); const v = {};
  _counts(toks).forEach((f, w) => {
    const wt = 1 + Math.log(f); v['w:' + w] = 0.35 * wt;
    (S._concept.get(w) || []).forEach(id => { v['c' + id] = (v['c' + id] || 0) + wt; });
  });
  let n = 0; for (const k in v) n += v[k] * v[k]; n = Math.sqrt(n) || 1; for (const k in v) v[k] /= n;
  return v;
};
S.denseIndex = docs => { const vecs = docs.map(S.embed); return { vecs, embed: S.embed, score: q => { const qv = S.embed(q); return vecs.map(v => S.cosine(qv, v)); } }; };

S.rank = scores => scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).map(x => x[1]);
S.rrf = (lists, o = {}) => {
  const k = o.k != null ? o.k : 60; const n = lists.length ? lists[0].length : 0; const out = new Array(n).fill(0);
  lists.forEach((sc, li) => { const w = o.weights ? o.weights[li] : 1; S.rank(sc).forEach((d, r) => { if (sc[d] > 1e-9) out[d] += w / (k + r + 1); }); });
  return out;
};
S.chunkWords = (text, size, overlap) => {
  const words = String(text).split(/\s+/).filter(Boolean); size = Math.max(1, Math.round(size)); overlap = M.clamp(Math.round(overlap || 0), 0, size - 1);
  const out = []; const step = size - overlap;
  for (let i = 0; i < words.length; i += step) { out.push(words.slice(i, i + size).join(' ')); if (i + size >= words.length) break; }
  return out;
};
S.highlight = (text, query) => {
  const q = new Set(S.tokenize(query)); const re = /[A-Za-z0-9]+(?:[_.\-][A-Za-z0-9]+)*/g; let out = '', last = 0, m; text = String(text);
  while ((m = re.exec(text))) {
    const low = m[0].toLowerCase(); const hit = q.has(low) || q.has(S.stem(low)) || (/[_.\-]/.test(low) && low.split(/[_.\-]/).some(p => q.has(S.stem(p)) && !S.STOP.has(p)));
    out += esc(text.slice(last, m.index)) + (hit ? '<mark>' + esc(m[0]) + '</mark>' : esc(m[0])); last = m.index + m[0].length;
  }
  return out + esc(text.slice(last));
};
LML.search = S;

/* ---------- tiny shared helpers ---------- */
const L = [];
const area = (value, rows, oninput) => { const t = h('textarea', { rows }); t.value = value; t.addEventListener('input', () => oninput && oninput(t.value)); return t; };
const lab = (text, node) => h('label', { class: 'small', style: { display: 'block', margin: '8px 0 2px' } }, h('b', {}, text), node);
const pre = (txt, st) => h('pre', { style: Object.assign({ margin: '6px 0' }, st || {}) }, txt);
const J = (o, n = 2) => JSON.stringify(o, null, n);
const wc = t => (String(t).trim().match(/\S+/g) || []).length;
const sgrid = (...k) => h('div', { style: { display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(260px,1fr))', gap: '6px 14px' } }, ...k);
const mono = { fontFamily: 'ui-monospace,Consolas,monospace', fontSize: '.85rem' };

/* =====================================================================================
   1. PROMPT ENGINEERING
   ===================================================================================== */
const VERBS = /\b(extract|classify|categori[sz]e|list|write|summari[sz]e|translate|identify|rewrite|generate|answer|compare|rank|label|convert|draft|find|determine|return|produce|detect|score)\b/i;
const LINT = [
  { id: 'role', label: 'Role / persona', pts: 10, tip: 'Say who the model is: "You are a meticulous meeting-notes analyst."', f: t => (/\byou are\b|\bact as\b|\byour role\b|\bas an? [a-z\- ]{0,25}(assistant|analyst|expert|engineer|editor|reviewer|classifier|extractor)\b/i.test(t) ? 1 : 0) },
  { id: 'task', label: 'Clear task verb', pts: 15, tip: 'Start with a precise instruction verb (extract, classify, rewrite…) and say what to do in a full sentence (7+ words).', f: t => { const s = t.split(/(?<=[.!?:])\s+|\n+/).find(x => VERBS.test(x)); return !s ? 0 : 0.5 + (wc(s) >= 7 ? 0.5 : 0); } },
  { id: 'delim', label: 'Delimited input', pts: 15, tip: 'Wrap the variable input in tags like &lt;notes&gt;…&lt;/notes&gt; (or a code fence) so instructions and data cannot be confused.', f: t => (/<([a-z_][\w\-]*)>[\s\S]*<\/\1>|```|"""|^#{2,3} /im.test(t) ? 1 : /^\s*(input|notes|text|document|email|ticket|context|transcript)\s*:/im.test(t) ? 0.5 : 0) },
  { id: 'format', label: 'Explicit output format', pts: 20, tip: 'Say exactly what the answer must look like, e.g. Return JSON: {"items": [{"task": string, "owner": string}]} — name the fields.', f: t => { const k = /\b(json|csv|table|bullet(ed)?|markdown|yaml|xml|numbered list|schema|one per line|format)\b/i.test(t); const fields = /\{\s*"|\bkeys?\b|\bfields?\b|\bcolumns?\b|\bproperties\b/i.test(t); return (k ? 0.6 : 0) + (k && fields ? 0.4 : 0); } },
  { id: 'rules', label: 'Constraints', pts: 15, tip: 'Add hard rules: "only…", "do not invent…", "at most 10 items", "must…". Two or more distinct rules score full marks.', f: t => { const ps = [/\bonly\b/i, /\bdo not\b|\bdon't\b|\bnever\b|\bavoid\b/i, /\bat most\b|\bno more than\b|\bmaximum\b|\bmax\b|\bunder \d+|\bwithin \d+|\b\d+ (words|sentences|items|bullets)\b/i, /\bexactly\b|\bmust\b|\balways\b/i, /\bat least\b/i]; return Math.min(1, ps.filter(p => p.test(t)).length / 2); } },
  { id: 'shots', label: 'Example (few-shot)', pts: 10, tip: 'Show one worked example: "Input: … Output: …". Examples beat adjectives.', f: t => (/input\s*:[\s\S]*output\s*:/i.test(t) ? 1 : /\bexamples?\b|\be\.g\.|\bfor instance\b/i.test(t) ? 0.4 : 0) },
  { id: 'edge', label: 'Edge cases / unknowns', pts: 10, tip: 'Tell it what to do when information is missing: "If there is no due date, use null. If there are no items, return an empty array."', f: t => (/\bif\b[^.\n]{0,70}\b(no|not|none|missing|unclear|unknown|cannot|empty|absent|isn't|aren't)\b/i.test(t) || /\bnull\b|\bunknown\b|"n\/a"/i.test(t) ? 1 : 0) },
  { id: 'len', label: 'Enough specifics', pts: 5, tip: 'Very short prompts leave the model guessing; add context (25+ words).', f: t => Math.min(1, wc(t) / 25) },
];
function lintPrompt(text) {
  const t = String(text || ''); const items = LINT.map(c => { const frac = M.clamp(c.f(t), 0, 1); return { id: c.id, label: c.label, max: c.pts, frac, got: Math.round(c.pts * frac * 10) / 10, tip: c.tip }; });
  return { score: Math.round(M.sum(items.map(i => i.got))), items };
}
function lintView(parent) {
  const score = ui.stat('Prompt score', '0 / 100'); const box = h('div'); parent.append(h('div', { class: 'row' }, score), box);
  return text => {
    const r = lintPrompt(text); score.set(r.score + ' / 100'); box.innerHTML = '';
    box.append(ui.table(['Check', 'Points', 'Feedback'], r.items.map(i => [(i.frac >= 0.999 ? '✅ ' : i.frac > 0 ? '🟡 ' : '⬜ ') + i.label, i.got + ' / ' + i.max, i.frac >= 0.999 ? '<span class="muted">ok</span>' : '<span class="small">' + i.tip + '</span>'])));
    return r;
  };
}

L.push({
  id: 'prompting', title: 'Prompt engineering', tagline: 'Treat a prompt like an API contract, not a wish.', time: '25 min',
  learn: `<p>A prompt is the only interface you have to a model, so write it like a <b>specification</b>: unambiguous, testable, and complete enough that a smart contractor who has never seen your project could do the job. Most "the model is bad at this" problems are really "the prompt left room for guessing" problems.</p>
<p>A solid prompt usually has these parts (order matters less than presence):</p>
<ul>
<li><b>Role</b> – who the model is acting as; sets vocabulary and standards.</li>
<li><b>Task</b> – one precise instruction verb and a goal ("<i>extract</i> every action item"), not a topic ("meetings").</li>
<li><b>Input, delimited</b> – wrap variable data in tags such as <code>&lt;notes&gt;…&lt;/notes&gt;</code>. This stops the data from being mistaken for instructions (a first line of defence against prompt injection) and makes long prompts navigable. Put long documents first and the question last.</li>
<li><b>Constraints</b> – hard rules: allowed values, length limits, "do not invent".</li>
<li><b>Output format</b> – name the fields. If a program reads the answer, use JSON (next lesson makes this enforceable).</li>
<li><b>Examples (few-shot)</b> – 1–5 input→output pairs teach format and edge cases faster than paragraphs of description. Make them diverse and correct; the model copies their quirks.</li>
<li><b>Escape hatches</b> – what to output when the answer is missing ("use null", "say you don't know"). Without one, models fill the gap with a plausible guess.</li>
</ul>
<p>Two more levers: give the model room to <b>think</b> (ask for reasoning before the final answer, or use the API's thinking and effort settings for hard problems; check your model's defaults, since many current models already think adaptively), and <b>iterate empirically</b> – change one thing, re-run on a fixed set of test inputs, compare. That is what the Evals lesson automates. Finally, remember that anything inside a prompt is also an attack surface when it contains untrusted text.</p>`,
  example: `<p><b>Task:</b> turn meeting notes into action items for a project tool.</p>
<p><b>Vague prompt</b> – <code>Summarize this meeting.</code> Output varies each run: a paragraph today, bullets tomorrow, no owners, no dates. Your parser breaks.</p>
<p><b>Engineered prompt</b></p>
<pre>You are a meticulous project coordinator.
Extract every action item from the meeting notes between the &lt;notes&gt; tags.

&lt;notes&gt;
Sam will send the revised budget to finance by Friday. We agreed the
launch slips a week. Priya to book the venue (no date yet).
&lt;/notes&gt;

Rules:
- Only include tasks that have a named owner. Do not invent owners.
- Return at most 10 items.
Return JSON: {"items": [{"task": string, "owner": string, "due": string|null}]}
If there is no due date use null. If there are no action items return {"items": []}.

Example
Input: "Lee will fix the login bug tomorrow."
Output: {"items":[{"task":"fix the login bug","owner":"Lee","due":"tomorrow"}]}</pre>
<p><b>Typical result:</b> <code>{"items":[{"task":"send the revised budget to finance","owner":"Sam","due":"Friday"},{"task":"book the venue","owner":"Priya","due":null}]}</code>. The "launch slips" decision is correctly <i>not</i> listed (no owner), and Priya's missing date became <code>null</code> instead of a guess — each rule in the prompt maps to one behaviour you can test.</p>`,
  uses: [['Support triage', 'Classify and route tickets with a fixed label set and JSON output that a queue system can consume.'], ['Data extraction', 'Pull invoice fields, contract clauses or meeting action items out of messy text.'], ['Code assistants', 'System prompts that fix style, allowed libraries and review rules for every request.'], ['Content pipelines', 'Rewrite, translate and summarise with brand-voice constraints and few-shot examples.']],
  play: {
    title: 'Prompt builder + linter', desc: 'Toggle each section on and off and watch the composed prompt and the score change. Try the <b>Vague</b> preset, then switch sections back on one at a time to see which gives the biggest jump (output format and delimiters are worth the most). Edit the ticket text and add a second example. (The linter is a set of heuristics — a teaching aid, not a measure of real model quality.)',
    mount(el) {
      const F = {
        role: { on: true, v: 'a support-triage assistant for a SaaS company', label: 'Role' },
        task: { on: true, v: 'Classify the customer ticket below into exactly one category and assign a priority.', label: 'Task' },
        input: { on: true, v: 'Hi, I was charged twice for my Pro plan this month (invoice #4471). Please fix this ASAP, I need it before our finance close on Friday. - Dana', label: 'Ticket text (delimit with tags)' },
        rules: { on: true, v: 'Use only these categories: billing, bug, how-to, account, other.\nDo not add explanations or any text outside the JSON.\nIf the ticket is unclear, use category "other".', label: 'Constraints (one per line)' },
        format: { on: true, v: 'Return JSON only: {"category": string, "priority": "low" | "medium" | "high"}', label: 'Output format' },
        shots: { on: true, v: 'Input: The export button crashes the app.\nOutput: {"category":"bug","priority":"medium"}', label: 'Example (Input/Output)' },
      };
      const GOODTASK = F.task.v;
      const compose = () => {
        const p = []; if (F.role.on) p.push('You are ' + F.role.v + '.');
        p.push(F.task.v);
        p.push(F.input.on ? '<ticket>\n' + F.input.v + '\n</ticket>' : F.input.v);
        if (F.rules.on) p.push('Rules:\n' + F.rules.v.split('\n').filter(Boolean).map(x => '- ' + x).join('\n'));
        if (F.format.on) p.push('Output format:\n' + F.format.v);
        if (F.shots.on) p.push('Example:\n<example>\n' + F.shots.v + '\n</example>');
        return p.join('\n\n');
      };
      const out = pre('', mono); const lint = h('div'); const info = h('div', { class: 'small muted' });
      const upd = lintView(lint);
      const refresh = () => { const t = compose(); out.textContent = t; info.textContent = wc(t) + ' words · ≈ ' + Math.ceil(t.length / 4) + ' tokens (rule of thumb: 4 chars ≈ 1 token)'; upd(t); };
      const checks = {}; const left = h('div'); const areas = {};
      Object.entries(F).forEach(([k, f]) => {
        const ta = area(f.v, k === 'input' || k === 'rules' || k === 'shots' ? 3 : 2, v => { f.v = v; refresh(); });
        const tg = ui.toggle(f.label, f.on, v => { f.on = v; refresh(); });
        checks[k] = tg; areas[k] = ta; left.append(h('div', { style: { margin: '6px 0' } }, tg, ta));
      });
      const preset = name => { const on = name === 'good'; ['role', 'input', 'rules', 'format', 'shots'].forEach(k => { F[k].on = on; checks[k].set(on); }); F.task.v = on ? GOODTASK : 'classify this ticket'; areas.task.value = F.task.v; refresh(); };
      const real = h('pre', { style: { display: 'none' } });
      const runBtn = ui.btn('Run on a real model', async () => { real.style.display = ''; real.textContent = 'Running…'; try { real.textContent = await LML.llm.ask({ user: compose(), max_tokens: 400 }); } catch (e) { real.textContent = 'Error: ' + e.message; } }, 'sec');
      el.append(h('div', { class: 'row' }, ui.seg([['good', 'Well-structured'], ['vague', 'Vague']], 'good', preset), LML.llm.has() ? runBtn : h('span', { class: 'small muted' }, 'Add an API key in Settings to run the prompt on a real model.')));
      el.append(h('div', { class: 'grid2' }, left, h('div', {}, h('b', { class: 'small' }, 'Composed prompt'), out, info)), lint, real);
      refresh();
    },
  },
  tasks: [{
    title: 'Rewrite the vague prompt', desc: 'A teammate shipped the prompt <code>summarize this</code> to turn meeting notes into action items. Rewrite it so it scores <b>80+</b> on the linter and is actually about extracting <b>action items</b> from meeting <b>notes</b>.',
    hint: 'Role, an instruction sentence naming "action items" and the notes, <code>&lt;notes&gt;</code> tags, 2+ rules (only / do not / at most), a JSON format with named fields, an Input/Output example, and what to do when nothing is found.',
    mount(el, { complete }) {
      const ta = area('summarize this', 9); const lint = h('div'); const goals = h('div', { class: 'small' }); const upd = lintView(lint);
      const check = () => {
        const t = ta.value; const r = upd(t); const g = [[r.score >= 80, 'Score ≥ 80 (now ' + r.score + ')'], [/action[\s-]?items?/i.test(t), 'Mentions "action items"'], [/\bnotes?\b|\bmeeting\b|\btranscript\b/i.test(t), 'Refers to the meeting notes']];
        goals.innerHTML = g.map(x => (x[0] ? '✅ ' : '⬜ ') + x[1]).join(' &nbsp; ');
        if (g.every(x => x[0])) complete();
      };
      ta.addEventListener('input', check); el.append(ta, goals, lint); check();
    },
  }],
  quiz: [
    { q: 'Why wrap untrusted input in tags such as <code>&lt;notes&gt;…&lt;/notes&gt;</code>?', o: ['It makes the prompt shorter', 'It separates data from instructions, reducing confusion and some injection attacks', 'The API requires XML', 'It lowers the price per token'], a: 1, why: 'Delimiters make the boundary explicit; they are not a complete security measure but remove a lot of ambiguity.' },
    { q: 'Which addition most improves a prompt whose output is parsed by code?', o: ['"Be very careful"', 'A named-field output format plus an example', 'Writing it in capital letters', 'A longer role description'], a: 1, why: 'Explicit fields and a worked example constrain the shape of the answer; emphasis words do not.' },
    { q: 'You changed the prompt and the three examples you tried look better. What next?', o: ['Ship it', 'Re-run a fixed test set and compare scores before/after', 'Add more adjectives', 'Switch to a bigger model'], a: 1, why: 'Prompts are code: change one thing, measure on the same inputs (see the Evals lesson).' },
  ],
  recap: ['A prompt is a spec: role, task, delimited input, constraints, output format, examples, and an escape hatch for missing info.', 'Few-shot examples teach format and edge cases better than adjectives.', 'Name the output fields; if code consumes the answer, ask for JSON.', 'Delimit untrusted input, and put long documents first, the question last.', 'Iterate against a fixed test set instead of eyeballing single outputs.'],
});

/* =====================================================================================
   2. STRUCTURED OUTPUTS
   ===================================================================================== */
function validate(sc, v, path = '$') {
  const errs = []; sc = sc || {};
  const tyName = x => (x === null ? 'null' : Array.isArray(x) ? 'array' : typeof x);
  const isType = (t, x) => (t === 'number' ? typeof x === 'number' && isFinite(x) : t === 'integer' ? Number.isInteger(x) : t === 'null' ? x === null : t === 'array' ? Array.isArray(x) : t === 'object' ? x !== null && typeof x === 'object' && !Array.isArray(x) : typeof x === t);
  if (sc.type) {
    const ts = [].concat(sc.type);
    if (!ts.some(t => isType(t, v))) { errs.push(`${path}: expected ${ts.join(' or ')}, got ${tyName(v)}${typeof v === 'string' || typeof v === 'number' ? ' ' + JSON.stringify(v) : ''}`); return errs; }
  }
  if (sc.enum && !sc.enum.some(e => JSON.stringify(e) === JSON.stringify(v))) errs.push(`${path}: ${JSON.stringify(v)} is not one of ${JSON.stringify(sc.enum)}`);
  if ('const' in sc && JSON.stringify(sc.const) !== JSON.stringify(v)) errs.push(`${path}: must equal ${JSON.stringify(sc.const)}`);
  if (typeof v === 'string') {
    if (sc.minLength != null && v.length < sc.minLength) errs.push(`${path}: string shorter than minLength ${sc.minLength}`);
    if (sc.maxLength != null && v.length > sc.maxLength) errs.push(`${path}: string longer than maxLength ${sc.maxLength}`);
    if (sc.pattern) { try { if (!new RegExp(sc.pattern).test(v)) errs.push(`${path}: does not match pattern ${sc.pattern}`); } catch (e) { errs.push(`${path}: bad pattern in schema`); } }
  }
  if (typeof v === 'number') {
    if (sc.minimum != null && v < sc.minimum) errs.push(`${path}: ${v} is below minimum ${sc.minimum}`);
    if (sc.maximum != null && v > sc.maximum) errs.push(`${path}: ${v} is above maximum ${sc.maximum}`);
  }
  if (Array.isArray(v)) {
    if (sc.minItems != null && v.length < sc.minItems) errs.push(`${path}: needs at least ${sc.minItems} items (has ${v.length})`);
    if (sc.maxItems != null && v.length > sc.maxItems) errs.push(`${path}: at most ${sc.maxItems} items allowed (has ${v.length})`);
    if (sc.items) v.forEach((x, i) => errs.push(...validate(sc.items, x, `${path}[${i}]`)));
  }
  if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
    (sc.required || []).forEach(k => { if (!(k in v)) errs.push(`${path}: missing required property "${k}"`); });
    const props = sc.properties || {};
    Object.keys(v).forEach(k => {
      if (props[k]) errs.push(...validate(props[k], v[k], `${path}.${k}`));
      else if (sc.additionalProperties === false) errs.push(`${path}: unexpected property "${k}"`);
    });
  }
  return errs;
}
function extractJson(text) {
  const s = String(text); const start = s.search(/[{[]/); if (start < 0) return null;
  const open = s[start], close = open === '{' ? '}' : ']'; let depth = 0, inStr = false, esc_ = false;
  for (let i = start; i < s.length; i++) {
    const c = s[i];
    if (inStr) { if (esc_) esc_ = false; else if (c === '\\') esc_ = true; else if (c === '"') inStr = false; continue; }
    if (c === '"') inStr = true; else if (c === open) depth++; else if (c === close && --depth === 0) return s.slice(start, i + 1);
  }
  return null;
}
/* strict check used by playground and task: the whole text must be JSON, then it must satisfy the schema */
function checkOutput(schema, text) {
  let v; try { v = JSON.parse(text); } catch (e) { return { parsed: false, errors: ['Not valid JSON: ' + e.message], value: undefined }; }
  return { parsed: true, errors: validate(schema, v), value: v };
}
const TICKET_SCHEMA = { type: 'object', properties: { customer: { type: 'string', minLength: 1 }, priority: { type: 'integer', minimum: 1, maximum: 5 }, category: { type: 'string', enum: ['billing', 'bug', 'how-to', 'other'] }, tags: { type: 'array', items: { type: 'string' }, maxItems: 3 } }, required: ['customer', 'priority', 'category'], additionalProperties: false };
const SO_SAMPLES = {
  'Valid': '{"customer":"Ada Lovelace","priority":2,"category":"billing","tags":["refund"]}',
  'Missing field': '{"customer":"Ada Lovelace","priority":2}',
  'Wrong type': '{"customer":"Ada Lovelace","priority":"2","category":"billing"}',
  'Prose around JSON': 'Sure! Here is the JSON you asked for:\n```json\n{"customer":"Ada Lovelace","priority":2,"category":"billing"}\n```\nLet me know if you need anything else!',
  'Enum violation': '{"customer":"Ada Lovelace","priority":2,"category":"Billing issue"}',
  'Extra + range': '{"customer":"Ada Lovelace","priority":9,"category":"bug","note":"urgent!!"}',
  'Trailing comma': '{"customer":"Ada Lovelace","priority":2,"category":"bug",}',
};
const CD = {
  schema: { type: 'object', properties: { sentiment: { type: 'string', enum: ['positive', 'negative', 'neutral'] }, score: { type: 'integer', minimum: 1, maximum: 5 } }, required: ['sentiment', 'score'], additionalProperties: false },
  slots: [
    { name: 'start of output', pre: '', toks: [['{', 3.0, true], ['Sure! {', 2.4, false], ['```json\n{', 1.4, false], ['Here is the JSON: {', 1.0, false]] },
    { name: 'value of "sentiment"', pre: '"sentiment": ', toks: [['"positive"', 2.2, true], ['"negative"', 0.4, true], ['"neutral"', 0.8, true], ['"Positive"', 1.6, false], ['"mixed"', 1.0, false], ['"very positive"', 0.9, false]] },
    { name: 'value of "score"', pre: ', "score": ', toks: [['5', 1.6, true], ['4', 1.9, true], ['3', 0.5, true], ['2', -0.5, true], ['10', 0.6, false], ['"4"', 1.0, false], ['four', 0.2, false]] },
  ],
};
function cdProbs(slot, constrained) { const lg = slot.toks.map(t => (constrained && !t[2] ? -Infinity : t[1])); return M.softmax(lg); }
function cdGenerate(constrained, rnd) {
  let text = '';
  CD.slots.forEach(s => { const p = cdProbs(s, constrained); text += s.pre + s.toks[M.sample(p, rnd)][0]; });
  return text + '}';
}

L.push({
  id: 'structured-outputs', title: 'Structured outputs', tagline: 'Make model answers something your code can trust.', time: '25 min',
  learn: `<p>Free text is fine for chat, but software needs <b>data</b>: a priority between 1 and 5, a category from a fixed list, a date. If you ask a model for JSON in the prompt, you will usually get JSON — and occasionally prose around it, a missing field, <code>"2"</code> instead of <code>2</code>, or an invented category. A backend that crashes 1 time in 50 is not production-ready.</p>
<p>There are three layers of defence, from weakest to strongest:</p>
<ul>
<li><b>Ask nicely</b> – describe the format and show an example (prompting lesson). Cheap, but only probabilistic.</li>
<li><b>Validate and retry</b> – parse the output, check it against a <b>JSON Schema</b> (types, required fields, enums, ranges), and on failure send the error list back to the model: "your output failed validation: …, return corrected JSON". Two retries fix most failures. This is the same pattern as validating any untrusted API input — the model is an untrusted producer.</li>
<li><b>Constrained decoding</b> – the provider compiles your schema into a grammar and, at each generation step, <i>masks every token that would break it</i> (sets its probability to zero) before sampling. Invalid JSON becomes impossible, not just unlikely. Provider "structured outputs" modes and open-source libraries (outlines, llama.cpp grammars) work this way.</li>
</ul>
<p><b>What constraints do not give you:</b> correctness. The model can return a perfectly valid <code>{"priority": 5}</code> for a trivial ticket. Schemas guarantee <i>shape</i>; evals check <i>substance</i>. Keep schemas simple (few nested levels, enums over free text) and put a short "description" on each field – the model reads them.</p>
<p>The validator in the playground is a small real JSON Schema subset (type, required, properties, enum, items, min/max, minLength/maxLength, pattern, additionalProperties). Real projects use Zod, Pydantic, Ajv or the SDK's built-in parsing.</p>`,
  example: `<p><b>Schema</b> (a ticket): <code>priority</code> is an integer 1–5, <code>category</code> one of billing | bug | how-to | other, no extra properties.</p>
<p><b>Raw model output:</b></p>
<pre>{"customer": "Ada Lovelace", "priority": "2", "category": "Billing issue", "note": "urgent"}</pre>
<p><b>Validator report:</b></p>
<pre>$.priority: expected integer, got string "2"
$.category: "Billing issue" is not one of ["billing","bug","how-to","other"]
$: unexpected property "note"</pre>
<p><b>Retry message you send back</b> (the model sees its own answer + the errors):</p>
<pre>Your previous output failed validation:
- $.priority: expected integer, got string "2"
- ...
Return only corrected JSON.</pre>
<p>With constrained decoding the first two errors cannot happen at all: at the token for <code>category</code> the grammar allows only the four enum values, and at <code>priority</code> only an integer. Numeric limits such as 1–5 are not enforced by every provider\'s constrained decoding, so still validate them in your code. The other remaining risk is <i>semantic</i> (was it really a "bug"?), which is what evals measure.</p>`,
  uses: [['Data extraction pipelines', 'Invoices, resumes or emails become rows in your database with guaranteed column types.'], ['Classifiers & routers', 'Return exactly one label from a fixed enum so a switch statement can act on it.'], ['Tool arguments', 'Function-calling arguments are schema-validated JSON — the same machinery (next lesson).'], ['UI generation', 'Models return component trees or form specs that your front end renders safely.']],
  play: {
    title: 'JSON Schema validator + constrained decoding', desc: 'Tab 1: pick the broken samples and read the error list; try <b>Prose around JSON</b> and click "Extract JSON" (the cheap fix for markdown fences), then edit the schema (e.g. change the enum). Tab 2: switch constraining off, generate 500 outputs and see how often a model that is "usually right" produces invalid JSON; switch it on and see 100%.',
    mount(el) {
      ui.tabs(el, [
        { id: 'val', label: 'Validator', mount(p) {
          const sch = area(J(TICKET_SCHEMA), 12); const out = area(SO_SAMPLES['Wrong type'], 5); const res = h('div'); const retry = pre('', mono);
          const run = () => {
            res.innerHTML = ''; let schema; try { schema = JSON.parse(sch.value); } catch (e) { res.append(ui.callout('Schema is not valid JSON: ' + esc(e.message), 'warn')); retry.style.display = 'none'; return; }
            const r = checkOutput(schema, out.value);
            res.append(ui.callout(r.parsed ? (r.errors.length ? '❌ Parsed, but fails the schema (' + r.errors.length + ' error' + (r.errors.length > 1 ? 's' : '') + ')' : '✅ Valid JSON and valid against the schema') : '❌ ' + esc(r.errors[0]), r.errors.length ? 'bad' : 'good'));
            if (r.parsed && r.errors.length) res.append(h('ul', {}, r.errors.map(e => h('li', { class: 'small' }, h('code', {}, e)))));
            retry.style.display = r.errors.length ? '' : 'none';
            retry.textContent = 'Retry message to send back to the model:\nYour previous output failed validation:\n' + r.errors.map(e => '- ' + e).join('\n') + '\nReturn only corrected JSON.';
          };
          sch.addEventListener('input', run); out.addEventListener('input', run);
          const samples = ui.seg(Object.keys(SO_SAMPLES).map(k => [k, k]), 'Wrong type', k => { out.value = SO_SAMPLES[k]; run(); });
          const ext = ui.btn('Extract JSON from text', () => { const j = extractJson(out.value); if (j) { out.value = j; run(); } else LML.toast('No JSON object found'); }, 'sec sm');
          const live = h('pre', { style: { display: 'none' } });
          const liveBtn = ui.btn('Extract from free text with a real model', async () => { live.style.display = ''; live.textContent = 'Running…'; try { const t = await LML.llm.ask({ system: 'Return only JSON matching this schema, no prose:\n' + sch.value, user: 'Ada Lovelace writes: "I was billed twice and need this fixed today, it is blocking our payroll."', max_tokens: 300 }); out.value = t; live.textContent = 'Raw model output copied into the box above.'; run(); } catch (e) { live.textContent = 'Error: ' + e.message; } }, 'sec sm');
          p.append(h('div', { class: 'grid2' }, h('div', {}, lab('Schema (editable)', sch)), h('div', {}, lab('Model output (editable)', out), h('div', { class: 'row' }, samples), h('div', { class: 'row' }, ext, LML.llm.has() ? liveBtn : null), live)), res, retry);
          run();
        } },
        { id: 'cd', label: 'Constrained decoding', mount(p) {
          let on = true; const bars = []; const rnd = M.rng(11);
          const wrap = h('div'); const status = h('div'); const sample = pre('', mono);
          CD.slots.forEach(s => { const box = h('div', { style: { margin: '10px 0' } }, h('b', { class: 'small' }, 'Next token: ' + s.name)); wrap.append(box); bars.push(ui.bars(box, s.toks.map(t => t[0].replace(/\n/g, '\\n')))); });
          const draw = () => CD.slots.forEach((s, i) => { const pr = cdProbs(s, on); bars[i](pr, { dim: s.toks.map(t => on && !t[2]), colors: s.toks.map(t => (t[2] ? '' : 'var(--bad)')) }); });
          const gen1 = () => { const t = cdGenerate(on, rnd); const r = checkOutput(CD.schema, t); sample.textContent = t + '\n→ ' + (r.errors.length ? '❌ ' + r.errors[0] : '✅ valid'); };
          const genN = () => { let ok = 0; const n = 500; for (let i = 0; i < n; i++) if (!checkOutput(CD.schema, cdGenerate(on, rnd)).errors.length) ok++; status.innerHTML = ''; status.append(ui.stat('Valid outputs', (ok / n * 100).toFixed(1) + '%'), ui.stat('Samples', n)); };
          p.append(h('div', { class: 'row' }, ui.toggle('Constrain decoding to the schema', true, v => { on = v; draw(); status.innerHTML = ''; }), ui.btn('Generate 1', gen1, 'sec'), ui.btn('Generate 500', genN)), ui.callout('<b>Illustrative:</b> the token probabilities are hand-authored to mimic a chatty model, but the masking, renormalising, sampling and validation here are real. Red bars are tokens the schema forbids — with constraints on, their probability is set to 0 and the rest renormalised.'), wrap, status, sample);
          draw(); gen1();
        } },
      ]);
    },
  },
  tasks: [{
    title: 'Repair three broken outputs', desc: 'Edit each model output until it parses as strict JSON <b>and</b> validates against its schema, keeping the facts the model got right (names, amounts, SKUs). The last schema is strict: no extra properties.',
    hint: 'Stage 1: delete everything except the JSON object. Stage 2: invoice_id must be a string, total a number, paid a boolean, qty at least 1. Stage 3: priority 1–5, category exactly one of the enum values, remove unexpected properties, keep at most 3 tags.',
    mount(el, { complete }) {
      const stages = [
        { title: 'Stage 1 — parse errors', schema: { type: 'object', properties: { name: { type: 'string' }, age: { type: 'integer' } }, required: ['name', 'age'] }, start: 'Here is the JSON you asked for:\n{"name": "Ada Lovelace", "age": 36}\nHope that helps!', must: v => v.name === 'Ada Lovelace' && v.age === 36 },
        { title: 'Stage 2 — types & ranges', schema: { type: 'object', properties: { invoice_id: { type: 'string' }, total: { type: 'number' }, paid: { type: 'boolean' }, items: { type: 'array', minItems: 1, items: { type: 'object', properties: { sku: { type: 'string' }, qty: { type: 'integer', minimum: 1 } }, required: ['sku', 'qty'] } } }, required: ['invoice_id', 'total', 'paid', 'items'] }, start: '{"invoice_id": 10234, "total": "199.90", "paid": "yes", "items": [{"sku": "A-1", "qty": 0}]}', must: v => v.total === 199.9 && v.items && v.items[0] && v.items[0].sku === 'A-1' },
        { title: 'Stage 3 — enums & strictness', schema: TICKET_SCHEMA, start: '{"customer": "Grace Hopper", "priority": 9, "category": "Billing issue", "note": "urgent!", "tags": ["a", "b", "c", "d"]}', must: v => v.customer === 'Grace Hopper' },
      ];
      const done = stages.map(() => false); const sum = h('div', { class: 'small' });
      stages.forEach((s, i) => {
        const ta = area(s.start, 4); const st = h('div', { class: 'small' });
        const check = () => {
          const r = checkOutput(s.schema, ta.value); const valid = r.parsed && !r.errors.length;
          done[i] = valid && s.must(r.value);
          st.innerHTML = done[i] ? '<span class="good">✅ valid</span>' : '<span class="bad">' + esc((valid ? ['Valid, but you changed a fact the model got right.'] : r.errors).slice(0, 4).join(' | ')) + '</span>';
          sum.textContent = done.filter(Boolean).length + ' / ' + stages.length + ' fixed';
          if (done.every(Boolean)) complete();
        };
        ta.addEventListener('input', check);
        el.append(h('div', { style: { margin: '12px 0' } }, h('b', {}, s.title), lab('Schema', pre(J(s.schema, 0), mono)), lab('Model output (edit me)', ta), st)); check();
      });
      el.append(sum);
    },
  }],
  quiz: [
    { q: 'What does constrained decoding guarantee?', o: ['The answer is factually correct', 'The output conforms to the schema/grammar', 'The model never refuses', 'Lower latency'], a: 1, why: 'It masks invalid tokens, so shape is guaranteed — correctness of the content is still a separate problem.' },
    { q: 'Validation fails on a prompt-only JSON request. Best production response?', o: ['Crash and alert', 'Retry with the validation errors appended, max 2 times, then fall back/queue', 'Silently drop the request', 'Regex out the fields'], a: 1, why: 'Feeding the concrete errors back usually fixes the output; cap retries and have a fallback.' },
    { q: 'Which schema choice usually gives more reliable classification?', o: ['<code>category: string</code>', '<code>category: enum [billing, bug, how-to, other]</code>', 'No schema, just a prose instruction', '<code>category: any</code>'], a: 1, why: 'Enums remove the model\'s freedom to invent labels, and with constrained decoding make invalid labels impossible.' },
  ],
  recap: ['Prompting for JSON is probabilistic; treat model output as untrusted input and validate it.', 'JSON Schema describes shape: types, required, enums, ranges, additionalProperties.', 'Validate → feed errors back → retry (capped) is the portable fallback.', 'Constrained decoding masks forbidden tokens so invalid output cannot be sampled.', 'A valid shape is not a correct answer — measure quality with evals.'],
});

/* =====================================================================================
   3. TOOL / FUNCTION CALLING
   ===================================================================================== */
const CITIES = { 'paris': [18, 'cloudy'], 'tokyo': [24, 'sunny'], 'london': [14, 'rain'], 'new york': [21, 'partly cloudy'], 'berlin': [16, 'windy'], 'sydney': [26, 'sunny'], 'mumbai': [31, 'humid'] };
const TOOL_DOCS = [
  { title: 'Refund policy', text: 'Refunds are available within 30 days of purchase for unused subscriptions. Annual plans are refunded pro rata.' },
  { title: 'Vacation policy', text: 'Full-time staff get 25 days of paid vacation per year; 5 unused days can be carried over.' },
  { title: 'Password reset', text: 'To reset your password click "Forgot password" on the sign-in page; the email link expires after 30 minutes.' },
  { title: 'API rate limits', text: 'The API allows 600 requests per minute per key. Exceeding it returns HTTP 429 with a Retry-After header.' },
  { title: 'Expense claims', text: 'Submit expense claims within 30 days with an itemised receipt. Claims under $50 are approved automatically.' },
];
let _docIdx = null;
function safeCalc(expr) {
  const s = String(expr).replace(/\s+/g, ''); if (!/^[0-9+\-*/^().]+$/.test(s)) throw new Error('Unsupported characters in expression');
  let i = 0;
  const peek = () => s[i];
  const num = () => { const m = /^(\d+(\.\d+)?|\.\d+)/.exec(s.slice(i)); if (!m) throw new Error('Expected a number at position ' + i); i += m[0].length; return parseFloat(m[0]); };
  const prim = () => { if (peek() === '(') { i++; const v = add(); if (peek() !== ')') throw new Error('Missing )'); i++; return v; } if (peek() === '-') { i++; return -prim(); } if (peek() === '+') { i++; return prim(); } return num(); };
  const pow = () => { const b = prim(); if (peek() === '^') { i++; return Math.pow(b, pow()); } return b; };
  const mul = () => { let v = pow(); while (peek() === '*' || peek() === '/') { const o = s[i++]; const r = pow(); if (o === '/' && r === 0) throw new Error('Division by zero'); v = o === '*' ? v * r : v / r; } return v; };
  const add = () => { let v = mul(); while (peek() === '+' || peek() === '-') { const o = s[i++]; const r = mul(); v = o === '+' ? v + r : v - r; } return v; };
  const v = add(); if (i < s.length) throw new Error('Unexpected "' + s[i] + '"'); return Math.round(v * 1e9) / 1e9;
}
const TOOLS = {
  get_weather: {
    def: { name: 'get_weather', description: 'Get the current weather for a city. Returns temperature in Celsius and a short condition.', input_schema: { type: 'object', properties: { city: { type: 'string', description: 'City name, e.g. "Paris"' } }, required: ['city'] } },
    run(inp) { const c = CITIES[String(inp.city || '').toLowerCase()]; return c ? { ok: true, value: { city: inp.city, temp_c: c[0], condition: c[1] } } : { ok: false, value: { error: 'Unknown city "' + inp.city + '". Known cities: ' + Object.keys(CITIES).join(', ') } }; },
  },
  calculator: {
    def: { name: 'calculator', description: 'Evaluate an arithmetic expression with + - * / ^ and parentheses. Use for any exact maths.', input_schema: { type: 'object', properties: { expression: { type: 'string', description: 'e.g. "12 * (3 + 4)"' } }, required: ['expression'] } },
    run(inp) { try { return { ok: true, value: { result: safeCalc(inp.expression) } }; } catch (e) { return { ok: false, value: { error: e.message } }; } },
  },
  search_docs: {
    def: { name: 'search_docs', description: 'Search the company knowledge base and return the best matching articles.', input_schema: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] } },
    run(inp) { _docIdx = _docIdx || S.bm25Index(TOOL_DOCS.map(d => d.title + ' ' + d.text)); const sc = _docIdx.score(inp.query || ''); const best = S.rank(sc).filter(i => sc[i] > 0).slice(0, 2); return { ok: true, value: { results: best.map(i => TOOL_DOCS[i]) } }; },
  },
};
const TOOL_DEFS = Object.values(TOOLS).map(t => t.def);
function mockPlan(q) {
  const calls = []; const low = q.toLowerCase();
  if (/weather|temperature|forecast|rain|how (hot|cold|warm)/.test(low)) {
    const found = Object.keys(CITIES).filter(c => low.includes(c));
    if (found.length) found.forEach(c => calls.push({ name: 'get_weather', input: { city: c.replace(/\b\w/g, x => x.toUpperCase()) } }));
    else { const m = /\bin ([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)?)/.exec(q); calls.push({ name: 'get_weather', input: { city: m ? m[1] : 'Unknown' } }); }
  }
  const em = q.match(/[\d(][\d\s.+\-*/^()x×]*[\d)]/g); const ex = em && em.slice().sort((a, b) => b.length - a.length).find(e => /[+\-*/^x×]/.test(e));
  if (ex) calls.push({ name: 'calculator', input: { expression: ex.trim().replace(/[x×]/g, '*') } });
  if (/\b(policy|handbook|docs?|refund|vacation|leave|password|expenses?|rate limit|how (do|can) i)\b/.test(low)) calls.push({ name: 'search_docs', input: { query: q.replace(/[?]/g, '') } });
  return calls;
}
function mockAnswer(calls, results) {
  return calls.map((c, i) => {
    const r = results[i];
    if (!r.ok) return 'I could not complete "' + c.name + '": ' + r.value.error;
    if (c.name === 'get_weather') return r.value.city + ' is ' + r.value.temp_c + '°C and ' + r.value.condition + '.';
    if (c.name === 'calculator') return c.input.expression + ' = ' + r.value.result + '.';
    const top = r.value.results[0]; return top ? top.title + ': ' + top.text : 'I found nothing relevant in the docs.';
  }).join(' ');
}
function toolSteps(q) {
  const calls = mockPlan(q); const user = { role: 'user', content: q }; const steps = [];
  steps.push({ title: '1. Your app → API', note: 'Every request carries the <b>tool definitions</b> plus the conversation so far. The model never sees your code, only these descriptions — so the descriptions are prompts.', obj: { model: 'claude-sonnet-5-5', max_tokens: 1024, tools: TOOL_DEFS, messages: [user] } });
  if (!calls.length) { steps.push({ title: '2. API → your app', note: 'No tool is relevant, so the model just answers (<code>stop_reason: "end_turn"</code>). The loop ends.', obj: { role: 'assistant', content: [{ type: 'text', text: 'No tool needed — I would answer this from my own knowledge.' }], stop_reason: 'end_turn' } }); return steps; }
  const uses = calls.map((c, i) => ({ type: 'tool_use', id: 'toolu_0' + (i + 1), name: c.name, input: c.input }));
  const asst = { role: 'assistant', content: [{ type: 'text', text: "I'll look that up." }, ...uses], stop_reason: 'tool_use' };
  steps.push({ title: '2. API → your app: the model asks for ' + (uses.length > 1 ? uses.length + ' tools in parallel' : 'a tool'), note: '<code>stop_reason: "tool_use"</code> means "run these and come back". The model has <b>not</b> run anything — it only produced structured arguments.', obj: asst });
  const results = uses.map(u => TOOLS[u.name].run(u.input));
  steps.push({ title: '3. Your code runs the tool(s)', note: 'This is ordinary code in <i>your</i> process. Validate the arguments first — they are model output, i.e. untrusted input.', log: uses.map((u, i) => u.name + '(' + JSON.stringify(u.input) + ')  →  ' + (results[i].ok ? '' : 'ERROR ') + JSON.stringify(results[i].value)).join('\n') });
  const trs = uses.map((u, i) => Object.assign({ type: 'tool_result', tool_use_id: u.id, content: JSON.stringify(results[i].value) }, results[i].ok ? {} : { is_error: true }));
  steps.push({ title: '4. Your app → API: results go back', note: 'A new request: the whole history again (user + assistant tool_use) plus a <code>tool_result</code> for each <code>tool_use</code> id. Shown: the new message.', obj: { role: 'user', content: trs } });
  steps.push({ title: '5. API → your app: final answer', note: 'With results in context the model writes the user-facing answer. It could also request more tools — real agents loop until <code>end_turn</code>.', obj: { role: 'assistant', content: [{ type: 'text', text: mockAnswer(calls, results) }], stop_reason: 'end_turn' } });
  return steps;
}
function checkToolDef(txt) {
  let d; try { d = JSON.parse(txt); } catch (e) { return { ok: false, checks: [[false, 'Valid JSON (' + e.message + ')']] }; }
  d = d || {}; const sc = d.input_schema; const tk = sc && sc.properties && sc.properties.ticker;
  const checks = [
    [d.name === 'get_stock_price', '<code>name</code> is "get_stock_price"'],
    [typeof d.description === 'string' && d.description.trim().length >= 20, '<code>description</code> is at least 20 characters (what it does and returns)'],
    [!!sc && sc.type === 'object', '<code>input_schema.type</code> is "object"'],
    [!!tk && tk.type === 'string', '<code>properties.ticker.type</code> is "string"'],
    [!!sc && Array.isArray(sc.required) && sc.required.includes('ticker'), '<code>required</code> contains "ticker"'],
  ];
  return { ok: checks.every(c => c[0]), checks };
}

L.push({
  id: 'tool-calling', title: 'Tool / function calling', tagline: 'How a model that only emits text gets to act on the world.', time: '25 min',
  learn: `<p>A language model can only produce text. <b>Tool calling</b> (a.k.a. function calling) turns that text into actions with a simple protocol: you describe your functions to the model as JSON Schema; when it decides one is needed it replies with a <b>structured request</b> (name + JSON arguments) instead of an answer; <i>your code</i> runs the function and sends the result back; the model then writes the final answer. The model never executes anything.</p>
<p>The loop, in API terms:</p>
<ol>
<li>Send <code>tools</code> (name, description, <code>input_schema</code>) + <code>messages</code>.</li>
<li>If the response has <code>stop_reason: "tool_use"</code>, it contains one or more <code>tool_use</code> blocks, each with an <code>id</code>, <code>name</code> and <code>input</code>. Several can appear in one turn — run them in parallel.</li>
<li>Execute them, then append a user message with a <code>tool_result</code> block per call (matching <code>tool_use_id</code>; set <code>is_error: true</code> on failure so the model can recover).</li>
<li>Call the API again. Repeat until <code>stop_reason</code> is <code>end_turn</code>. Cap the number of iterations.</li>
</ol>
<p><b>Design guidance.</b> The name and description are prompts — write them like docs for a new colleague: when to use the tool, what it returns, units, limits. Keep arguments flat and typed (enums beat free text). Return concise, relevant data (not 5 MB of JSON), and make errors informative ("Unknown city, try one of …"). Treat arguments as <b>untrusted input</b>: validate, authorise by the end user's permissions, rate-limit, and require confirmation before irreversible actions (sending email, payments). This protocol is exactly what agents (later) and MCP (a standard for sharing tools) are built on.</p>`,
  example: `<p>User: <i>"What's the weather in Paris, and what is 12 × (3 + 4)?"</i></p>
<pre>assistant → {"stop_reason":"tool_use","content":[
  {"type":"tool_use","id":"toolu_01","name":"get_weather","input":{"city":"Paris"}},
  {"type":"tool_use","id":"toolu_02","name":"calculator","input":{"expression":"12 * (3 + 4)"}}]}

your code → get_weather({"city":"Paris"})   = {"temp_c":18,"condition":"cloudy"}
            calculator({"expression":"12 * (3 + 4)"}) = {"result":84}

user      → [{"type":"tool_result","tool_use_id":"toolu_01","content":"{\\"temp_c\\":18,...}"},
             {"type":"tool_result","tool_use_id":"toolu_02","content":"{\\"result\\":84}"}]

assistant → "Paris is 18°C and cloudy. 12 × (3 + 4) = 84."</pre>
<p>Notice the calculator: LLMs are unreliable at exact arithmetic, so we hand that sub-task to deterministic code. The same idea covers database lookups, search, sending messages and anything with side effects.</p>`,
  uses: [['Chat assistants with live data', 'Weather, order status, calendar and CRM lookups instead of hallucinated answers.'], ['Text-to-SQL / analytics', 'The model writes a query as tool arguments; your code runs it read-only and returns rows.'], ['Coding agents', 'read_file, run_tests and edit_file tools in a loop.'], ['Workflow automation', 'Create tickets, send emails or update records — with approval gates.']],
  play: {
    title: 'Step through the tool-calling loop', desc: 'Click <b>Next step</b> to walk through each message. Try the sample questions: two cities plus maths (parallel tool calls), an unknown city (the tool returns an error and the model reports it), a docs question, and a question needing no tool. The "model" is a rule-based stand-in (illustrative), but the message formats are the real ones and the tools really run.',
    mount(el) {
      const samples = ["What's the weather in Paris and Tokyo, and what is 12 * (3 + 4)?", 'What is the weather in Atlantis?', 'How do I reset my password?', 'Calculate (2 + 3) ^ 2 / 5', 'Tell me a joke about databases'];
      let steps = toolSteps(samples[0]); let at = 1;
      const box = h('div'); const inp = h('input', { type: 'text', style: { width: '100%' } }); inp.value = samples[0];
      const next = ui.btn('Next step ▶', () => { if (at < steps.length) { at++; render(); } });
      const render = () => {
        box.innerHTML = '';
        steps.slice(0, at).forEach((s, i) => {
          const card = h('div', { class: 'card', style: { margin: '8px 0', borderLeft: i === at - 1 ? '4px solid var(--accent)' : '' } }, h('b', {}, s.title), h('div', { class: 'small muted', html: s.note }));
          if (s.obj) card.append(pre(J(s.obj), Object.assign({ maxHeight: '260px' }, mono))); if (s.log) card.append(pre(s.log, mono)); box.append(card);
        });
        next.disabled = at >= steps.length; next.textContent = at >= steps.length ? 'Done' : 'Next step ▶';
      };
      const reset = () => { steps = toolSteps(inp.value); at = 1; render(); };
      const sel = ui.select(samples.map((s, i) => [i, s.length > 50 ? s.slice(0, 48) + '…' : s]), 0, v => { inp.value = samples[+v]; reset(); });
      inp.addEventListener('change', reset);
      const defs = h('details', {}, h('summary', { class: 'small' }, 'Tool definitions sent in every request'), pre(J(TOOL_DEFS), mono));
      el.append(h('div', { class: 'row' }, sel), lab('User question (edit and press Enter)', inp), h('div', { class: 'row' }, next, ui.btn('Run all', () => { at = steps.length; render(); }, 'sec'), ui.btn('Reset', reset, 'sec')), defs, box);
      render();
    },
  },
  tasks: [{
    title: 'Write a tool definition', desc: 'Write the JSON tool definition for a function <code>get_stock_price</code> that takes a stock ticker symbol (string, required) and returns the latest price. Use the Anthropic format: <code>name</code>, <code>description</code>, <code>input_schema</code>.',
    hint: 'Shape: <pre>{"name":"…","description":"…(what it does, what it returns)","input_schema":{"type":"object","properties":{"ticker":{"type":"string"}},"required":["ticker"]}}</pre>',
    mount(el, { complete }) {
      const ta = area('{\n  "name": "get_stock_price"\n}', 9); const st = h('div', { class: 'small' });
      const check = () => { const r = checkToolDef(ta.value); st.innerHTML = r.checks.map(c => (c[0] ? '✅ ' : '⬜ ') + c[1]).join('<br>'); if (r.ok) complete(); };
      ta.addEventListener('input', check); el.append(ta, st); check();
    },
  }, {
    title: 'Who does what?', desc: 'Select <b>all</b> statements that are true about tool calling.',
    mount(el, { complete }) {
      Task.multi(el, { q: 'Which statements are true?', options: ['The model executes the function on the provider\'s servers.', 'Your code runs the function and returns a <code>tool_result</code> that references the <code>tool_use</code> id.', 'The model can request several tools in a single turn.', 'Tool descriptions barely matter; only the name is used.', 'Arguments produced by the model should be validated before you execute anything.'], correct: [1, 2, 4], why: 'The model only emits structured requests; your code executes, validates and decides what is allowed.' }, complete);
    },
  }],
  quiz: [
    { q: 'The API returns <code>stop_reason: "tool_use"</code>. What do you do?', o: ['Show the JSON to the user', 'Run the requested tool(s), append tool_result messages, call the API again', 'Retry the same request', 'Nothing; the answer is complete'], a: 1, why: 'tool_use means the model is waiting for results; the loop ends at end_turn.' },
    { q: 'Why give the model a calculator tool instead of letting it do arithmetic?', o: ['Tools are free', 'LLMs predict tokens and are unreliable at exact maths; code is exact', 'The model cannot do any maths', 'To reduce the context window'], a: 1, why: 'Delegate deterministic work to deterministic code.' },
    { q: 'A tool fails (unknown city). Best behaviour?', o: ['Crash the request', 'Return a tool_result with is_error and a helpful message so the model can recover', 'Return an empty string', 'Make up a plausible result'], a: 1, why: 'Informative errors let the model retry with corrected arguments or explain the problem.' },
  ],
  recap: ['The model emits structured tool requests; your code executes them — the model never runs anything.', 'Loop: send tools → tool_use → run → tool_result → repeat until end_turn (with an iteration cap).', 'Names and descriptions are prompts; keep arguments typed and flat.', 'Treat arguments as untrusted: validate, authorise, confirm irreversible actions.', 'Return errors as tool_results (is_error) so the model can recover.'],
});

LML._m4 = { lintPrompt, validate, checkOutput, extractJson, checkToolDef, safeCalc, mockPlan, toolSteps, cdGenerate, TICKET_SCHEMA };
/* =====================================================================================
   4. RAG
   ===================================================================================== */
const HANDBOOK = [
  ['Annual leave', 'Full-time employees receive 25 days of paid annual leave per calendar year, plus public holidays. Up to 5 unused days may be carried over into the next year and must be used by 31 March. Leave requests are approved by your manager in the HR portal at least two weeks ahead for absences longer than five days.'],
  ['Sick leave', 'Employees can take up to 10 days of paid sick leave a year without a doctor\'s note. After three consecutive sick days a medical certificate is required. Tell your manager before 10:00 on the first day of absence.'],
  ['Parental leave', 'Primary caregivers receive 16 weeks of fully paid parental leave; secondary caregivers receive 6 weeks. Leave can start up to 4 weeks before the due date and must be used within the first 12 months after birth or adoption.'],
  ['Remote work', 'Staff may work remotely up to 3 days per week. Core hours are 10:00 to 15:00 in your local time zone, when you must be reachable. Working from another country for more than 14 days per year requires approval from HR for tax and legal reasons.'],
  ['Expense reimbursement', 'Submit expenses in the Expensify app within 30 days of purchase with an itemised receipt. Claims under $50 are approved automatically; larger claims need manager approval. Reimbursement is paid with the next payroll run, usually within 10 working days.'],
  ['Business travel', 'Book flights and hotels through the Acme Travel portal. Economy class is required for flights under 6 hours. Hotel stays are capped at $180 per night in most cities, and the daily meal allowance is $60. Trips need manager approval before booking.'],
  ['Equipment', 'New hires receive a laptop and a monitor on their first day. Laptops are replaced every 3 years. A lost or stolen device must be reported to IT Security within 24 hours. Personal devices may not store customer data.'],
  ['Passwords and security', 'Passwords must have at least 14 characters and are rotated only when compromised. Multi-factor authentication is mandatory for all systems. Report phishing emails by forwarding them to security@acme.example. Use the company VPN on public Wi-Fi.'],
  ['Learning budget', 'Every employee has a $1,500 annual learning budget for courses, books and conferences. Conference travel is charged to the team budget, not the learning budget. Unused learning budget does not roll over.'],
  ['Performance reviews', 'Reviews happen twice a year, in June and December. Each review combines a self-assessment, peer feedback from three colleagues, and a manager rating on a 1 to 5 scale. Salary changes take effect on 1 January and 1 July.'],
  ['Onboarding', 'In your first week you will meet your buddy, complete the security training and set up your accounts. A 30-60-90 day plan is agreed with your manager in week two. Probation lasts 6 months, with a notice period of 1 month.'],
  ['Office and visitors', 'The office is open from 07:00 to 20:00 on weekdays. Visitors must register at reception and wear a badge. Bicycle parking is free; car parking costs $40 per month and is allocated by lottery.'],
];
const HB_TEXT = HANDBOOK.map(p => p[0] + '. ' + p[1]).join('\n\n');
/* [question, phrase that must appear in the retrieved context] — the first four are the task's test set */
const RAG_QS = [
  ['How many days of paid annual leave do I get per year?', '25 days of paid annual leave'],
  ['What is the meal allowance when I travel for work?', 'daily meal allowance is $60'],
  ['How soon must I tell IT if my laptop is stolen?', 'reported to IT Security within 24 hours'],
  ['What is the minimum password length?', 'at least 14 characters'],
  ['Can I work from another country?', 'more than 14 days per year'],
  ['When do salary changes take effect?', '1 January and 1 July'],
];
const _ragCache = {};
function ragIndex(text, size, overlap, method) {
  const key = method + '|' + size + '|' + overlap; let c = _ragCache[key];
  if (!c || c.text !== text) {
    const chunks = S.chunkWords(text, size, overlap);
    c = _ragCache[key] = { text, chunks, idx: method === 'bm25' ? S.bm25Index(chunks) : method === 'tfidf' ? S.tfidfIndex(chunks) : S.denseIndex(chunks) };
  }
  return c;
}
/* retrieve: returns {chunks, picked:[{i,score,text}], words, context} */
function ragRun(text, q, o) {
  const c = ragIndex(text, o.size, o.overlap, o.method || 'dense'); const sc = c.idx.score(q);
  const picked = S.rank(sc).filter(i => sc[i] > 0).slice(0, o.k).map(i => ({ i, score: sc[i], text: c.chunks[i] }));
  return { chunks: c.chunks, scores: sc, picked, words: M.sum(picked.map(p => wc(p.text))), context: picked.map(p => p.text).join('\n---\n') };
}
const ragFound = (ctx, phrase) => ctx.replace(/\s+/g, ' ').toLowerCase().includes(phrase.toLowerCase());
function ragPrompt(q, picked) {
  return 'Answer the question using ONLY the context below. If the answer is not in the context, say "I don\'t know". Cite chunk numbers like [1].\n\n<context>\n' + picked.map((p, n) => '[' + (n + 1) + '] ' + p.text).join('\n') + '\n</context>\n\nQuestion: ' + q;
}
function ragExample() {
  const q = RAG_QS[1][0]; const o = { size: 60, overlap: 10, k: 2, method: 'dense' }; const r = ragRun(HB_TEXT, q, o);
  return `<p><b>Corpus:</b> the 12-paragraph "Acme handbook" below (${wc(HB_TEXT)} words). <b>Question:</b> <i>"${q}"</i></p>
<ol>
<li><b>Chunk</b> – sliding windows of ${o.size} words with ${o.overlap} words of overlap → <b>${r.chunks.length} chunks</b>.</li>
<li><b>Embed + index</b> – each chunk becomes a vector (here: the toy TF-IDF + synonym-concept embedding from the playground; in production an embedding model) stored in an index.</li>
<li><b>Retrieve</b> – the question is embedded the same way and compared to every chunk with cosine similarity. Top ${o.k} scores: <code>${r.picked.map(p => p.score.toFixed(2)).join('</code>, <code>')}</code> (chunk #${r.picked.map(p => p.i + 1).join(', #')}).</li>
<li><b>Augment</b> – the top ${o.k} chunks (${r.words} words) go into the prompt:
<pre>${esc(ragPrompt(q, r.picked))}</pre></li>
<li><b>Generate</b> – the model answers from the supplied text. Is the needed phrase in the context? <b>${ragFound(r.context, RAG_QS[1][1]) ? 'Yes' : 'No'}</b> (checked by the playground's "answer in context?" test). Notice that the handbook says "business travel" while the question says "travel for work": retrieval works on similarity, not exact matches, and the figure in the answer comes from the document, not from the model's memory.</li>
</ol>`;
}

L.push({
  id: 'rag', title: 'Retrieval-augmented generation (RAG)', tagline: 'Give the model the right pages before it answers.', time: '35 min',
  learn: `<p>Models know nothing about your private documents and their training data goes stale. <b>RAG</b> fixes this without retraining: at question time you <i>retrieve</i> the few passages most likely to contain the answer and paste them into the prompt, instructing the model to answer only from them. The model becomes a reader, not a memoriser — and you can show citations.</p>
<p><b>Offline (indexing):</b> load documents → <b>chunk</b> them → turn each chunk into an <b>embedding</b> (a vector where similar meaning means a nearby direction) → store vectors + text + metadata in an index (next lesson). <b>Online (query):</b> embed the question with the same model → fetch the <b>top-k</b> nearest chunks → build a prompt (instructions + context + question) → generate → return answer with sources.</p>
<p><b>Chunking decides most of your quality.</b> Too small and the answer is cut in half or lacks context; too large and the chunk is mostly noise, diluting the embedding and burning tokens. Overlap protects facts that straddle a boundary. Better still, split on structure (headings, paragraphs, code blocks) and keep the heading with each chunk. <b>top-k</b> is the same trade-off: low k misses the answer, high k adds distractors and cost (and models can lose information in the middle of long contexts).</p>
<p><b>Debug in two halves.</b> A wrong answer is either a <i>retrieval</i> failure (the right chunk was never fetched — fix chunking, embeddings, hybrid search, reranking) or a <i>generation</i> failure (the chunk was there but ignored or misread — fix the prompt, add citations, use a stronger model). Measure retrieval alone with questions that have a known source passage (recall@k), as the task on the Tasks page does. Other production concerns: re-index when documents change, filter by user permissions <i>at retrieval time</i>, and consider just using a long context (plus prompt caching) when the whole corpus fits in a few hundred thousand tokens.</p>
<p>The playground's embedding is a <b>toy</b>: TF-IDF weights plus hand-made synonym groups, which behaves like a very small semantic model. Real embedding models are neural networks but are used identically.</p>`,
  example: ragExample(),
  uses: [['Internal knowledge bots', 'HR, IT and policy questions answered from the wiki with links to the source page.'], ['Customer support copilots', 'Draft replies grounded in help-centre articles and past resolved tickets.'], ['Code & docs search', 'Ask questions of a repository or API reference; retrieve the relevant functions or sections.'], ['Legal & research assistants', 'Answer from contracts or papers and quote the exact passage.']],
  play: {
    title: 'RAG pipeline on the Acme handbook', desc: 'Pick a sample question and watch retrieval. Try: (1) chunk size 15, overlap 0, top-k 3 — the laptop and salary questions fail because the answer phrase is cut across chunks; (2) chunk size 60, overlap 10, top-k 1 — the meal-allowance question fails because the best chunk is not the one holding the figure; (3) chunk size 150, top-k 8 — everything is retrieved and the prompt is huge; (4) compare the three retrievers on your own questions. Edit the handbook text or type your own questions (the answer check only works for the samples).',
    mount(el) {
      let text = HB_TEXT; let q = RAG_QS[0][0];
      const sSize = ui.slider('Chunk size (words)', { min: 10, max: 200, step: 5, value: 60, onInput: run }); const sOv = ui.slider('Overlap (words)', { min: 0, max: 100, step: 5, value: 10, onInput: run });
      const sK = ui.slider('Top-k', { min: 1, max: 8, step: 1, value: 3, onInput: run });
      let method = 'dense'; const segM = ui.seg([['dense', 'Toy embedding'], ['tfidf', 'TF-IDF'], ['bm25', 'BM25']], 'dense', v => { method = v; run(); });
      const inp = h('input', { type: 'text', style: { width: '100%' } }); inp.value = q; inp.addEventListener('input', () => { q = inp.value; run(); });
      const sel = ui.select(RAG_QS.map((x, i) => [i, x[0]]), 0, v => { inp.value = q = RAG_QS[+v][0]; run(); });
      const ta = area(text, 10, v => { text = v; run(); });
      const stats = h('div'); const map = h('div', { style: { margin: '6px 0' } }); const res = h('div'); const prm = pre('', mono); const ans = h('div'); const verdict = h('div');
      function run() {
        const o = { size: sSize.get(), overlap: sOv.get(), k: sK.get(), method }; const r = ragRun(text, q, o);
        stats.innerHTML = ''; stats.append(ui.stat('Chunks', r.chunks.length), ui.stat('Retrieved words', r.words), ui.stat('Prompt tokens ≈', Math.ceil((r.words + 40 + wc(q)) * 1.3)));
        map.innerHTML = ''; const pick = new Set(r.picked.map(p => p.i)); const mx = Math.max(...r.scores, 1e-9);
        r.chunks.forEach((c, i) => map.append(h('span', { title: 'chunk ' + (i + 1) + ' score ' + r.scores[i].toFixed(3), style: { display: 'inline-block', width: '14px', height: '14px', margin: '1px', borderRadius: '3px', background: pick.has(i) ? 'var(--accent)' : 'var(--panel2)', border: '1px solid var(--border)', opacity: pick.has(i) ? 1 : 0.4 + 0.6 * (r.scores[i] / mx) } })));
        res.innerHTML = ''; if (!r.picked.length) res.append(ui.callout('No chunk shares any term or concept with the question.', 'warn'));
        r.picked.forEach((p, n) => res.append(h('div', { class: 'card', style: { margin: '6px 0', padding: '10px 12px' } }, h('div', { class: 'small muted' }, '#' + (n + 1) + ' · chunk ' + (p.i + 1) + ' · similarity ' + p.score.toFixed(3) + ' · ' + wc(p.text) + ' words'), h('div', { class: 'small', html: S.highlight(p.text, q) }))));
        prm.textContent = ragPrompt(q, r.picked);
        const known = RAG_QS.find(x => x[0] === q); verdict.innerHTML = '';
        if (known) { const ok = ragFound(r.context, known[1]); verdict.append(ui.callout((ok ? '✅ The context contains the answer: ' : '❌ The context does NOT contain the answer: ') + '<code>' + esc(known[1]) + '</code>' + (ok ? '' : ' — a model can only guess or say "I don\'t know". This is a retrieval failure.'), ok ? 'good' : 'bad')); }
        const sents = r.context.split(/(?<=[.!?])\s+|\n---\n/).filter(x => wc(x) > 2); ans.innerHTML = '';
        if (sents.length) { const bi = S.bm25Index(sents); const ss = bi.score(q); const b = M.argmax(ss); ans.append(h('div', { class: 'small' }, h('b', {}, 'Stand-in "answer" (best sentence of the context, extractive — a real LLM would phrase it): '), ss[b] > 0 ? sents[b] : "I don't know.")); }
      }
      el.append(h('div', { class: 'row' }, sel), lab('Question', inp), sgrid(sSize, sOv, sK), h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'Retriever:'), segM), h('details', {}, h('summary', { class: 'small' }, 'Edit the handbook (re-chunks and re-indexes live)'), ta), stats, h('div', { class: 'small muted' }, 'Chunk map — blue = retrieved, fainter = less similar:'), map, verdict, res, lab('Assembled prompt sent to the LLM', prm), ans);
      run();
    },
  },
  tasks: [{
    title: 'Tune the retriever', desc: 'Four test questions each have a phrase that must appear in the retrieved context (toy embedding retriever). Choose chunk size, overlap and top-k so that <b>all four</b> contexts contain their answer phrase while each context stays within <b>200 words</b> (context costs money and attention).',
    hint: 'Chunks that are too small cut the answer phrase in half (overlap helps); chunks that are too large blow the word budget when k grows. Try size 40, overlap 10, top-k 2–3, then move one slider at a time and watch which question flips.',
    mount(el, { complete }) {
      const sSize = ui.slider('Chunk size (words)', { min: 10, max: 200, step: 5, value: 25, onInput: run }); const sOv = ui.slider('Overlap (words)', { min: 0, max: 100, step: 5, value: 0, onInput: run }); const sK = ui.slider('Top-k', { min: 1, max: 8, step: 1, value: 2, onInput: run });
      const tb = h('div'); const vd = h('div');
      function run() {
        const rs = ragEval(sSize.get(), sOv.get(), sK.get()); tb.innerHTML = '';
        tb.append(ui.table(['Question', 'Needed phrase', 'Found?', 'Context words'], rs.map(r => [esc(r.q), '<code>' + esc(r.a) + '</code>', r.found ? '✅' : '❌', r.words + (r.words > 200 ? ' ⚠️ over budget' : '')])));
        const ok = rs.every(r => r.found && r.words <= 200); vd.innerHTML = ''; vd.append(ui.callout(ok ? '✅ All four answerable within the budget.' : rs.filter(r => r.found).length + ' / 4 answerable' + (rs.some(r => r.words > 200) ? ' · some contexts exceed 200 words' : ''), ok ? 'good' : ''));
        if (ok) complete();
      }
      el.append(sgrid(sSize, sOv, sK), tb, vd); run();
    },
  }, {
    title: 'Order the pipeline', desc: 'Put the RAG steps in the order they happen.',
    mount(el, { complete }) {
      Task.order(el, { items: ['Split the documents into chunks', 'Embed every chunk and store the vectors in an index', 'Embed the user\'s question with the same embedding model', 'Retrieve the top-k most similar chunks', 'Build a prompt: instructions + retrieved context + question', 'Generate the answer (with citations) from that prompt'], why: 'Indexing happens once, offline (steps 1–2); steps 3–6 happen for every question.' }, complete);
    },
  }],
  quiz: [
    { q: 'The correct answer exists in your handbook but the bot says "I don\'t know". Where do you look first?', o: ['Retrieval: was the right chunk in the top-k?', 'Increase the model temperature', 'Fine-tune the model', 'Shorten the system prompt'], a: 0, why: 'If the chunk never reaches the prompt the generator cannot use it — check retrieval first.' },
    { q: 'What is the main purpose of chunk overlap?', o: ['To make search faster', 'To avoid losing facts that straddle a chunk boundary', 'To reduce embedding cost', 'To rank results'], a: 1, why: 'Overlap repeats boundary text so a sentence cut in one chunk is whole in the next (at the price of some duplication).' },
    { q: 'Why filter retrieved documents by the user\'s permissions?', o: ['It improves recall', 'Otherwise the bot can leak documents the user may not read', 'The embedding model requires it', 'It lowers latency'], a: 1, why: 'Retrieval is a data-access path — enforce access control there, not in the prompt.' },
  ],
  recap: ['RAG = retrieve relevant chunks, put them in the prompt, answer only from them.', 'Chunk size, overlap and top-k are the first knobs: too small loses context, too large adds noise and cost.', 'Embeddings map meaning to vectors; cosine similarity ranks chunks.', 'Debug retrieval and generation separately; test retrieval with recall@k on known question→passage pairs.', 'Enforce permissions at retrieval and re-index when sources change.'],
});
function ragEval(size, overlap, k) {
  return RAG_QS.slice(0, 4).map(([q, a]) => { const r = ragRun(HB_TEXT, q, { size, overlap, k, method: 'dense' }); return { q, a, found: ragFound(r.context, a), words: r.words }; });
}

/* =====================================================================================
   5. VECTOR DATABASES
   ===================================================================================== */
const V_CEN = [[.15, .2], [.38, .14], [.62, .22], [.86, .18], [.9, .45], [.68, .5], [.45, .42], [.2, .48], [.14, .78], [.4, .72], [.65, .82], [.88, .8]];
const d2 = (a, b) => (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]);
const VDB = {};
function vdbData() {
  if (VDB.d) return VDB.d;
  const r = M.rng(2024); const pts = [];
  V_CEN.forEach((c, ci) => { const s = 0.07 + 0.02 * (ci % 3); for (let i = 0; i < 34; i++) pts.push([M.clamp(c[0] + M.randn(r) * s, .01, .99), M.clamp(c[1] + M.randn(r) * s, .01, .99)]); });
  const queries = []; for (let i = 0; i < 40; i++) { const p = pts[Math.floor(r() * pts.length)]; queries.push([M.clamp(p[0] + M.randn(r) * .05, .01, .99), M.clamp(p[1] + M.randn(r) * .05, .01, .99)]); }
  const d = VDB.d = { pts, queries }; d.exact = queries.map(q => exactTop(pts, q)); return d;
}
function exactTop(pts, q, k = 5) { return pts.map((p, i) => [d2(p, q), i]).sort((a, b) => a[0] - b[0]).slice(0, k).map(x => x[1]); }
function kmeans(pts, k, seed = 7) {
  const r = M.rng(seed); const cs = [pts[Math.floor(r() * pts.length)].slice()];
  while (cs.length < k) { const d = pts.map(p => Math.min(...cs.map(c => d2(p, c)))); let x = r() * M.sum(d), i = 0; for (; i < d.length - 1; i++) { x -= d[i]; if (x <= 0) break; } cs.push(pts[i].slice()); }
  const asg = new Array(pts.length).fill(0);
  for (let it = 0; it < 25; it++) {
    let ch = false; pts.forEach((p, i) => { let b = 0, bd = Infinity; cs.forEach((c, j) => { const d = d2(p, c); if (d < bd) { bd = d; b = j; } }); if (asg[i] !== b) { asg[i] = b; ch = true; } });
    const sx = cs.map(() => [0, 0, 0]); pts.forEach((p, i) => { const s = sx[asg[i]]; s[0] += p[0]; s[1] += p[1]; s[2]++; }); sx.forEach((s, j) => { if (s[2]) cs[j] = [s[0] / s[2], s[1] / s[2]]; });
    if (!ch) break;
  }
  const cells = cs.map(() => []); asg.forEach((a, i) => cells[a].push(i)); return { cs, asg, cells };
}
function vdbKm(n) { const key = 'k' + n; if (!VDB[key]) VDB[key] = kmeans(vdbData().pts, n); return VDB[key]; }
function ivfSearch(q, nlist, nprobe, k = 5) {
  const { pts } = vdbData(); const km = vdbKm(nlist);
  const order = km.cs.map((c, j) => [d2(c, q), j]).sort((a, b) => a[0] - b[0]).slice(0, Math.min(nprobe, nlist)).map(x => x[1]);
  const cand = []; order.forEach(j => cand.push(...km.cells[j]));
  return { top: cand.map(i => [d2(pts[i], q), i]).sort((a, b) => a[0] - b[0]).slice(0, k).map(x => x[1]), comps: cand.length + nlist, cells: new Set(order) };
}
function vdbGraph() {
  if (VDB.g) return VDB.g; const { pts } = vdbData(); const r = M.rng(3); const adj = pts.map(() => new Set());
  pts.forEach((p, i) => { pts.map((q, j) => [d2(p, q), j]).filter(x => x[1] !== i).sort((a, b) => a[0] - b[0]).slice(0, 6).forEach(([, j]) => { adj[i].add(j); adj[j].add(i); }); for (let t = 0; t < 2; t++) { const j = Math.floor(r() * pts.length); if (j !== i) { adj[i].add(j); adj[j].add(i); } } });
  return (VDB.g = adj.map(s => [...s]));
}
function graphSearch(q, ef, k = 5) {
  const { pts } = vdbData(); const adj = vdbGraph(); const dist = i => d2(pts[i], q); const seen = new Set([0]);
  const cand = [[dist(0), 0]]; let res = [[dist(0), 0]];
  while (cand.length) {
    cand.sort((a, b) => a[0] - b[0]); const [dc, c] = cand.shift(); if (res.length >= ef && dc > res[ef - 1][0]) break;
    for (const nb of adj[c]) {
      if (seen.has(nb)) continue; seen.add(nb); const d = dist(nb);
      if (res.length < ef || d < res[res.length - 1][0]) { cand.push([d, nb]); res.push([d, nb]); res.sort((a, b) => a[0] - b[0]); if (res.length > ef) res.pop(); }
    }
  }
  res.sort((a, b) => a[0] - b[0]); return { top: res.slice(0, k).map(x => x[1]), comps: seen.size, seen };
}
const recallOf = (top, ex) => top.filter(x => ex.includes(x)).length / ex.length;
/* average over the 40 stored queries; cost = distance computations / N (brute force = 1.0) */
function vdbEval(mode, a, b) {
  const key = 'e' + mode + a + '_' + b; if (VDB[key]) return VDB[key]; const d = vdbData(); let rec = 0, cost = 0;
  d.queries.forEach((q, i) => { const r = mode === 'ivf' ? ivfSearch(q, a, b) : graphSearch(q, a); rec += recallOf(r.top, d.exact[i]); cost += r.comps / d.pts.length; });
  return (VDB[key] = { recall: rec / d.queries.length, cost: cost / d.queries.length });
}

L.push({
  id: 'vector-db', title: 'Vector databases', tagline: 'Find the nearest of a billion vectors without comparing them all.', time: '30 min',
  learn: `<p>RAG needs one operation, fast: <b>given a query vector, return the k most similar stored vectors</b> (nearest-neighbour search). Brute force compares the query with every vector: for 10 million 768-dimensional float vectors that is ~30 GB of memory and 10 million distance computations <i>per query</i>. A <b>vector database</b> (or a vector index inside Postgres/Elasticsearch/Redis) trades a little accuracy for orders of magnitude of speed — <b>approximate nearest neighbour (ANN)</b> search.</p>
<p><b>The two classic ANN indexes</b></p>
<ul>
<li><b>IVF (inverted file):</b> cluster the vectors with k-means into <code>nlist</code> cells. At query time find the <code>nprobe</code> nearest centroids and scan only their members. Bigger <code>nprobe</code> → higher recall, more work. Weakness: a true neighbour sitting just across a cell boundary is missed when <code>nprobe</code> is too small.</li>
<li><b>HNSW (hierarchical navigable small world):</b> a graph where each vector links to near neighbours, plus sparse long-range links on upper layers. Search greedily hops towards the query, keeping a beam of <code>efSearch</code> candidates. Very high recall at low latency, but the graph lives in RAM and building it is slower. (The third mode in the playground is a single-layer version of this idea.)</li>
</ul>
<p>Production add-ons: <b>product quantization</b> compresses vectors 8–32× at some recall cost; <b>metadata filters</b> ("tenant = 42, year ≥ 2024") are combined with vector search; upserts and deletes must be handled without full rebuilds. Common choices: <b>pgvector</b> (if you already run Postgres and have ≤ a few million vectors), Qdrant, Weaviate, Milvus, Pinecone, or FAISS as a library.</p>
<p><b>How to tune:</b> pick a recall target (e.g. 95% recall@10 versus exact search on a sample of real queries), then use the cheapest <code>nprobe</code>/<code>efSearch</code> that reaches it, and watch p95 latency, memory and cost. Measure recall against <b>exact</b> search — otherwise you only know the index is fast, not whether it still finds the right chunks. Distance metrics: for normalised embeddings, cosine similarity, dot product and (inverted) Euclidean distance rank identically.</p>`,
  example: `<p><b>Scale example:</b> 10,000,000 vectors × 768 dims × 4 bytes ≈ <b>30.7 GB</b>. Brute force = 10,000,000 distance computations per query.</p>
<p>IVF with <code>nlist = 4096</code> (≈ √N is a common starting point) and <code>nprobe = 16</code>:</p>
<pre>compare query with 4,096 centroids            =  4,096
scan 16 cells × (10,000,000 / 4,096 ≈ 2,441)   = 39,062
total                                          ≈ 43,158 computations  (0.43 % of brute force → ≈ 230× less work)</pre>
<p>If the true nearest neighbour is in the 17th-closest cell it is missed — that is the recall loss. Doubling <code>nprobe</code> to 32 roughly doubles the work (≈ 82k computations) and recovers most misses. The Playground page does exactly this on 408 two-dimensional points so you can <i>see</i> which cells are scanned and which neighbours are lost.</p>`,
  uses: [['RAG retrieval', 'Millions of chunk embeddings searched in milliseconds with metadata filters per tenant.'], ['Semantic search & recommendations', '"Similar products", "more like this", duplicate detection.'], ['Image & audio search', 'Embeddings of images/audio make non-text search possible.'], ['Agent memory', 'Store past conversations and facts as vectors and recall the relevant ones.']],
  play: {
    title: 'Exact vs IVF vs graph search', desc: 'Click or drag on the canvas to move the query. <b>Exact</b> checks all points. <b>IVF</b>: points are coloured by k-means cell; only the bright cells are scanned. Try nlist 16 with nprobe 1 and drag the query to a cell border: a true neighbour (red ring) is missed. Raise nprobe until the 40-query average recall reaches ~0.99 and compare the work. <b>Graph</b> shows a navigable-small-world search whose cost grows with efSearch.',
    mount(el) {
      const d = vdbData(); const pts = d.pts; const N = pts.length; const HT = 380;
      let mode = 'ivf', q = [0.52, 0.36];
      const c = ui.canvas(el, HT); const T = () => ui.theme();
      const sNl = ui.slider('nlist (cells)', { min: 1, max: 64, step: 1, value: 16, onInput: refresh }); const sNp = ui.slider('nprobe (cells scanned)', { min: 1, max: 32, step: 1, value: 1, onInput: refresh }); const sEf = ui.slider('efSearch', { min: 5, max: 60, step: 1, value: 10, onInput: refresh });
      const seg = ui.seg([['exact', 'Exact (brute force)'], ['ivf', 'IVF'], ['graph', 'Graph (HNSW-style)']], mode, v => { mode = v; refresh(); });
      const stats = h('div'); const avg = h('div');
      const side = () => Math.min(c.w - 10, HT) - 20; const ox = () => (c.w - side()) / 2; const X = x => ox() + x * side(), Y = y => 10 + y * side();
      function search(qq) {
        if (mode === 'exact') return { top: exactTop(pts, qq), comps: N };
        if (mode === 'ivf') return ivfSearch(qq, sNl.get(), sNp.get()); return graphSearch(qq, sEf.get());
      }
      function draw() {
        const g = c.g; if (!g) return; const th = T(); ui.clear(c); const r = search(q); const ex = exactTop(pts, q); const km = mode === 'ivf' ? vdbKm(sNl.get()) : null;
        g.fillStyle = th.panel2; g.fillRect(X(0), Y(0), side(), side());
        pts.forEach((p, i) => {
          let col = th.muted, al = 0.55;
          if (mode === 'ivf') { col = th.cat[km.asg[i] % 6]; al = r.cells.has(km.asg[i]) ? 1 : 0.22; } else if (mode === 'graph') { al = r.seen.has(i) ? 1 : 0.3; col = r.seen.has(i) ? th.accent : th.muted; }
          g.globalAlpha = al; g.fillStyle = col; g.beginPath(); g.arc(X(p[0]), Y(p[1]), 3, 0, 7); g.fill();
        });
        g.globalAlpha = 1;
        if (km) km.cs.forEach((cc, j) => { g.strokeStyle = th.text; g.lineWidth = r.cells.has(j) ? 2 : 1; g.globalAlpha = r.cells.has(j) ? 1 : 0.4; const x = X(cc[0]), y = Y(cc[1]); g.beginPath(); g.moveTo(x - 4, y); g.lineTo(x + 4, y); g.moveTo(x, y - 4); g.lineTo(x, y + 4); g.stroke(); }); g.globalAlpha = 1;
        ex.forEach(i => { const found = r.top.includes(i); g.strokeStyle = found ? th.good : th.bad; g.lineWidth = 2; g.beginPath(); g.arc(X(pts[i][0]), Y(pts[i][1]), 7, 0, 7); g.stroke(); });
        r.top.forEach(i => { g.strokeStyle = th.accent; g.lineWidth = 1; g.beginPath(); g.moveTo(X(q[0]), Y(q[1])); g.lineTo(X(pts[i][0]), Y(pts[i][1])); g.stroke(); });
        g.fillStyle = th.text; g.beginPath(); g.moveTo(X(q[0]), Y(q[1]) - 9); g.lineTo(X(q[0]) + 6, Y(q[1])); g.lineTo(X(q[0]), Y(q[1]) + 9); g.lineTo(X(q[0]) - 6, Y(q[1])); g.closePath(); g.fill();
        return { r, ex };
      }
      function refresh() {
        sNl.style.display = sNp.style.display = mode === 'ivf' ? '' : 'none'; sEf.style.display = mode === 'graph' ? '' : 'none';
        const o = draw(); if (!o) return; const rec = recallOf(o.r.top, o.ex);
        stats.innerHTML = ''; stats.append(ui.stat('Distance computations', o.r.comps + ' (' + (o.r.comps / N * 100).toFixed(0) + '%)'), ui.stat('Recall@5 (this query)', (rec * 100).toFixed(0) + '%'));
        avg.innerHTML = '';
        if (mode === 'exact') avg.append(ui.stat('Avg recall@5 (40 queries)', '100%'), ui.stat('Avg work', '100%'), ui.stat('Speed-up', '1×'));
        else { const e = mode === 'ivf' ? vdbEval('ivf', sNl.get(), sNp.get()) : vdbEval('graph', sEf.get(), 0); avg.append(ui.stat('Avg recall@5 (40 queries)', (e.recall * 100).toFixed(1) + '%'), ui.stat('Avg work', (e.cost * 100).toFixed(1) + '%'), ui.stat('Speed-up', (1 / Math.max(e.cost, 1e-6)).toFixed(1) + '×')); }
      }
      c.redraw = refresh; let down = false;
      const set = e => { const [px, py] = c.pos(e); q = [M.clamp((px - ox()) / side(), 0.01, 0.99), M.clamp((py - 10) / side(), 0.01, 0.99)]; refresh(); };
      c.cv.style.touchAction = 'none'; c.cv.addEventListener('pointerdown', e => { down = true; try { c.cv.setPointerCapture(e.pointerId); } catch (_) {} set(e); }); c.cv.addEventListener('pointermove', e => { if (down) set(e); }); c.cv.addEventListener('pointerup', () => { down = false; });
      el.append(h('div', { class: 'row' }, seg), sgrid(sNl, sNp, sEf), stats, avg, h('div', { class: 'small muted' }, 'Diamond = query. Rings = the true 5 nearest (green = returned, red = missed). Lines = what this index returned. ' + N + ' points in 2-D; real embeddings have 384–3072 dimensions but the trade-off is identical.'));
      refresh();
    },
  },
  tasks: [{
    title: 'Hit 95% recall with a quarter of the work', desc: 'Configure an IVF index so that average recall@5 over the 40 test queries is <b>at least 0.95</b> while the average number of distance computations (centroid comparisons + scanned points) is <b>at most 25%</b> of brute force.',
    hint: 'Recall needs enough probed cells; work grows with nprobe × (points per cell) plus nlist centroid comparisons. A few dozen cells and nprobe 2–4 is the usual sweet spot — nprobe = 1 is rarely enough.',
    mount(el, { complete }) {
      const sNl = ui.slider('nlist', { min: 1, max: 64, step: 1, value: 8, onInput: run }); const sNp = ui.slider('nprobe', { min: 1, max: 16, step: 1, value: 1, onInput: run }); const out = h('div'); const goals = h('div', { class: 'small' });
      function run() {
        const e = vdbEval('ivf', sNl.get(), sNp.get()); out.innerHTML = ''; out.append(ui.stat('Avg recall@5', e.recall.toFixed(3)), ui.stat('Work vs brute force', (e.cost * 100).toFixed(1) + '%'));
        const g = [[e.recall >= 0.95, 'Recall ≥ 0.95'], [e.cost <= 0.25, 'Work ≤ 25%']]; goals.innerHTML = g.map(x => (x[0] ? '✅ ' : '⬜ ') + x[1]).join(' &nbsp; '); if (g.every(x => x[0])) complete();
      }
      el.append(sgrid(sNl, sNp), out, goals); run();
    },
  }],
  quiz: [
    { q: 'You raise <code>nprobe</code> from 2 to 8. What happens?', o: ['Recall and latency both usually go up', 'Recall goes down, latency goes down', 'Only memory usage changes', 'Nothing; it only affects index build time'], a: 0, why: 'More cells are scanned: more true neighbours found, more distance computations.' },
    { q: 'Why measure ANN recall against exact search?', o: ['Exact search is faster', 'It tells you how many true neighbours the approximate index misses', 'It is required by the database', 'To compress vectors'], a: 1, why: 'Speed alone is meaningless if the index quietly stops returning the right chunks.' },
    { q: 'For L2-normalised embeddings, which ranking is identical to cosine similarity?', o: ['Dot product', 'Hamming distance', 'Edit distance', 'Random order'], a: 0, why: 'With unit vectors cosine = dot product, and Euclidean distance is a monotone function of it.' },
  ],
  recap: ['Nearest-neighbour search over millions of vectors needs an index; brute force costs N distance computations per query.', 'IVF = k-means cells + scan the nprobe nearest; HNSW = navigable graph + beam of efSearch candidates.', 'Both trade recall for speed through one query-time knob (nprobe / efSearch).', 'Measure recall@k against exact search on real queries and tune the cheapest setting that meets the target.', 'Real systems add quantization, metadata filters and incremental updates.'],
});

LML._m4.ragRun = ragRun; LML._m4.ragEval = ragEval; LML._m4.vdbEval = vdbEval; LML._m4.HB_TEXT = HB_TEXT;
/*MORE*/

LML.addModule({ id: 'building', num: 4, icon: '🛠️', title: 'Building AI applications', blurb: 'Prompting, structured outputs, tools, RAG, agents, MCP, evals and guardrails — the AI Engineer\'s daily toolkit.', lessons: L });
})();
