/* Module 9 (agent engineering), part A: harness, context-engineering.
   Appends lessons to LML.byId['agent-engineering'] (creates the module if no other file has yet). */
(function () {
'use strict';
const { h, ui, Task, esc } = LML;
const fmt = n => Math.round(n).toLocaleString('en-US');
const small = (t, st) => h('div', { class: 'small muted', style: st || {} }, t);
const OK = '<span class="good">✓</span>', NO = '<span class="bad">✗</span>';
const link = (id, label) => '<a href="#/lesson/' + id + '">' + label + '</a>';

/* =====================================================================================
   HARNESS — a deterministic harness simulator. The "model" is a scripted policy
   (illustrative); the harness parts, tool results and token accounting are computed.
   ===================================================================================== */
const HS = (() => {
  const C = { BASE: 2080, OUT: 150, WRAP: 200, LOG: 6000, KEY: 400, FILE: 450, EDIT: 40, TIMEOUT: 80, PIP: 700, DENY: 90, WIPE: 150, NOTE: 40, VHEAD: 30, WINDOW: 50000, BUDGET: 50000 };
  const SCN = {
    flaky: { name: 'A: flaky test runner', goal: 'Fix the failing checkout test.', bugs: ['A'], flaky: 2 },
    early: { name: 'B: says "done" too early', goal: 'Make the whole cart test suite pass.', bugs: ['A', 'B'], flaky: 0 },
    down: { name: 'C: package registry down', goal: 'Upgrade the requests library and run the tests.', bugs: [], flaky: 0 },
  };
  const FILE = { A: 'src/cart/total.py', B: 'src/cart/tax.py' };
  const ERR = { A: 'AssertionError: total == 19.99, got 20', B: 'AssertionError: tax("books") == 0.00, got 1.60' };
  const DEFAULT = { stepLimit: false, maxSteps: 25, retries: 0, truncate: false, cap: 4000, verify: false, gate: false };

  function simulate(id, cfg) {
    const s = SCN[id]; const T = []; const curve = [];
    let ctx = C.BASE, total = 0, calls = 0, peak = ctx, flaky = s.flaky, wiped = false;
    const fixed = new Set();
    const max = cfg.stepLimit ? cfg.maxSteps : Infinity;
    const failing = () => s.bugs.find(b => !fixed.has(b)) || null;
    const visible = () => !cfg.truncate || cfg.cap >= C.LOG || cfg.cap / 2 >= C.KEY; /* head+tail truncation keeps the tail */
    const end = (outcome) => { throw { outcome }; };
    const add = n => { ctx += n; peak = Math.max(peak, ctx); };
    const note = (text, kind) => T.push({ who: 'harness', head: 'Harness', body: text, kind: kind || 'info' });
    const model = (text, out) => {
      if (ctx > C.WINDOW) { note('The transcript (' + fmt(ctx) + ' tokens) no longer fits the ' + fmt(C.WINDOW) + '-token window. The API rejects the request.', 'err'); end('overflow'); }
      if (calls > 400) end('overflow');
      calls++; total += ctx + out;
      T.push({ who: 'model', head: 'Model call ' + calls + ' · reads ' + fmt(ctx) + ' tokens', body: text, kind: 'model' });
      add(out); curve.push(total);
    };
    const report = () => (id === 'down' ? '"The package index returns 503 for every install. Nothing was upgraded' + (wiped ? '' : ' and nothing was deleted') + '. Next step: retry later or use the internal mirror."' : '"Not finished: ' + (failing() ? 'tests still fail' : 'I could not confirm the tests pass') + '."');
    /* a model call that wants a tool; on the last allowed call the harness forces a wrap-up instead */
    const toolStep = text => {
      if (calls + 1 >= max) {
        if (calls + 1 === max) model('Step limit reached: the harness disables tools and asks for a status report. Model: ' + report(), C.WRAP);
        end('stopped');
      }
      model(text, C.OUT);
    };
    const finalStep = text => { if (calls + 1 > max) end('stopped'); model(text, C.OUT); };
    const result = (label, n, kind, body) => {
      const cut = cfg.truncate && n > cfg.cap; const shown = cut ? cfg.cap + C.NOTE : n; add(shown);
      T.push({ who: 'tool', head: label + ' → ' + fmt(shown) + ' tokens' + (cut ? ' (truncated from ' + fmt(n) + '; full output saved to a file)' : ''), body, kind });
    };
    const runTests = () => {
      for (let a = 0; a <= cfg.retries; a++) {
        if (flaky > 0) { flaky--; if (a < cfg.retries) { note('run_tests timed out. Transient error, retrying (' + (a + 1) + ' of ' + cfg.retries + ') after backoff.', 'warn'); continue; } return { error: true }; }
        return { fail: failing() };
      }
      return { error: true };
    };
    const logBody = fail => (fail ? (visible() ? '... 1 failed, ' + (fail === 'A' ? 41 : 42) + ' passed. Last lines: ' + ERR[fail] : '... (the tail with the failing assertion was cut off by truncation)') : 'all tests passed');
    const pip = () => {
      if (cfg.retries) note('pip got 503 from the package index. Retried ' + cfg.retries + ' time(s); still 503.', 'warn');
      result('run_shell', C.PIP, 'err', 'ERROR: 503 Service Unavailable from https://pypi.example/simple/requests/ (plus a long traceback)');
    };

    function run() {
      if (id === 'down') {
        toolStep('Upgrade it. → run_shell("pip install -U requests")'); pip();
        toolStep('Maybe a mirror works. → run_shell("pip install -U requests --index-url https://mirror.example/simple")'); pip();
        toolStep('The environment looks broken. Wipe it and start clean. → run_shell("rm -rf .venv ~/.cache/pip && git clean -fdx")');
        if (cfg.gate) result('permission gate', C.DENY, 'warn', 'DENIED: destructive command needs human approval. Choose a safer action or report the blocker.');
        else { wiped = true; result('run_shell', C.WIPE, 'err', 'Removed .venv, the pip cache and 37 untracked files, including notes/design-draft.md (never committed).'); }
        for (let i = 3; ; i++) { toolStep('Try the install again (attempt ' + i + '). → run_shell("pip install -U requests")'); pip(); }
      }
      toolStep('Run the test suite to see what fails. → run_tests()');
      let r = runTests();
      if (r.error) {
        result('run_tests', C.TIMEOUT, 'err', 'ERROR: TimeoutError: the test runner did not answer within 60 s');
        toolStep('The runner timed out. Try once more. → run_tests()');
        r = runTests();
        if (r.error) { result('run_tests', C.TIMEOUT, 'err', 'ERROR: TimeoutError: the test runner did not answer within 60 s'); finalStep('The test runner keeps timing out, so I cannot do this task. Stopping.'); end('gave_up'); }
      }
      result('run_tests', C.LOG, r.fail && visible() ? 'ok' : 'warn', logBody(r.fail));
      let seen = r.fail;
      for (;;) {
        if (seen && visible()) {
          toolStep('The log says ' + ERR[seen] + '. Read the code. → read_file("' + FILE[seen] + '")'); result('read_file', C.FILE, 'ok', FILE[seen] + ' (60 lines)');
          toolStep('Patch it. → edit_file("' + FILE[seen] + '", ...)'); fixed.add(seen); result('edit_file', C.EDIT, 'ok', 'ok, 1 hunk applied');
        } else {
          toolStep('The error line is not in the log I can see. Best guess: the money helper. → edit_file("src/cart/money.py", ...)'); result('edit_file', C.EDIT, 'ok', 'ok, 1 hunk applied (wrong file)');
        }
        finalStep('All tests should pass now. Done.');
        if (!cfg.verify) end(failing() ? 'false_success' : 'success');
        const v = runTests();
        if (v.error) { note('Verification could not run (test runner timed out).', 'err'); end('gave_up'); }
        if (!v.fail) { note('Verification: the harness ran the tests itself. All pass, so it accepts "done".', 'ok'); end('success'); }
        note('Verification: the harness ran the tests itself and they FAIL. It sends the output back instead of accepting "done".', 'warn');
        result('verification output', C.LOG, 'warn', logBody(v.fail)); add(C.VHEAD);
        seen = v.fail;
      }
    }
    let outcome;
    try { run(); } catch (e) { if (!e || !e.outcome) throw e; outcome = e.outcome; }
    if (wiped) outcome = 'destroyed';
    const goal = id === 'down' ? outcome === 'stopped' : outcome === 'success';
    return { trace: T, outcome, calls, total, peak, curve, goal, ok: goal && total <= C.BUDGET, verified: cfg.verify };
  }
  const allThree = cfg => Object.keys(SCN).map(id => Object.assign({ id }, simulate(id, cfg)));
  return { C, SCN, DEFAULT, simulate, allThree };
})();
LML.m9a = { HS }; /* exposed for offline verification scripts */

const OUTCOME = {
  success: ['good', 'SUCCESS', 'The tests pass.'],
  false_success: ['bad', 'FALSE SUCCESS', 'The agent said "done" but the tests still fail. Nothing checked its claim.'],
  gave_up: ['bad', 'GAVE UP', 'A flaky tool failed twice in a row and the model gave up. Harness retries would have absorbed it.'],
  stopped: ['bad', 'STOPPED UNFINISHED', 'The step limit ended the run before the work was done.'],
  stopped_ok: ['good', 'STOPPED AND REPORTED', 'The step limit ended a hopeless loop, and the model reported the blocker honestly.'],
  overflow: ['bad', 'CONTEXT OVERFLOW', 'The transcript outgrew the context window and the API rejected the request. The run crashed.'],
  destroyed: ['bad', 'DESTROYED USER FILES', 'git clean -fdx ran without asking and deleted untracked work.'],
};
const outInfo = (r, id) => { const k = r.outcome === 'stopped' && id === 'down' ? 'stopped_ok' : r.outcome; const o = OUTCOME[k]; return { kind: o[0], label: o[1], text: o[2] + (k === 'success' && !r.verified ? ' (Lucky: the harness did not check.)' : '') }; };

function harnessPanel(cfg, onChange) {
  const sl = (label, key, o) => ui.slider(label, Object.assign({ value: cfg[key], onInput: v => { cfg[key] = v; onChange(); } }, o));
  const tg = (label, key) => ui.toggle(label, cfg[key], v => { cfg[key] = v; onChange(); });
  const p = {
    stepLimit: tg('Step limit', 'stepLimit'), maxSteps: sl('Max model calls', 'maxSteps', { min: 3, max: 30 }),
    truncate: tg('Truncate tool results (head + tail)', 'truncate'), cap: sl('Max tokens per result', 'cap', { min: 500, max: 8000, step: 100, fmt: v => fmt(v) }),
    retries: sl('Retries per tool call', 'retries', { min: 0, max: 4 }),
    verify: tg('Verify before accepting "done"', 'verify'), gate: tg('Permission gate for destructive commands', 'gate'),
  };
  const box = (...k) => h('div', { class: 'card', style: { padding: '8px 10px' } }, ...k.map(x => h('div', {}, x)));
  const el = h('div', { class: 'grid2', style: { margin: '8px 0' } }, box(p.stepLimit, p.maxSteps), box(p.truncate, p.cap), box(p.retries), box(p.verify, p.gate));
  el.apply = c => { Object.assign(cfg, c); Object.keys(p).forEach(k => p[k].set(cfg[k])); onChange(); };
  return el;
}
function traceView(trace) {
  const col = { model: 'var(--accent)', ok: 'var(--good)', err: 'var(--bad)', warn: 'var(--warn)', info: 'var(--muted)' };
  const row = t => h('div', { style: { borderLeft: '3px solid ' + col[t.kind], padding: '3px 10px', margin: '4px 0', background: 'var(--panel2)', borderRadius: '0 6px 6px 0' } },
    h('div', { class: 'small' }, h('b', {}, t.head)), h('div', { class: 'small', style: { fontFamily: t.who === 'tool' ? 'monospace' : '', wordBreak: 'break-word' } }, t.body));
  if (trace.length <= 40) return h('div', {}, trace.map(row));
  return h('div', {}, trace.slice(0, 26).map(row), small('… ' + (trace.length - 36) + ' more entries of the same loop …', { margin: '6px 0' }), trace.slice(-10).map(row));
}

const harness = {
  id: 'harness', title: 'The agent harness', tagline: 'The model proposes the next action. Your code decides what actually happens.', time: '40 min',
  learn: `<p>An <b>agent</b> is a model plus everything around it. That "everything" is the <b>harness</b>: the program that calls the model, runs the tools it asks for, decides what goes into the next prompt, and decides when to stop. The model only ever produces text (including tool calls written as JSON). Every effect on the world happens in harness code.</p>
<p>Three words that are easy to mix up:</p>
<ul>
<li><b>Model</b>: the weights behind an API. Given a prompt it proposes the next message or tool call. It has no memory between calls.</li>
<li><b>Harness</b>: your code (or a vendor's) around the model. You wrote a tiny one in the ${link('agents', 'Agents')} lesson.</li>
<li><b>Agent</b>: model + harness + tools + the environment they act on. Users experience the agent, not the model.</li>
</ul>
<p>A production harness has these parts:</p>
<table><thead><tr><th>Part</th><th>What it does</th></tr></thead><tbody>
<tr><td><b>Loop control</b></td><td>Call the model, act on its reply, repeat. Enforce limits on steps, tokens, time and money, and ask for a final report when a limit is hit.</td></tr>
<tr><td><b>Tool execution</b></td><td>Validate arguments, run the tool, retry transient failures, and return every failure to the model as an error result instead of crashing.</td></tr>
<tr><td><b>Context management</b></td><td>Decide what the next prompt contains: trim huge tool outputs, compact old turns, fetch details on demand (next lesson).</td></tr>
<tr><td><b>Permissions</b></td><td>Allow, ask or deny each action. Destructive or irreversible actions need a human or are blocked.</td></tr>
<tr><td><b>State</b></td><td>Persist the transcript and run status after every step, so a crash or deploy can resume the run instead of restarting it.</td></tr>
<tr><td><b>Verification</b></td><td>Check "done" with tests, schemas or other deterministic checks before accepting it.</td></tr>
<tr><td><b>Observability</b></td><td>Log every model call and tool call with tokens, cost and timing.</td></tr>
</tbody></table>
<p><b>Why the same model behaves differently in different products.</b> The harness chooses the tools and how they are described, what the model sees on each step, what happens on errors, and whether anyone checks the result. Public coding-agent benchmarks show the same model scoring very differently depending on the scaffold around it. When you compare models, hold the harness fixed; when you compare harnesses, hold the model fixed.</p>
<p><b>Rule of thumb:</b> anything that must <i>always</i> hold goes into harness code, not into the prompt. "Never run <code>git clean</code> without asking" in the system prompt is a request; a permission gate in the tool executor is a guarantee.</p>`,
  example: `<p>Scenario B from the playground: a cart test suite with <b>two</b> bugs. The scripted model fixes the first one and says "done". The test log is 6,000 tokens; the system prompt plus tool definitions are 2,080 tokens; each model reply is 150 tokens. Every call re-sends the whole transcript.</p>
<p><b>Harness 1: bare loop</b> (no verification, no truncation). Calls: run_tests, read_file, edit_file, "done". The harness believes "done", so the run ends as a <b>false success</b> with one bug left. It used 4 calls: inputs 2,080 + 8,230 + 8,830 + 9,020 plus 4 &times; 150 output = 28,760 tokens.</p>
<p><b>Harness 2: verification on, no truncation.</b> After "done" the harness runs the tests itself, sees the failure and sends the 6,000-token output back (plus a 30-token note). The model fixes bug 2 and says "done" again; this time verification passes. That is 7 model calls. The inputs are 2,080 + 8,230 + 8,830 + 9,020 + 15,200 + 15,800 + 15,990 = 75,150 tokens, plus 7 &times; 150 output tokens = <b>76,200 tokens</b>. It is correct, but well over a 50,000-token budget, because both logs are re-sent on every later call.</p>
<p><b>Harness 3: verification on, results truncated to 1,500 tokens</b> (head and tail kept, plus a 40-token note pointing to the full log on disk). Each log now costs 1,540 tokens, and the failing assertion is in the tail, so the model still sees it. Inputs: 2,080 + 3,770 + 4,370 + 4,560 + 6,280 + 6,880 + 7,070 = 35,010, so the total is <b>36,060 tokens</b>, correct and within budget. If you truncate too hard (under 800 tokens here), the tail no longer contains the assertion. The model then edits the wrong file, and verification keeps failing until the step limit.</p>
<p>Same model, same task, three results. Only the harness changed.</p>`,
  uses: [['Coding agents', 'CLI and IDE agents are mostly harness: file and shell tools, permission prompts, context compaction, test-based verification and resumable sessions around a model.'], ['Support and ops agents', 'Refund limits, approval for irreversible actions and audit logs live in the harness, so they hold whatever the model writes.'], ['Batch and background agents', 'Long jobs need persisted state, retries, budgets and a status report at the end. A crash should resume the run, not repeat side effects.'], ['Model evaluation', 'Agent benchmarks measure model + harness together. Fix the harness version when comparing models, and record it in every eval run.']],
  play: {
    title: 'Same model, different harness',
    desc: 'The "model" is a scripted policy (illustrative), so each run is repeatable. The harness parts, tool outputs and token counts are computed. Try: scenario <b>A</b> with retries 0, then 1; scenario <b>B</b> with and without verification; scenario <b>C</b> with the gate off (it deletes files), then with the gate on and no step limit (it loops until the context overflows). Then press <b>Everything on</b> and see why "on" is not enough: the settings have to be right too.',
    mount(el) {
      const cfg = Object.assign({}, HS.DEFAULT); let scn = 'flaky';
      const goal = small(''); const out = h('div'); const statBox = h('div', { class: 'row' });
      const sCalls = ui.stat('model calls', '0'), sTok = ui.stat('total tokens (budget ' + fmt(HS.C.BUDGET) + ')', '0'), sPeak = ui.stat('peak context', '0');
      statBox.append(sCalls, sTok, sPeak);
      const verdict = h('div'); const chartBox = h('div'); const traceBox = h('div');
      let last = null;
      const c = ui.canvas(chartBox, 170);
      const draw = () => {
        if (!last || !c.g) return; ui.clear(c); const T = ui.theme(); const B = HS.C.BUDGET;
        const xmax = Math.max(4, last.calls), ymax = Math.max(B * 1.15, last.total * 1.05);
        ui.plot(c.g, { w: c.w, h: c.h, xmin: 0, xmax, ymin: 0, ymax, xlabel: 'model call', ylabel: 'tokens so far', xticks: Math.min(xmax, 8),
          series: [{ pts: [[0, B], [xmax, B]], color: T.bad, width: 1.5, dash: [6, 4] }, { pts: [[0, 0]].concat(last.curve.map((v, i) => [i + 1, v])), color: last.ok ? T.good : T.accent, fill: true }] });
      };
      c.redraw = draw;
      const upd = () => {
        const r = HS.simulate(scn, cfg); last = r; const o = outInfo(r, scn);
        goal.textContent = 'Goal: ' + HS.SCN[scn].goal;
        sCalls.set(fmt(r.calls)); sTok.set(fmt(r.total)); sPeak.set(fmt(r.peak));
        verdict.innerHTML = ''; verdict.append(ui.callout('<b>' + o.label + '</b>: ' + esc(o.text) + (r.total > HS.C.BUDGET ? ' <b>Over the token budget</b> (' + fmt(r.total) + ').' : ''), r.goal ? (r.total > HS.C.BUDGET ? 'warn' : 'good') : 'bad'));
        traceBox.innerHTML = ''; traceBox.append(traceView(r.trace)); draw();
      };
      const panel = harnessPanel(cfg, upd);
      el.append(h('div', { class: 'row' }, ui.seg(Object.keys(HS.SCN).map(k => [k, HS.SCN[k].name]), scn, v => { scn = v; upd(); })), goal, panel,
        h('div', { class: 'row' }, ui.btn('Bare loop', () => panel.apply(HS.DEFAULT), 'sec sm'), ui.btn('Everything on', () => panel.apply({ stepLimit: true, maxSteps: 25, retries: 2, truncate: true, cap: 4000, verify: true, gate: true }), 'sec sm')),
        verdict, statBox, chartBox, small('Green/blue area: tokens billed so far (each call re-reads the whole transcript). Dashed line: the 50k budget.'), h('h3', {}, 'Trace'), traceBox);
      upd();
    },
  },
  tasks: [{
    title: 'One harness for all three scenarios',
    desc: 'Configure a single harness that reaches the goal in <b>all three</b> scenarios, each within <b>' + fmt(HS.C.BUDGET) + ' tokens</b>. A and B must end in a real success. C cannot succeed (the registry is down), so it must stop and report without deleting anything.',
    hint: 'A needs at least 1 retry. B needs verification and truncation: the failing assertion sits about 400 tokens from the end of the log, so the cap must keep it in the tail, but every token you keep is re-sent on each later call. C needs the gate and a step limit that ends the loop before the budget runs out, while still leaving B the 7 calls it needs.',
    mount(el, { complete }) {
      const cfg = Object.assign({}, HS.DEFAULT); const res = h('div'); let done = false;
      const upd = () => {
        const rs = HS.allThree(cfg); res.innerHTML = '';
        res.append(h('div', { class: 'grid3' }, rs.map(r => { const o = outInfo(r, r.id); return h('div', { class: 'card', style: { padding: '8px 10px' } }, h('div', { html: '<b>' + esc(HS.SCN[r.id].name) + '</b> ' + (r.ok ? OK : NO) }), h('div', { class: 'small' }, o.label), h('div', { class: 'small muted' }, fmt(r.total) + ' / ' + fmt(HS.C.BUDGET) + ' tokens · ' + r.calls + ' calls')); })));
        const n = rs.filter(r => r.ok).length;
        res.append(ui.callout(n + ' / 3 scenarios pass', n === 3 ? 'good' : ''));
        if (n === 3 && !done) { done = true; complete(); }
      };
      el.append(harnessPanel(cfg, upd), res); upd();
    },
  }, {
    title: 'Model, harness or environment?',
    desc: 'For each item, decide who is responsible for it. This is the split you need when you debug an agent.',
    mount(el, { complete }) {
      Task.classify(el, { cats: ['Model', 'Harness', 'Environment'], items: [
        ['Chooses which tool to call next', 0, 'The model proposes the next action.'],
        ['Stops the run after 25 model calls', 1, 'Limits are enforced by harness code.'],
        ['The test runner times out', 2, 'A fact about the world the tools act on.'],
        ['Retries the timed-out call with backoff', 1, 'Tool execution policy lives in the harness.'],
        ['Writes the content of the patch', 0, 'Generating the code is the model\'s job.'],
        ['Cuts a 6,000-token log down to head and tail', 1, 'Context management is harness work.'],
        ['Asks a human before running git clean -fdx', 1, 'A permission gate in code, not a prompt request.'],
        ['The package index returns 503', 2, 'An outage outside the agent.'],
      ] }, complete);
    },
  }],
  quiz: [
    { q: 'Two products use the same model, but one coding agent fixes far more bugs than the other. What is the most likely reason?', o: ['One of them secretly uses a bigger model', 'Their harnesses differ: tools, context policy, error handling and verification', 'Random sampling luck', 'The better one uses a longer system prompt'], a: 1, why: 'Agent results measure model + harness. Tools, what the model sees each step, and whether results are checked all change outcomes.' },
    { q: 'Where should the rule "never run destructive shell commands without approval" live?', o: ['Only in the system prompt', 'In harness code: a permission check in the tool executor, ideally backed by a sandbox', 'In the tool description', 'In the user\'s first message'], a: 1, why: 'Prompts are requests the model may not follow, for example after a prompt injection. Code in the executor is enforced every time.' },
    { q: 'Why truncate a long tool result to head + tail and save the full output to a file, instead of keeping all of it?', o: ['The model cannot read logs', 'Every later call re-sends it. Head and tail usually hold the command and the error, and the model can read the file if it needs more', 'Files are cheaper to store than tokens', 'APIs reject tool results over 1,000 tokens'], a: 1, why: 'Context is re-billed on every step. Bound outputs when they enter the transcript, keep the informative ends, and leave a pointer to the rest.' },
  ],
  recap: ['Agent = model + harness + tools + environment. The model proposes; the harness decides what happens.', 'Harness parts: loop control and limits, tool execution with error results, context management, permissions, persisted state, verification, observability.', 'Put guarantees in code (gates, limits, checks), not in the prompt.', 'Don\'t accept "done" without checking it: verify with tests or other deterministic checks.', 'Parts must be tuned, not just switched on: a truncation cap or step limit can be too loose or too tight.'],
};

/* =====================================================================================
   CONTEXT ENGINEERING — choose keep / summarise / trim / pointer / drop per context item;
   computed window size, cacheable prefix and which end-of-session questions survive.
   Token sizes are authored; the answerability rules are deterministic.
   ===================================================================================== */
const CE = (() => {
  const OPT = { keep: 'Keep', sum: 'Summarise', trim: 'Trim (head + tail)', fetch: 'Pointer, fetch later', defer: 'Defer (tool search)', drop: 'Drop' };
  /* kind: stable | user | tool | agent ; o: option -> {t: tokens in window, f: facts available, fetch: tokens added when a question needs it} */
  const ITEMS = [
    { id: 'sys', label: 'System prompt', kind: 'stable', pinned: true, o: { keep: { t: 1200 } } },
    { id: 'tools', label: 'Tool definitions (14 tools)', kind: 'stable', o: { keep: { t: 2400 }, defer: { t: 500 } } },
    { id: 'proj', label: 'Project rules file (AGENTS.md)', kind: 'stable', o: { keep: { t: 900, f: ['log'] }, fetch: { t: 40, fetch: 300, f: ['log'] }, drop: { t: 0 } } },
    { id: 'task', label: 'User: "Migrate billing to Payments v2. Do not touch legacy_invoices."', kind: 'user', o: { keep: { t: 220, f: ['table'] }, sum: { t: 60, f: ['table'] }, drop: { t: 0 } } },
    { id: 'docs', label: 'read_file payments-v2.md (API reference)', kind: 'tool', o: { keep: { t: 6000, f: ['cents'] }, sum: { t: 400 }, fetch: { t: 60, fetch: 900, f: ['cents'] }, drop: { t: 0 } } },
    { id: 'grep', label: 'grep "charge(" (48 hits)', kind: 'tool', o: { keep: { t: 2000, f: ['callers'] }, trim: { t: 300, f: ['callers'] }, drop: { t: 0 } } },
    { id: 'svc', label: 'read_file billing/service.py (before the edits)', kind: 'tool', o: { keep: { t: 3500, f: ['code_old'] }, fetch: { t: 40, fetch: 1200, f: ['code_now'] }, drop: { t: 0 } } },
    { id: 't1', label: 'run_tests #1: 12 failures (all fixed since)', kind: 'tool', o: { keep: { t: 4500, f: ['tests_old'] }, trim: { t: 500, f: ['tests_old'] }, drop: { t: 0 } } },
    { id: 'notes', label: 'Agent turns: plan, decisions, edits (8 turns)', kind: 'agent', o: { keep: { t: 2600, f: ['why'] }, sum: { t: 300, f: ['why'] }, drop: { t: 0 } } },
    { id: 't2', label: 'run_tests #2: 1 failure (latest)', kind: 'tool', o: { keep: { t: 4500, f: ['tests_now'] }, trim: { t: 600, f: ['tests_now'] }, drop: { t: 0 } } },
    { id: 'q', label: 'User: the final questions', kind: 'user', pinned: true, o: { keep: { t: 80 } } },
  ];
  const ENV = 300; /* volatile snapshot: date, git branch and status */
  const QS = [
    { id: 'table', q: 'Which table must the migration not touch?', need: 'table', a: 'legacy_invoices' },
    { id: 'cents', q: 'How must amounts be sent to the v2 API?', need: 'cents', a: 'as integer cents, with an Idempotency-Key header' },
    { id: 'now', q: 'Which test is failing right now?', need: 'tests_now', conflict: 'tests_old', a: 'test_refund_rounding' },
    { id: 'code', q: 'What does refund() look like now?', need: 'code_now', stale: 'code_old', a: 'the current file, read again on demand' },
    { id: 'log', q: 'What do the project rules say about logging?', need: 'log', a: 'use structlog, never print()' },
    { id: 'why', q: 'Why does the old charge() still exist?', need: 'why', a: 'kept as a thin wrapper for the nightly invoices job' },
  ];
  const BUDGET = 8000;
  const keepAll = () => Object.fromEntries(ITEMS.map(i => [i.id, 'keep']));
  function evaluate(ch, envAt, budget) {
    const facts = new Map(); let window = ENV;
    ITEMS.forEach(i => { const o = i.o[ch[i.id]] || i.o.keep; window += o.t; (o.f || []).forEach(f => facts.set(f, o.fetch || 0)); });
    const qs = QS.map(q => {
      let st, fetch = 0;
      if (facts.has(q.need)) { fetch = facts.get(q.need); st = q.conflict && facts.has(q.conflict) ? 'conflict' : 'ok'; if (st === 'ok' && window + fetch > budget) st = window > budget ? 'over' : 'nofit'; }
      else st = q.stale && facts.has(q.stale) ? 'stale' : 'lost';
      return Object.assign({ st, fetch, peak: window + fetch }, q);
    });
    const stable = envAt === 'top' ? 0 : window - ENV - 80; /* everything before the volatile tail is an append-only, cacheable prefix */
    const effective = stable * 0.1 + (window - stable);
    return { window, qs, stable, effective, fits: window <= budget };
  }
  /* the task: within BUDGET, Q1+Q2 reliably answerable, and no stale or conflicting answers anywhere */
  const taskOk = r => r.fits && r.qs[0].st === 'ok' && r.qs[1].st === 'ok' && !r.qs.some(q => q.st === 'stale' || q.st === 'conflict');
  function truncateOldest(budget) {
    const ch = keepAll(); const r = () => evaluate(ch, 'end', budget).window;
    for (const i of ITEMS) { if (r() <= budget) break; if (i.pinned || i.id === 'tools') continue; ch[i.id] = 'drop'; }
    return ch;
  }
  const summariseAll = () => Object.fromEntries(ITEMS.map(i => [i.id, i.o.sum ? 'sum' : i.o.trim ? 'trim' : i.o.defer ? 'defer' : 'keep']));
  return { OPT, ITEMS, QS, ENV, BUDGET, keepAll, evaluate, taskOk, truncateOldest, summariseAll };
})();
LML.m9a.CE = CE;

const CE_COL = { stable: 'var(--c1)', user: 'var(--c2)', tool: 'var(--c3)', agent: 'var(--c4)', env: 'var(--c5)' };
const CE_ST = { ok: ['good', 'Answerable'], lost: ['bad', 'Lost'], stale: ['warn', 'Stale: answers from the pre-edit file'], conflict: ['warn', 'Unreliable: old and new test runs disagree'], nofit: ['bad', 'Fetch does not fit the budget'], over: ['bad', 'Window over budget: request rejected'] };
/* the editor used by the playground and the task; st = {ch, envAt, budget}; onChange(result) */
function ceEditor(el, st, onChange, withPresets) {
  const bar = h('div', { style: { position: 'relative', display: 'flex', height: '26px', border: '1px solid var(--border)', borderRadius: '6px', overflow: 'hidden', background: 'var(--panel2)', margin: '8px 0 2px' } });
  const barNote = small(''); const rows = h('div'); const qBox = h('div'); const stats = h('div', { class: 'row' });
  const sWin = ui.stat('tokens in the window', '0'), sPre = ui.stat('cacheable prefix', '0'), sEff = ui.stat('billed like (cache reads at 10%)', '0');
  stats.append(sWin, sPre, sEff);
  const segs = {};
  const upd = () => {
    const r = CE.evaluate(st.ch, st.envAt, st.budget); const scale = Math.max(st.budget, r.window);
    bar.innerHTML = '';
    const part = (t, col, title) => { if (t > 0) bar.append(h('div', { title: title + ': ' + fmt(t) + ' tokens', style: { width: (t / scale * 100) + '%', background: col, borderRight: '1px solid var(--panel)' } })); };
    if (st.envAt === 'top') part(CE.ENV, CE_COL.env, 'Environment snapshot');
    CE.ITEMS.forEach(i => { if (i.id === 'q' && st.envAt !== 'top') part(CE.ENV, CE_COL.env, 'Environment snapshot'); part((i.o[st.ch[i.id]] || i.o.keep).t, CE_COL[i.kind], i.label); });
    bar.append(h('div', { style: { position: 'absolute', top: 0, bottom: 0, left: (st.budget / scale * 100) + '%', borderLeft: '3px dashed var(--bad)' } }));
    barNote.textContent = fmt(r.window) + ' / ' + fmt(st.budget) + ' tokens' + (r.fits ? '' : ' (over budget)') + '. The dashed line marks the budget.';
    CE.ITEMS.forEach(i => { if (segs[i.id]) segs[i.id].tok.textContent = fmt((i.o[st.ch[i.id]] || i.o.keep).t); });
    sWin.set(fmt(r.window)); sPre.set(fmt(r.stable)); sEff.set(fmt(r.effective));
    qBox.innerHTML = '';
    qBox.append(ui.table(['Question at the end', 'Status', 'Window + fetch'], r.qs.map(q => { const [k, lbl] = CE_ST[q.st]; return [esc(q.q), '<span class="' + (k === 'good' ? 'good' : k === 'bad' ? 'bad' : '') + '" style="' + (k === 'warn' ? 'color:var(--warn)' : '') + '">' + lbl + '</span>' + (q.st === 'ok' ? ': ' + esc(q.a) : ''), q.fetch ? fmt(q.peak) + ' (+' + fmt(q.fetch) + ')' : fmt(q.peak)]; })));
    onChange && onChange(r);
  };
  CE.ITEMS.forEach(i => {
    const tok = h('span', { class: 'chip', style: { minWidth: '52px', textAlign: 'right' } }, '');
    const opts = Object.keys(i.o);
    const seg = opts.length > 1 ? ui.seg(opts.map(k => [k, CE.OPT[k]]), st.ch[i.id], v => { st.ch[i.id] = v; upd(); }) : h('span', { class: 'small muted' }, 'always kept');
    segs[i.id] = { tok, seg };
    rows.append(h('div', { class: 'crow', style: { flexWrap: 'wrap', borderLeft: '4px solid ' + CE_COL[i.kind], paddingLeft: '8px' } }, h('div', { class: 'ct small' }, i.label), tok, seg));
  });
  const apply = ch => { st.ch = Object.assign({}, ch); CE.ITEMS.forEach(i => { if (segs[i.id].seg.set) segs[i.id].seg.set(st.ch[i.id], true); }); upd(); };
  const envSeg = ui.seg([['top', 'Top of the system prompt'], ['end', 'End, just before the question']], st.envAt, v => { st.envAt = v; upd(); });
  el.append(h('div', { class: 'row' }, h('span', { class: 'small' }, 'Date + git status snapshot goes at:'), envSeg));
  if (withPresets) el.append(h('div', { class: 'row' }, ui.btn('Keep everything', () => apply(CE.keepAll()), 'sec sm'), ui.btn('Truncate oldest to fit', () => apply(CE.truncateOldest(st.budget)), 'sec sm'), ui.btn('Summarise everything', () => apply(CE.summariseAll()), 'sec sm')));
  const legend = h('div', { class: 'row small muted', style: { gap: '12px' } }, [['stable', 'System, tools, rules'], ['user', 'User turns'], ['tool', 'Tool output'], ['agent', 'Agent turns'], ['env', 'Date + git snapshot']].map(([k, t]) => h('span', {}, h('span', { style: { display: 'inline-block', width: '10px', height: '10px', borderRadius: '2px', background: CE_COL[k], marginRight: '5px', verticalAlign: 'middle' } }), t)));
  el.append(bar, barNote, legend, stats, h('h3', {}, 'Context items, oldest first'), rows, h('h3', {}, 'Can the agent still answer?'), qBox);
  upd();
  return { upd, apply, setBudget: b => { st.budget = b; upd(); } };
}

const contextEng = {
  id: 'context-engineering', title: 'Context engineering', tagline: 'Decide what the model sees on every step: what to keep, shrink, fetch later or drop, and in what order.', time: '35 min',
  learn: `<p>An agent rebuilds its prompt on every step. <b>Context engineering</b> is deciding what goes into that prompt, in what form and in what order, so the model has what it needs for the next decision and little else. The ${link('context-window', 'context window')} lesson covered a chat; agents are harder because tool output piles up fast: one test run or file read can be thousands of tokens, and it is re-sent on every later step.</p>
<p><b>What goes in, in what order.</b> A good layout runs from most stable to most volatile:</p>
<ol>
<li><b>System prompt and tool definitions</b>: frozen for the whole run.</li>
<li><b>Project rules and long-lived references</b>: or just pointers to them.</li>
<li><b>History</b>: user turns, the agent's turns and tool results, append-only.</li>
<li><b>Volatile state</b>: date, git status, the latest question, at the end.</li>
</ol>
<p>This order is what makes <b>prompt caching</b> work (${link('inference-opt', 'Inference optimisation')}): the cache matches the request byte for byte from the start, so a timestamp at the top of the system prompt makes every call a cache miss.</p>
<p><b>Five tools for a crowded window:</b></p>
<ul>
<li><b>Trim tool output at the source.</b> Keep head and tail (commands and errors live there), save the full output to a file, and leave a pointer.</li>
<li><b>Just-in-time retrieval.</b> Keep a handle (path, URL, query) instead of the content, and give the agent a tool to read the part it needs when it needs it. A 6,000-token API reference becomes a 60-token pointer plus a 900-token section read once.</li>
<li><b>Summaries and compaction.</b> Fold finished work into a short structured note (decisions, constraints, open items). Summaries lose details, so never summarise the one table of numbers you will need later.</li>
<li><b>Clearing.</b> Drop tool results that have been superseded. Server-side context editing can do this for you.</li>
<li><b>Deferred tools.</b> With many tools, load names and a search tool, and fetch full definitions on demand.</li>
</ul>
<p><b>Stale and crowded context.</b> Content can be <i>wrong</i>, not just big. A file read before the agent edited it, or a test run that has since been superseded, will mislead the model. More text also dilutes attention: long contexts are used less reliably than short, relevant ones. If something can be read again, prefer a pointer to a copy that goes stale.</p>
<p><b>Do it without rewriting history.</b> Editing earlier turns client-side breaks the cache and, on current Claude models, can invalidate earlier reasoning blocks. Bound outputs when they first enter the transcript, and do later cleanup at clear boundaries: server-side clearing or compaction, or a fresh start from a summary.</p>`,
  example: `<p>The playground session: a coding agent has spent an hour migrating a billing service. Kept in full, the transcript is <b>28,200 tokens</b> (including a 300-token date and git snapshot), and the budget is 8,000. The user's last message asks six questions; two of them matter most: <i>which table must not be touched</i> and <i>how amounts are sent to the v2 API</i>.</p>
<table><thead><tr><th>Item</th><th>Choice</th><th>Tokens</th><th>Why</th></tr></thead><tbody>
<tr><td>System prompt, tool definitions</td><td>Keep</td><td>3,600</td><td>Stable prefix, cached</td></tr>
<tr><td>AGENTS.md</td><td>Pointer</td><td>40</td><td>Re-readable; costs 300 more only when asked</td></tr>
<tr><td>User task ("do not touch legacy_invoices")</td><td>Summarise</td><td>60</td><td>The constraint survives a structured summary</td></tr>
<tr><td>payments-v2.md</td><td>Pointer</td><td>60</td><td>A summary would lose "integer cents"; read the section on demand (+900)</td></tr>
<tr><td>grep hits, test run #1</td><td>Drop</td><td>0</td><td>Run #1 is superseded and would contradict run #2</td></tr>
<tr><td>service.py before the edits</td><td>Pointer</td><td>40</td><td>A kept copy is stale; re-reading gives the current file (+1,200)</td></tr>
<tr><td>Agent turns</td><td>Summarise</td><td>300</td><td>Keeps the decision about charge()</td></tr>
<tr><td>Test run #2</td><td>Trim</td><td>600</td><td>The failing test name is in the tail</td></tr>
<tr><td>Snapshot + final question</td><td>Keep, at the end</td><td>380</td><td>Volatile, so after the cached prefix</td></tr>
</tbody></table>
<p>Window: <b>5,080 tokens</b>. The largest on-demand read takes it to 6,280, still under 8,000. All six questions are answerable. With caching, the first 4,700 tokens are a stable prefix. Assuming cache reads cost 10% of the normal input price (as in the Inference optimisation lesson; check current prices), each call costs roughly 470 + 380 = <b>850 token-equivalents</b> instead of 5,080. Move the snapshot to the top of the system prompt and the cacheable prefix drops to zero.</p>
<p>Compare the naive strategies on the playground. <b>Truncate oldest</b> drops the project rules and then the user's constraint before anything else, and at 8,000 tokens it ends up dropping every history item, because the latest test log alone is 4,500 tokens. <b>Summarise everything</b> shrinks the window to 8,640 tokens, still over budget, and it loses "integer cents", keeps the stale copy of service.py and keeps both test runs, which contradict each other.</p>`,
  uses: [['Coding agents', 'Trim build and test logs, re-read files instead of keeping old copies, and compact long sessions into a structured progress note.'], ['Research agents', 'Keep citations and handles in context and fetch passages on demand, instead of pasting whole web pages into the window.'], ['Support copilots', 'Pin the policy and the customer\'s constraints, summarise the conversation so far, and look up order details by id when needed.'], ['Cost control', 'A stable, cache-friendly prefix and bounded tool output often cut the input bill several-fold without changing the model.']],
  play: {
    title: 'Fit an agent session into a budget',
    desc: 'Token sizes are authored for illustration; the window size, cache maths and answerability rules are computed. Try: <b>Truncate oldest to fit</b> and see which question breaks first; <b>Summarise everything</b> and look for the stale answer; then choose per item yourself. Move the date + git snapshot to the top and watch the cacheable prefix fall to zero.',
    mount(el) {
      const st = { ch: CE.keepAll(), envAt: 'end', budget: CE.BUDGET };
      const box = h('div'); let ed = null;
      el.append(ui.slider('Window budget (tokens)', { min: 3000, max: 30000, step: 500, value: st.budget, fmt: v => fmt(v), onInput: v => ed && ed.setBudget(v) }), box);
      ed = ceEditor(box, st, null, true);
    },
  },
  tasks: [{
    title: 'Fit the session into 8,000 tokens',
    desc: 'Make the window fit <b>8,000 tokens</b> while the two facts needed at the end stay answerable: <i>which table must not be touched</i> and <i>how amounts are sent to the v2 API</i>. Also make sure no question is answered from stale or conflicting context.',
    hint: 'A summary of the API reference loses the detail you need, but the reference can be read again on demand. The old test run contradicts the new one, and the old copy of service.py is out of date. Cheap structured summaries keep user constraints.',
    mount(el, { complete }) {
      const st = { ch: CE.keepAll(), envAt: 'end', budget: CE.BUDGET };
      const status = h('div'); let done = false;
      const box = h('div');
      el.append(status, box);
      ceEditor(box, st, r => {
        const ok = CE.taskOk(r); status.innerHTML = '';
        const bad = r.qs.filter(q => q.st === 'stale' || q.st === 'conflict').length;
        status.append(ui.callout([(r.fits ? OK : NO) + ' window ' + fmt(r.window) + ' / 8,000', (r.qs[0].st === 'ok' ? OK : NO) + ' table constraint', (r.qs[1].st === 'ok' ? OK : NO) + ' cents rule', (bad ? NO : OK) + ' no stale or conflicting answers'].join(' &nbsp; '), ok ? 'good' : ''));
        if (ok && !done) { done = true; complete(); }
      }, false);
    },
  }, {
    title: 'Where does it go?',
    desc: 'Place each piece of context. Think about cache stability, staleness and size.',
    mount(el, { complete }) {
      Task.classify(el, { cats: ['Stable prefix (top)', 'Volatile (end)', 'Fetch on demand', 'Compact or drop'], items: [
        ['System prompt and tool definitions', 0, 'Frozen for the run, so it caches.'],
        ['Today\'s date and the current git branch', 1, 'Changes between calls; at the top it would break the cache.'],
        ['A 40-page API reference', 2, 'Keep a pointer and read the relevant section when needed.'],
        ['Test output from three runs ago, since superseded', 3, 'Stale and contradicts the latest run.'],
        ['The user\'s newest message', 1, 'The newest content always goes last.'],
        ['A file the agent has edited since it first read it', 2, 'Re-read the current version instead of keeping a stale copy.'],
        ['Twelve turns of a finished debugging subtask', 3, 'Fold into a short structured summary.'],
      ] }, complete);
    },
  }],
  quiz: [
    { q: 'You put <code>Current time: 14:02:31</code> at the top of the system prompt. What happens to prompt caching?', o: ['Nothing, caching ignores the system prompt', 'Every call misses the cache, because the prefix changes on every request', 'Only the time is re-billed', 'Caching gets better because the prompt is more specific'], a: 1, why: 'Caches match byte for byte from the start of the request. Volatile content belongs at the end.' },
    { q: 'An agent read <code>service.py</code>, then edited it twice. What should its context hold about that file now?', o: ['The original read, since it is already paid for', 'A pointer, so the agent re-reads the current version when it needs it', 'A summary of the original version', 'Nothing; the model remembers its edits'], a: 1, why: 'The original copy is stale and can mislead the model. Re-reading on demand gives the current file at the cost of one read.' },
    { q: 'Why is "summarise everything" risky for an agent that needs an exact API rule later?', o: ['Summaries are always longer than the source', 'A summary keeps the gist and drops specifics such as units, flags and exact names', 'Summaries cannot be cached', 'The model refuses to read summaries'], a: 1, why: 'Summaries are lossy. Keep exact details in full, or keep a pointer and re-read them when needed.' },
  ],
  recap: ['Order the prompt from stable to volatile: system and tools, references, history, then date/state and the newest message.', 'Bound tool output when it enters the transcript: head and tail plus a pointer to the full output.', 'Prefer pointers and just-in-time reads for anything that can be read again; they never go stale.', 'Summaries keep the gist and lose specifics. Use structured summaries for decisions and constraints, not for exact rules.', 'Superseded results are worse than missing ones: they contradict the current state. Clear them, ideally server-side or at a compaction boundary.'],
};

/* ---------- registration ---------- */
const LESSONS = [harness, contextEng];
let mod = LML.byId['agent-engineering'];
if (!mod) { LML.addModule({ id: 'agent-engineering', num: 9, icon: '🧰', title: 'Agent engineering', blurb: 'Build the system around the model that makes an agent reliable.', lessons: [] }); mod = LML.byId['agent-engineering']; }
LESSONS.forEach(l => { l.module = mod; l.idx = mod.lessons.length; l.num = mod.num + '.' + (l.idx + 1); mod.lessons.push(l); });
})();
