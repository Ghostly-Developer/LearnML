/* Module 9: Agent engineering (part f): MCP deep dive (primitives, transports).
   Targets MCP specification revision 2026-07-28 (stateless, no initialize handshake). */
(function () {
'use strict';
const { h, ui, Task, esc } = LML;
const P = (LML.m9f = LML.m9f || {});
const J = o => JSON.stringify(o);
const J2 = o => JSON.stringify(o, null, 2);
const pre = (t, st) => h('pre', { style: Object.assign({ margin: '4px 0', whiteSpace: 'pre-wrap', wordBreak: 'break-word', fontSize: '12px' }, st || {}) }, t);
const small = (t, st) => h('div', { class: 'small muted', style: st || {} }, t);
const scroll = el => h('div', { style: { overflowX: 'auto' } }, el);
const area = rows => h('textarea', { rows, style: { width: '100%', fontFamily: 'monospace', fontSize: '12px' }, spellcheck: 'false' });

const PV = '2026-07-28';
const PVK = 'io.modelcontextprotocol/protocolVersion', CAPK = 'io.modelcontextprotocol/clientCapabilities';

/* =====================================================================================
   PRIMITIVES: a mock 2026-07-28 server with capability checks and multi round-trip requests
   ===================================================================================== */
const CONFIRM = { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };
/* tool -> client capability it needs while running, and the request it embeds in the result */
const TOOLS = {
  list_releases: { description: 'List releases. Read-only.' },
  publish: { description: 'Publish release notes. Emails customers.', need: ['elicitation', 'form'], key: 'confirm', ask: a => ({ method: 'elicitation/create', params: { mode: 'form', message: 'Publish release ' + a.version + '?', requestedSchema: CONFIRM } }) },
  connect_billing: { description: 'Link a billing account.', need: ['elicitation', 'url'], key: 'billing', ask: () => ({ method: 'elicitation/create', params: { mode: 'url', message: 'Sign in to your billing provider.', url: 'https://billing.example.com/connect' } }) },
  summarize_log: { description: 'Summarise the build log using the client\'s model.', need: ['sampling'], key: 'summary', old: true, ask: () => ({ method: 'sampling/createMessage', params: { messages: [{ role: 'user', content: { type: 'text', text: 'Summarise: 3 tests failed in auth.' } }], maxTokens: 100 } }) },
  scan_project: { description: 'Count files in the project folders.', need: ['roots'], key: 'dirs', old: true, ask: () => ({ method: 'roots/list' }) },
};
const hasCap = (caps, need) => {
  const c = caps[need[0]]; if (!c) return false;
  if (need[0] !== 'elicitation') return true;
  return Object.keys(c).length ? !!c[need[1]] : need[1] === 'form'; /* {} means form only */
};
/* toy integrity tag so tampering is detectable. Real servers use HMAC or AEAD. */
const tag = s => { let x = 2166136261; for (const ch of 'server-secret|' + s) { x ^= ch.charCodeAt(0); x = Math.imul(x, 16777619); } return (x >>> 0).toString(16); };
const seal = o => { const s = encodeURIComponent(J(o)); return 'rs1~' + s + '~' + tag(s); };
const unseal = t => { const p = String(t).split('~'); if (p.length !== 3 || p[0] !== 'rs1' || tag(p[1]) !== p[2]) return null; try { return JSON.parse(decodeURIComponent(p[1])); } catch (e) { return null; } };
function serve(offers, msg) {
  const out = (k, v) => Object.assign({ jsonrpc: '2.0', id: msg && msg.id !== undefined ? msg.id : null }, { [k]: v });
  const fail = (code, message, data) => out('error', data ? { code, message, data } : { code, message });
  const ok = r => out('result', Object.assign({ resultType: 'complete' }, r));
  if (!msg || msg.jsonrpc !== '2.0' || typeof msg.method !== 'string' || msg.id === undefined) return fail(-32600, 'Invalid request');
  const p = msg.params || {}, meta = p._meta || {};
  if (msg.method === 'initialize') return fail(-32022, 'Unsupported protocol version: this server is modern-only', { supported: [PV] });
  if (typeof meta[PVK] !== 'string' || !meta[CAPK] || typeof meta[CAPK] !== 'object') return fail(-32602, 'params._meta must carry protocolVersion and clientCapabilities');
  if (meta[PVK] !== PV) return fail(-32022, 'Unsupported protocol version', { supported: [PV], requested: meta[PVK] });
  if (msg.method === 'server/discover') { const capabilities = {}; Object.keys(offers).forEach(k => { if (offers[k]) capabilities[k] = {}; }); return ok({ supportedVersions: [PV], capabilities, ttlMs: 3600000, cacheScope: 'public' }); }
  const group = { 'tools/list': 'tools', 'tools/call': 'tools', 'resources/templates/list': 'resources', 'resources/read': 'resources', 'prompts/list': 'prompts', 'prompts/get': 'prompts', 'completion/complete': 'completions' }[msg.method];
  if (!group || !offers[group]) return fail(-32601, 'Method not found');
  const cache = { ttlMs: 300000, cacheScope: 'public' };
  if (msg.method === 'tools/list') return ok(Object.assign({ tools: Object.entries(TOOLS).map(([name, t]) => ({ name, description: t.description, inputSchema: { type: 'object' } })) }, cache));
  if (msg.method === 'resources/templates/list') return ok(Object.assign({ resourceTemplates: [{ uriTemplate: 'release://{version}', name: 'notes' }] }, cache));
  if (msg.method === 'resources/read') return p.uri === 'release://1.4.0' ? ok(Object.assign({ contents: [{ uri: p.uri, text: 'Fixes ERR-4012 at login.' }] }, cache)) : fail(-32602, 'Resource not found', { uri: p.uri });
  if (msg.method === 'prompts/list') return ok(Object.assign({ prompts: [{ name: 'announce', arguments: [{ name: 'version', required: true }] }] }, cache));
  if (msg.method === 'prompts/get') return p.name === 'announce' ? ok({ messages: [{ role: 'user', content: { type: 'text', text: 'Write a customer announcement for ' + ((p.arguments || {}).version || '?') } }] }) : fail(-32602, 'Unknown prompt');
  if (msg.method === 'completion/complete') return ok({ completion: { values: ['1.4.0'], hasMore: false } });
  const t = TOOLS[p.name]; if (!t) return fail(-32602, 'Unknown tool: ' + p.name);
  const text = s => ok({ content: [{ type: 'text', text: s }], isError: false });
  if (!t.need) return text('1.4.0');
  if (!hasCap(meta[CAPK], t.need)) return fail(-32021, 'Missing required client capability', { requiredCapabilities: { [t.need[0]]: t.need[1] ? { [t.need[1]]: {} } : {} } });
  const args = p.arguments || {}, bound = J([p.name, args]);
  const answer = (p.inputResponses || {})[t.key];
  if (!answer) return out('result', { resultType: 'input_required', inputRequests: { [t.key]: t.ask(args) }, requestState: seal({ bound }) });
  const st = unseal(p.requestState);
  if (!st || st.bound !== bound) return fail(-32602, 'Invalid or expired requestState');
  if (t.need[0] === 'sampling') return text('Summary from the client\'s model: ' + ((answer.content || {}).text || '(empty)'));
  if (t.need[0] === 'roots') return text('Scanned ' + (answer.roots || []).length + ' root(s)');
  if (answer.action !== 'accept') return text('not done: the user chose ' + answer.action);
  if (t.need[1] === 'url') return text('Consent recorded. A real server now checks whether the sign-in on its own page finished.');
  return text(answer.content && answer.content.ok === true ? 'published ' + args.version : 'not published');
}
P.serve = serve;

const REQS = {
  'server/discover': ['server/discover', {}], 'tools/list': ['tools/list', {}], 'resources/read': ['resources/read', { uri: 'release://1.4.0' }],
  'prompts/get': ['prompts/get', { name: 'announce', arguments: { version: '1.4.0' } }], 'completion/complete': ['completion/complete', { ref: { type: 'ref/prompt', name: 'announce' }, argument: { name: 'version', value: '1' } }],
  'call publish': ['tools/call', { name: 'publish', arguments: { version: '1.4.0' } }], 'call connect_billing': ['tools/call', { name: 'connect_billing', arguments: {} }],
  'call summarize_log': ['tools/call', { name: 'summarize_log', arguments: {} }], 'call scan_project': ['tools/call', { name: 'scan_project', arguments: {} }],
};
function playPrimitives(el) {
  const offers = { tools: true, resources: true, prompts: true, completions: false };
  const cli = { elicitation: 'form', sampling: false, roots: false, version: PV, tamper: false };
  let pick = 'call publish', nid = 1;
  const caps = () => { const c = {}; if (cli.elicitation !== 'none') c.elicitation = cli.elicitation === 'form' ? {} : cli.elicitation === 'url' ? { url: {} } : { form: {}, url: {} }; if (cli.sampling) c.sampling = {}; if (cli.roots) c.roots = {}; return c; };
  const matrix = h('div'), log = h('div'), host = h('div');
  const drawMatrix = () => { matrix.innerHTML = ''; matrix.append(scroll(ui.table(['Tool', 'Needs from the client', 'With these capabilities'], Object.entries(TOOLS).map(([n, t]) => [n, t.need ? t.need.join(' / ') + (t.old ? ' (deprecated)' : '') : 'nothing', !t.need || hasCap(caps(), t.need) ? '<span class="good">can run</span>' : '<span class="bad">-32021</span>'])))); };
  const show = (req, res) => { log.prepend(h('div', { class: 'card', style: { padding: '8px 10px', margin: '6px 0' } }, small('client → server'), pre(J2(req)), small('server → client'), pre(J2(res), { color: res.error ? 'var(--bad)' : 'inherit' }))); while (log.children.length > 3) log.lastChild.remove(); };
  const exchange = req => {
    const res = serve(offers, req); show(req, res); host.innerHTML = '';
    if (!res.result || res.result.resultType !== 'input_required') return;
    const [key, ask] = Object.entries(res.result.inputRequests)[0];
    const retry = answer => {
      const params = Object.assign({}, req.params, { inputResponses: { [key]: answer }, requestState: cli.tamper ? res.result.requestState.replace('publish', 'delete_all').replace('rs1~', 'rs1~x') : res.result.requestState });
      exchange({ jsonrpc: '2.0', id: nid++, method: req.method, params });
    };
    const url = ask.params && ask.params.mode === 'url';
    const choices = ask.method === 'roots/list' ? [['Share /home/dev/shop', { roots: [{ uri: 'file:///home/dev/shop' }] }]]
      : ask.method === 'sampling/createMessage' ? [['Approve and run the model (canned reply)', { role: 'assistant', content: { type: 'text', text: 'auth tests are failing' }, model: 'client-model', stopReason: 'endTurn' }]]
      : [[url ? 'Consent to open the link' : 'Accept: ok = true', url ? { action: 'accept' } : { action: 'accept', content: { ok: true } }]].concat(url ? [] : [['Accept: ok = false', { action: 'accept', content: { ok: false } }]], [['Decline', { action: 'decline' }], ['Cancel', { action: 'cancel' }]]);
    host.append(h('div', { class: 'callout warn' }, h('b', {}, 'Host UI: the server needs input. '), (ask.params && ask.params.message) || ask.method, url ? h('div', { class: 'small' }, 'Target: ' + ask.params.url) : null, h('div', { class: 'row' }, choices.map(([label, a]) => ui.btn(label, () => retry(a), 'sec sm')))));
  };
  const send = () => { const [method, params] = REQS[pick]; exchange({ jsonrpc: '2.0', id: nid++, method, params: Object.assign({}, params, { _meta: { [PVK]: cli.version, [CAPK]: caps() } }) }); };
  const tog = (label, obj, k) => ui.toggle(label, obj[k], v => { obj[k] = v; drawMatrix(); });
  el.append(
    small('Server offers (what server/discover advertises)'), h('div', { class: 'row' }, tog('tools', offers, 'tools'), tog('resources', offers, 'resources'), tog('prompts', offers, 'prompts'), tog('completions', offers, 'completions')),
    small('Client declares, on every request'), h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'elicitation'), ui.seg([['none', 'none'], ['form', '{} (form)'], ['url', 'url only'], ['both', 'form + url']], cli.elicitation, v => { cli.elicitation = v; drawMatrix(); })),
    h('div', { class: 'row' }, tog('sampling (deprecated)', cli, 'sampling'), tog('roots (deprecated)', cli, 'roots'), ui.toggle('Tamper with requestState on retry', false, v => { cli.tamper = v; })),
    h('div', { class: 'row' }, h('span', { class: 'small muted' }, 'protocol version'), ui.select([PV, '2099-01-01'], cli.version, v => { cli.version = v; }), h('span', { class: 'small muted' }, 'request'), ui.select(Object.keys(REQS), pick, v => { pick = v; }), ui.btn('Send', send), ui.btn('Clear log', () => { log.innerHTML = ''; host.innerHTML = ''; }, 'sec sm')),
    matrix, host, log);
  drawMatrix(); send();
}

/* task: carry a tool call through both rounds by hand */
const FIRST = { jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'publish', arguments: { version: '1.4.0' }, _meta: { [PVK]: PV, [CAPK]: {} } } };
function checkRounds(state, text) {
  let req; try { req = JSON.parse(text); } catch (e) { return { res: null, msg: 'That is not valid JSON: ' + e.message }; }
  const res = serve({ tools: true }, req), r = res.result;
  if (r && r.resultType === 'input_required' && req.params.name === 'publish') { state.firstId = req.id; return { res, msg: 'Round 1 done: the server is asking. Now build the retry from this response.' }; }
  if (r && r.content && r.content[0].text === 'published 1.4.0') {
    if (state.firstId === undefined) return { res, msg: 'Send round 1 here first, so you have seen the question you are answering.' };
    if (req.id === state.firstId) return { res, msg: 'The mock answered, but the spec says the retry is a new request: it must use a different id.' };
    return { res, done: true, msg: 'Published. Two independent requests, and the server kept nothing in memory between them.' };
  }
  return { res, msg: res.error ? 'Rejected with ' + res.error.code + ': ' + res.error.message : 'Answered, but the release is not published yet.' };
}
P.checkRounds = checkRounds; P.FIRST = FIRST;

function taskRounds(el, { complete }) {
  const state = {}, ta = area(14), out = h('div');
  ta.value = J2(FIRST);
  const go = () => { const r = checkRounds(state, ta.value); out.innerHTML = ''; if (r.res) out.append(small('server response'), pre(J2(r.res), { color: r.res.error ? 'var(--bad)' : 'inherit' })); out.append(ui.callout((r.done ? '✓ ' : '') + esc(r.msg), r.done ? 'good' : '')); if (r.done) complete(); };
  el.append(ta, h('div', { class: 'row' }, ui.btn('Send request', go), ui.btn('Reset', () => { ta.value = J2(FIRST); out.innerHTML = ''; delete state.firstId; }, 'sec sm')), out);
}

const primitives = {
  id: 'mcp-primitives', title: 'MCP primitives, both directions', tagline: 'What a server offers, what a client offers back, and how each side finds out.', time: '35 min',
  learn: `<p>The <a href="#/lesson/mcp">MCP lesson</a> introduced hosts, clients and servers. This one covers the contract between them as of specification revision <b>2026-07-28</b>. That revision removed the <code>initialize</code> handshake shown there (2025-11-25 and older peers still use it): the protocol is now <b>stateless</b>.</p>
<p><b>Servers offer</b> three primitives, told apart by <i>who decides to use them</i>: <b>tools</b> (the model), <b>resources</b> (the application, addressed by URI or URI template) and <b>prompts</b> (the user, from a menu). Helpers include argument <b>completion</b> and opt-in change notifications.</p>
<div style="overflow-x:auto"><table><tr><th>Clients and utilities</th><th>What it is</th><th>Status in 2026-07-28</th></tr>
<tr><td><b>Elicitation</b>, form mode</td><td>ask the user for a few flat fields</td><td>current; never for secrets</td></tr>
<tr><td><b>Elicitation</b>, URL mode</td><td>send the user to a web page for sign-in, keys or payment</td><td>current</td></tr>
<tr><td><b>Sampling</b></td><td>server borrows the client's model</td><td>deprecated: call a model API</td></tr>
<tr><td><b>Roots</b></td><td>client lists relevant folders</td><td>deprecated: use arguments or config</td></tr>
<tr><td><b>Logging</b> (server side)</td><td>log messages over MCP</td><td>deprecated: stderr or OpenTelemetry</td></tr></table></div>
<p>Deprecated means still specified, but not for new code; earliest removal is a revision released on or after 2027-07-28.</p>
<p><b>Negotiation.</b> A server advertises capabilities in <code>server/discover</code>. A client declares its own in <code>_meta</code> on <i>every request</i>. A server must not use what was not declared: it answers <code>-32021</code>.</p>
<p><b>Asking back.</b> Servers no longer send requests. A <code>tools/call</code>, <code>prompts/get</code> or <code>resources/read</code> may return <code>resultType: "input_required"</code>; the client collects the answer and <i>retries</i> with a new id, <code>inputResponses</code> and the echoed <code>requestState</code>. This is a <b>multi round-trip request</b>.</p>`,
  example: `<p>Publishing release notes needs a human yes. The wire, as produced by the Python SDK <code>mcp</code> 2.3.0 (shortened):</p>
<pre>→ {"id":3,"method":"tools/call","params":{"name":"publish","arguments":{"version":"1.4.0"},
     "_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
              "io.modelcontextprotocol/clientCapabilities":{"elicitation":{}}}}}
← {"id":3,"result":{"resultType":"input_required",
     "inputRequests":{"__main__:ask_confirm":{"method":"elicitation/create",
        "params":{"mode":"form","message":"Publish release 1.4.0?", "requestedSchema":{...}}}},
     "requestState":"v1.VmX2vmJJ..."}}

   (the host shows a form; the user ticks "ok" and submits)

→ {"id":4,"method":"tools/call","params":{ ...same name, arguments and _meta...,
     "inputResponses":{"__main__:ask_confirm":{"action":"accept","content":{"ok":true}}},
     "requestState":"v1.VmX2vmJJ..."}}
← {"id":4,"result":{"resultType":"complete","isError":false,
     "content":[{"type":"text","text":"published 1.4.0"}]}}</pre>
<p>Send round 1 with <code>"clientCapabilities":{}</code> instead and the same server replies with error <code>-32021</code> and <code>data.requiredCapabilities</code> naming form elicitation. Because the retry carries everything, it can land on a different server instance.</p>`,
  uses: [['Confirm before side effects', 'A deploy or refund tool returns a form question first, so the approval is collected by the host UI rather than guessed by the model.'], ['Connect a third-party account', 'URL mode sends the user to the provider\'s own page; the credential never passes through the MCP client or the model.'], ['Attachable context', 'A schema, runbook or ticket is exposed as a resource that the application or user attaches, without a tool call.'], ['Reusable workflows', 'A team ships prompts such as /incident-summary so every host offers the same starting point.']],
  play: { title: 'Capability negotiation lab', desc: 'A mock 2026-07-28 server in JavaScript (its <code>requestState</code> tag is a toy, not real cryptography). Try: set elicitation to <b>url only</b> and call <code>publish</code>; send it again with <b>{} (form)</b>, then answer the host UI; turn on <b>Tamper</b> before answering; switch off <code>prompts</code> and request <code>prompts/get</code>; pick version <code>2099-01-01</code>.', mount: playPrimitives },
  tasks: [
    { title: 'Carry a tool call through both rounds', desc: 'The request below calls <code>publish</code> but fails. Edit it until round 1 returns <code>input_required</code>, then edit it again into a retry that publishes release 1.4.0.', hint: 'Round 1: the client must declare <code>"elicitation": {}</code> inside <code>clientCapabilities</code>. Retry: new <code>id</code>, same name and arguments, plus <code>params.inputResponses.confirm = {"action":"accept","content":{"ok":true}}</code> and <code>params.requestState</code> copied exactly from the response.', mount: taskRounds },
    { title: 'Pick the right primitive', desc: 'You are designing a new server against revision 2026-07-28. Choose a home for each requirement.', mount(el, { complete }) {
      Task.classify(el, { cats: ['Tool', 'Resource', 'Prompt', 'Form elicitation', 'URL elicitation', 'Argument, config or own API'], items: [
        ['The model should issue a refund when it concludes one is due.', 0, 'An action the model decides on.'],
        ['The user wants a /postmortem menu entry that starts from the team template.', 2, 'User-controlled template.'],
        ['The app lets the user attach the database schema as read-only context.', 1, 'Application-controlled data with a URI.'],
        ['Mid-booking, the server needs the user to choose one of three seats.', 3, 'A flat enum field is exactly form mode.'],
        ['The server needs the user to enter an API key for another service.', 4, 'Secrets must not go through form mode.'],
        ['The server needs an LLM to condense a long log.', 5, 'Sampling is deprecated: call a model provider yourself.'],
        ['The server needs to know which project folder to index.', 5, 'Roots is deprecated: take a tool argument, resource URI or config value.'],
      ] }, complete);
    } },
  ],
  quiz: [
    { q: 'Under revision 2026-07-28, how does a server get a confirmation from the user in the middle of a tool call?', o: ['It sends an elicitation/create request to the client over the open stream', 'It returns an input_required result, and the client retries the call with the answer', 'It writes the question to stderr', 'It stores the question in the session and waits'], a: 1, why: 'Server-initiated requests were replaced by multi round-trip requests.' },
    { q: 'Where does the server learn what the client supports?', o: ['Once, during initialize', 'From the client name', 'From the capabilities in _meta on every request', 'It tries and sees what fails'], a: 2, why: 'The protocol is stateless: every request carries its own protocol version and client capabilities.' },
    { q: 'Which set is deprecated in 2026-07-28?', o: ['Tools, resources and prompts', 'Form and URL elicitation', 'Resources and completion', 'Sampling, roots and logging'], a: 3, why: 'They still work during the deprecation window, but new implementations should not adopt them.' },
  ],
  recap: ['Tools are model-controlled, resources application-controlled, prompts user-controlled.', 'Elicitation (form or URL) is the current way to ask the user; sampling, roots and logging are deprecated.', 'Server capabilities come from server/discover; client capabilities travel with every request.', 'To ask back, a server returns input_required and the client retries with inputResponses and requestState.', 'requestState passes through the client, so protect its integrity and bind it to the user, request and expiry.'],
};

/* =====================================================================================
   TRANSPORTS: stdio framing, a small load-balanced cluster, request headers
   ===================================================================================== */
const reply = id => J({ jsonrpc: '2.0', id, result: { resultType: 'complete' } }) + '\n';
/* what a client sees when it splits a server's stdout into lines. policy: 'skip' | 'strict' */
function readLines(out, policy) {
  const lines = out.split('\n'), rest = lines.pop(), ids = [], problems = []; let closed = false;
  for (const line of lines) {
    let m, why = null;
    try { m = JSON.parse(line); if (!m || m.jsonrpc !== '2.0') why = 'JSON, but not a JSON-RPC message'; } catch (e) { why = 'not JSON'; }
    if (!why) { ids.push(m.id); continue; }
    problems.push({ line, why });
    if (policy === 'strict') { closed = true; break; }
  }
  return { ids, problems, rest, closed };
}
function runPipe(c) {
  let out = '', err = '';
  const diag = () => {
    if (c.stmt === 'stderr') err += 'loading plugins\n';
    else if (c.stmt === 'line') out += 'loading plugins\n';
    else if (c.stmt === 'json') out += J({ level: 'info', msg: 'loading plugins' }) + '\n';
    else out += 'loading plugins... ';
  };
  if (c.when === 'startup') diag();
  out += reply(1);
  if (c.when === 'call') diag();
  out += reply(2);
  const seen = readLines(c.flush ? out : '', c.client);
  const result = [1, 2].map(id => (seen.ids.includes(id) ? 'answered' : seen.closed ? 'connection closed' : 'timed out'));
  const clean = c.flush && readLines(out, 'skip').problems.length === 0;
  return { out, err, seen, result, clean, works: result.every(r => r === 'answered') };
}
P.readLines = readLines; P.runPipe = runPipe;

/* one client, several replicas behind a load balancer */
function runCluster(c) {
  let gen = 0, turn = 0;
  const reps = Array.from({ length: c.replicas }, () => ({ session: false, baskets: false, waiting: false }));
  let storeBasket = false, session = null, sealedBy = null;
  const keyOf = i => (c.key === 'shared' ? 'shared' : 'replica ' + i + ' gen ' + gen);
  const next = () => (c.lb === 'sticky' ? 0 : turn++ % c.replicas);
  const hasBasket = i => (c.state === 'store' ? storeBasket : reps[i].baskets);
  const legacy = c.era === 'legacy';
  const needSession = i => (legacy && !reps[i].session ? '404 Session not found' : null);
  const noBasket = 'tool error: unknown basket';
  const steps = (legacy ? [['initialize', i => { reps[i].session = true; session = true; return null; }]] : []).concat([
    ['create_basket', i => { if (needSession(i)) return needSession(i); if (c.state === 'store') storeBasket = true; else reps[i].baskets = true; return null; }],
    ['add_item', i => needSession(i) || (hasBasket(i) ? null : noBasket)],
    ['checkout (server asks "confirm?")', i => { if (needSession(i)) return needSession(i); if (!hasBasket(i)) return noBasket; if (legacy) reps[i].waiting = true; else sealedBy = keyOf(i); return null; }],
    [legacy ? 'answer (separate POST)' : 'checkout retry with answer', i => {
      if (legacy) return needSession(i) || (reps[i].waiting ? null : 'no handler here is waiting for this answer');
      if (sealedBy !== keyOf(i)) return '-32602 Invalid or expired requestState';
      return hasBasket(i) ? null : noBasket;
    }],
  ]);
  const rows = []; let ok = true;
  steps.forEach(([name, f], n) => {
    if (c.restart && n === steps.length - 1 && ok) { gen++; reps.forEach(r => { r.session = r.baskets = r.waiting = false; }); rows.push({ name: 'rolling deploy: every replica restarts', replica: '-', error: null, event: true }); }
    if (!ok) { rows.push({ name, replica: '-', error: 'not sent' }); return; }
    const i = next(), error = f(i);
    rows.push({ name, replica: i + 1, error }); if (error) ok = false;
  });
  return { rows, ok, session };
}
P.runCluster = runCluster;

function playPipe(el) {
  const c = { stmt: 'partial', when: 'startup', client: 'skip', flush: true };
  const out = h('div');
  const draw = () => {
    const r = runPipe(c); out.innerHTML = '';
    out.append(small('stdout: the protocol channel (⏎ marks a newline byte)'), pre(r.out.replace(/\n/g, '⏎\n'), { border: '1px solid var(--border)', borderRadius: '8px', padding: '8px', background: 'var(--panel2)' }),
      small('stderr: free-form'), pre(r.err || '(empty)'),
      scroll(ui.table(['Request', 'What the client sees'], [['1 server/discover', 0], ['2 tools/call', 1]].map(([n, i]) => [n, '<span class="' + (r.result[i] === 'answered' ? 'good' : 'bad') + '">' + r.result[i] + '</span>']))),
      r.seen.problems.length ? small('Rejected by the client: ' + r.seen.problems.map(p => p.why + ': ' + p.line.slice(0, 50)).join(' | ')) : '',
      ui.callout(r.clean ? '<b>Clean.</b> Every byte on stdout is protocol.' : r.works ? '<b>Works by luck.</b> Both requests were answered, but stdout carried junk. Another client may not forgive it.' : !c.flush ? '<b>Hang.</b> The replies sit in the server\'s output buffer.' : '<b>Broken.</b> A reply was lost.', r.clean ? 'good' : r.works ? 'warn' : 'bad'));
  };
  const seg = (label, k, opts) => h('div', { class: 'row' }, h('span', { class: 'small muted' }, label), ui.seg(opts, c[k], v => { c[k] = v; draw(); }));
  el.append(seg('Diagnostic', 'stmt', [['stderr', 'to stderr'], ['line', 'print()'], ['json', 'JSON log line'], ['partial', 'print without newline']]),
    seg('When', 'when', [['startup', 'at startup'], ['call', 'inside the tool call']]),
    seg('Client on a bad line', 'client', [['skip', 'skips it'], ['strict', 'disconnects']]),
    h('div', { class: 'row' }, ui.toggle('Server flushes after each reply', true, v => { c.flush = v; draw(); })), out);
  draw();
}
function playCluster(el) {
  const c = { replicas: 3, lb: 'rr', era: 'legacy', state: 'memory', key: 'per', restart: false };
  const out = h('div');
  const draw = () => {
    const r = runCluster(c); out.innerHTML = '';
    out.append(scroll(ui.table(['Request', 'Replica', 'Outcome'], r.rows.map(x => [esc(x.name), String(x.replica), x.event ? '<span class="muted">memory is gone</span>' : x.error ? '<span class="bad">' + esc(x.error) + '</span>' : '<span class="good">ok</span>']))),
      ui.callout(r.ok ? '<b>The whole flow succeeded.</b>' : '<b>The flow broke.</b> Find what one replica knew that another did not.', r.ok ? 'good' : 'bad'));
  };
  const seg = (label, k, opts) => h('div', { class: 'row' }, h('span', { class: 'small muted' }, label), ui.seg(opts, c[k], v => { c[k] = v; draw(); }));
  el.append(ui.slider('Replicas', { min: 1, max: 4, value: c.replicas, onInput: v => { c.replicas = v; draw(); } }),
    seg('Client era', 'era', [['legacy', '2025-11-25 (sessions)'], ['modern', '2026-07-28 (stateless)']]),
    seg('Load balancer', 'lb', [['rr', 'round-robin'], ['sticky', 'sticky']]),
    seg('Basket stored in', 'state', [['memory', 'process memory'], ['store', 'shared store']]),
    seg('requestState key (2026-07-28)', 'key', [['per', 'per process'], ['shared', 'shared']]),
    h('div', { class: 'row' }, ui.toggle('Deploy while the user is reading the question', false, v => { c.restart = v; draw(); })), out);
  draw();
}

/* task 1: a hand-written stdio server, no SDK safety net */
const WIRE = [
  ['At import time', ['print("loading plugins...")', 'print("loading plugins...", file=sys.stderr)', '(delete the line)']],
  ['Logging setup', ['logging.basicConfig(level=logging.INFO, stream=sys.stdout)', 'logging.basicConfig(level=logging.INFO, stream=sys.stderr)', '(delete the line)']],
  ['In the loop: progress note', ['print("searching", end=" ")', 'log.info("searching")', '(delete the line)']],
  ['In the loop: helper program that prints "indexed 12 files"', ['subprocess.run(["indexer"])', 'subprocess.run(["indexer"], stdout=sys.stderr)', '(delete the line)']],
  ['In the loop: send the reply', ['sys.stdout.write(json.dumps(reply) + "\\n")', 'sys.stderr.write(json.dumps(reply) + "\\n")', '(delete the line)']],
  ['In the loop: after the reply', ['sys.stdout.flush()', '(delete the line)']],
];
function cleanWire(pick) {
  const [a, b, c, d, e, f] = pick; let out = '', err = '';
  const log = s => { if (b === 2) return; if (b === 0) out += 'INFO:tools:' + s + '\n'; else err += 'INFO:tools:' + s + '\n'; };
  if (a === 0) out += 'loading plugins...\n'; if (a === 1) err += 'loading plugins...\n';
  [1, 2].forEach(id => {
    log('request ' + id);
    if (c === 0) out += 'searching '; if (c === 1) log('searching');
    if (d === 0) out += 'indexed 12 files\n'; if (d === 1) err += 'indexed 12 files\n';
    if (e === 0) out += reply(id); if (e === 1) err += reply(id);
  });
  const seen = readLines(f === 0 ? out : '', 'strict');
  const checks = [
    ['Every line on stdout is a JSON-RPC message', readLines(out, 'skip').problems.length === 0],
    ['The client receives both replies', seen.ids.includes(1) && seen.ids.includes(2)],
    ['The indexer still runs', d !== 2],
    ['Operators still see all diagnostics on stderr (plugins, request, searching, indexed)', ['loading plugins', 'request 2', 'searching', 'indexed 12'].every(s => err.includes(s))],
  ];
  return { out, err, checks, ok: checks.every(x => x[1]) };
}
P.cleanWire = cleanWire;
function taskWire(el, { complete }) {
  const pick = WIRE.map(() => 0), out = h('div');
  const selects = WIRE.map(([label, opts], i) => h('div', { style: { margin: '6px 0' } }, small(label), h('select', { style: { width: '100%', maxWidth: '100%', fontFamily: 'monospace', fontSize: '12px' }, onchange: e => { pick[i] = +e.target.value; } }, opts.map((o, k) => h('option', { value: k }, o)))));
  const go = () => {
    const r = cleanWire(pick); out.innerHTML = '';
    out.append(small('stdout'), pre(r.out || '(empty)'), small('stderr'), pre(r.err || '(empty)'), h('ul', {}, r.checks.map(([t, ok]) => h('li', { class: ok ? 'good' : 'bad' }, (ok ? '✓ ' : '✗ ') + t))));
    if (r.ok) complete();
  };
  el.append(...selects, h('div', { class: 'row' }, ui.btn('Run the server', go)), out);
}

/* task 2: the headers of one Streamable HTTP request */
const HBODY = { jsonrpc: '2.0', id: 7, method: 'tools/call', params: { name: 'add_item', arguments: { basket_id: 'bsk_91', sku: 'A1' }, _meta: { [PVK]: PV, [CAPK]: {} } } };
function checkHeaders(hd) {
  const v = k => String(hd[k] || '').trim(), acc = v('Accept').toLowerCase();
  if (!acc.includes('application/json') || !acc.includes('text/event-stream')) return { ok: false, text: 'Accept must list both application/json and text/event-stream: the server chooses which one it sends back.' };
  const want = { 'MCP-Protocol-Version': HBODY.params._meta[PVK], 'Mcp-Method': HBODY.method, 'Mcp-Name': HBODY.params.name };
  for (const k of Object.keys(want)) {
    if (!v(k)) return { ok: false, text: '400, error -32020 HeaderMismatch: required header ' + k + ' is missing.' };
    if (v(k) !== want[k]) return { ok: false, text: '400, error -32020 HeaderMismatch: ' + k + ' does not match the body.' };
  }
  return { ok: true, text: '200 OK. A gateway can now route and rate-limit this call without parsing the body.' };
}
P.checkHeaders = checkHeaders;
function taskHeaders(el, { complete }) {
  const hd = { Accept: 'application/json', 'MCP-Protocol-Version': '', 'Mcp-Method': '', 'Mcp-Name': '' }, out = h('div');
  const inputs = Object.keys(hd).map(k => h('label', { style: { display: 'block', margin: '6px 0' } }, small(k), h('input', { type: 'text', value: hd[k], style: { width: '100%', fontFamily: 'monospace' }, oninput: e => { hd[k] = e.target.value; } })));
  el.append(small('POST /mcp with this body'), pre(J2(HBODY)), ...inputs, h('div', { class: 'row' }, ui.btn('POST', () => { const r = checkHeaders(hd); out.innerHTML = ''; out.append(ui.callout((r.ok ? '✓ ' : '') + esc(r.text), r.ok ? 'good' : 'bad')); if (r.ok) complete(); })), out);
}

const transports = {
  id: 'mcp-transports', title: 'MCP transports: stdio and HTTP', tagline: 'One protocol, two very different ways to run it, and one print statement that breaks the first.', time: '35 min',
  learn: `<p>MCP messages are the same JSON-RPC everywhere; the <b>transport</b> decides how they travel. Revision <b>2026-07-28</b> defines two (the old two-endpoint HTTP+SSE transport is deprecated).</p>
<p><b>stdio</b>: the host starts your server as a child process. One JSON message per line goes in on <code>stdin</code> and out on <code>stdout</code>, with no embedded newlines. The server <b>must not write anything else to stdout</b>; logs go to <code>stderr</code>. Credentials come from the environment, and the server should exit when stdin closes.</p>
<p>Why <code>print()</code> is fatal: stdout <i>is</i> the wire, and the only framing is the newline. An extra line is an invalid message. Text without a newline is worse: it glues itself to the next reply and destroys it.</p>
<p><b>Streamable HTTP</b>: one endpoint, usually <code>/mcp</code>. Every message is its own POST; the reply is a JSON object or an SSE stream for that request only. Requests mirror the version, method and name into headers so gateways can route them, and the server must reject a bad <code>Origin</code>. Closing the stream cancels the request.</p>
<p><b>Sessions are gone.</b> Up to 2025-11-25 a server could issue an <code>Mcp-Session-Id</code> that every later request had to carry, which forced sticky routing or shared session storage. In 2026-07-28 any replica can serve any request. State that spans calls becomes an explicit <b>handle</b> (a <code>basket_id</code> argument) backed by a shared store, and replicas must share the <code>requestState</code> key from the <a href="#/lesson/mcp-primitives">primitives lesson</a>. Old clients still exist, so a server serving both eras still has to plan for sessions or turn them off.</p>
<p>For building the server itself see <a href="#/lesson/mcp-build-server">build a server</a>; for threats see <a href="#/lesson/mcp-security">MCP security</a>.</p>`,
  example: `<p>A stdio server prints a startup note without a newline. These are the actual first bytes it wrote with the Python SDK <code>mcp</code> 2.3.0:</p>
<pre>loading... {"jsonrpc":"2.0","id":1,"result":{"cacheScope":"private","capabilities":{...</pre>
<p>That line is not JSON, so request 1 (<code>server/discover</code>) never gets an answer. The Python client waited, assumed an old server, tried <code>initialize</code>, was told the connection was already speaking 2026-07-28, and probed again. It connected after <b>10.3 s</b> instead of about 1 s, and nothing said "your print statement did this".</p>
<p>Other results from the same tests:</p>
<ul><li>TypeScript SDK 2.4.0: a <code>console.log</code> line inside a tool was <b>silently skipped</b> by its own client. The bug was invisible until another client.</li>
<li>Same SDK: <code>process.stdout.write("adding... ")</code> inside a tool glued onto the reply, and the call <b>timed out</b>.</li>
<li>Python SDK 2.3.0 points file descriptor 1 at stderr <i>while serving</i>, which catches many stray prints. It cannot catch output written before serving starts, and text still sitting in the buffer inside a handler reached the real stdout at exit.</li></ul>`,
  uses: [['Local developer tools', 'A filesystem or git server over stdio runs with the user\'s own permissions and needs no network setup.'], ['Shared company service', 'One Streamable HTTP deployment in front of a ticket system, behind TLS, authentication and a normal load balancer.'], ['Gateways', 'The Mcp-Method and Mcp-Name headers let a proxy route, meter or block individual tools without reading bodies.'], ['Serverless hosting', 'With no protocol session, request-scoped functions can serve modern clients; long-lived change subscriptions still need a held connection.']],
  play: { title: 'Break the wire, then break the cluster', desc: '<b>Stdio pipe</b>: switch the diagnostic between the four styles, move it into the tool call, and change how forgiving the client is; then turn off flushing. <b>Replicas</b> (a simplified model): start with sessions and round-robin, try sticky, add a deploy, then switch to 2026-07-28 and fix state and key.', mount(el) { ui.tabs(el, [{ id: 'pipe', label: 'Stdio pipe', mount: playPipe }, { id: 'lb', label: 'Replicas', mount: playCluster }]); } },
  tasks: [
    { title: 'Clean the wire', desc: 'This hand-written stdio server (no SDK safety net) corrupts its output. Choose a version of each line so that stdout is pure protocol, both requests are answered, the helper still runs and no diagnostic is lost. Python\'s <code>logging</code> shows INFO only after it is configured, and a child process inherits the parent\'s stdout unless told otherwise.', hint: 'Everything that is not a reply goes to stderr, including the child process. Deleting a diagnostic loses information, and the reply itself must stay on stdout and be flushed.', mount: taskWire },
    { title: 'Send a valid HTTP request', desc: 'Fill in the headers so a conforming 2026-07-28 server accepts this call.', hint: 'The three MCP headers repeat values that are already in the body: the protocol version in <code>_meta</code>, the <code>method</code>, and <code>params.name</code>.', mount: taskHeaders },
  ],
  quiz: [
    { q: 'Why can one <code>print()</code> break a stdio MCP server?', o: ['Printing is slow', 'stdout is the protocol channel: every line on it must be a valid MCP message', 'The host encrypts stdout', 'print() closes stdin'], a: 1, why: 'The client splits stdout on newlines and parses each line as JSON-RPC.' },
    { q: 'Under 2026-07-28, a server needs to remember a shopping basket between calls. What should it do?', o: ['Issue an Mcp-Session-Id', 'Keep it in a variable and require sticky routing', 'Return a basket id from a tool, take it as an argument later, and store the data where every replica can reach it', 'Put the whole basket in an HTTP cookie'], a: 2, why: 'Protocol sessions were removed; cross-call state is referenced by an explicit identifier.' },
    { q: 'Behind two replicas, some confirmation retries fail with "Invalid or expired requestState". Likely cause?', o: ['The client edited the state', 'stdout logging', 'Too many tools', 'Each replica protects requestState with its own process-local key'], a: 3, why: 'The retry can land on another replica, which cannot verify state sealed with a different key.' },
  ],
  recap: ['stdio: a child process, one JSON message per line, nothing but protocol on stdout, logs on stderr.', 'Streamable HTTP: one POST per message, JSON or a per-request SSE stream, mirrored headers, Origin checks.', '2026-07-28 removed sessions: use explicit handles, a shared store and a shared requestState key.', 'Older clients still use initialize and Mcp-Session-Id; plan for both eras.', 'SDK safety nets and forgiving clients hide stdout bugs, so test the raw bytes in CI.'],
};

const LESSONS = [primitives, transports];
let mod = LML.byId['agent-engineering'];
if (!mod) { LML.addModule({ id: 'agent-engineering', num: 9, icon: '⚙️', title: 'Agent engineering', blurb: 'Build the system around the model that makes an agent reliable.', lessons: [] }); mod = LML.byId['agent-engineering']; }
LESSONS.forEach(l => { l.module = mod; l.idx = mod.lessons.length; l.num = mod.num + '.' + (l.idx + 1); mod.lessons.push(l); });
})();
