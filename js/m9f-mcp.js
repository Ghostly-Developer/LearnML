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

const LESSONS = [primitives];
let mod = LML.byId['agent-engineering'];
if (!mod) { LML.addModule({ id: 'agent-engineering', num: 9, icon: '⚙️', title: 'Agent engineering', blurb: 'Build the system around the model that makes an agent reliable.', lessons: [] }); mod = LML.byId['agent-engineering']; }
LESSONS.forEach(l => { l.module = mod; l.idx = mod.lessons.length; l.num = mod.num + '.' + (l.idx + 1); mod.lessons.push(l); });
})();
