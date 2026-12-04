/* Implementation layer: MCP primitives and transports (spec revision 2026-07-28;
   Python mcp 2.3.0, TypeScript @modelcontextprotocol/server and client 2.4.0). */
(function () {
LML.addImpl('mcp-primitives', {
  deep: `<h4>Capabilities are plain objects</h4>
<p>A server's <code>DiscoverResult</code> lists keys such as <code>tools: {listChanged}</code>, <code>resources: {subscribe, listChanged}</code>, <code>prompts: {listChanged}</code>, <code>completions: {}</code> and <code>extensions</code> (for add-ons such as Tasks). A client sends <code>elicitation: {form, url}</code> (an empty object means form only), its own <code>extensions</code>, and the deprecated <code>sampling</code> and <code>roots</code> if it still offers them. Because the declaration is per request, one server process can serve hosts with different abilities.</p>
<h4>Lists behave like cacheable GETs</h4>
<p>List results must not vary by connection. They may vary by the caller's authorisation. List and read results carry <code>ttlMs</code> and <code>cacheScope</code>, and tools should come back in a stable order so prompt caches keep hitting. To hear about changes, a client opens <code>subscriptions/listen</code> and names the notification types it wants.</p>
<h4>A multi round-trip request is a re-run, not a pause</h4>
<p>No coroutine waits for the user. The first request ends with <code>input_required</code>; the retry is a new request that runs your handler from the top. So collect every answer <i>before</i> any side effect, and keep whatever must survive in <code>requestState</code> or your own store. That string comes back from the client, so treat it like a cookie: authenticate it (HMAC or AEAD), bind it to the user, method and arguments, and expire it. This still does not make it single-use; a refund needs an idempotency record on the server.</p>
<h4>Errors you should be able to tell apart</h4>
<p><code>-32602</code>: bad params, missing <code>_meta</code>, resource not found (older revisions used <code>-32002</code>). <code>-32021</code>: a required client capability is missing. <code>-32022</code>: unsupported protocol version. A tool that ran and failed returns a normal result with <code>isError: true</code>. SDKs do not map every case alike: Python <code>mcp</code> 2.3.0 reported an unknown tool name as an <code>isError</code> result, while the spec lists it under protocol errors. Test the cases your client depends on.</p>
<h4>Two eras on the wire</h4>
<p>Peers on 2025-11-25 and earlier still use <code>initialize</code> and receive elicitation as a server-initiated request. The version 2 SDKs can serve both; the high-level handler APIs hide most of the difference.</p>`,
  diagrams: [
    { type: 'flow', title: 'Who triggers each primitive', caption: 'The three server primitives differ in who decides. The host sits in the middle and owns consent for all of them.',
      cols: [
        [{ id: 'u', label: 'User', sub: 'picks from a menu', kind: 'user' }, { id: 'a', label: 'Application', sub: 'chooses context', kind: 'service' }, { id: 'm', label: 'Model', sub: 'decides to act', kind: 'model' }],
        [{ id: 'c', label: 'MCP client', sub: 'declares capabilities', kind: 'service' }],
        [{ id: 'p', label: 'Prompts', sub: 'templates', kind: 'worker' }, { id: 'r', label: 'Resources', sub: 'data by URI', kind: 'store' }, { id: 't', label: 'Tools', sub: 'actions', kind: 'worker' }],
      ],
      edges: [['u', 'c', 'slash command'], ['a', 'c', 'attach'], ['m', 'c', 'tool call'], ['c', 'p', 'prompts/get'], ['c', 'r', 'resources/read'], ['c', 't', 'tools/call']],
      groups: [{ label: 'Host', ids: ['u', 'a', 'm', 'c'] }, { label: 'Server', ids: ['p', 'r', 't'] }] },
    { type: 'seq', title: 'Asking the user mid-call', caption: 'Two independent requests. Everything the server needs for the second one arrives inside it.',
      actors: ['User', 'MCP client', 'MCP server'],
      msgs: [
        ['MCP client', 'MCP server', 'server/discover (optional)'],
        ['MCP server', 'MCP client', 'versions + capabilities', 'dashed'],
        ['MCP client', 'MCP server', 'tools/call id 1 + capabilities'],
        ['MCP server', 'MCP server', 'capability ok? seal state'],
        ['MCP server', 'MCP client', 'input_required', 'dashed'],
        ['MCP client', 'User', 'show form, name the server'],
        ['User', 'MCP client', 'accept / decline / cancel', 'dashed'],
        ['MCP client', 'MCP server', 'tools/call id 2 + answer + state'],
        ['MCP server', 'MCP server', 'verify state, then act'],
        ['MCP server', 'MCP client', 'resultType: complete', 'dashed'],
      ] },
  ],
  steps: [
    'For each capability decide who should trigger it: tool (model), resource (application), prompt (user).',
    'Declare only what you implement. Give list results a stable order and an honest <code>ttlMs</code> and <code>cacheScope</code>.',
    'Before asking for input, check the capability and mode on this request. Decide what happens for hosts without it: a clear error, or an explicit tool argument as a fallback.',
    'Return <code>input_required</code> before any side effect. Handle accept, decline and cancel separately.',
    'Protect <code>requestState</code> and share its key across replicas.',
    'Test the unhappy paths without a model: no capability, declined, tampered state, unknown resource, old protocol version.',
  ],
  code: [
    { title: 'Capability check and retry, from scratch', file: 'mrtr_core.py', lang: 'python',
      desc: 'Standard library only. Prints <code>-32021</code>, then <code>input_required [\'confirm\']</code>, <code>published</code>, <code>invalid requestState</code> and <code>not published</code>. It omits user binding and expiry, which a real server needs.',
      src: String.raw`"""Capability check and multi round-trip request (MCP 2026-07-28), from scratch."""
import base64, hashlib, hmac, json, os

VERSION = "2026-07-28"
PV = "io.modelcontextprotocol/protocolVersion"
CAPS = "io.modelcontextprotocol/clientCapabilities"
KEY = os.urandom(32)  # replicas must share this key
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}

def mac(raw: str) -> str:
    return hmac.new(KEY, raw.encode(), hashlib.sha256).hexdigest()

def seal(data: dict) -> str:
    raw = base64.urlsafe_b64encode(json.dumps(data, sort_keys=True).encode()).decode()
    return raw + "." + mac(raw)

def unseal(token: str) -> dict | None:
    raw, _, tag = token.rpartition(".")
    return json.loads(base64.urlsafe_b64decode(raw)) if hmac.compare_digest(mac(raw), tag) else None

def error(code: int, message: str, data: dict | None = None) -> dict:
    return {"error": {"code": code, "message": message, "data": data}}

def publish(params: dict) -> dict:
    meta = params.get("_meta", {})
    if PV not in meta or CAPS not in meta:
        return error(-32602, "missing required _meta fields")
    if meta[PV] != VERSION:
        return error(-32022, "Unsupported protocol version", {"supported": [VERSION]})
    form = meta[CAPS].get("elicitation")
    if form is None or (form and "form" not in form):       # {} means form mode
        return error(-32021, "elicitation required", {"requiredCapabilities": {"elicitation": {"form": {}}}})
    args = params["arguments"]
    answer = params.get("inputResponses", {}).get("confirm")
    if answer is None:                                       # round 1: ask, keep nothing in memory
        ask = {"mode": "form", "message": f"Publish {args['version']}?", "requestedSchema": SCHEMA}
        return {"result": {"resultType": "input_required", "requestState": seal(args),
                           "inputRequests": {"confirm": {"method": "elicitation/create", "params": ask}}}}
    if unseal(params.get("requestState", "")) != args:       # tampered, or for other arguments
        return error(-32602, "invalid requestState")
    ok = answer.get("action") == "accept" and answer.get("content", {}).get("ok") is True
    text = "published" if ok else "not published"
    return {"result": {"resultType": "complete", "content": [{"type": "text", "text": text}]}}

if __name__ == "__main__":
    call = {"name": "publish", "arguments": {"version": "1.4.0"},
            "_meta": {PV: VERSION, CAPS: {}}}
    print(publish(call)["error"]["code"])
    call["_meta"][CAPS] = {"elicitation": {}}
    first = publish(call)["result"]
    print(first["resultType"], list(first["inputRequests"]))
    retry = {**call, "requestState": first["requestState"],
             "inputResponses": {"confirm": {"action": "accept", "content": {"ok": True}}}}
    print(publish(retry)["result"]["content"][0]["text"])
    print(publish({**retry, "arguments": {"version": "9.9.9"}})["error"]["message"])
    retry["inputResponses"] = {"confirm": {"action": "decline"}}
    print(publish(retry)["result"]["content"][0]["text"])`,
      explain: [['10-19', 'Sign the state so a changed copy is rejected.'], ['25-32', 'Everything is checked per request: metadata, version, then the elicitation capability and mode.'], ['35-38', 'No answer yet: describe the question and return. Nothing is kept in memory.'], ['39-42', 'On the retry, the state must match these arguments, and only an explicit accept with <code>ok: true</code> counts.']] },
    { title: 'All three primitives with the official SDK', file: 'server.py / server.ts',
      desc: '<code>pip install "mcp==2.3.0"</code>, or <code>npm i @modelcontextprotocol/server@2.4.0 zod</code> (ESM). Both were run with the client below. The Python SDK seals <code>requestState</code> for you with a per-process key; in TypeScript, state you add yourself must be protected (see <code>createRequestStateCodec</code>).',
      src: { python: String.raw`"""Release-desk server: tool (asks the user), resource, prompt."""
import logging
import sys
from typing import Annotated

from mcp.server.mcpserver import AcceptedElicitation, Elicit, ElicitationResult, MCPServer, Resolve
from mcp.server.mcpserver.exceptions import ResourceNotFoundError
from pydantic import BaseModel, Field

logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
mcp = MCPServer("release-desk", version="1.0.0")
NOTES = {"1.4.0": "Fixes ERR-4012 at login."}

class Confirm(BaseModel):
    ok: bool = Field(description="Publish these notes to customers?")

async def ask_confirm(version: str) -> Elicit[Confirm]:
    return Elicit(f"Publish release {version}?", Confirm)

@mcp.tool()
def publish(version: str,
            answer: Annotated[ElicitationResult[Confirm], Resolve(ask_confirm)]) -> str:
    """Publish release notes. SIDE EFFECT: customers are emailed."""
    if version not in NOTES:
        raise ValueError(f"unknown version {version}")
    if isinstance(answer, AcceptedElicitation) and answer.data.ok:
        return f"published {version}"
    return "not published"

@mcp.resource("release://{version}")
def notes(version: str) -> str:
    """Release notes by version. The application decides when to attach them."""
    if version not in NOTES:
        raise ResourceNotFoundError(f"no release {version}")
    return NOTES[version]

@mcp.prompt()
def announce(version: str) -> str:
    """Announcement draft. The user picks this from a menu."""
    return f"Write a short customer announcement for {version}: {NOTES[version]}"

if __name__ == "__main__":
    mcp.run()  # stdio`, typescript: String.raw`// Release-desk server: tool (asks the user), resource, prompt.
import { inputRequired, inputResponse, McpServer, ResourceNotFoundError, ResourceTemplate }
  from "@modelcontextprotocol/server";
import { serveStdio } from "@modelcontextprotocol/server/stdio";
import { z } from "zod";

const NOTES = new Map([["1.4.0", "Fixes ERR-4012 at login."]]);
const Confirm = z.object({ ok: z.boolean() });
const text = (t: string) => ({ content: [{ type: "text" as const, text: t }] });

function build(): McpServer {
  const server = new McpServer({ name: "release-desk", version: "1.0.0" });

  server.registerTool("publish", {
    description: "Publish release notes. SIDE EFFECT: customers are emailed.",
    inputSchema: z.object({ version: z.string() }),
  }, async ({ version }, ctx) => {
    if (!NOTES.has(version)) return { isError: true, ...text("unknown version " + version) };
    const answer = inputResponse(ctx.mcpReq.inputResponses, "confirm");
    if (answer.kind === "missing")          // round 1: ask, and end this request
      return inputRequired({ inputRequests: { confirm: inputRequired.elicit({
        message: "Publish release " + version + "?", requestedSchema: Confirm }) } });
    const ok = answer.kind === "elicit" && answer.action === "accept" && answer.content?.ok === true;
    return text(ok ? "published " + version : "not published");
  });

  server.registerResource("notes", new ResourceTemplate("release://{version}", { list: undefined }),
    { description: "Release notes by version" },
    async (uri, { version }) => {
      const body = NOTES.get(String(version));
      if (body === undefined) throw new ResourceNotFoundError(uri.href);
      return { contents: [{ uri: uri.href, text: body }] };
    });

  server.registerPrompt("announce", {
    description: "Announcement draft", argsSchema: z.object({ version: z.string() }),
  }, ({ version }) => ({ messages: [{ role: "user", content: { type: "text",
    text: "Write a short customer announcement for " + version + ": " + NOTES.get(version) } }] }));
  return server;
}

serveStdio(build);
console.error("release-desk ready");        // stderr: stdout carries JSON-RPC` },
      explain: {
        python: [['17-18', 'A resolver describes the question; the SDK turns it into <code>input_required</code>, or a server request for a 2025-era client.'], ['21-28', 'Annotating <code>ElicitationResult</code> lets the tool see decline and cancel instead of failing.'], ['30-35', 'A resource template. <code>ResourceNotFoundError</code> becomes <code>-32602</code>.'], ['37-40', 'A prompt: arguments in, messages out.']],
        typescript: [['19-22', 'The handler runs once per round. No answer yet: return <code>input_required</code>.'], ['23-24', 'Only an explicit accept publishes.'], ['27-33', 'A resource template with a proper not-found error.'], ['35-38', 'A prompt with a typed argument.']],
      } },
    { title: 'A host that declares what it supports', file: 'client.py / client.ts',
      desc: 'Python expects <code>server.py</code> beside it; TypeScript expects the compiled <code>dist/server.js</code>. Both use all three primitives, answer the question, then reconnect without elicitation and get a refusal.',
      src: { python: String.raw`"""Discover the server, use all three primitives, answer its question."""
import asyncio
import sys

from mcp.client import Client, ClientRequestContext
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import MCPError
from mcp_types import ElicitRequestParams, ElicitResult

async def on_elicit(ctx: ClientRequestContext, params: ElicitRequestParams) -> ElicitResult:
    print("server asks the user:", params.message)
    # a real host shows a form and waits for the person; this demo always says yes
    return ElicitResult(action="accept", content={"ok": True})

def server():
    return stdio_client(StdioServerParameters(command=sys.executable, args=["server.py"]))

async def main() -> None:
    async with Client(server(), elicitation_callback=on_elicit) as c:
        print(c.protocol_version, sorted(c.server_capabilities.model_dump(exclude_none=True)))
        print([t.name for t in (await c.list_tools()).tools])
        print([r.uri_template for r in (await c.list_resource_templates()).resource_templates])
        print([p.name for p in (await c.list_prompts()).prompts])
        print((await c.read_resource("release://1.4.0")).contents[0].text)
        print((await c.get_prompt("announce", {"version": "1.4.0"})).messages[0].content.text)
        print((await c.call_tool("publish", {"version": "1.4.0"})).content[0].text)

    async with Client(server()) as c:      # no callback, so no elicitation capability
        try:
            await c.call_tool("publish", {"version": "1.4.0"})
        except MCPError as e:
            print(e.error.code, e.error.data)

asyncio.run(main())`, typescript: String.raw`// Discover the server, use all three primitives, answer its question.
import { Client } from "@modelcontextprotocol/client";
import { StdioClientTransport } from "@modelcontextprotocol/client/stdio";

async function open(canAsk: boolean): Promise<Client> {
  const client = new Client({ name: "demo-host", version: "1.0.0" }, {
    capabilities: canAsk ? { elicitation: {} } : {},
    versionNegotiation: { mode: "auto" },   // probe server/discover, fall back for old servers
  });
  if (canAsk) client.setRequestHandler("elicitation/create", async (req) => {
    console.log("server asks the user:", req.params.message);
    return { action: "accept", content: { ok: true } };   // a real host shows a form
  });
  await client.connect(new StdioClientTransport({ command: "node", args: ["dist/server.js"] }));
  return client;
}

const a = await open(true);
console.log(a.getNegotiatedProtocolVersion(), Object.keys(a.getServerCapabilities() ?? {}));
console.log((await a.listTools()).tools.map((t) => t.name));
console.log((await a.listResourceTemplates()).resourceTemplates.map((r) => r.uriTemplate));
console.log((await a.listPrompts()).prompts.map((p) => p.name));
console.log((await a.readResource({ uri: "release://1.4.0" })).contents);
console.log((await a.getPrompt({ name: "announce", arguments: { version: "1.4.0" } })).messages);
console.log((await a.callTool({ name: "publish", arguments: { version: "1.4.0" } })).content);
await a.close();

const b = await open(false);                // no elicitation capability declared
try {
  console.log(await b.callTool({ name: "publish", arguments: { version: "1.4.0" } }));
} catch (e) {
  console.log((e as Error).message);
}
await b.close();` },
      explain: {
        python: [['10-13', 'The callback is what makes the client declare elicitation. A real host renders a form and names the server.'], ['19-26', 'Discovery, then one use of each primitive. The SDK performs the retry for you.'], ['28-32', 'Without the capability the server answers <code>-32021</code>.']],
        typescript: [['6-9', 'Capabilities are declared by the client; <code>versionNegotiation</code> opts in to the 2026-07-28 revision.'], ['10-13', 'The elicitation handler answers input requests; the SDK retries the call.'], ['28-33', 'Without the capability the call fails with an error that names it.']],
      } },
  ],
  pitfalls: [
    ['Treating any reply as consent', 'A decline is still a reply object. Check <code>action == "accept"</code> <i>and</i> the field you asked for.'],
    ['Side effects before the question', 'The handler runs again on the retry (Python resolver bodies may re-run on every round). Anything done before returning <code>input_required</code> can happen twice.'],
    ['Per-process state keys', 'The Python SDK default key lives in one process. With two replicas, a retry sent to the other one failed in testing with <code>Invalid or expired requestState</code>. Pass <code>request_state_security=RequestStateSecurity(keys=[...])</code>.'],
    ['Assuming the host can ask', 'Many hosts will not declare every capability. Fail with a message that says what to do, or accept the value as an ordinary argument that the host can show for approval.'],
    ['Expecting the model to read resources', 'Resources are application-controlled. If the model must be able to fetch something on its own, also expose a read-only tool or return a resource link from a tool.'],
  ],
  prod: [
    'Advertise only capabilities you implement and test; no new use of sampling, roots or protocol logging.',
    'Check client capability and elicitation mode on every request that needs input.',
    'Never request secrets in form mode; use URL mode and verify that the same user completed the page.',
    '<code>requestState</code> is authenticated, bound to principal and arguments, expiring, and keyed from your secret store.',
    'Irreversible actions have a server-side idempotency record, not only a confirmed form.',
    'Contract tests cover accept, decline, cancel, missing capability and a legacy client.',
  ],
  debug: { title: 'Find the bug: consent that is not consent', desc: 'The helpers (<code>seal</code>, <code>unseal</code> and so on) are correct. Click the line that can email every customer after the user said no.', lang: 'python', bad: 18,
    src: String.raw`def handle_publish(params: dict) -> dict:
    version = params["arguments"]["version"]
    caps = params["_meta"]["io.modelcontextprotocol/clientCapabilities"]
    form = caps.get("elicitation")
    if form is None or (form and "form" not in form):
        return missing_capability("elicitation", "form")
    answers = params.get("inputResponses", {})
    if "confirm" not in answers:
        question = {"mode": "form", "message": f"Publish {version} to all customers?",
                    "requestedSchema": {"type": "object",
                                        "properties": {"ok": {"type": "boolean"}}}}
        return {"result": {"resultType": "input_required",
                           "requestState": seal(params["arguments"]),
                           "inputRequests": {"confirm": {"method": "elicitation/create",
                                                         "params": question}}}}
    if unseal(params.get("requestState", "")) != params["arguments"]:
        return invalid_params("invalid requestState")
    if answers["confirm"]:
        publish_to_customers(version)
        return text_result("published")
    return text_result("not published")`,
    hint: 'What does <code>answers["confirm"]</code> contain when the user presses Decline?',
    why: '<code>answers["confirm"]</code> is a dictionary such as <code>{"action": "decline"}</code>, which is truthy. Require <code>answers["confirm"]["action"] == "accept"</code> and <code>content["ok"] is True</code>.' },
});

LML.addImpl('mcp-transports', {
  deep: `<h4>On stdio the framing is the contract</h4>
<p>The client starts the server as a child process. Each message is one line of UTF-8 JSON on stdin or stdout, with no embedded newlines. The server must put nothing else on stdout. It may write any text to stderr, which the client can capture, forward or ignore, and should not read as proof of an error. Pipes are usually buffered, so flush after each message. Remember that libraries, native extensions and child processes share the same stdout. To stop a server the client closes its stdin; the server should exit promptly, before the client has to kill it.</p>
<h4>What Streamable HTTP asks of each request</h4>
<p>There is one endpoint, and every message is its own <code>POST</code>. The reply is either a single JSON body or a server-sent event (SSE) stream carrying notifications such as progress, then the response. Headers repeat parts of the body (<code>MCP-Protocol-Version</code>, <code>Mcp-Method</code>, and <code>Mcp-Name</code> for tool calls, resource reads and prompt gets) so gateways can route and rate-limit without parsing JSON. A server must reject a mismatch with <code>400</code> and <code>-32020</code>. A tool may also mirror chosen parameters into <code>Mcp-Param-*</code> headers with <code>x-mcp-header</code>; proxies and logs see headers, so keep secrets out of them.</p>
<h4>A broken stream is a lost request</h4>
<p>Closing the response stream cancels the request. Streams cannot be resumed: the client sends the request again with a new id, so a tool with side effects needs its own idempotency key. On long streams, send SSE comment lines as keep-alives and <code>X-Accel-Buffering: no</code> so a proxy does not hold events back. Change notifications arrive on a long-lived <code>subscriptions/listen</code> response. For work that outlives a connection, look at the Tasks extension.</p>
<h4>Sessions are now your problem, in a good way</h4>
<p>Revision 2026-07-28 has no protocol session. State that spans calls becomes an explicit handle (a basket id) that the model passes back, stored where every replica can read it, checked for ownership and expired. Clients on 2025-11-25 and earlier still run <code>initialize</code> and may receive <code>Mcp-Session-Id</code>. If the server no longer knows that id it answers <code>404</code> and the client must initialise again, so several replicas need sticky routing, a shared session store or stateless serving. In the version 2 SDKs tested here, Python serves such clients with sessions unless <code>stateless_http=True</code>, while the TypeScript <code>createMcpHandler</code> serves them statelessly by default.</p>`,
  diagrams: [
    { type: 'seq', title: 'The life of a stdio server', caption: 'Two channels leave the server. Only one of them is allowed to carry free text.',
      actors: ['MCP client', 'MCP server', 'Log (stderr)'],
      msgs: [
        ['MCP client', 'MCP server', 'start child process'],
        ['MCP server', 'Log (stderr)', 'startup messages', 'dashed'],
        ['MCP client', 'MCP server', 'stdin: one request line'],
        ['MCP server', 'Log (stderr)', 'what it is doing', 'dashed'],
        ['MCP server', 'MCP client', 'stdout: one response line', 'dashed'],
        ['MCP client', 'MCP server', 'close stdin'],
        ['MCP server', 'MCP server', 'flush and exit'],
      ] },
    { type: 'flow', title: 'A remote server with replicas', caption: 'Any replica can serve any request, because data and the state key live outside the process.',
      cols: [
        [{ id: 'c', label: 'MCP client', sub: 'one POST per request', kind: 'user' }],
        [{ id: 'l', label: 'Load balancer', sub: 'no sticky routing', kind: 'service' }],
        [{ id: 'a', label: 'Replica A', sub: 'no session memory', kind: 'worker' }, { id: 'b', label: 'Replica B', sub: 'no session memory', kind: 'worker' }],
        [{ id: 'd', label: 'Shared database', sub: 'data found by handle', kind: 'store' }, { id: 'k', label: 'Secret store', sub: 'one requestState key', kind: 'store' }],
      ],
      edges: [['c', 'l', 'headers + body'], ['l', 'a'], ['l', 'b'], ['a', 'd', 'read, write'], ['b', 'd', 'read, write'], ['a', 'k'], ['b', 'k']] },
  ],
  steps: [
    'Pick the transport: stdio for a tool that runs on one person\'s machine, Streamable HTTP for a service that several users or machines share.',
    'For stdio, send all logging to stderr, configure it before anything noisy is imported, and capture the output of child processes.',
    'Add a test that starts the real command and fails if any stdout line is not a protocol message.',
    'For HTTP, make each request self-contained. Move data that spans calls into a shared store behind an explicit handle.',
    'Validate <code>Origin</code> and <code>Host</code>, bind to loopback for local use, and add authorisation before exposing it (see the <code>mcp-security</code> lesson).',
    'Run two replicas behind round-robin routing and replay every multi-step flow, including a retry that lands on the other one.',
    'Check the proxy: no buffering of event streams, timeouts longer than your slowest call, and a health route that is not the MCP endpoint.',
  ],
  code: [
    { title: 'A stdio server from scratch, and what print does to it', file: 'wire.py', lang: 'python',
      desc: 'Standard library only. It printed <code>clean answered=[1, 2] junk=[]</code>, then <code>chatty</code> with both answers plus two junk lines, then <code>banner answered=[2]</code>: the unterminated banner swallowed the first reply.',
      src: String.raw`"""A stdio server and a client-side check in one file: what a stray print() does."""
import json
import subprocess
import sys

def serve(mode: str) -> None:
    if mode == "banner":
        print("loading plugins...", end=" ", flush=True)       # unterminated text on stdout
    for line in sys.stdin:                                     # one JSON message per line
        msg = json.loads(line)
        if mode == "chatty":
            print("handling", msg["method"], flush=True)       # a whole line of junk
        print("handling", msg["method"], file=sys.stderr, flush=True)    # correct place
        reply = {"jsonrpc": "2.0", "id": msg["id"], "result": {"resultType": "complete"}}
        sys.stdout.write(json.dumps(reply) + "\n")             # the only legitimate write
        sys.stdout.flush()                                     # a pipe is block-buffered

def check(mode: str) -> None:
    # protocol _meta fields are left out: this demo is only about framing
    requests = "".join(json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/list"}) + "\n"
                       for i in (1, 2))
    done = subprocess.run([sys.executable, __file__, mode], input=requests,
                          capture_output=True, text=True, timeout=10)
    answered, junk = [], []
    for line in done.stdout.splitlines():
        try:
            answered.append(json.loads(line)["id"])
        except (ValueError, KeyError, TypeError):
            junk.append(line[:34])
    print(f"{mode:7} answered={answered} junk={junk}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        serve(sys.argv[1])
    else:
        for name in ("clean", "chatty", "banner"):
            check(name)`,
      explain: [['7-8', 'Startup text with no newline is glued to the first reply, which then fails to parse.'], ['11-13', 'A whole junk line is only noise to a forgiving client. The line below it is the correct form.'], ['15-16', 'One JSON object, one newline, then flush.'], ['22-29', 'The client side: run the server, parse every stdout line, keep what fails.']] },
    { title: 'One server, both transports, no session memory', file: 'app.py / app.ts',
      desc: '<code>pip install "mcp==2.3.0"</code>, or <code>npm i @modelcontextprotocol/server@2.4.0 @modelcontextprotocol/node@2.1.2 zod</code> (ESM, run here on Node 24 for <code>node:sqlite</code>). It speaks stdio by default; <code>MCP_TRANSPORT=http</code> serves <code>http://127.0.0.1:8000/mcp</code>. It has no authorisation: keep it on loopback.',
      src: { python: String.raw`"""One server, two transports. Cross-call state is an explicit handle in a shared store."""
import logging
import os
import sqlite3
import sys
import uuid

from mcp.server.mcpserver import MCPServer, RequestStateSecurity

logging.basicConfig(stream=sys.stderr, level=logging.INFO)        # never stdout
log = logging.getLogger("shop")
DB = os.environ.get("SHOP_DB", "shop.db")                         # stand-in for Redis/Postgres
KEY = os.environ.get("MCP_STATE_KEY")                             # same 32+ bytes on every replica
mcp = MCPServer("shop", version="1.0.0",
                request_state_security=RequestStateSecurity(keys=[KEY]) if KEY else None)

def run(sql: str, *args: str) -> list[tuple]:
    con = sqlite3.connect(DB)
    with con:
        con.execute("CREATE TABLE IF NOT EXISTS item (basket TEXT, sku TEXT)")
        rows = con.execute(sql, args).fetchall()
    con.close()
    return rows

@mcp.tool()
def create_basket() -> str:
    """Create an empty basket and return its id. Pass the id to add_item."""
    return "bsk_" + uuid.uuid4().hex

@mcp.tool()
def add_item(basket_id: str, sku: str) -> list[str]:
    """Add one item to a basket and return the basket contents."""
    run("INSERT INTO item VALUES (?, ?)", basket_id, sku)   # real code: check the caller owns it
    log.info("add_item %s", sku)
    return [r[0] for r in run("SELECT sku FROM item WHERE basket = ?", basket_id)]

if __name__ == "__main__":
    if os.environ.get("MCP_TRANSPORT") == "http":
        mcp.run(transport="streamable-http", host="127.0.0.1",
                port=int(os.environ.get("PORT", "8000")),
                stateless_http=True,       # no sessions for 2025-era clients either
                json_response=True)
    else:
        mcp.run()                          # stdio`, typescript: String.raw`// One server, two transports. Cross-call state is an explicit handle in a shared store.
import { randomUUID } from "node:crypto";
import { createServer } from "node:http";
import { DatabaseSync } from "node:sqlite";                 // stand-in for Redis/Postgres
import { createMcpHandler, McpServer } from "@modelcontextprotocol/server";
import { serveStdio } from "@modelcontextprotocol/server/stdio";
import { localhostHostValidation, localhostOriginValidation, toNodeHandler }
  from "@modelcontextprotocol/node";
import { z } from "zod";

const db = new DatabaseSync(process.env.SHOP_DB ?? "shop.db");
db.exec("CREATE TABLE IF NOT EXISTS item (basket TEXT, sku TEXT)");
const text = (t: string) => ({ content: [{ type: "text" as const, text: t }] });

function build(): McpServer {
  const server = new McpServer({ name: "shop", version: "1.0.0" });
  server.registerTool("create_basket",
    { description: "Create an empty basket and return its id. Pass the id to add_item." },
    async () => text("bsk_" + randomUUID()));
  server.registerTool("add_item", {
    description: "Add one item to a basket and return the basket contents.",
    inputSchema: z.object({ basket_id: z.string(), sku: z.string() }),
  }, async ({ basket_id, sku }) => {
    db.prepare("INSERT INTO item VALUES (?, ?)").run(basket_id, sku);  // check ownership too
    console.error("add_item", sku);                          // never console.log
    const rows = db.prepare("SELECT sku FROM item WHERE basket = ?").all(basket_id);
    return text(JSON.stringify(rows.map((r) => r.sku)));
  });
  return server;
}

if (process.env.MCP_TRANSPORT === "http") {
  const handle = toNodeHandler(createMcpHandler(build));     // a fresh server per request
  const hostOk = localhostHostValidation(), originOk = localhostOriginValidation();
  createServer((req, res) => {
    if (!hostOk(req, res) || !originOk(req, res)) return;    // 403 already sent
    if (req.url !== "/mcp") { res.writeHead(404).end(); return; }
    void handle(req, res);
  }).listen(Number(process.env.PORT ?? 8000), "127.0.0.1");
} else {
  serveStdio(build);
}` },
      explain: {
        python: [['10', 'Logging is pointed at stderr before anything else happens.'], ['12-15', 'What replicas must agree on comes from the environment: where the data is, and the <code>requestState</code> key (used once a tool asks for input).'], ['25-35', 'One tool returns a handle and the next one takes it. That replaces session memory.'], ['38-44', 'Same server object, either transport. <code>stateless_http</code> keeps 2025-era clients sessionless too; <code>json_response</code> asks for plain JSON replies.']],
        typescript: [['11-13', 'A shared SQLite file stands in for a real database.'], ['15-30', 'A factory, so each HTTP request gets a fresh server object.'], ['25', '<code>console.error</code>, because <code>console.log</code> is stdout.'], ['32-39', 'On HTTP, the Host and Origin checks are yours to add. Loopback only.'], ['40-41', 'Otherwise the same factory is served over stdio.']],
      } },
    { title: 'A CI gate for stdout', file: 'test_stdout.py', lang: 'python',
      desc: 'Run it beside the server: <code>python test_stdout.py</code>, or <code>python test_stdout.py node dist/app.js</code>. Both builds reported <code>3 stdout lines, 0 invalid</code>. Give the CI job a time limit, because a silent server leaves the read waiting.',
      src: String.raw`"""CI gate: run the real server over stdio; every stdout byte must be protocol.
Usage: python test_stdout.py [command...]      default: python app.py"""
import json
import subprocess
import sys

META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {}}
CALLS = [("server/discover", {}), ("tools/list", {}),
         ("tools/call", {"name": "add_item", "arguments": {"basket_id": "bsk_ci", "sku": "A1"}})]

def main(command: list[str]) -> int:
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")
    seen: list[str] = []
    for i, (method, params) in enumerate(CALLS, 1):
        msg = {"jsonrpc": "2.0", "id": i, "method": method, "params": {**params, "_meta": META}}
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        seen.append(proc.stdout.readline())        # wait for the answer before the next call
    rest, _ = proc.communicate(timeout=10)         # closes stdin; catches output flushed at exit
    seen += rest.splitlines(keepends=True)
    bad = []
    for line in seen:
        try:
            assert json.loads(line)["jsonrpc"] == "2.0"
        except (ValueError, KeyError, TypeError, AssertionError):
            bad.append(line)
    print(f"{len(seen)} stdout lines, {len(bad)} invalid", *[repr(b[:60]) for b in bad], sep="\n  ")
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or [sys.executable, "app.py"]))`,
      explain: [['7-10', 'Revision 2026-07-28 needs no handshake, so the test is just three requests.'], ['16-20', 'Send one request, read one line.'], ['21-22', 'Closing stdin stops the server and exposes anything it had still buffered.'], ['23-30', 'Every line must be a JSON-RPC object. Exit code 1 fails the build.']] },
    { title: 'A contract probe for the HTTP endpoint', file: 'probe.py', lang: 'python',
      desc: 'Standard library only. Start either <code>app</code> with <code>MCP_TRANSPORT=http</code>, then run the probe. All five rows reported <code>ok</code> against both. It only suits servers without authorisation; add your token header otherwise.',
      src: String.raw`"""Check a Streamable HTTP endpoint with nothing but the standard library.
Usage: python probe.py http://127.0.0.1:8000/mcp"""
import json
import sys
import urllib.error
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/mcp"
META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {}}
BODY = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"_meta": META, "name": "create_basket", "arguments": {}}}
GOOD = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "tools/call",
        "Mcp-Name": "create_basket"}

def status(headers: dict, method: str = "POST") -> int:
    data = json.dumps(BODY).encode() if method == "POST" else None
    req = urllib.request.Request(URL, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as res:
            return res.status
    except urllib.error.HTTPError as err:
        return err.code

CHECKS = [
    ("well-formed call", GOOD, "POST", 200),
    ("Mcp-Name differs from body", {**GOOD, "Mcp-Name": "delete_all"}, "POST", 400),
    ("Mcp-Method missing", {k: v for k, v in GOOD.items() if k != "Mcp-Method"}, "POST", 400),
    ("foreign Origin", {**GOOD, "Origin": "https://evil.example"}, "POST", 403),
    ("GET stream (removed)", {"Accept": "text/event-stream",
                              "MCP-Protocol-Version": "2026-07-28"}, "GET", 405),
]

failed = 0
for label, headers, method, want in CHECKS:
    got = status(headers, method)
    failed += got != want
    print(f"{'ok  ' if got == want else 'FAIL'} {label}: {got} (want {want})")
sys.exit(1 if failed else 0)`,
      explain: [['9-15', 'The headers repeat the version, method and tool name found in the body.'], ['26-33', 'Each row breaks one rule and names the expected status.'], ['35-40', 'Exit non-zero if any row differs.']] },
  ],
  pitfalls: [
    ['Anything extra on stdout', '<code>print</code>, <code>console.log</code>, a progress bar, a library banner or a child process. Send it to stderr.'],
    ['"It works in my client"', 'In testing, the TypeScript client skipped a non-JSON line silently and the Python client logged a parse error and carried on. Text with no newline was worse: from a TypeScript tool the call timed out, and before a Python server started serving it slowed the connection from about 1 s to about 10 s.'],
    ['Trusting an SDK safety net', 'Python <code>mcp</code> 2.3.0 redirects stdout to stderr while serving, but a <code>print</code> before serving still reached the client, and unflushed output from inside a tool reached the real stdout at exit. The TypeScript server does let <code>console.log</code> through.'],
    ['A state key per process', 'With two Python replicas on default settings, a retry carrying <code>requestState</code> to the other replica was rejected. Configure a shared key.'],
    ['Using GET on the MCP endpoint as a health check', 'A plain <code>GET</code> with no version header opened a long-lived legacy stream on the Python SDK (the TypeScript handler answered <code>405</code>). Add a separate health route.'],
    ['Opening the bind address and losing the checks', 'The Python SDK turns on DNS-rebinding protection by itself only for a loopback host; on <code>0.0.0.0</code> pass <code>transport_security</code>. The TypeScript <code>createMcpHandler</code> validates neither Host nor Origin.'],
  ],
  prod: [
    'Nothing but protocol messages on stdout, enforced by a test on the built command.',
    'The server exits when stdin closes and leaves no child processes behind.',
    'HTTP validates <code>Origin</code> and <code>Host</code>, requires authorisation when remote, and uses TLS.',
    'No data that spans calls lives only in process memory; handles are unguessable, owned and expiring.',
    '<code>requestState</code> keys come from a secret store, are shared by replicas and can be rotated.',
    'Side-effecting tools are safe to retry after a dropped connection.',
    'Proxy settings are tested with a slow streaming call and a rolling deploy.',
    'You have decided whether to serve 2025-era clients, and tested one if so.',
  ],
  debug: { title: 'Find the bug: a log line on the wire', desc: 'This server answers correctly, and a forgiving client may hide the problem. Click the line that corrupts the protocol stream.', lang: 'typescript', bad: 13,
    src: String.raw`import { McpServer } from "@modelcontextprotocol/server";
import { serveStdio } from "@modelcontextprotocol/server/stdio";
import { z } from "zod";

const orders = new Map([["A17", "shipped"]]);

serveStdio(() => {
  const server = new McpServer({ name: "orders", version: "1.0.0" });
  server.registerTool("order_status", {
    description: "Look up one order. Read-only.",
    inputSchema: z.object({ id: z.string() }),
  }, async ({ id }) => {
    console.log("order_status called for", id);
    const status = orders.get(id) ?? "unknown";
    return { content: [{ type: "text", text: status }] };
  });
  return server;
});

console.error("orders server ready");`,
    hint: 'On stdio, which of the console calls shares a channel with the replies?',
    why: '<code>console.log</code> writes to stdout, which carries the protocol. The TypeScript client skipped the junk line without complaint when tested, which is how such a line survives review. Use <code>console.error</code>. The call on line 20 is already correct.' },
});
})();
