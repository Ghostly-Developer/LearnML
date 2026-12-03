/* Implementation layer: module 9 part A (harness, context-engineering) */
(function () {
'use strict';

LML.addImpl('harness', {
  deep: `<h4>A harness is a state machine with a durable log</h4>
<p>Strip away the product and every harness is the same loop: build a request, call the model, act on the reply, append the outcome, repeat. The engineering is in the edges. Each run is a small state machine (<code>running</code>, <code>awaiting_approval</code>, <code>done</code>, <code>stopped_at_limit</code>, <code>failed</code>), and every transition is written to storage <i>before</i> the next side effect. A queue consumer works the same way: at-least-once execution plus deduplication on the <code>tool_use</code> id.</p>
<h4>Three layers of guarantees</h4>
<p>The system prompt is a request: it shapes behaviour, but a prompt injection or an unusual situation can override it. Harness code is a guarantee for everything that passes through it: limits, permission checks, schema validation, verification. A sandbox (container, restricted user, egress allow-list) is the guarantee for everything else, including what a shell tool might do. Put each rule in the lowest layer that can enforce it. The model's output is untrusted input to your executor, and tool results are untrusted input to the model.</p>
<h4>Keep the transcript append-only</h4>
<p>Each call re-sends the whole transcript, so input tokens grow roughly with the square of the step count. Prompt caching makes the repeated prefix cheap, but only if it is byte-identical: freeze the system prompt and the tool list (sorted, no timestamps), and never edit earlier turns. On current Claude models, thinking blocks are also bound to the conversation prefix that produced them, so rewriting old turns can invalidate them and the request may be rejected. Bound tool output <i>when it first enters</i> the transcript. For later cleanup, use server-side context editing or compaction, which do not count as edits (next lesson).</p>
<h4>Errors are data, bugs are exceptions</h4>
<p>A tool that times out, gets bad arguments or is denied returns a <code>tool_result</code> with <code>is_error: true</code>. The model reads it and adapts. Only harness bugs and model-side stops (<code>refusal</code>, <code>max_tokens</code> in the middle of a tool call) should raise, and those are retried by your job system, not by the model. Retry only errors you know are transient: retrying a <code>ValueError</code> wastes time, and retrying a call that already had its effect duplicates the effect.</p>
<h4>Ending well</h4>
<p>When a step, token, time or money limit is reached, one more call with tools disabled (<code>tool_choice: none</code>, same tool list so the prefix stays intact) gets a status report instead of a silent kill. "Done" from the model is a claim: run tests, validate the output schema or diff the end state, and feed failures back with a cap on repair rounds.</p>
<h4>Build or buy</h4>
<p>The SDK tool runner loops over your own tools; agent SDKs such as the Claude Agent SDK package a full coding harness (file and shell tools, permissions, compaction, sessions) as a library; hosted agent services also run the loop and a sandbox for you. Writing one small harness yourself, as below, tells you what to check in any of them.</p>`,
  diagrams: [
    { type: 'flow', title: 'Harness components and trust boundaries',
      caption: 'The model only proposes tool calls. Everything with an effect passes the permission gate and the executor, both in your code. The sandbox limits what an allowed command can still do. The run store makes every step resumable.',
      cols: [
        [{ id: 'user', label: 'User / CI job', sub: 'task in, report out', kind: 'user' }],
        [{ id: 'loop', label: 'Loop controller', sub: 'limits, stop rules', kind: 'service' }, { id: 'ctx', label: 'Context builder', sub: 'order, bound, compact', kind: 'service' }],
        [{ id: 'llm', label: 'Model API', sub: 'proposes next action', kind: 'model' }, { id: 'store', label: 'Run store', sub: 'transcript + status', kind: 'store' }],
        [{ id: 'gate', label: 'Permission gate', sub: 'allow / ask / deny', kind: 'service' }, { id: 'exec', label: 'Tool executor', sub: 'validate, retry, bound', kind: 'worker' }, { id: 'ver', label: 'Verifier', sub: 'tests, schema checks', kind: 'service' }],
        [{ id: 'sbx', label: 'Sandbox', sub: 'files, shell, network', kind: 'external' }, { id: 'trace', label: 'Traces', sub: 'calls, tokens, cost', kind: 'store' }],
      ],
      edges: [['user', 'loop', 'task'], ['loop', 'ctx'], ['ctx', 'llm', 'prompt'], ['ctx', 'store', 'persist each step'], ['llm', 'gate', 'tool_use (untrusted)'], ['gate', 'exec', 'allowed'], ['llm', 'ver', '"done" claim'], ['exec', 'sbx', 'run'], ['exec', 'trace', 'spans']],
      groups: [{ label: 'Harness: action side', ids: ['gate', 'exec', 'ver'] }, { label: 'Isolated', ids: ['sbx'] }] },
    { type: 'seq', title: 'One turn with a denied action',
      actors: ['Loop', 'Model API', 'Gate + executor', 'Run store'],
      caption: 'The assistant turn is saved before anything runs, so a crash after step 3 and before step 7 resumes by executing the saved calls, not by asking the model again. The denial goes back as an error result the model can react to.',
      msgs: [
        ['Loop', 'Model API', 'system + tools + transcript'],
        ['Model API', 'Loop', 'tool_use: git clean -fdx', 'dashed'],
        ['Loop', 'Run store', 'save assistant turn (step 7)'],
        ['Loop', 'Gate + executor', 'execute(tool_use)'],
        ['Gate + executor', 'Gate + executor', 'policy: destructive, deny'],
        ['Gate + executor', 'Loop', 'tool_result is_error: denied', 'dashed'],
        ['Loop', 'Run store', 'save results'],
        ['Loop', 'Model API', 'same prefix + 2 new messages'],
        ['Loop', 'Model API', 'Append-only: the cached prefix is reused', 'note'],
        ['Model API', 'Loop', 'tool_use: rm -rf build/ (allowed)', 'dashed'],
      ] },
  ],
  steps: [
    'Write the bare loop against a <b>scripted fake model</b> first, so the harness is unit-testable without an API key or tokens.',
    'Add a <b>tool registry</b>: JSON Schema per tool, a risk level (read / write / destructive), and an <code>execute</code> that never raises and returns errors as results.',
    'Add <b>bounds</b>: a step limit, a token limit and a wall-clock timeout; on the last step, ask for a report with tools disabled.',
    'Enforce <b>permissions in code</b>: allow reads, ask or deny destructive actions, and run tools in a sandbox with scoped credentials.',
    '<b>Persist</b> the run after every model reply and every batch of results (atomic write); make resume execute pending calls instead of asking the model again.',
    'Add <b>verification</b> before accepting "done", with a cap on repair rounds, then trace every call and build an eval set of tasks with checkable end states.',
  ],
  code: [
    { title: 'The smallest harness', file: 'loop.py', desc: 'A loop, a tool table and a stop rule, using the same block shapes as the Messages API. The scripted model makes it runnable offline. The output below was produced by running the file.',
      src: { python: String.raw`# loop.py - the smallest harness: call the model, run the tools it asks for, repeat
from typing import Any, Callable

Block = dict[str, Any]
Model = Callable[[list[dict]], dict]     # messages -> {"content": [blocks], "stop_reason": str}


def run(model: Model, tools: dict[str, Callable[..., str]], task: str) -> str:
    messages: list[dict] = [{"role": "user", "content": task}]
    while True:
        reply = model(messages)
        messages.append({"role": "assistant", "content": reply["content"]})   # keep blocks as returned
        if reply["stop_reason"] != "tool_use":
            return "".join(b["text"] for b in reply["content"] if b["type"] == "text")
        results = [{"type": "tool_result", "tool_use_id": b["id"],
                    "content": tools[b["name"]](**b["input"])}
                   for b in reply["content"] if b["type"] == "tool_use"]
        messages.append({"role": "user", "content": results})               # all results, one turn


def text(t: str) -> Block:
    return {"type": "text", "text": t}


def use(call_id: str, name: str, **args: Any) -> Block:
    return {"type": "tool_use", "id": call_id, "name": name, "input": args}


def scripted(*replies: list[Block]) -> Model:
    """A fake model that plays back fixed replies, so the harness is unit-testable."""
    it = iter(replies)

    def model(messages: list[dict]) -> dict:
        content = next(it)
        calls = any(b["type"] == "tool_use" for b in content)
        return {"content": content, "stop_reason": "tool_use" if calls else "end_turn"}
    return model


if __name__ == "__main__":
    files = {"total.py": "return round(price * qty)"}
    tools = {"read_file": lambda path: files[path],
             "write_file": lambda path, text: files.update({path: text}) or "ok"}
    model = scripted([text("Reading the code."), use("t1", "read_file", path="total.py")],
                     [use("t2", "write_file", path="total.py", text="return round(price * qty, 2)")],
                     [text("Fixed: totals were rounded to whole units.")])
    print(run(model, tools, "Fix the rounding bug in total.py"))
    print(files["total.py"])` + '\n\n# Output:\n# Fixed: totals were rounded to whole units.\n# return round(price * qty, 2)' },
      explain: [['8-18', 'The whole loop. Note what is missing: an unknown tool name raises <code>KeyError</code>, any tool exception crashes the run, nothing limits the number of steps, and huge outputs go straight into the transcript.'], ['12', 'Append the assistant content exactly as returned (including any thinking blocks), or later requests will not match what the model produced.'], ['15-18', 'All results of one turn go back in a single user message, each tied to its <code>tool_use</code> id.'], ['29-37', 'A fake model that replays fixed replies turns the harness into ordinary, testable code.']] },
    { title: 'Tool registry: validation, permissions, retries, bounded output', file: 'tools.py', desc: 'Everything between "the model asked" and "something happened" goes through one choke point. Exercised offline with a scripted model: denial, unknown tool, missing argument, transient retry and truncation all behaved as commented.',
      src: { python: String.raw`# tools.py - a tool registry: validation, permission gate, retries, error results, truncation
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

class Transient(Exception):
    """Raise from a tool for timeouts, 429 and 503: the harness may retry these."""

@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]               # JSON Schema the model sees
    fn: Callable[..., Any]
    risk: str = "read"                   # "read" | "write" | "destructive"

Policy = Callable[[str, dict], bool]     # (tool name, input) -> allowed?

class Registry:
    def __init__(self, tools: list[Tool], policy: Policy, *, max_chars: int = 8000,
                 retries: int = 2, spill_dir: str = "runs/spill"):
        self.tools = {t.name: t for t in tools}
        self.policy, self.max_chars, self.retries = policy, max_chars, retries
        self.spill = Path(spill_dir)
        self.spill.mkdir(parents=True, exist_ok=True)

    def specs(self) -> list[dict]:       # sorted and stable, so the prompt prefix stays cacheable
        return [{"name": t.name, "description": t.description, "input_schema": t.schema}
                for t in sorted(self.tools.values(), key=lambda t: t.name)]

    def execute(self, call: dict) -> dict:
        """tool_use block in, tool_result block out. Never raises."""
        def result(content: str, error: bool = False) -> dict:
            return {"type": "tool_result", "tool_use_id": call["id"], "content": content,
                    "is_error": error}
        tool = self.tools.get(call["name"])
        if tool is None:
            return result(f"Unknown tool {call['name']!r}. Available: {', '.join(self.tools)}", True)
        missing = [k for k in tool.schema.get("required", []) if k not in call["input"]]
        if missing:
            return result(f"Missing required argument(s): {', '.join(missing)}", True)
        if tool.risk != "read" and not self.policy(tool.name, call["input"]):
            return result("Denied by the permission policy. Do not retry this action; "
                          "choose a safer one or report the blocker.", True)
        for attempt in range(self.retries + 1):
            try:
                out = tool.fn(**call["input"])
                return result(self.fit(call["id"], out if isinstance(out, str) else json.dumps(out)))
            except Transient as e:
                if attempt == self.retries:
                    return result(f"{e} (failed {attempt + 1} times, it may be down)", True)
                time.sleep(0.2 * 2 ** attempt)
            except Exception as e:                   # a real failure: report it, don't retry
                return result(f"{type(e).__name__}: {e}", True)

    def fit(self, call_id: str, text: str) -> str:
        """Bound the output before it enters the transcript: keep head and tail, spill the rest."""
        if len(text) <= self.max_chars:
            return text
        path = self.spill / f"{call_id}.txt"
        path.write_text(text, encoding="utf-8")
        half = self.max_chars // 2
        return (f"{text[:half]}\n[... {len(text) - 2 * half} chars omitted; "
                f"full output in {path} ...]\n{text[-half:]}")` },
      explain: [['8-9', 'Tools mark retryable failures explicitly. Everything else is reported once.'], ['11-17', 'Each tool declares its schema, its function and its risk level.'], ['29-31', 'A stable, sorted tool list keeps the cached prompt prefix identical between calls.'], ['38-43', 'Model output is untrusted input: unknown tools and missing arguments become error results the model can correct.'], ['44-46', 'The permission check runs in code, whatever the prompt says.'], ['47-56', 'Capped backoff for transient errors only; a real exception is returned immediately.'], ['58-66', 'Head and tail survive (commands echo at the top, errors at the bottom); the full text goes to a file the model can read on demand.']] },
    { title: 'Limits, verification and resume', file: 'harness.py', desc: 'The loop from step 1, now bounded, checked and crash-safe. Tested offline: a run killed mid-way resumed from the saved file and finished, and a looping model was stopped with a report at the step limit.',
      src: { python: String.raw`# harness.py - limits, verification and resumable runs, on top of tools.py
import json
from pathlib import Path
from typing import Callable

from tools import Registry

WRAP_UP = "You have reached this run's limit. Do not call tools. Report what is done, what is not, and why."

class Harness:
    def __init__(self, model: Callable, registry: Registry, *, run_dir: str = "runs",
                 max_steps: int = 25, max_input_tokens: int = 500_000,
                 verify: Callable[[], str | None] | None = None):
        self.model, self.reg, self.verify = model, registry, verify
        self.max_steps, self.max_input = max_steps, max_input_tokens
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def start(self, run_id: str, task: str) -> dict:
        return self._loop(run_id, {"status": "running", "steps": 0, "input_tokens": 0,
                                   "messages": [{"role": "user", "content": task}]})

    def resume(self, run_id: str) -> dict:
        state = json.loads((self.dir / f"{run_id}.json").read_text(encoding="utf-8"))
        if state["status"] == "running" and state["messages"][-1]["role"] == "assistant":
            self._act(state)        # crashed after the model answered: finish that turn, don't re-ask
        return self._loop(run_id, state)

    def _save(self, run_id: str, state: dict) -> None:
        tmp = self.dir / f"{run_id}.tmp"
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(self.dir / f"{run_id}.json")            # atomic rename: never half-written

    def _act(self, state: dict) -> None:
        msgs = state["messages"]
        calls = [b for b in msgs[-1]["content"] if b["type"] == "tool_use"]
        if calls:                                           # every result goes back in ONE turn
            msgs.append({"role": "user", "content": [self.reg.execute(c) for c in calls]})
            return
        problem = self.verify() if self.verify else None    # never accept "done" unchecked
        if problem is None:
            state["status"] = "done"
        else:
            msgs.append({"role": "user", "content": f"Verification failed. Keep working.\n{problem}"})

    def _loop(self, run_id: str, state: dict) -> dict:
        msgs = state["messages"]
        while state["status"] == "running":
            final = state["steps"] + 1 >= self.max_steps or state["input_tokens"] >= self.max_input
            if final:
                msgs.append({"role": "user", "content": WRAP_UP})
            reply = self.model(msgs, self.reg.specs(), final)
            state["steps"] += 1
            state["input_tokens"] += reply["input_tokens"]
            msgs.append({"role": "assistant", "content": reply["content"]})
            self._save(run_id, state)                       # intent is durable before any effect
            if final:
                state["status"] = "stopped_at_limit"
            else:
                self._act(state)
            self._save(run_id, state)
        return state` },
      explain: [['23-27', 'Resume never re-asks the model for a turn it already answered: pending tool calls are executed from the saved transcript. Make side-effecting tools idempotent on the <code>tool_use</code> id.'], ['29-32', 'Write to a temp file and rename, so a crash never leaves a half-written run.'], ['40-44', '"Done" triggers the harness\'s own check. A failure goes back as a normal user turn and the loop continues.'], ['49-51', 'On the last allowed step the harness asks for a report instead of killing the run silently.'], ['55-56', 'The assistant turn is durable before any tool runs.']] },
    { title: 'Plug in Claude and real tools', file: 'claude_agent.py', desc: 'The model adapter, workspace-confined file tools and pytest as the verifier. Needs <code>pip install anthropic pytest</code> and credentials; not executed here (no credentials in this environment), but it compiles.',
      src: { python: String.raw`# claude_agent.py - run the harness with Claude on a real repository (pip install anthropic pytest)
import os
import subprocess
import sys
from pathlib import Path

import anthropic

from harness import Harness
from tools import Registry, Tool

client = anthropic.Anthropic()                      # credentials come from the environment
MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
ROOT = Path(os.environ.get("AGENT_WORKSPACE", ".")).resolve()
SYSTEM = ("You fix bugs in the repository at the workspace root. Read code before editing it. "
          "If a tool is denied or keeps failing, report the blocker instead of working around it.")

def claude(messages: list[dict], tools: list[dict], final: bool) -> dict:
    r = client.beta.messages.create(
        model=MODEL, max_tokens=16000, system=SYSTEM, tools=tools, messages=messages,
        tool_choice={"type": "none"} if final else {"type": "auto"},   # same tools, so the prefix is unchanged
        cache_control={"type": "ephemeral"},        # the transcript only grows, so it caches well
        betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    if r.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"stopped with {r.stop_reason}; not executing a partial turn")
    u = r.usage
    return {"content": [b.to_dict() for b in r.content], "stop_reason": r.stop_reason,
            "input_tokens": u.input_tokens + (u.cache_read_input_tokens or 0)
            + (u.cache_creation_input_tokens or 0)}

def inside(path: str) -> Path:
    p = (ROOT / path).resolve()
    if not p.is_relative_to(ROOT):
        raise ValueError(f"{path} is outside the workspace")
    return p

def read_file(path: str) -> str:
    return inside(path).read_text(encoding="utf-8")

def write_file(path: str, text: str) -> str:
    inside(path).write_text(text, encoding="utf-8")
    return f"wrote {len(text)} chars to {path}"

def pytest() -> str:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT,
                       capture_output=True, text=True, timeout=600)
    return f"exit {r.returncode}\n{r.stdout}{r.stderr}"

def verify() -> str | None:                         # the harness checks; the model's word is not enough
    return None if (out := pytest()).startswith("exit 0") else out[-4000:]

obj = lambda props, req: {"type": "object", "properties": props, "required": req}
TOOLS = [Tool("read_file", "Read a UTF-8 file. Path is relative to the workspace root.",
              obj({"path": {"type": "string"}}, ["path"]), read_file),
         Tool("write_file", "Replace a file's whole content. Path is relative to the workspace root.",
              obj({"path": {"type": "string"}, "text": {"type": "string"}}, ["path", "text"]),
              write_file, risk="write"),
         Tool("run_tests", "Run the test suite (pytest -q). Returns the exit code and output.",
              obj({}, []), pytest)]

if __name__ == "__main__":                          # python claude_agent.py run-1 "Fix the cart tests"
    allow_writes = lambda name, args: name == "write_file"
    h = Harness(claude, Registry(TOOLS, allow_writes), max_steps=30, verify=verify)
    run_id, task = sys.argv[1], " ".join(sys.argv[2:])
    state = h.resume(run_id) if Path(f"runs/{run_id}.json").exists() else h.start(run_id, task)
    print(state["status"], state["steps"], "steps", state["input_tokens"], "input tokens")` },
      explain: [['18-23', 'One Messages API call per step. On the final step <code>tool_choice</code> is <code>none</code> but the tool list is unchanged, so the prompt prefix (and its cache) stays intact. Server-side fallbacks handle safety declines.'], ['24-25', 'Never execute a turn that ended on <code>max_tokens</code> or a refusal: a tool call in it may be incomplete.'], ['27', '<code>to_dict()</code> keeps the blocks in wire format, so the saved transcript can be replayed exactly.'], ['31-35', 'Resolve and confine every path to the workspace. This is a harness check; a container is the stronger version.'], ['49-50', 'The verifier is the test suite, run by the harness.'], ['61-66', 'Re-running with the same run id resumes from <code>runs/&lt;id&gt;.json</code>.']] },
  ],
  pitfalls: [
    ['Rewriting history', 'Trimming old tool results or re-rendering the system prompt each step breaks the prompt cache and, on current Claude models, can invalidate earlier thinking blocks. Bound outputs when they enter the transcript, keep everything else append-only, and use server-side context editing or compaction for later cleanup.'],
    ['Retrying everything', 'A blanket <code>except Exception: retry</code> repeats validation errors, permission denials and calls that already had their effect (duplicate emails, double charges). Retry only errors marked transient, and give side-effecting tools an idempotency key.'],
    ['Trusting "done"', 'Models sometimes report success after fixing half the problem, or after a test they could not run. Accept completion only after a deterministic check run by the harness, with a cap on repair rounds.'],
    ['Safety in the prompt only', '"Ask before deleting" in the system prompt does not stop a prompt-injected or confused model. Put the rule in the executor and back it with a sandbox and scoped credentials.'],
    ['Limits that reset', 'A step counter kept in memory starts at zero after every crash, so a crash-looping run never hits its limit. Store counters and spend in the persisted run state.'],
  ],
  prod: [
    'Every run has a step limit, an input-token or cost limit and a wall-clock timeout, all stored in the run record.',
    'The transcript is append-only and stored in wire format; the system prompt and tool list are frozen for the life of a run.',
    'Tool executor validates arguments, applies the permission policy, retries only transient errors and never raises.',
    'Destructive and irreversible actions require approval or are denied; tools run in a sandbox with scoped, short-lived credentials.',
    'The run is persisted after every model reply and every batch of results; resume executes pending calls with their original ids.',
    'Completion is verified by the harness (tests, schema, end-state check), and the result of that check is logged.',
    'Each trace records the harness version, model id, tokens, cost and outcome, so evals can compare harness changes and model changes separately.',
  ],
  debug: { title: 'Find the bug: four copies of the same email', desc: 'In production, a <code>send_email</code> tool that raised <code>ValueError("unknown template")</code> took 3.5 seconds to report the error. Another call raised a timeout <i>after</i> the mail server had accepted the message, and the customer got four copies. Click the line that causes both.', lang: 'python',
    src: ['import time', '', 'class Transient(Exception):', '    """Timeouts, 429 and 503: safe to try again."""', '', 'def execute(tool, args: dict, retries: int = 3) -> dict:', '    for attempt in range(retries + 1):', '        try:', '            out = tool.fn(**args)', '            return {"content": str(out)[:8000], "is_error": False}', '        except Exception as e:', '            if attempt == retries:', '                return {"content": f"{type(e).__name__}: {e}", "is_error": True}', '            time.sleep(0.5 * 2 ** attempt)', '    raise AssertionError("unreachable")'].join('\n'),
    bad: 11, why: '<code>except Exception</code> retries every failure. A <code>ValueError</code> will fail the same way four times (0.5 + 1 + 2 s of sleeping), and a timeout after the side effect repeats the effect. Catch only <code>Transient</code> for retries, return other errors at once, and make side-effecting tools idempotent (an idempotency key) so even a correct retry cannot duplicate the email.', hint: 'Which exceptions are actually safe to try again? The class on line 3 exists for a reason.' },
});

LML.addImpl('context-engineering', {
  deep: `<h4>The prompt is a view, rebuilt every step</h4>
<p>Treat the transcript and the artifact store as the source of truth and the prompt as a budgeted view of them. Every step the harness decides, per item, between five forms: full, trimmed (head and tail), summarised, a pointer (path, URL, artifact handle) or nothing. Those forms are a lossiness ladder. The engineering question is which facts each form loses, not only how many tokens it saves: a summary of an API reference keeps the gist and drops units and header names; a trimmed test log keeps the failing assertion only if the tail is long enough.</p>
<h4>Cost model</h4>
<p>Input is billed on every call. With caching, a stable prefix is billed at a small fraction of the input price (check your provider's current price list), so what matters is the size of the <i>uncached</i> tail and how often the prefix is rewritten. Each rewrite of an earlier part of the prompt costs a cache write and starts a new prefix. That is why clearing works best in large chunks (<code>clear_at_least</code>) and why compaction happens at a threshold, not on every step.</p>
<h4>Append-only, edited at boundaries</h4>
<p>On current Claude models, thinking blocks are bound to the prefix that produced them, and editing earlier turns client-side can invalidate them (the API may reject the request). Two patterns stay safe. First, bound tool output <i>before</i> it enters the transcript, because the first version sent is the only version. Second, do later cleanup with server-side context editing (clearing old tool results or thinking) or compaction, which the API does not count as history edits. A client-side alternative is a clean restart: summarise into one message and start a new conversation from it.</p>
<h4>Just-in-time beats just-in-case</h4>
<p>Pointers cost tens of tokens and never go stale: re-reading a file after an edit returns the current version. The price is an extra tool call and some latency, so keep small, always-needed items (constraints, the current plan) in full, and fetch large or rarely needed ones. The same applies to tools: with dozens of tools, load a search tool and a few core tools, and mark the rest <code>defer_loading</code> so their schemas load only when found.</p>
<h4>Stale and crowded context</h4>
<p>Superseded results are not neutral filler: two test runs that disagree, or the pre-edit copy of a file, give the model a wrong fact to anchor on. Track which items an action invalidates (an edit invalidates earlier reads of that file; a new test run supersedes the last one) and clear or replace them. Long contexts are also used less reliably than short ones, so a smaller, relevant window often gives better answers as well as cheaper ones.</p>
<h4>Server-side options on the Claude API (beta)</h4>
<p><code>clear_tool_uses_20250919</code> (header <code>context-management-2025-06-27</code>) clears the oldest tool results above a trigger, keeps the newest N, and can exclude tools. <code>compact_20260112</code> (header <code>compact-2026-01-12</code>) summarises earlier context when input passes a trigger (default 150k tokens, minimum 50k) and accepts your own summarisation instructions. Check the current docs before combining them in one request; this lesson's code uses clearing only.</p>`,
  diagrams: [
    { type: 'flow', title: 'Context assembly for one step',
      caption: 'Raw tool output never enters the transcript directly: the bounder stores it and passes on head, tail and a handle. The request builder lays out stable parts first and volatile parts last. When the model calls read_artifact, the page comes from the artifact store as a new, small tool result.',
      cols: [
        [{ id: 'raw', label: 'Tool outputs (raw)', sub: 'logs, files, search hits', kind: 'worker' }],
        [{ id: 'bound', label: 'Output bounder', sub: 'head + tail + handle', kind: 'service' }, { id: 'art', label: 'Artifact store', sub: 'full outputs by handle', kind: 'store' }],
        [{ id: 'tx', label: 'Transcript', sub: 'all turns, append-only', kind: 'store' }, { id: 'notes', label: 'Progress notes', sub: 'plan, decisions', kind: 'store' }],
        [{ id: 'asm', label: 'Request builder', sub: 'stable, then volatile', kind: 'service' }],
        [{ id: 'api', label: 'Model API', sub: 'prefix cache + clearing', kind: 'model' }],
      ],
      edges: [['raw', 'bound', 'raw output'], ['bound', 'art', 'full text'], ['bound', 'tx', 'bounded result'], ['tx', 'asm', 'history'], ['notes', 'asm', 'after compaction'], ['asm', 'api', 'request']],
      groups: [{ label: 'Your harness', ids: ['bound', 'art', 'tx', 'notes', 'asm'] }] },
    { type: 'seq', title: 'Just-in-time reading of a long log',
      actors: ['Agent loop', 'Model API', 'Artifact store'],
      caption: 'The 400-line log costs a few hundred tokens in the transcript instead of thousands, and the model still finds the failing test by asking for exactly the lines it needs.',
      msgs: [
        ['Agent loop', 'Model API', 'cached prefix + new turn'],
        ['Model API', 'Agent loop', 'tool_use: run_tests', 'dashed'],
        ['Agent loop', 'Artifact store', 'save full log (403 lines)'],
        ['Agent loop', 'Model API', 'tool_result: head + tail + handle'],
        ['Model API', 'Agent loop', 'tool_use: grep_artifact(FAILED)', 'dashed'],
        ['Agent loop', 'Artifact store', 'grep handle'],
        ['Agent loop', 'Model API', 'tool_result: 2 matching lines'],
        ['Agent loop', 'Model API', 'The transcript grew by two small results, not 16k chars', 'note'],
        ['Model API', 'Agent loop', 'end_turn: fix plan', 'dashed'],
      ] },
  ],
  steps: [
    '<b>Measure first</b>: log input tokens per step, split by section (system, tools, history, tool results), plus cache read and write tokens.',
    '<b>Fix the layout</b>: freeze the system prompt and tool list, move dates and state to the end, and confirm cache reads are non-zero from the second call.',
    '<b>Bound every tool output</b> at the source: head and tail plus a handle, and give the model <code>read_artifact</code> / <code>grep_artifact</code>.',
    '<b>Replace copies with pointers</b> for re-readable content, and mark reads as stale when the agent edits or re-runs what they came from.',
    '<b>Add clearing and compaction</b> with thresholds (server-side where available), with a summary prompt that keeps decisions, constraints and open items.',
    '<b>Test recall</b>: plant facts early in long sessions and check that the agent can still use them after trimming, clearing and compaction.',
  ],
  code: [
    { title: 'A budget planner with a lossiness ladder', file: 'context_plan.py', desc: 'Each item lists only the forms that keep the facts it must keep, so the planner cannot pick a lossy summary of the API reference. Output produced by running the file.',
      src: { python: String.raw`# context_plan.py - fit context items into a token budget, cheapest losses first
from dataclasses import dataclass

LADDER = ["keep", "trim", "summary", "pointer", "drop"]      # each step is cheaper and lossier

@dataclass
class Item:
    name: str
    priority: int                 # 0 = must stay intact ... 9 = nice to have
    cost: dict[str, int]          # allowed forms -> tokens; leave out forms that lose needed facts
    volatile: bool = False        # changes every call (date, git status, newest message): goes last
    stale: bool = False           # superseded or edited since it was read: never keep a copy
    choice: str = "keep"

    def forms(self) -> list[str]:
        return [f for f in LADDER if f in self.cost]

    def next_form(self) -> str | None:
        f = self.forms()
        i = f.index(self.choice)
        return f[i + 1] if i + 1 < len(f) else None

def plan(items: list[Item], budget: int) -> list[Item]:
    for it in items:                                           # stale copies go, whatever the budget
        if it.stale:
            it.choice = "pointer" if "pointer" in it.cost else "drop"
    total = lambda: sum(i.cost[i.choice] for i in items)
    while total() > budget:
        # degrade where it hurts least: many tokens saved, low importance
        movable = [i for i in items if i.next_form()]
        if not movable:
            raise ValueError(f"cannot fit {total()} tokens into {budget}")
        best = max(movable, key=lambda i: (i.cost[i.choice] - i.cost[i.next_form()]) * (i.priority + 1))
        best.choice = best.next_form()
    return sorted(items, key=lambda i: i.volatile)             # stable sort: history order is kept

if __name__ == "__main__":
    items = [
        Item("system prompt", 0, {"keep": 1200}), Item("tool definitions", 0, {"keep": 2400}),
        Item("AGENTS.md", 3, {"keep": 900, "pointer": 40}),
        Item("env snapshot", 0, {"keep": 300}, volatile=True),
        Item("user task + constraint", 0, {"keep": 220, "summary": 60}),
        Item("payments-v2.md", 2, {"keep": 6000, "pointer": 60}),   # no summary: it would lose units
        Item("grep charge(", 8, {"keep": 2000, "trim": 300, "drop": 0}),
        Item("service.py (pre-edit)", 4, {"keep": 3500, "pointer": 40}, stale=True),
        Item("test run #1", 9, {"keep": 4500, "trim": 500, "drop": 0}, stale=True),
        Item("agent turns", 5, {"keep": 2600, "summary": 300, "drop": 0}),
        Item("test run #2", 1, {"keep": 4500, "trim": 600}),
        Item("final question", 0, {"keep": 80}, volatile=True),
    ]
    for it in plan(items, budget=8000):
        print(f"{it.name:24} {it.choice:8} {it.cost[it.choice]:>5}")
    print("total", sum(i.cost[i.choice] for i in items))` + '\n\n# Output:\n# system prompt            keep      1200\n# tool definitions         keep      2400\n# AGENTS.md                keep       900\n# user task + constraint   keep       220\n# payments-v2.md           pointer     60\n# grep charge(             trim       300\n# service.py (pre-edit)    pointer     40\n# test run #1              drop         0\n# agent turns              summary    300\n# test run #2              trim       600\n# env snapshot             keep       300\n# final question           keep        80\n# total 6400' },
      explain: [['4', 'Forms from full to nothing; each is cheaper and loses more.'], ['10', 'The allowed forms per item are a product decision: leaving out <code>summary</code> for the API reference is how you say "exact details matter here".'], ['24-26', 'Stale copies are replaced by pointers before any budgeting: they are wrong, not just big.'], ['28-34', 'Degrade one step at a time where the saving, weighted by low importance, is largest.'], ['35', 'Volatile items move to the end; everything else keeps its order, so the prefix stays cacheable.']] },
    { title: 'Bounded tool output and just-in-time reading', file: 'artifacts.py', desc: 'Long outputs are stored in full and enter the transcript as head + tail + handle. The model pages in what it needs. Output produced by running the file (head and tail set to 2 lines so the effect is visible).',
      src: { python: String.raw`# artifacts.py - bound tool output with a handle, and let the model read the rest just in time
import hashlib
import re
from pathlib import Path

class Artifacts:
    def __init__(self, root: str = "runs/artifacts", head: int = 30, tail: int = 30):
        self.root, self.head, self.tail = Path(root), head, tail
        self.root.mkdir(parents=True, exist_ok=True)

    def bound(self, tool: str, output: str) -> str:
        """What enters the transcript: short output as is, long output as head + tail + handle."""
        lines = output.splitlines()
        if len(lines) <= self.head + self.tail:
            return output
        handle = f"{tool}-{hashlib.sha256(output.encode()).hexdigest()[:10]}"
        (self.root / f"{handle}.txt").write_text(output, encoding="utf-8")
        note = (f"[... {len(lines) - self.head - self.tail} lines hidden. Use read_artifact('{handle}', "
                f"start, count) or grep_artifact('{handle}', pattern) ...]")
        return "\n".join(lines[: self.head] + [note] + lines[-self.tail:])

    # The two tools the model gets for just-in-time reading. Their output is small by design.
    def read_artifact(self, handle: str, start: int = 1, count: int = 40) -> str:
        lines = self._load(handle)
        start, count = max(1, start), max(1, min(count, 200))
        page = lines[start - 1: start - 1 + count]
        return "\n".join(f"{start + i}: {line}" for i, line in enumerate(page)) + f"\n({len(lines)} lines in total)"

    def grep_artifact(self, handle: str, pattern: str, limit: int = 20) -> str:
        rx = re.compile(pattern)
        hits = [f"{n}: {line}" for n, line in enumerate(self._load(handle), 1) if rx.search(line)]
        if not hits:
            return "no matches"
        more = f"\n... {len(hits) - limit} more matches" if len(hits) > limit else ""
        return "\n".join(hits[:limit]) + more

    def _load(self, handle: str) -> list[str]:
        if not re.fullmatch(r"[\w-]+", handle):              # handles come from the model: validate
            raise ValueError(f"bad handle {handle!r}")
        return (self.root / f"{handle}.txt").read_text(encoding="utf-8").splitlines()

if __name__ == "__main__":
    log = "\n".join([f"tests/test_cart.py::test_case_{i} PASSED" for i in range(400)]
                    + ["tests/test_refund.py::test_refund_rounding FAILED",
                       "E   AssertionError: refund == 1999 cents, got 2000",
                       "1 failed, 400 passed in 9.12s"])
    store = Artifacts(head=2, tail=2)
    shown = store.bound("run_tests", log)
    print(shown)
    handle = re.search(r"read_artifact\('([\w-]+)'", shown).group(1)
    print(store.grep_artifact(handle, r"FAILED|Error"))
    print(f"{len(log)} chars produced, {len(shown)} chars entered the transcript")` + "\n\n# Output:\n# tests/test_cart.py::test_case_0 PASSED\n# tests/test_cart.py::test_case_1 PASSED\n# [... 399 lines hidden. Use read_artifact('run_tests-69ebcefe50', start, count) or grep_artifact('run_tests-69ebcefe50', pattern) ...]\n# E   AssertionError: refund == 1999 cents, got 2000\n# 1 failed, 400 passed in 9.12s\n# 401: tests/test_refund.py::test_refund_rounding FAILED\n# 402: E   AssertionError: refund == 1999 cents, got 2000\n# 16420 chars produced, 292 chars entered the transcript" },
      explain: [['11-20', 'Bounding happens once, when the output first enters the transcript, so the history never needs rewriting.'], ['16', 'A content hash as the handle: the same output gets the same handle, which is handy for caching and dedup.'], ['23-27', 'Paging is bounded too: at most 200 lines per read.'], ['29-35', 'Search is often better than paging: the model asks for the lines it needs.'], ['37-40', 'The handle comes from the model, so validate it before touching the file system.']] },
    { title: 'Layout, deferred tools and clearing with Claude', file: 'claude_context.py', desc: 'A frozen, cached system prompt; core tools loaded and rare ones found by tool search; old tool results cleared server-side; the volatile git snapshot at the end of each new turn. Parameter names checked against the current context-editing docs. Not executed here (needs credentials), but it compiles.',
      src: { python: String.raw`# claude_context.py - cache-friendly layout, deferred tools and server-side clearing of old results
# pip install anthropic    (needs credentials; uses Artifacts from artifacts.py for the JIT tools)
import os
import subprocess

import anthropic

client = anthropic.Anthropic()
MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")

SYSTEM = [  # frozen for the whole run: no dates, ids or counters in here
    {"type": "text", "text": "You are the billing migration agent. Read before you edit."},
    {"type": "text", "text": open("AGENTS.md", encoding="utf-8").read(),
     "cache_control": {"type": "ephemeral"}},
]
obj = lambda props, req: {"type": "object", "properties": props, "required": req}
CORE = [  # always loaded
    {"name": "read_artifact", "description": "Read lines start..start+count-1 of a saved tool output.",
     "input_schema": obj({"handle": {"type": "string"}, "start": {"type": "integer"},
                          "count": {"type": "integer"}}, ["handle"])},
    {"name": "grep_artifact", "description": "Regex search in a saved tool output; returns matching lines.",
     "input_schema": obj({"handle": {"type": "string"}, "pattern": {"type": "string"}}, ["handle", "pattern"])},
]
RARE = [  # found through tool search only when needed
    {"name": "open_pull_request", "description": "Open a pull request from the current branch.",
     "input_schema": obj({"title": {"type": "string"}, "body": {"type": "string"}}, ["title", "body"])},
]
TOOLS = ([{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}]
         + CORE + [dict(t, defer_loading=True) for t in RARE])

CONTEXT_EDITS = {"edits": [{
    "type": "clear_tool_uses_20250919",
    "trigger": {"type": "input_tokens", "value": 60_000},         # start clearing above this size
    "keep": {"type": "tool_uses", "value": 4},                    # the newest 4 results stay
    "clear_at_least": {"type": "input_tokens", "value": 10_000},  # each clear costs a cache write
    "exclude_tools": ["read_artifact"],                           # pages the agent asked for on purpose
}]}

def user_turn(blocks: list[dict]) -> dict:
    """A new user turn: results (or text) first, then the volatile snapshot. Appended once, never edited."""
    snap = subprocess.run(["git", "status", "--short", "--branch"], capture_output=True, text=True).stdout
    return {"role": "user", "content": blocks + [{"type": "text", "text": f"<env>\n{snap}</env>"}]}

def step(messages: list[dict]):
    r = client.beta.messages.create(
        model=MODEL, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages,
        cache_control={"type": "ephemeral"},          # also cache the growing, append-only history
        context_management=CONTEXT_EDITS,
        betas=["context-management-2025-06-27", "server-side-fallback-2026-07-01"], fallbacks="default")
    u = r.usage
    print(f"in={u.input_tokens} cache_read={u.cache_read_input_tokens} "
          f"cache_write={u.cache_creation_input_tokens} out={u.output_tokens}")
    return r

if __name__ == "__main__":
    history = [user_turn([{"type": "text", "text": "Which test is failing right now?"}])]
    reply = step(history)
    history.append({"role": "assistant", "content": [b.to_dict() for b in reply.content]})
    print(reply.stop_reason, [b.type for b in reply.content])` },
      explain: [['11-15', 'Nothing in the system prompt changes during a run. The breakpoint caches system and everything before it.'], ['28-29', 'The search tool itself is never deferred; rare tools load only when the model finds them.'], ['31-37', 'Server-side clearing above 60k input tokens, keeping the newest four results and never clearing pages the agent asked for. Clearing invalidates the cached prefix, so clear at least 10k at a time.'], ['39-42', 'Volatile state rides at the end of the new turn. The turn is appended once and never edited, so earlier turns stay byte-identical.'], ['47', 'Top-level automatic caching covers the growing history.'], ['58', 'Store the assistant content exactly as returned.']] },
  ],
  pitfalls: [
    ['Volatile data in the prefix', 'A timestamp, request id or "step 7 of 25" in the system prompt changes the first bytes of every request, so the cache never hits. Put it at the end of the newest turn. If <code>cache_read_input_tokens</code> stays at zero, diff two consecutive requests.'],
    ['Lossy summaries of exact facts', 'Summaries keep the gist and drop units, flags, version numbers and names. Keep exact references as pointers and re-read them; summarise decisions and progress, not specifications.'],
    ['Stale copies', 'An agent that keeps its first read of a file after editing it will reason about code that no longer exists. Invalidate reads on edit and prefer re-reading by path.'],
    ['Trimming the wrong end', 'Keeping only the head of a log hides the error, which is usually at the bottom. Keep head and tail, and give the model a way (grep or paging) to see the middle.'],
    ['Rewriting old turns client-side', 'Deleting or shortening earlier tool results after they were sent breaks the cache and, on current Claude models, can invalidate earlier thinking. Bound at the source, then use server-side clearing or compaction, or restart from a summary.'],
  ],
  prod: [
    'Input tokens per step are logged by section, with cache read and write counts, and alert on a falling cache hit rate.',
    'System prompt and tool list are frozen per run; volatile state is appended at the end of new turns.',
    'Every tool output is bounded at the source, with the full output stored and readable by handle.',
    'Edits and re-runs mark earlier reads and results as stale, and stale items are cleared or replaced by pointers.',
    'Clearing and compaction run at thresholds, with a summary prompt that keeps decisions, constraints, open items and file paths.',
    'A recall eval plants facts early in long sessions and checks they survive trimming, clearing and compaction.',
  ],
  debug: { title: 'Find the bug: a cache that never hits', desc: 'The rules file and the tool list never change during a run, yet <code>usage.cache_read_input_tokens</code> is 0 on every call and the input bill is ten times the estimate. Click the line that causes it.', lang: 'python',
    src: ['import datetime', '', 'def build_request(history: list[dict], tools: list[dict], rules: str) -> dict:', '    system = [', '        {"type": "text", "text": f"You are the billing agent. Now: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"},', '        {"type": "text", "text": rules, "cache_control": {"type": "ephemeral"}},', '    ]', '    return {', '        "model": "claude-sonnet-5-5",', '        "max_tokens": 16000,', '        "system": system,', '        "tools": sorted(tools, key=lambda t: t["name"]),', '        "messages": history,', '        "cache_control": {"type": "ephemeral"},', '    }'].join('\n'),
    bad: 5, why: 'The first system block contains the current time to the second, so the request prefix differs on every call and nothing after it can be read from the cache. Freeze the system prompt and send the time as a text block at the end of the newest user turn. Sorting the tools (line 12) is correct: it keeps their order stable.', hint: 'Caches match the request byte for byte from the start: tools, then system, then messages. What changes between two calls?' },
});
})();
