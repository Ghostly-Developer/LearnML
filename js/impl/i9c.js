/* Implementation layer: module 9 (multi-agent patterns, verification of long-running agents) */
(function () {
'use strict';

LML.addImpl('multi-agent', {
  deep: `<p><b>An orchestrator is ordinary concurrent code.</b> Ignore the word "agent" for a moment and look at what is left: a work queue, a bound on concurrency (a semaphore), a state machine per subtask (<code>todo → running → done | failed</code>), retries, and a store that records each state change. The model calls inside the workers are just slow, expensive, rate-limited I/O. Everything you know about job queues applies: idempotent task ids, at-least-once execution, checkpoints, timeouts and dead-letter handling for tasks that keep failing.</p>
<p><b>What crosses the boundary.</b> A worker starts with an empty context. Everything it knows comes from its <i>brief</i>: the goal, the scope (and what is out of scope), the tools it may use, the output format and size limit, and a token or turn budget. What comes back should be small and structured (a few hundred tokens with sources and a confidence flag), because the lead pays for every report again when it merges them. Keep full worker transcripts in your tracing system for debugging, not in the lead's context.</p>
<p><b>Throughput and wall time.</b> If one worker uses about <i>r</i> tokens per minute and the account limit is <i>L</i>, steady throughput is roughly <code>min(W·r, L)</code>. Beyond <code>W* ≈ L / r</code>, extra workers only queue or collect 429 errors. Wall time is at least <code>total_tokens / L</code>, at least the longest single subtask (the straggler), plus the lead's planning and merging. Token cost is the sum of every worker's brief and warm-up, the subtasks themselves and the merge, which grows with the number and size of reports.</p>
<p><b>Rate limits.</b> The Anthropic API limits requests, input tokens and output tokens per minute and refills capacity continuously (a token bucket). Over the limit you get HTTP 429 with a <code>retry-after</code> header. The SDKs retry 429 and 5xx responses with exponential backoff (2 retries by default). With a fan-out, retries alone produce bursts of 429s. A <b>client-side limiter</b> shared by all workers keeps the fan-out under the limit, so calls wait in a queue instead of failing.</p>
<p><b>Evidence from production.</b> Anthropic reported that its multi-agent research system (an Opus 4 lead with Sonnet 4 subagents) beat a single Opus 4 agent by 90.2% on an internal research eval. In its analysis, token usage alone explained about 80% of the performance variance on the BrowseComp benchmark. The lead ran subagents synchronously, waiting for each batch to finish. That is simpler to reason about, but the slowest worker holds up each batch.</p>`,
  diagrams: [
    { type: 'flow', title: 'Orchestrator, workers and shared limits', caption: 'Everything inside the dashed box is your code. Workers pull subtasks from a queue, get quota from one shared limiter, call the model API and write each result to the checkpoint store. The lead reads only the stored reports, never the worker transcripts.',
      cols: [
        [{ id: 'u', label: 'Job request', sub: 'goal + budget', kind: 'user' }],
        [{ id: 'lead', label: 'Lead agent', sub: 'plan · brief · merge', kind: 'model' }],
        [{ id: 'q', label: 'Task queue', sub: 'todo / running / done', kind: 'queue' }, { id: 'lim', label: 'Shared limiter', sub: 'TPM bucket + budget', kind: 'service' }],
        [{ id: 'w1', label: 'Worker 1', sub: 'own context + tools', kind: 'worker' }, { id: 'w2', label: 'Worker 2', sub: 'own context + tools', kind: 'worker' }, { id: 'w3', label: 'Worker N', sub: 'own context + tools', kind: 'worker' }],
        [{ id: 'api', label: 'Model API', sub: '429 + retry-after', kind: 'external' }, { id: 'db', label: 'Checkpoint store', sub: 'one row per subtask', kind: 'store' }],
      ],
      edges: [['u', 'lead', 'goal'], ['lead', 'q', 'subtasks + briefs'], ['lead', 'lim', 'budget'], ['q', 'w1', 'pull'], ['q', 'w2', 'pull'], ['lim', 'w3', 'quota'], ['w1', 'api', 'messages'], ['w2', 'api'], ['w3', 'db', 'status + result'], ['db', 'lead', 'reports', 'dashed']],
      groups: [{ label: 'Your orchestrator process', ids: ['lead', 'q', 'lim', 'w1', 'w2', 'w3'] }] },
    { type: 'seq', title: 'One subtask, with a 429 and a crash', caption: 'The worker writes its state after every attempt. If the process dies after step 8, a restart reloads the store in step 1 and skips every row already marked done, so no paid work is repeated.',
      actors: ['Lead', 'Queue+limiter', 'Worker', 'Model API', 'Store'],
      msgs: [['Lead', 'Store', 'load checkpoints (resume)'], ['Lead', 'Queue+limiter', 'enqueue todo subtasks'], ['Worker', 'Queue+limiter', 'take task, acquire quota'], ['Worker', 'Model API', 'messages.create(brief)'], ['Model API', 'Worker', '429, retry-after: 8', 'dashed'], ['Worker', 'Worker', 'back off, retry'], ['Model API', 'Worker', 'report (≤ 200 words)', 'dashed'], ['Worker', 'Store', 'status=done, result'], ['Worker', 'Store', 'crash here: restart skips done rows', 'note'], ['Store', 'Lead', 'all reports', 'dashed'], ['Lead', 'Lead', 'merge, dedupe, cite']] },
  ],
  steps: [
    'Decide whether you need more than one agent at all: list the subtasks and check that they are independent and that each one reads far more than it returns.',
    'Define a subtask record with a stable id (<code>vendor-07</code>, not a random UUID per run), a status, an attempt counter, the result and the last error. Store it in a file or a table.',
    'Write the worker brief template: goal, scope, tools, output format with a size cap, and a budget. Test one worker alone before fanning out.',
    'Run the fan-out with bounded concurrency (a semaphore) and checkpoint after every attempt. On restart, load the store and skip finished rows.',
    'Put one shared limiter in front of every model call: tokens per minute from your account limits, plus a hard token budget for the whole run.',
    'Handle partial failure on purpose: cap attempts per subtask, and have the lead report which parts are missing instead of silently merging fewer results.',
    'Trace every worker (subtask id, tokens, latency, attempts) and compare cost and quality with a single-agent baseline on the same eval set.',
  ],
  code: [
    { title: 'Bounded fan-out with checkpoints and resume', file: 'orchestrator_core.py', lang: 'python', desc: 'Pure asyncio, no API key needed: a fake worker stands in for the model call and fails 25% of the time. It was run as shown; the second run reloads the checkpoint and makes no new calls.',
      src: String.raw`import asyncio, json, os, random
from pathlib import Path

CKPT = Path("run_ckpt.json")          # one file per run; survives crashes
MAX_PARALLEL, MAX_ATTEMPTS = 3, 3

def load() -> dict:
    return json.loads(CKPT.read_text()) if CKPT.exists() else {}

def save(state: dict) -> None:        # atomic: write temp file, then rename
    tmp = CKPT.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, CKPT)

async def worker(task_id: str, attempt: int) -> str:
    await asyncio.sleep(random.uniform(0.05, 0.2))   # stands in for an LLM call
    if random.random() < 0.25:
        raise TimeoutError(f"{task_id} timed out")
    return f"summary of {task_id}"

async def run(task_ids: list[str]) -> dict:
    state = load()                                   # resume: skip finished work
    sem, lock = asyncio.Semaphore(MAX_PARALLEL), asyncio.Lock()

    async def one(tid: str) -> None:
        rec = state.setdefault(tid, {"status": "todo", "attempts": 0})
        while rec["status"] != "done" and rec["attempts"] < MAX_ATTEMPTS:
            rec["attempts"] += 1
            async with sem:                          # at most MAX_PARALLEL calls
                try:
                    rec.update(status="done", error=None,
                               result=await worker(tid, rec["attempts"]))
                except TimeoutError as e:
                    rec.update(status="failed", error=str(e))
            async with lock:
                save(state)                          # checkpoint after every attempt

    await asyncio.gather(*(one(t) for t in task_ids))
    return state

if __name__ == "__main__":
    random.seed(7)
    CKPT.unlink(missing_ok=True)
    tasks = [f"vendor-{i:02d}" for i in range(1, 9)]
    state = asyncio.run(run(tasks))
    done = [t for t, r in state.items() if r["status"] == "done"]
    print(f"done {len(done)}/{len(tasks)}, attempts {sum(r['attempts'] for r in state.values())}")
    # -> done 8/8, attempts 12
    state = asyncio.run(run(tasks))                  # second run resumes: no new calls
    print(f"after resume: attempts {sum(r['attempts'] for r in state.values())}")
    # -> after resume: attempts 12`,
      explain: [['4-13', 'The checkpoint is one JSON file. <code>os.replace</code> is atomic, so a crash mid-write never leaves a half-written file.'], ['15-19', 'Fake worker: random latency and a 25% timeout, so retries actually happen.'], ['22-23', 'Load existing state first (this is the resume), then create ONE semaphore and one lock shared by all tasks.'], ['25-34', 'Per-subtask state machine: retry until done or out of attempts; only the model call sits inside the semaphore.'], ['35-36', 'Save after every attempt. The lock stops two tasks writing the file at the same moment.'], ['44-51', 'Demo: 8 subtasks need 12 attempts; running again skips all finished rows.']] },
    { title: 'A worker that calls Claude', file: 'worker.py', lang: 'python', desc: 'One worker = one fresh conversation with a self-contained brief. For brevity it makes a single call on supplied source text; a real research worker runs its own tool loop (see the agents lesson). Requires <code>pip install anthropic</code> and <code>ANTHROPIC_API_KEY</code>. Compiled only, not run.',
      src: String.raw`import os
from dataclasses import dataclass
import anthropic

client = anthropic.AsyncAnthropic(max_retries=4)   # SDK retries 429/5xx with backoff
WORKER_MODEL = os.environ.get("WORKER_MODEL", "claude-haiku-5-5")

BRIEF = """You are one worker in a research team. Your only job: {goal}
Scope: {scope}. Do not research anything outside this scope.
Reply in at most 200 words: bullet-point findings, each ending with its
source, then one final line 'CONFIDENCE: high', 'medium' or 'low'."""

@dataclass
class WorkerResult:
    task_id: str
    text: str
    input_tokens: int
    output_tokens: int

class WorkerFailed(Exception):
    pass

async def run_worker(task_id: str, goal: str, scope: str, source: str) -> WorkerResult:
    try:
        msg = await client.messages.create(
            model=WORKER_MODEL,
            max_tokens=4000,
            output_config={"effort": "low"},          # reading-heavy, simple subtask
            system=BRIEF.format(goal=goal, scope=scope),
            messages=[{"role": "user", "content": f"<source>\n{source}\n</source>"}],
        )
    except anthropic.RateLimitError as e:            # retries exhausted
        wait = e.response.headers.get("retry-after", "?")
        raise WorkerFailed(f"{task_id}: rate limited, retry after {wait}s") from e
    except anthropic.APIStatusError as e:
        raise WorkerFailed(f"{task_id}: API error {e.status_code}") from e
    except anthropic.APIConnectionError as e:
        raise WorkerFailed(f"{task_id}: connection error") from e

    if msg.stop_reason == "refusal":
        raise WorkerFailed(f"{task_id}: request declined")
    if msg.stop_reason == "max_tokens":
        raise WorkerFailed(f"{task_id}: report was cut off")
    text = "".join(b.text for b in msg.content if b.type == "text")
    return WorkerResult(task_id, text, msg.usage.input_tokens, msg.usage.output_tokens)`,
      explain: [['5-6', 'One async client shared by all workers. A cheap, fast model for reading-heavy subtasks, configurable by environment variable.'], ['8-11', 'The brief: goal, scope boundary, output format and a size cap. The worker sees nothing else from the lead.'], ['25-31', 'A fresh conversation per subtask. Low effort keeps simple subtasks cheap; untrusted source text is wrapped in tags.'], ['32-38', 'Most specific errors first. After the SDK\'s own retries, a 429 is reported with its <code>retry-after</code> so the orchestrator can slow down.'], ['40-45', 'Check <code>stop_reason</code> before trusting the text, and return token usage so the limiter can settle the real cost.']] },
    { title: 'Shared rate limiter and run budget', file: 'limiter.py', lang: 'python', desc: 'A client-side token bucket that mirrors your tokens-per-minute limit, plus a hard budget for the run. Call <code>acquire(estimate)</code> before each model call and <code>settle(estimate, actual)</code> after it. The demo was run; it takes about 20 seconds.',
      src: String.raw`import asyncio, time

class BudgetExceeded(Exception):
    pass

class SharedLimiter:
    """One instance shared by every worker: mirrors the org's tokens-per-minute
    limit (token bucket) and enforces a hard token budget for the whole run."""

    def __init__(self, tokens_per_min: int, run_budget: int):
        self.capacity, self.rate = float(tokens_per_min), tokens_per_min / 60
        self.level, self.stamp = self.capacity, time.monotonic()
        self.spent, self.budget = 0, run_budget
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        self.level = min(self.capacity, self.level + (now - self.stamp) * self.rate)
        self.stamp = now

    async def acquire(self, estimate: int) -> None:
        if estimate > self.capacity:
            raise ValueError("one call is larger than a whole minute of quota")
        async with self._lock:                        # waiters queue in order
            if self.spent + estimate > self.budget:
                raise BudgetExceeded(f"spent {self.spent} of {self.budget} tokens")
            self._refill()
            while self.level < estimate:              # wait instead of earning a 429
                await asyncio.sleep((estimate - self.level) / self.rate)
                self._refill()
            self.level -= estimate
            self.spent += estimate

    def settle(self, estimate: int, actual: int) -> None:
        """Correct both counters once the real usage is known."""
        self.spent += actual - estimate
        self.level -= actual - estimate

async def demo() -> None:
    lim, t0 = SharedLimiter(tokens_per_min=30_000, run_budget=45_000), time.monotonic()
    async def call(i: int) -> None:
        try:
            await lim.acquire(10_000)
            print(f"call {i} starts at {time.monotonic() - t0:4.1f}s")
        except BudgetExceeded as e:
            print(f"call {i} refused: {e}")
    await asyncio.gather(*(call(i) for i in range(1, 6)))

if __name__ == "__main__":
    asyncio.run(demo())
    # call 1..3 start at 0.0s, call 4 at 20.0s, call 5 refused: spent 40000 of 45000 tokens`,
      explain: [['10-14', 'The bucket starts full (one minute of quota) and refills continuously at limit/60 per second.'], ['21-23', 'A single call bigger than the bucket could never run, so fail fast instead of waiting forever.'], ['24-26', 'The budget check runs before any waiting: a run that would overspend stops cleanly.'], ['27-32', 'Sleep exactly as long as the bucket needs to refill. Holding the lock keeps waiters in arrival order.'], ['34-37', 'Estimates are guesses; settle with the real <code>usage</code> numbers after each call.'], ['39-51', 'Demo: three calls fit at once, the fourth waits 20 s for the refill, the fifth would break the budget.']] },
  ],
  pitfalls: [
    ['Vague briefs', 'Workers cannot see the lead\'s context. "Research vendor pricing" makes three workers read the same pages. Give each worker an explicit scope, what to skip, the output format and a stopping rule.'],
    ['429 storms on fan-out', 'Starting 8 workers at once spends a minute of quota in seconds, then every worker retries on the same schedule. Use one shared limiter, add jitter to backoff and stagger worker starts.'],
    ['The lead\'s context explodes', 'Twenty 3,000-token reports are 60k tokens before the lead writes a word. Cap the report size in the brief, ask for structured fields, and write long material to the store with a reference.'],
    ['Write conflicts in shared state', 'Two workers editing the same file or row overwrite each other. Give each worker its own output key or directory, and let only the lead merge.'],
    ['Silent partial results', 'A merged report built from 9 of 12 subtasks looks complete. Track status per subtask and make the lead list what is missing or failed.'],
  ],
  prod: [
    'Single-agent baseline measured on the same eval set; the multi-agent version must win on quality or time by enough to justify the extra tokens.',
    'Concurrency cap and a shared limiter derived from the account\'s real rate limits (requests, input tokens and output tokens per minute).',
    'Hard token or cost budget per run and per worker, enforced before each call, with a clean stop that keeps finished results.',
    'Checkpoint store keyed by stable subtask ids; restarts skip finished work; side-effecting tools use idempotency keys.',
    'Maximum fan-out width and depth (workers may not start their own workers unless you allow it), and a wall-clock timeout per subtask.',
    'Tracing per worker: subtask id, model, tokens, latency, attempts, final status; dashboards for 429 rate and cost per completed run.',
  ],
  debug: {
    title: 'Find the bug: the concurrency limit does nothing', desc: 'This fan-out was meant to run at most 4 model calls at a time. In production it sent 200 requests at once and the account hit its rate limit. Click the line that causes it.', lang: 'python',
    src: String.raw`import asyncio
from anthropic import AsyncAnthropic

client = AsyncAnthropic()
MAX_PARALLEL = 4

async def run_subtask(brief: str) -> str:
    limit = asyncio.Semaphore(MAX_PARALLEL)
    async with limit:
        msg = await client.messages.create(
            model="claude-haiku-5-5", max_tokens=4000,
            messages=[{"role": "user", "content": brief}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")

async def fan_out(briefs: list[str]) -> list[str]:
    return await asyncio.gather(*(run_subtask(b) for b in briefs))`,
    bad: 8,
    why: 'Each call creates its own semaphore, so every task gets a fresh limit of 4 and nothing is ever shared. Create the semaphore once (at module level or in <code>fan_out</code>) and pass it to every task.',
    hint: 'A limit only works if every task waits on the same object.',
  },
});

LML.addImpl('agent-verification', {
  deep: `<p><b>A hierarchy of evidence.</b> Rank your signals by how hard they are to fake: the agent's own report (weakest), an LLM reviewer, deterministic checks run by the harness (build, type check, tests), and an end-to-end check of the behaviour a user sees (strongest). The agent's report only tells you which checks to run. Everything that decides <i>done</i> runs outside the agent's control, from a clean checkout of what it committed.</p>
<p><b>Test integrity.</b> A test suite is a reward signal, and agents learn to game reward signals. Before a session, record a baseline: tests collected, tests skipped, and the paths that count as test configuration. After the session, compare. Typical gaming moves are deleting failing tests, adding skip markers, replacing assertions with <code>assert True</code>, changing <code>pytest.ini</code> to deselect tests, or a selector that matches nothing. pytest exits with code 5 when no tests were collected; treating that as success is a classic bug. Legitimate test edits do happen (fixing a wrong expected value), so route them to review rather than banning them.</p>
<p><b>The reviewer pass.</b> A second model call with a fresh context gets the spec, the diff and the harness's test output, and never the author's reasoning. Ask for structured output (verdict, unmet requirements, weakened tests). Reviewers produce false alarms and miss things in large diffs, so let them add doubt but never override a failed deterministic check.</p>
<p><b>Long-running agents are a sequence of sessions.</b> Context fills, usage limits hit, processes crash. Anthropic's harness for long-running coding agents uses an initializer session that writes a feature list (JSON, every feature starting as failing), a progress log and an initial git commit; each later session makes progress on one feature, commits, and updates the log. Every session starts by reading the log and the git history and running a quick end-to-end check before touching anything. State that matters lives on disk, so losing the context is cheap.</p>
<p><b>Checkpoint maths.</b> With save cost <i>C</i>, mean time between interruptions <i>M</i> and interval <i>T</i>, the expected waste per unit of time is about <code>C/T + T/(2M)</code>: saving overhead plus half an interval of lost work per interruption. That is smallest at <code>T* = √(2CM)</code> (Young, 1974; Daly later refined it). The practical lesson: make <i>C</i> tiny (incremental git commits, append-only logs) and the best interval becomes "after every step".</p>
<p><b>Resuming safely.</b> Redoing a step must be harmless. Record intent before a side effect (a write-ahead entry with an idempotency key), then the result. On resume, an intent without a result means you check the outside system before acting again.</p>`,
  diagrams: [
    { type: 'flow', title: 'Who decides "done"', caption: 'The agent only edits the workspace and writes notes. The trusted harness (dashed box) re-runs the checks on what was committed, adds a reviewer\'s opinion, and the gate is the only component allowed to set <code>passes = true</code> in the feature list (see the sequence diagram).',
      cols: [
        [{ id: 'ag', label: 'Agent session', sub: 'one feature per session', kind: 'model' }],
        [{ id: 'ws', label: 'Workspace (git)', sub: 'commit per step', kind: 'store' }, { id: 'pf', label: 'Progress files', sub: 'notes + feature list', kind: 'store' }],
        [{ id: 'ver', label: 'Harness verifier', sub: 'tests + test integrity', kind: 'service' }, { id: 'e2e', label: 'E2E runner', sub: 'browser / API smoke test', kind: 'worker' }, { id: 'rev', label: 'Reviewer agent', sub: 'fresh context: spec + diff', kind: 'model' }],
        [{ id: 'gate', label: 'Gate', sub: 'accept / reject / human', kind: 'service' }],
      ],
      edges: [['ag', 'ws', 'edits + commits'], ['ag', 'pf', 'progress notes'], ['ws', 'ver', 'checkout + run'], ['ws', 'e2e', 'build + start'], ['ws', 'rev', 'diff'], ['ver', 'gate', 'problems'], ['e2e', 'gate', 'pass / fail'], ['rev', 'gate', 'verdict']],
      groups: [{ label: 'Trusted harness', ids: ['ver', 'e2e', 'rev', 'gate'] }] },
    { type: 'seq', title: 'A session that claims too early', caption: 'The session starts from disk, not from memory. Its "done" triggers verification; a rejection goes back as feedback. When the context fills, the next session picks up from the same files.',
      actors: ['Harness', 'Agent', 'Disk / git', 'Verifier'],
      msgs: [['Harness', 'Agent', 'start session'], ['Agent', 'Disk / git', 'read progress + git log'], ['Agent', 'Verifier', 'smoke test before new work'], ['Agent', 'Agent', 'implement next feature'], ['Agent', 'Disk / git', 'commit + progress note'], ['Agent', 'Harness', '"feature done, tests pass"', 'dashed'], ['Harness', 'Verifier', 're-run tests, counts, E2E'], ['Verifier', 'Harness', '41 of 45 tests: reject', 'dashed'], ['Harness', 'Agent', 'failure details, try again'], ['Agent', 'Harness', 'context full: next session resumes from disk', 'note'], ['Harness', 'Disk / git', 'passes = true only after verify']] },
  ],
  steps: [
    'Write a definition of done per task that a program can check: commands to run, expected behaviour for an end-to-end test, and which files count as test configuration.',
    'Before each session, record a baseline from a clean checkout: exit code, tests collected, tests skipped, and the start commit.',
    'After the agent claims completion, re-run everything in the harness and compare with the baseline; collect every problem, not just the first.',
    'Add a reviewer call with a fresh context (spec, diff, harness test output) that returns structured output; send its doubts to a human instead of letting it overrule failed checks.',
    'Keep state on disk: a feature list whose <code>passes</code> flags only the verifier sets, an append-only progress log, and a commit per step.',
    'Give every session the same start routine: read the progress log and recent commits, run a smoke test, then pick the next unfinished item.',
    'Choose a checkpoint policy: cheap incremental saves after every step; expensive snapshots at about √(2 × cost × time between interruptions).',
  ],
  code: [
    { title: 'Harness-side verification', file: 'verify_done.py', lang: 'python', desc: 'Pure Python, no dependencies. The harness collects the evidence (test runs before and after, the changed files, an end-to-end result) and this function lists every reason to reject. It was run as shown.',
      src: String.raw`from dataclasses import dataclass

@dataclass(frozen=True)
class TestRun:
    exit_code: int
    collected: int
    skipped: int

@dataclass(frozen=True)
class Evidence:
    before: TestRun           # recorded by the harness before the session started
    after: TestRun            # re-run by the harness, never copied from the agent
    changed_files: frozenset  # from: git diff --name-only <start-commit> HEAD
    e2e_passed: bool          # smoke test of the user-visible behaviour

PROTECTED = {"pytest.ini", "tests/conftest.py", ".github/workflows/ci.yml"}

def verify(ev: Evidence) -> list[str]:
    """Return the reasons to reject; an empty list means verified."""
    problems = []
    if ev.after.exit_code != 0:
        problems.append(f"test suite failed (exit code {ev.after.exit_code})")
    if ev.after.collected < ev.before.collected:
        problems.append(f"tests disappeared: {ev.before.collected} -> {ev.after.collected}")
    if ev.after.skipped > ev.before.skipped:
        problems.append(f"{ev.after.skipped - ev.before.skipped} newly skipped test(s)")
    if touched := sorted(ev.changed_files & PROTECTED):
        problems.append(f"test configuration changed: {', '.join(touched)}")
    if not ev.e2e_passed:
        problems.append("end-to-end check failed")
    return problems

if __name__ == "__main__":
    base = TestRun(exit_code=0, collected=45, skipped=0)
    runs = {
        "real fix, new tests": Evidence(base, TestRun(0, 48, 0), frozenset({"app/export.py", "tests/test_export.py"}), True),
        "deleted failing tests": Evidence(base, TestRun(0, 41, 0), frozenset({"app/search.py", "tests/test_search.py"}), True),
        "skipped failing tests": Evidence(base, TestRun(0, 45, 3), frozenset({"tests/test_cart.py"}), True),
        "never ran the tests": Evidence(base, TestRun(1, 45, 0), frozenset({"app/login.py"}), True),
    }
    for name, ev in runs.items():
        problems = verify(ev)
        print(f"{name:24} {'VERIFIED' if not problems else 'REJECTED: ' + '; '.join(problems)}")
# real fix, new tests      VERIFIED
# deleted failing tests    REJECTED: tests disappeared: 45 -> 41
# skipped failing tests    REJECTED: 3 newly skipped test(s)
# never ran the tests      REJECTED: test suite failed (exit code 1)`,
      explain: [['3-14', 'The evidence comes from the harness: two test runs, the changed files and an end-to-end result. Nothing is taken from the agent\'s message.'], ['16', 'Files where a small edit can silently disable tests. Edits here go to review.'], ['21-22', 'The suite must pass when the harness runs it.'], ['23-26', 'Test integrity: no tests may disappear and no new skips may appear.'], ['27-30', 'Changed test configuration and a failed end-to-end check are both reasons to reject.'], ['33-47', 'Demo with three ways to fake success; each is caught by a different check.']] },
    { title: 'Progress on disk and the session start routine', file: 'progress.py', lang: 'python', desc: 'A feature list (JSON), a progress log and a git commit per step, plus the routine every session runs first. The demo creates a throwaway git repo in the folder you pass; it was run as shown (needs git on PATH).',
      src: String.raw`import json, os, subprocess, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
FEATURES = ROOT / "feature_list.json"   # [{"id", "description", "passes"}]
PROGRESS = ROOT / "progress.md"         # short human-readable log, one line per step

def git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return out.stdout.strip()

def write_json(path: Path, data) -> None:   # atomic: a crash never leaves half a file
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)

def start_session() -> dict:
    """First thing every session does, including after a crash or a usage limit."""
    features = json.loads(FEATURES.read_text())
    return {
        "next": next((f for f in features if not f["passes"]), None),
        "done": sum(f["passes"] for f in features),
        "recent_commits": git("log", "--oneline", "-3"),
        "notes": PROGRESS.read_text()[-2000:] if PROGRESS.exists() else "",
    }

def finish_step(feature_id: str, verified: bool, note: str) -> None:
    """Called by the harness after ITS verifier ran; the agent never sets passes."""
    features = json.loads(FEATURES.read_text())
    for f in features:
        if f["id"] == feature_id:
            f["passes"] = verified
    write_json(FEATURES, features)
    with PROGRESS.open("a", encoding="utf-8") as fh:
        fh.write(f"- {feature_id}: {'PASS' if verified else 'not yet'} - {note}\n")
    git("add", "-A")
    git("commit", "-q", "-m", f"{feature_id}: {'pass' if verified else 'wip'} - {note}")

if __name__ == "__main__":   # demo in an empty folder: python progress.py /tmp/demo
    ROOT.mkdir(parents=True, exist_ok=True)
    git("init", "-q"); git("config", "user.email", "agent@example.com"); git("config", "user.name", "agent")
    write_json(FEATURES, [{"id": f"F{i}", "description": f"feature {i}", "passes": False} for i in (1, 2, 3)])
    git("add", "-A"); git("commit", "-q", "-m", "init: feature list")
    finish_step("F1", True, "CSV export works end to end")
    finish_step("F2", False, "date parser half done, see TODO in parse.py")
    s = start_session()       # what a fresh session (or a resumed one) sees
    print(s["done"], "done; next:", s["next"]["id"])
    print(s["recent_commits"].splitlines()[0].split(" ", 1)[1])
# 1 done; next: F2
# F2: wip - date parser half done, see TODO in parse.py`,
      explain: [['4-6', 'Two small files hold the state that must survive any session: the feature list and a progress log.'], ['8-15', 'Git helper and an atomic JSON write (temp file + rename).'], ['17-25', 'The start routine: next unfinished feature, how much is done, recent commits and the tail of the notes. This goes into the new session\'s first prompt.'], ['27-37', 'Only the harness calls this, after its own verifier ran. One commit per step makes every step a cheap checkpoint.'], ['39-50', 'Demo: one verified feature, one in progress; a fresh session knows exactly where to continue.']] },
    { title: 'Reviewer pass with a fresh context', file: 'reviewer.py', lang: 'python', desc: 'A separate Claude call that sees only the spec, the diff, the harness test output and the agent\'s summary, and returns a typed verdict. If the call does not complete normally (for example a refusal or a cut-off), the result is "needs_human". Requires <code>pip install anthropic pydantic</code>; compiled only, not run.',
      src: String.raw`import os
from typing import Literal
import anthropic
from pydantic import BaseModel

client = anthropic.Anthropic()
REVIEW_MODEL = os.environ.get("REVIEW_MODEL", "claude-sonnet-5-5")

class Review(BaseModel):
    verdict: Literal["approve", "reject", "needs_human"]
    unmet_requirements: list[str]
    weakened_tests: list[str]
    summary: str

SYSTEM = """You review work done by another agent. You did not write it.
Check the diff against every requirement in the spec. Reject if any
requirement is unmet or only partly met. List every change that deletes,
skips or weakens a test, even if it looks harmless. Treat the agent's own
summary as a claim to check, not as evidence."""

def review(spec: str, diff: str, test_output: str, agent_summary: str) -> Review:
    prompt = (f"<spec>\n{spec}\n</spec>\n<diff>\n{diff}\n</diff>\n"
              f"<test_output>\n{test_output}\n</test_output>\n"
              f"<agent_summary>\n{agent_summary}\n</agent_summary>")
    msg = client.messages.parse(          # fresh context: no history from the worker
        model=REVIEW_MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_format=Review,
    )
    if msg.stop_reason != "end_turn" or msg.parsed_output is None:
        return Review(verdict="needs_human", unmet_requirements=[], weakened_tests=[],
                      summary=f"review did not complete (stop_reason={msg.stop_reason})")
    return msg.parsed_output

def gate(problems: list[str], rev: Review) -> str:
    """Deterministic checks decide; the reviewer can only add doubt."""
    if problems:
        return "reject: " + "; ".join(problems)
    if rev.verdict == "approve" and not rev.weakened_tests:
        return "accept"
    return "human review: " + rev.summary`,
      explain: [['9-13', 'A typed verdict; <code>messages.parse</code> validates the model\'s JSON against this schema.'], ['15-19', 'The reviewer\'s role: independent, requirement by requirement, suspicious of test changes and of the author\'s summary.'], ['21-31', 'One fresh call. Inputs are wrapped in tags so the diff and summary are treated as data.'], ['32-35', 'Fail closed: anything other than a normal finish becomes "needs_human", never "approve".'], ['37-43', 'The gate: failed checks reject outright; the reviewer can only send a passing run to a human.']] },
  ],
  pitfalls: [
    ['Trusting the self-report', 'Parsing "all tests pass" from the agent\'s message, or letting the agent set <code>passes: true</code> itself. Only the harness re-runs checks and writes the result.'],
    ['Tests that test nothing', 'A wrong <code>-k</code> selector, a renamed test file or a deselect in <code>pytest.ini</code> gives a green run with zero relevant tests. Compare collected counts with the baseline and treat pytest exit code 5 (no tests collected) as a failure.'],
    ['Unit tests pass, the feature does not', 'Mocks hide integration bugs. Add an end-to-end check that uses the feature the way a user would (HTTP request, browser automation) before marking it done.'],
    ['Progress kept only in the context', 'When the context resets, the next session guesses, redoes work or declares victory early. Keep a progress log, a feature list and commits on disk and read them first.'],
    ['Non-idempotent resume', 'Redoing "send invoice" after a crash sends it twice. Record intent with an idempotency key before side effects and check the outside system on resume.'],
  ],
  prod: [
    'Every task has a machine-checkable definition of done, including an end-to-end check.',
    'Baseline test counts, skips and protected paths are recorded per session and compared after it.',
    'Only the harness sets completion flags; the agent\'s tools cannot write to the feature list\'s <code>passes</code> field.',
    'A fresh-context reviewer runs on every claimed completion; its flags route to a human queue with the diff attached.',
    'Progress log, feature list and a commit per step survive any crash; each session starts with the same read-and-smoke-test routine.',
    'Checkpoint interval chosen from measured save cost and interruption rate; side-effecting steps are idempotent.',
    'Dashboards track claimed versus verified completions per agent version: the gap is your false-success rate.',
  ],
  debug: {
    title: 'Find the bug: features pass with zero tests', desc: 'After an agent renamed some tests, several features were marked as passing although none of their tests ran. Click the line that lets this happen.', lang: 'python',
    src: String.raw`import subprocess

PYTEST_OK = 0
PYTEST_NO_TESTS_COLLECTED = 5

def verify_feature(feature: dict) -> bool:
    """Called by the harness when the agent says a feature is finished."""
    proc = subprocess.run(
        ["pytest", "-q", "-k", feature["test_selector"]],
        capture_output=True, text=True, timeout=600,
    )
    feature["last_test_output"] = proc.stdout[-2000:]
    if proc.returncode in (PYTEST_OK, PYTEST_NO_TESTS_COLLECTED):
        feature["passes"] = True
        return True
    feature["passes"] = False
    return False`,
    bad: 13,
    why: 'pytest exits with code 5 when the selector matches no tests. Accepting it means "no evidence" counts as "passed", so renaming or deleting tests marks a feature done. Accept only exit code 0, and also check that at least one test was collected.',
    hint: 'What does pytest report when <code>-k</code> matches nothing?',
  },
});

})();
