/* Module 5 implementation layer: customize-choice, lora, quantization, distillation. */
(function () {

/* ===================================================== customize-choice */
LML.addImpl('customize-choice', {
  deep: `<p><b>The decision is an optimisation problem with three costs.</b> Every lever has a <i>build</i> cost (engineer-days), a <i>run</i> cost (tokens, retrieval latency, GPUs) and a <i>change</i> cost (what it takes to update when facts or the base model change). Prompting is cheap to build, expensive to run when the prompt is long (you pay for those tokens on every request) and trivial to change. RAG adds a retrieval service (embedding call, ANN search, optional reranker: typically +50-300 ms and +500-3,000 input tokens per request) but makes <i>facts</i> cheap to change. Fine-tuning is the reverse: expensive to build (data, training, evals), cheap to run (short prompt, smaller model), and expensive to change (retrain, re-validate on every base-model upgrade).</p>
<p><b>What each lever can actually change.</b> The model's behaviour is a function of weights and context. Prompting and RAG only edit context, so they cannot teach a skill that is absent from the base model (a proprietary DSL, a rare language) and they are bounded by the context window and by how well the model follows long instructions. Fine-tuning edits weights, which is excellent at <i>format, tone, narrow skills and latency/cost</i> but unreliable at <i>facts</i>: the model memorises some of them, blurs others, and cannot cite where they came from.</p>
<p><b>Data rules of thumb</b> (orders of magnitude, task dependent): a few hundred clean examples can fix a format or tone; thousands are needed for a new skill or classification at high accuracy; quality beats quantity (LIMA-style results show ~1,000 curated examples can shape style). Always hold out an eval set <i>before</i> you build anything, and split by the real unit of independence (ticket, customer, document), never by row.</p>
<p><b>Break-even.</b> Fine-tuning pays off when <code>(cost_per_request_before - cost_per_request_after) x volume &gt; training + hosting + maintenance</code>. At 2M requests/month a 1,500-token prompt cut saves real money; at 5,000 requests/month it never will. Use the code below to put numbers on your own workload.</p>
<p><b>Combining.</b> They compose: the fine-tuned model owns <i>how</i> to answer, retrieval supplies <i>what is true today</i>, the prompt carries per-request instructions. The failure mode of combining is debugging: when an answer is wrong you need traces (Module 6) to tell whether retrieval, the prompt or the weights are at fault.</p>`,
  diagrams: [
    { type: 'flow', title: 'Production stack that combines all three levers',
      caption: 'The prompt builder owns instructions, the retriever owns facts (re-index on change, no retraining), the fine-tuned small model owns style and format. The frontier model is a <b>fallback</b> for low-confidence or failing-validation requests, which also generates new training examples for the next fine-tune.',
      cols: [
        [{ id: 'cl', label: 'Client', sub: 'chat / API', kind: 'user' }],
        [{ id: 'api', label: 'API + prompt builder', sub: 'system prompt, few-shot', kind: 'service' }],
        [{ id: 'ret', label: 'Retriever', sub: 'embed, search, rerank', kind: 'service' }],
        [{ id: 'idx', label: 'Vector index', sub: 'docs-v12, re-indexed', kind: 'store' }, { id: 'ft', label: 'Fine-tuned small LLM', sub: 'LoRA adapter v7', kind: 'model' }, { id: 'big', label: 'Frontier model', sub: 'fallback + labeller', kind: 'external' }]],
      edges: [['cl', 'api', 'question'], ['api', 'ret', 'rewritten query'], ['ret', 'idx', 'ANN top-k'], ['ret', 'ft', 'prompt + chunks'], ['ret', 'big', 'if validation fails', 'dashed']],
      groups: [{ label: 'Your backend', ids: ['api', 'ret', 'idx', 'ft'] }] },
    { type: 'seq', title: 'Eval-gated escalation: how a change is approved',
      caption: 'No lever is adopted on intuition. Each step must beat the previous one on the <b>same held-out eval set</b>, and the registry stores the data hash so a result can be reproduced.',
      actors: ['Engineer', 'Eval harness', 'Prompt / RAG', 'Training job', 'Registry'],
      msgs: [['Engineer', 'Eval harness', 'run prompt baseline'], ['Eval harness', 'Engineer', 'score 0.71 (target 0.90)', 'dashed'], ['Engineer', 'Prompt / RAG', 'add retrieval'], ['Eval harness', 'Engineer', 'facts 0.93, format 0.84', 'dashed'], ['Engineer', 'Eval harness', 'Only format fails: facts are already fixed', 'note'], ['Engineer', 'Training job', 'LoRA on 9k approved pairs'], ['Training job', 'Registry', 'adapter v1 + data hash'], ['Engineer', 'Eval harness', 'candidate vs baseline'], ['Eval harness', 'Engineer', 'score 0.95, cost -60%', 'dashed'], ['Engineer', 'Registry', 'promote: canary 5%']] },
  ],
  steps: [
    'Write the <b>eval set first</b>: 100-500 real inputs with expected outputs or a grading rubric, split by ticket/customer. Without it you cannot tell whether any lever helped.',
    'Build the <b>prompt baseline</b> (instructions, 3-5 examples, output schema) and record score, tokens per request and latency.',
    'Classify the failures: <i>wrong or missing facts</i> point to RAG; <i>wrong format, tone or skill</i> point to fine-tuning; <i>reasoning errors</i> point to a stronger model or a better prompt.',
    'Add RAG only if facts are the bottleneck. Measure retrieval separately (recall@k) from generation so you know which half is failing.',
    'Estimate the break-even for fine-tuning with real volumes (code block 1). If it does not pay back inside ~6 months, stop here.',
    'Build the SFT dataset from approved outputs (dedupe, length filter, split by ticket), train a LoRA adapter, and compare against the baseline on the held-out set (code block 3).',
    'Ship behind a canary with the frontier model as fallback, log the fallbacks, and feed them into the next training round.',
  ],
  code: [
    { title: 'Cost model: what each lever costs per month', file: 'cost_model.py', desc: 'Pure Python. Prices are illustrative; load yours from config. The point is the shape of the trade-off, not the exact dollars.',
      src: String.raw`"""Monthly cost of each lever for one workload. Run: python cost_model.py"""
from dataclasses import dataclass

BIG = (3.0, 15.0)        # frontier model, $ per 1M input / output tokens (illustrative)
SMALL = (0.3, 1.5)       # small model
RAG_EXTRA_TOKENS = 1_500 # retrieved chunks added to every prompt

@dataclass(frozen=True)
class Workload:
    requests: int         # per month
    in_tokens: int        # prompt tokens with today's long prompt
    out_tokens: int
    short_in_tokens: int  # prompt length once behaviour lives in the weights

def api_cost(w: Workload, in_tokens: int, price: tuple[float, float]) -> float:
    return w.requests * (in_tokens * price[0] + w.out_tokens * price[1]) / 1e6

def compare(w: Workload, train_usd: float, hosting_usd_month: float) -> dict[str, float]:
    return {
        "prompt only (big)": api_cost(w, w.in_tokens, BIG),
        "prompt + RAG (big)": api_cost(w, w.in_tokens + RAG_EXTRA_TOKENS, BIG),
        "fine-tuned small, short prompt": api_cost(w, w.short_in_tokens, SMALL) + hosting_usd_month,
    }

def months_to_break_even(w: Workload, train_usd: float, hosting_usd_month: float) -> float:
    saving = api_cost(w, w.in_tokens, BIG) - api_cost(w, w.short_in_tokens, SMALL) - hosting_usd_month
    return float("inf") if saving <= 0 else train_usd / saving

if __name__ == "__main__":
    for requests in (2_000_000, 20_000):
        w = Workload(requests, in_tokens=1_800, out_tokens=150, short_in_tokens=300)
        print(f"--- {requests:,} requests/month")
        for name, usd in compare(w, 4_000, 900).items():
            print(f"{name:32s} $" + format(usd, ",.0f"))
        print("break-even (months):", round(months_to_break_even(w, 4_000, 900), 1))
`,
      explain: [['5-7', 'Prices and the RAG overhead are constants you replace with your own measurements.'], ['9-14', 'A workload is four numbers. <code>short_in_tokens</code> is the key: fine-tuning removes the long instructions and examples from every prompt.'], ['16-17', 'Plain per-request token arithmetic.'], ['19-24', 'Three options side by side. Hosting is a flat monthly line for the small model; the API options have none.'], ['26-29', 'Payback time = one-off training cost divided by the monthly saving. If the saving is negative the answer is "never".'], ['31-35', 'Same prompts at two traffic levels: volume decides whether fine-tuning pays.']] },
    { title: 'Eval-gated escalation: pick the cheapest lever that clears the bar', file: 'escalate.py', desc: 'The decision procedure as code. Predictors here are stubs; in your project they call the prompt, the RAG pipeline and the fine-tuned model.',
      src: String.raw`"""Pick the cheapest lever whose accuracy on YOUR eval set clears the target."""
from typing import Callable

Lever = tuple[str, float, Callable[[str], str]]   # (name, relative cost, predict)

def accuracy(predict: Callable[[str], str], dataset: list[tuple[str, str]]) -> float:
    hits = sum(predict(q).strip().lower() == a.lower() for q, a in dataset)
    return hits / len(dataset)

def choose(levers: list[Lever], dataset, target: float):
    report = []
    for name, cost, predict in sorted(levers, key=lambda lv: lv[1]):   # cheapest first
        acc = accuracy(predict, dataset)
        report.append((name, round(acc, 2)))
        if acc >= target:
            return name, report
    return None, report                                                 # nothing is good enough

if __name__ == "__main__":
    kb = {"refund window": "30 days", "max seats": "50", "sso": "enterprise"}
    dataset = [("refund window", "30 days"), ("max seats", "50"),
               ("sso", "enterprise"), ("export format", "csv")]
    prompt_only = lambda q: {"refund window": "14 days"}.get(q, "unknown")   # stale facts baked into the prompt
    with_rag = lambda q: kb.get(q, "unknown")                                # looks facts up, no format skill
    fine_tuned = lambda q: kb.get(q, "csv" if q == "export format" else "unknown")
    levers = [("prompt", 1.0, prompt_only), ("prompt+RAG", 3.0, with_rag), ("fine-tune", 20.0, fine_tuned)]
    for target in (0.5, 0.7, 1.0):
        print(target, choose(levers, dataset, target))
`,
      explain: [['3', 'A lever is just a name, a relative cost and a function from input to output. This is what makes the harness reusable.'], ['5-7', 'Exact-match scoring keeps the demo small; swap in a rubric or LLM judge for free-text tasks.'], ['9-16', 'Walk the ladder from cheapest to most expensive and stop at the first lever that reaches the target. Returning <code>None</code> is a valid answer: the task may need a stronger base model.'], ['18-27', 'Stub levers: the stale prompt gets facts wrong, RAG fixes facts but not the unseen "export format" case, the tuned model fixes both. Raising the bar moves the choice right.']] },
    { title: 'Build the SFT dataset: dedupe, filter, split by ticket', file: 'build_sft_data.py', desc: 'Turns approved replies into chat-format JSONL. The split hashes the <b>ticket id</b> so near-duplicates can never land on both sides of the train/eval boundary.',
      src: String.raw`"""Approved support replies -> chat-format SFT data. Run: python build_sft_data.py"""
import hashlib
import json
from pathlib import Path

SYSTEM = "You are Acme support. Reply briefly and in the Acme tone."

def fingerprint(text: str) -> str:
    return hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()

def rows(tickets):
    seen: set[str] = set()
    for t in tickets:
        fp = fingerprint(t["question"])
        if fp in seen or not (20 <= len(t["reply"]) <= 1200):     # dedupe + length filter
            continue
        seen.add(fp)
        yield {"ticket_id": t["id"], "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": t["question"]},
            {"role": "assistant", "content": t["reply"]}]}

def bucket(ticket_id) -> int:
    return int(hashlib.sha1(str(ticket_id).encode()).hexdigest(), 16) % 1000

def split_by_ticket(data, eval_frac: float = 0.1):
    cut = int(eval_frac * 1000)
    train = [r for r in data if bucket(r["ticket_id"]) >= cut]   # stable across re-runs
    held = [r for r in data if bucket(r["ticket_id"]) < cut]
    return train, held

def write_jsonl(path: str, data) -> None:
    lines = (json.dumps(r, ensure_ascii=False) for r in data)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

if __name__ == "__main__":
    reply = "Go to Settings > Security > Reset password. The link is valid for 1 hour."
    tickets = [{"id": i, "question": f"How do I reset the password for workspace {i}?", "reply": reply}
               for i in range(400)]
    tickets += tickets[:50]                                    # 50 exact duplicates
    train, held = split_by_ticket(list(rows(tickets)))
    print(len(train), len(held))
`,
      explain: [['8-9', 'Normalise case and whitespace before hashing so trivially different copies of the same question collapse to one.'], ['11-21', 'Dedupe and drop empty or runaway replies, then emit the chat <code>messages</code> format that TRL, OpenAI-style and most hosted fine-tuning APIs accept. Keep <code>ticket_id</code> for splitting.'], ['23-24', 'Hash the id into 1,000 buckets: deterministic, so adding data later never moves an old example between train and eval.'], ['26-30', 'The split unit is the ticket, not the row. If you augment or paraphrase, do it <i>after</i> this split and only on the train side.'], ['32-34', 'JSONL: one JSON object per line, UTF-8, trailing newline.']] },
  ],
  pitfalls: [
    ['Fine-tuning to inject facts', 'The model learns the <i>style</i> of your facts and states them confidently when wrong. Facts that change belong in a store you can update and cite. If you must bake in stable domain knowledge, evaluate it separately from behaviour.'],
    ['Train/eval leakage', 'Paraphrase-augmented data, the same customer in many tickets, or a template repeated 500 times: random row splits put near-copies on both sides and the eval looks great. Split by the unit of independence and dedupe first.'],
    ['No baseline', 'A fine-tune that scores 0.88 means nothing until a <i>well-prompted</i> big model has been scored on the same set. Teams routinely discover their prompt baseline was already 0.90.'],
    ['Hidden maintenance cost', 'Every base-model upgrade means retraining, re-evaluating and re-canarying the adapter. Budget this ongoing cost, not just the first training run.'],
    ['Over-long prompts as a crutch', 'Prompts that grow to 4,000 tokens of rules start to contradict themselves and cost money on every call. That is the signal to distil the rules into weights, <i>if</i> volume justifies it.'],
  ],
  prod: [
    'The eval set is versioned, split by real-world unit, and never used for training or prompt tuning.',
    'Every model change is reported as (quality, latency, cost per request) against the current production baseline.',
    'Adapters and prompts are versioned artifacts with the dataset hash recorded; rollback is one config change.',
    'Fallback to a frontier model exists, is rate-limited, and every fallback is logged for the next training round.',
    'Retrieval is evaluated separately (recall@k, stale-document rate) from generation.',
    'A re-evaluation job runs when the base model, the index or the prompt changes.',
  ],
  debug: { title: 'Find the leak in the dataset builder', lang: 'python', desc: 'A fine-tune scores 99% on its held-out set and 71% on real traffic. Click the line that makes the held-out number meaningless.',
    src: String.raw`import random

def paraphrase(text):
    return [text, text.lower(), text + " please", "hi, " + text, text.replace("?", " ?")]

def split(rows, eval_frac=0.1, seed=7):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n_eval = int(len(rows) * eval_frac)
    return rows[n_eval:], rows[:n_eval]

def build_dataset(tickets):
    rows = []
    for t in tickets:
        for q in paraphrase(t["question"]):
            rows.append({"q": q, "a": t["reply"]})
    train, held_out = split(rows)
    return train, held_out
`,
    bad: 17, why: 'Each ticket was expanded into 5 paraphrases <i>before</i> splitting, so 4 of its 5 variants sit in the training set while the 5th is "held out". The model has memorised the answer; the eval measures recall, not generalisation. Split the <b>tickets</b> first, then augment only the training side.', hint: 'What is the unit that must never appear on both sides of the split: a row or a ticket?' },
});

/* ===================================================== lora */
LML.addImpl('lora', {
  deep: `<p><b>The layer.</b> For a frozen weight <code>W</code> (out x in), LoRA learns <code>A</code> (r x in) and <code>B</code> (out x r) and computes <code>y = Wx + (alpha/r) B(Ax)</code>. <code>A</code> gets a Kaiming-uniform init, <code>B</code> is zero, so the product starts at exactly 0 and training starts from the base model's behaviour. Gradients flow only into <code>A</code> and <code>B</code>; the cost of the extra path is two skinny matmuls, <code>O(r(in+out))</code> per token versus <code>O(in x out)</code> for <code>W</code>.</p>
<p><b>Why alpha/r.</b> The scale decouples "how much capacity" (r) from "how loud the update is" (alpha): when you sweep r you can keep alpha fixed (or alpha = 2r) and keep a similar effective learning rate. At large r the plain alpha/r scaling makes updates shrink; <i>rsLoRA</i> uses alpha/sqrt(r) to stay stable. <i>DoRA</i> splits the weight into magnitude and direction and applies LoRA to the direction, often closing more of the gap to full fine-tuning at the same rank.</p>
<p><b>Memory.</b> Training memory = frozen weights + (activations) + for <i>trainable</i> parameters only: gradients and Adam's two moment estimates (typically fp32, plus an fp32 master copy). Full fine-tuning pays about 16 bytes per parameter (bf16 weight 2 + bf16 grad 2 + fp32 master 4 + Adam m 4 + v 4), so 7B needs ~110 GB before activations. LoRA keeps the base at 2 bytes/param and pays 16 bytes only on ~40M adapter parameters. Activations still scale with batch x sequence; <b>gradient checkpointing</b> trades ~30% more compute for a large cut in activation memory.</p>
<p><b>QLoRA</b> stores the frozen base in 4-bit <b>NF4</b> (quantile-based levels optimal for normally distributed weights), quantises the quantisation constants too ("double quantisation"), and uses paged optimizers to survive memory spikes. Weights are dequantised to bf16 on the fly for each matmul; the adapter stays in bf16/fp32. Quality is close to bf16 LoRA; speed is somewhat lower because of the dequantisation.</p>
<p><b>Serving.</b> Merging (<code>W += (alpha/r)BA</code>) removes the extra path, but you must merge into a <i>non-quantised</i> copy and re-quantise afterwards. Alternatively keep adapters separate: vLLM's multi-LoRA batches requests for different adapters on one base model, which is how a SaaS serves one adapter per tenant.</p>`,
  diagrams: [
    { type: 'flow', title: 'One LoRA-adapted linear layer',
      caption: 'The base path (top) is frozen and identical to the original model. The adapter path (bottom) is two thin matrices; only <b>A</b> and <b>B</b> receive gradients. Their output is scaled by alpha/r and added.',
      cols: [
        [{ id: 'x', label: 'x', sub: 'activations (batch, in)', kind: 'user' }],
        [{ id: 'W', label: 'W (out x in)', sub: 'frozen, 4-bit or bf16', kind: 'store' }, { id: 'A', label: 'A (r x in)', sub: 'trainable, Kaiming init', kind: 'worker' }],
        [{ id: 'wo', label: 'Wx', sub: 'base output', kind: 'model' }, { id: 'B', label: 'B (out x r)', sub: 'trainable, init zeros', kind: 'worker' }],
        [{ id: 'y', label: 'y = Wx + (a/r)BAx', sub: 'layer output', kind: 'service' }]],
      edges: [['x', 'W', ''], ['x', 'A', 'down-project'], ['W', 'wo', ''], ['A', 'B', 'up-project'], ['wo', 'y', ''], ['B', 'y', 'scale a/r']] },
    { type: 'flow', title: 'From dataset to served adapter',
      caption: 'The adapter is a small artifact (tens of MB) that references a base model by name and version. Serve it merged for one tenant, or hot-load many adapters over one base in vLLM.',
      cols: [
        [{ id: 'ds', label: 'SFT dataset', sub: 'JSONL, chat format', kind: 'store' }],
        [{ id: 'tr', label: 'TRL + PEFT job', sub: 'QLoRA on 1 GPU', kind: 'worker' }],
        [{ id: 'reg', label: 'Adapter registry', sub: 'S3: files + data hash', kind: 'store' }],
        [{ id: 'vl', label: 'vLLM multi-LoRA', sub: 'base + N adapters', kind: 'model' }, { id: 'mg', label: 'Merged checkpoint', sub: 'single-tenant, fp16', kind: 'model' }]],
      edges: [['ds', 'tr', 'train / eval split'], ['tr', 'reg', 'adapter 20-200 MB'], ['reg', 'vl', 'load by name'], ['reg', 'mg', 'merge_and_unload', 'dashed']],
      groups: [{ label: 'Training', ids: ['ds', 'tr'] }, { label: 'Serving', ids: ['vl', 'mg'] }] },
  ],
  steps: [
    'Fix the base model and chat template first. An adapter is only valid for the exact base it was trained on.',
    'Start with <code>r = 16, alpha = 32</code>, all linear layers, dropout 0.05, learning rate about 2e-4 (LoRA tolerates ~10x the LR of full fine-tuning).',
    'Load the base in 4-bit NF4 (QLoRA) if memory is tight, otherwise bf16. Enable gradient checkpointing.',
    'Train 1-3 epochs with a held-out eval set and loss on <b>assistant tokens only</b>. Watch eval loss, not train loss.',
    'Sweep rank (8, 16, 64) and target modules only if the first run under-fits; more rank rarely beats better data.',
    'Evaluate the adapter against the prompted baseline on the task metric, then check for regressions on a general sanity set.',
    'Ship either merged (merge into a bf16 copy, then quantise) or as a named adapter in vLLM. Record base model id, adapter version, data hash and eval scores together.',
  ],
  code: [
    { title: 'LoRA from scratch in PyTorch', file: 'lora_linear.py', desc: 'The whole idea in ~40 lines: freeze, add a low-rank path, merge. The self-test at the bottom checks the two properties that matter: zero-init equals the base model, and merging does not change outputs.',
      src: String.raw`import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B(A(x)), with W frozen."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)                              # freeze W and bias
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))     # zeros: start at the base model
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (self.drop(x) @ self.A.T) @ self.B.T                # (..., in) -> (..., r) -> (..., out)
        return self.base(x) + self.scale * update

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        self.base.weight += self.scale * (self.B @ self.A)           # (out, r) @ (r, in) -> (out, in)
        return self.base


def wrap(model: nn.Module, targets=("q_proj", "v_proj"), **kw) -> int:
    n = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, **kw))
                n += 1
    return n


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(64, 64), r=4, alpha=8)
    x = torch.randn(2, 5, 64)
    assert torch.allclose(layer(x), layer.base(x))                   # B = 0 -> identical to base
    layer.B.data.normal_(0, 0.1)                                     # pretend we trained
    y = layer(x)
    print("trainable:", [n for n, p in layer.named_parameters() if p.requires_grad])
    assert torch.allclose(y, layer.merge()(x), atol=1e-5)            # merged == unmerged
`,
      explain: [['8', 'Wraps an existing <code>nn.Linear</code>; the original module stays inside so its weights are untouched.'], ['12-16', 'Freeze the base, then create the thin matrices. <code>B</code> is zeros so the adapter contributes nothing at step 0.'], ['17', 'Kaiming-uniform init for A, as in the paper and in PEFT. Random A with zero B gives non-zero gradients to B immediately.'], ['20-22', 'Two skinny matmuls. The input is projected down to r dimensions, then back up, then scaled by alpha/r.'], ['24-27', 'Merging folds the update into W. The scale must be included here or the merged model will differ from the trained one.'], ['30-37', 'Helper that swaps matching projection layers (q and v by default) for LoRA wrappers.'], ['40-48', 'Self-test: zero-init equivalence, then merge equivalence.']] },
    { title: 'QLoRA fine-tuning with TRL + PEFT', file: 'train_qlora.py', desc: 'The production recipe: a 4-bit base, adapters on all linear layers, chat-format data from the previous lesson. Requires a CUDA GPU and <code>pip install transformers peft trl bitsandbytes datasets</code>. Argument names move between TRL releases; check the version you install.',
      src: String.raw`import os

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

BASE = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16)
model = prepare_model_for_kbit_training(model)        # casts norms to fp32, enables input grads

peft_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules="all-linear")

data = load_dataset("json", data_files={"train": "data/train.jsonl", "eval": "data/eval.jsonl"})
data = data.select_columns(["messages"])

args = SFTConfig(
    output_dir="out/support-lora", num_train_epochs=2,
    per_device_train_batch_size=4, gradient_accumulation_steps=8,   # effective batch 32
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
    bf16=True, gradient_checkpointing=True, max_length=2048,
    eval_strategy="steps", eval_steps=100, save_steps=100, logging_steps=10,
    # assistant_only_loss=True,   # if your chat template has generation markers
)
trainer = SFTTrainer(model=model, args=args, train_dataset=data["train"],
                     eval_dataset=data["eval"], processing_class=tok, peft_config=peft_cfg)
trainer.train()
trainer.save_model("out/support-lora")                # saves only the adapter (tens of MB)
`,
      explain: [['11-13', 'NF4 4-bit storage with double quantisation; matmuls run in bf16.'], ['14-17', 'Load the frozen base in 4-bit. <code>device_map="auto"</code> spreads layers over available GPUs.'], ['18', 'Prepares the quantised model for training (gradient checkpointing hooks, fp32 layer norms).'], ['20-22', 'The adapter hyper-parameters. <code>all-linear</code> targets every linear layer except the output head.'], ['24-25', 'Chat-format JSONL from <code>build_sft_data.py</code>; keep only the <code>messages</code> column.'], ['27-34', 'Effective batch 32 via accumulation, cosine schedule, checkpointing to fit memory, periodic eval to catch over-fitting.'], ['35-37', 'The trainer wraps the model with the PEFT config; <code>save_model</code> writes the small adapter, not the 8B base.']] },
    { title: 'Ship it: merge, or serve many adapters', file: 'merge_and_serve', desc: 'Python tab: merge into a bf16 copy of the base (never into the 4-bit one). Shell tab: serve adapters by name over a shared base with vLLM.',
      src: {
        python: String.raw`import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
ADAPTER, OUT = "out/support-lora", "out/support-merged"

# Reload the base in bf16: merging into 4-bit weights would round the update away.
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cpu")
merged = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
merged.save_pretrained(OUT, safe_serialization=True)
AutoTokenizer.from_pretrained(BASE).save_pretrained(OUT)
print("saved", OUT)
`,
        bash: String.raw`# Multi-LoRA serving: one base model in GPU memory, adapters selected per request by name.
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --enable-lora --max-loras 4 --max-lora-rank 16 \
  --lora-modules support=out/support-lora legal=out/legal-lora

# Pick the adapter with the "model" field (OpenAI-compatible endpoint).
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "support",
  "messages": [{"role": "user", "content": "How do I reset my password?"}],
  "max_tokens": 128
}'
` },
      explain: { python: [['10-12', 'The base is reloaded in bf16 on CPU (RAM is plentiful and merging is a one-off). <code>merge_and_unload</code> returns a plain model with the update folded into W.'], ['13-14', 'Save weights as safetensors and copy the tokenizer so the directory is self-contained.']], bash: [['2-4', '<code>--max-lora-rank</code> must be at least the largest adapter rank you will load; <code>--max-loras</code> is how many adapters can be active in one batch.'], ['7-11', 'Requests choose an adapter via the <code>model</code> field; the base model name is still available for un-adapted requests.']] } },
    { title: 'Estimate training memory before you rent the GPU', file: 'vram_estimate.py', desc: 'Back-of-envelope VRAM for full fine-tuning vs LoRA vs QLoRA. Activations depend on batch size, sequence length and checkpointing, so treat them as an input.',
      src: String.raw`"""Rough training VRAM in GB. Run: python vram_estimate.py"""

def training_gb(params_b: float, mode: str, adapter_m: float = 40.0, act_gb: float = 6.0) -> float:
    if mode == "full":
        # bf16 weight 2 + bf16 grad 2 + fp32 master 4 + Adam m 4 + Adam v 4 = 16 bytes/param
        return params_b * 16 + act_gb
    base_bytes = {"lora": 2.0, "qlora": 0.55}[mode]       # 4-bit + scales ~ 0.55 B/param
    adapter = adapter_m * 1e6 * 16 / 1e9                  # only trainable params pay the 16 B
    return params_b * base_bytes + adapter + act_gb

if __name__ == "__main__":
    for size in (7, 13, 70):
        row = {m: training_gb(size, m) for m in ("full", "lora", "qlora")}
        print(f"{size:>3}B  " + "  ".join(f"{m}: {gb:6.1f} GB" for m, gb in row.items()))
`,
      explain: [['3-8', 'Full fine-tuning pays 16 bytes per parameter for weights, gradients, fp32 master copy and both Adam moments.'], ['9-12', 'LoRA keeps the base at 2 bytes/param (bf16) or about 0.55 (4-bit with scales); only the adapter pays the 16 bytes.'], ['14', 'Typical result: full fine-tuning of 7B does not fit a 80 GB card, LoRA fits a 24 GB card, QLoRA a 12-16 GB card.']] },
  ],
  pitfalls: [
    ['Merging into a quantised base', 'Adding a small update to 4-bit weights loses it in rounding. Merge into a bf16/fp16 copy, test it, <i>then</i> quantise the merged model for serving.'],
    ['Wrong chat template or masked tokens', 'Training with a different template than inference (or computing loss on the prompt tokens) yields adapters that look fine in loss curves and behave oddly in production. Render prompts with the tokenizer\'s own chat template in both places and train on assistant tokens only.'],
    ['Adapter / base mismatch', 'An adapter is meaningless on a different base revision. Store the exact base model id and revision beside the adapter and assert it at load time.'],
    ['Rank and LR cargo-culting', 'Higher rank is not automatically better: past r of 16-64 you mostly add memory and over-fit risk. Fix rank, tune the data and learning rate first; use alpha = 2r as a starting point.'],
    ['Catastrophic forgetting', 'Narrow SFT can degrade general ability and safety behaviour. Keep a small general eval (instruction following, refusals) and compare before and after.'],
  ],
  prod: [
    'Adapters are stored with base model id and revision, training data hash, hyper-parameters and eval scores.',
    'Loading an adapter checks base-model compatibility and fails closed.',
    'The merged and the adapter-served paths are both tested against the same eval to prove they match (within tolerance).',
    'Multi-tenant serving caps the number of loaded adapters and the maximum rank; cold adapter load time is measured.',
    'Training runs are reproducible: seed, library versions, data snapshot.',
    'A regression suite (general capabilities and safety prompts) runs before every promotion.',
  ],
  debug: { title: 'Find the merge bug', lang: 'python', desc: 'After training, the adapter-served model is great, but the merged checkpoint answers differently. Click the faulty line.',
    src: String.raw`import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

    @torch.no_grad()
    def merge(self):
        self.base.weight += self.B @ self.A
        return self.base
`,
    bad: 17, why: 'The forward pass multiplies the adapter output by <code>alpha / r</code>, but the merge adds <code>B @ A</code> unscaled. With alpha = 16 and r = 8 the merged model applies a 2x smaller update than the one you trained and evaluated. The merge must add <code>self.scale * (self.B @ self.A)</code>.', hint: 'Compare what forward() adds to the base output with what merge() adds to the weight. Are they the same quantity?' },
});

/* ===================================================== quantization */
LML.addImpl('quantization', {
  deep: `<p><b>Why 4 bits works at all.</b> Rounding to a grid of step <code>s</code> adds noise with variance about <code>s^2/12</code>. Signal-to-noise ratio therefore improves by ~6 dB per bit (each bit halves <code>s</code>). Trained weights are bell-shaped with a few large values, so most of the grid is wasted on outliers unless scales are local: <b>group-wise scales</b> (32-128 weights each) are the standard fix, costing 16/g extra bits per weight for an fp16 scale (and another 16/g if you store a zero-point for asymmetric schemes).</p>
<p><b>Round-to-nearest is the baseline, not the state of the art.</b> <i>GPTQ</i> quantises a layer column by column and updates the not-yet-quantised weights to compensate the error, using the Hessian of the layer's output on a few hundred calibration samples. <i>AWQ</i> observes that ~1% of channels (those multiplying large activations) matter most and scales them up before quantising, so they are represented more precisely. <i>GGUF k-quants</i> (Q4_K_M and friends) use blocks of 32 inside super-blocks of 256, with the block scales themselves quantised. <i>NF4</i> replaces the uniform grid by 16 levels placed at quantiles of a normal distribution, which suits Gaussian-like weights better than evenly spaced integers.</p>
<p><b>Where the speed comes from.</b> Decoding one token reads every weight once, so it is bandwidth-bound: tokens/s is roughly <code>memory bandwidth / bytes of weights</code>. An 8B model in fp16 (16 GB) on a 1 TB/s card tops out near 60 tokens/s at batch 1; at 4-bit (about 4.5 GB) near 200. A fused kernel unpacks the 4-bit values and applies the scale in registers; if the kernel dequantises to a full fp16 tensor in memory first, you lose the benefit. At large batch sizes the workload becomes compute-bound and 4-bit weights help less.</p>
<p><b>Weights vs activations vs KV cache.</b> Weight-only quantisation (W4A16) is easy and safe. Quantising activations too (W8A8, FP8) is faster on hardware with low-precision tensor cores but hits <i>outlier channels</i> in activations (the LLM.int8 finding), which methods like SmoothQuant migrate into the weights. The KV cache can be stored in FP8 to roughly double the number of concurrent requests; it is often a better first step than lowering weight precision.</p>
<p><b>How to decide.</b> Quantise, then re-run your own eval: perplexity is a weak proxy, and degradation concentrates on long-context, maths, code and low-resource languages.</p>`,
  diagrams: [
    { type: 'flow', title: 'Group-wise absmax quantisation, step by step',
      caption: 'Each group of weights gets its own fp16 scale, so one outlier only damages its own group. Storage is the packed 4-bit codes plus one scale per group; the inference kernel reverses the process while multiplying.',
      cols: [
        [{ id: 'w', label: 'fp16 weights', sub: 'W (out x in)', kind: 'store' }],
        [{ id: 'g', label: 'Split into groups', sub: 'g = 32 to 128 weights', kind: 'worker' }],
        [{ id: 'sc', label: 'Scale per group', sub: 'absmax / 7, fp16', kind: 'worker' }, { id: 'rd', label: 'Round + clip', sub: 'int codes in -7..7', kind: 'worker' }],
        [{ id: 'pk', label: 'Pack 2 codes / byte', sub: 'uint8 nibbles', kind: 'worker' }],
        [{ id: 'ck', label: 'Quantised checkpoint', sub: 'codes + scales', kind: 'store' }]],
      edges: [['w', 'g', ''], ['g', 'sc', 'absmax'], ['g', 'rd', 'w / scale'], ['sc', 'rd', 'divide', 'dashed'], ['rd', 'pk', ''], ['pk', 'ck', ''], ['sc', 'ck', 'scales', 'dashed']] },
    { type: 'flow', title: 'Which toolchain for which target',
      caption: 'The format follows the runtime. GPU servers want GPTQ/AWQ (or FP8) checkpoints; laptops and phones want GGUF; training on a single GPU uses on-the-fly NF4 from bitsandbytes.',
      cols: [
        [{ id: 'm', label: 'Trained model', sub: 'bf16 safetensors', kind: 'store' }],
        [{ id: 'gp', label: 'GPTQ / AWQ', sub: 'needs calibration data', kind: 'worker' }, { id: 'gg', label: 'GGUF k-quants', sub: 'llama-quantize', kind: 'worker' }, { id: 'nf', label: 'bitsandbytes NF4', sub: 'quantise at load time', kind: 'worker' }],
        [{ id: 'vl', label: 'vLLM / TGI', sub: 'GPU server, W4A16', kind: 'service' }, { id: 'lc', label: 'llama.cpp / Ollama', sub: 'CPU, Metal, small GPU', kind: 'service' }, { id: 'ql', label: 'QLoRA training', sub: 'frozen 4-bit base', kind: 'worker' }]],
      edges: [['m', 'gp', ''], ['m', 'gg', ''], ['m', 'nf', ''], ['gp', 'vl', ''], ['gg', 'lc', ''], ['nf', 'ql', '']] },
  ],
  steps: [
    'Decide the target runtime (GPU server, laptop, edge) and the memory budget; the weights-only formula is <code>params x (bits + 16/group) / 8</code>.',
    'Choose a format that the runtime supports: AWQ/GPTQ or FP8 for vLLM, GGUF for llama.cpp/Ollama, NF4 for QLoRA training.',
    'Quantise with a calibration set that looks like your production inputs (a few hundred samples), not generic web text.',
    'Verify the artifact: file size, peak memory under load, and tokens/s at your real batch size and context length.',
    'Evaluate quality on your task eval and a long-context check; compare to the unquantised model and to a smaller unquantised model of equal memory.',
    'Consider quantising the KV cache (FP8) before going below 4-bit weights.',
    'Ship with the quantisation recipe recorded (method, bits, group size, calibration set, library version).',
  ],
  code: [
    { title: 'Absmax group quantisation in NumPy', file: 'absmax_quant.py', desc: 'The scheme from the lesson, vectorised. With two outliers in a 4,096-weight tensor, group size changes the SNR by an order of magnitude.',
      src: String.raw`import numpy as np


def quantize(w: np.ndarray, bits: int = 4, group: int = 32):
    """Symmetric absmax quantisation, one scale per group. Returns (int8 codes, fp16 scales)."""
    qmax = 2 ** (bits - 1) - 1                          # 4 bit -> 7, so levels are -7..7
    g = w.reshape(-1, group)                            # (n_groups, group)
    scale = np.abs(g).max(axis=1, keepdims=True) / qmax
    scale = np.where(scale == 0, 1.0, scale).astype(np.float16)
    q = np.clip(np.round(g / scale.astype(np.float32)), -qmax, qmax).astype(np.int8)
    return q, scale


def dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) * scale.astype(np.float32)).reshape(-1)


def snr_db(w: np.ndarray, w_hat: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(w ** 2) / np.sum((w - w_hat) ** 2)))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    w = rng.standard_normal(4096).astype(np.float32)
    w[[37, 2001]] = [9.0, -7.5]                         # two outliers
    for bits, group in [(4, 4096), (4, 128), (4, 32), (8, 128), (3, 32)]:
        q, s = quantize(w, bits, group)
        print(f"{bits}-bit group {group:>4}: SNR {snr_db(w, dequantize(q, s)):5.1f} dB, {bits + 16 / group:.2f} bits/weight")
`,
      explain: [['6-7', 'Largest code is 2^(bits-1)-1; the grid is symmetric so zero is exactly representable.'], ['8-9', 'Reshape so each row is one group, then take absmax <b>per row</b> (axis=1). This line is what makes it group-wise.'], ['10-11', 'Guard against all-zero groups (division by zero) and store scales in fp16 as real formats do.'], ['12', 'Divide, round to nearest, clip to the legal range, store as int8 (a real format would pack 4-bit codes).'], ['16-17', 'Dequantise = code x scale. This is what the GPU kernel does in registers.'], ['25-28', 'Compare per-tensor (group 4096), group 128/32, and different bit widths on the same outlier-laden tensor.']] },
    { title: 'Pack two 4-bit codes per byte and check the maths', file: 'pack_int4.py', desc: 'Storage is where the memory saving comes from. This packs/unpacks nibbles and compares the output of a matmul with the quantised weight against the original.',
      src: String.raw`import numpy as np

from absmax_quant import dequantize, quantize


def pack_int4(q: np.ndarray) -> np.ndarray:
    """int8 codes in [-8, 7] -> two per byte, low nibble first."""
    u = (q.reshape(-1).astype(np.int16) + 8).astype(np.uint8)    # shift to 0..15
    assert u.size % 2 == 0
    return (u[0::2] | (u[1::2] << 4)).astype(np.uint8)


def unpack_int4(packed: np.ndarray) -> np.ndarray:
    lo = (packed & 0x0F).astype(np.int16) - 8
    hi = (packed >> 4).astype(np.int16) - 8
    out = np.empty(packed.size * 2, dtype=np.int8)
    out[0::2], out[1::2] = lo, hi
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    W = (rng.standard_normal((256, 512)) * 0.02).astype(np.float32)
    q, s = quantize(W.reshape(-1), bits=4, group=64)
    packed = pack_int4(q)
    assert np.array_equal(unpack_int4(packed), q.reshape(-1))     # lossless round trip
    W_hat = dequantize(unpack_int4(packed).reshape(q.shape), s).reshape(W.shape)
    x = rng.standard_normal((4, 512)).astype(np.float32)
    ref, got = x @ W.T, x @ W_hat.T
    print("fp32 bytes:", W.nbytes, " packed + scales:", packed.nbytes + s.nbytes)
    print("max rel. error of x @ W.T: %.3f" % (np.abs(ref - got).max() / np.abs(ref).max()))
`,
      explain: [['6-10', 'Shift signed codes into 0..15, then put the odd element in the high nibble of the same byte.'], ['13-18', 'Reverse: mask the low nibble, shift for the high nibble, subtract the offset, interleave.'], ['22-26', 'Quantise a weight matrix with group 64 and verify the pack/unpack round trip is lossless.'], ['27-30', 'What matters is the error of the <b>layer output</b>, not of individual weights. Memory: fp32 vs 4-bit codes plus fp16 scales.']] },
    { title: 'Real tooling: 4-bit load, GPTQ recipe, GGUF', file: 'quantize_tools', desc: 'Python tab: bitsandbytes NF4 loading and a GPTQ W4A16 recipe with llm-compressor (the vLLM-supported route). Shell tab: llama.cpp GGUF conversion and Ollama. Library APIs change quickly, so pin versions.',
      src: {
        python: String.raw`import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = os.environ.get("MODEL", "meta-llama/Llama-3.1-8B-Instruct")

# 1) On-the-fly NF4 (QLoRA-style): quantised at load time, nothing to ship.
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
print(f"NF4 footprint: {model.get_memory_footprint() / 1e9:.1f} GB")

# 2) One-shot GPTQ to a checkpoint that vLLM loads directly (4-bit weights, 16-bit activations).
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

oneshot(
    model=MODEL, dataset="open_platypus", max_seq_length=2048, num_calibration_samples=512,
    recipe=GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
    output_dir="out/llama-8b-w4a16")
# then:  vllm serve out/llama-8b-w4a16
`,
        bash: String.raw`# GGUF for llama.cpp / Ollama: convert once to f16, then quantise to Q4_K_M (~4.8 bits/weight).
python convert_hf_to_gguf.py ./Llama-3.1-8B-Instruct --outfile llama-8b-f16.gguf --outtype f16
./llama-quantize llama-8b-f16.gguf llama-8b-Q4_K_M.gguf Q4_K_M
./llama-cli -m llama-8b-Q4_K_M.gguf -p "Explain KV caching in one sentence." -n 64

# Ollama: wrap the GGUF in a Modelfile and run it.
printf 'FROM ./llama-8b-Q4_K_M.gguf\nPARAMETER temperature 0.2\n' > Modelfile
ollama create llama8b-q4 -f Modelfile
ollama run llama8b-q4 "Explain KV caching in one sentence."
` },
      explain: { python: [['9-12', 'NF4 with double quantisation: simplest route, used for QLoRA training and quick experiments. Not a deployable checkpoint.'], ['15-22', 'GPTQ needs calibration data to measure layer outputs. Use samples that resemble production prompts; keep <code>lm_head</code> in 16-bit.']], bash: [['1-4', 'Two steps: HF to GGUF (f16), then k-quant. Q4_K_M is the usual quality/size sweet spot.'], ['6-9', 'Ollama just needs a Modelfile that points at the GGUF.']] } },
    { title: 'Memory budget calculator', file: 'quant_budget.py', desc: 'Weights plus KV cache for different formats. Reproduces the lesson formula and shows why the KV cache decides how many users fit.',
      src: String.raw`"""Weights + KV memory for a few formats. Run: python quant_budget.py"""

FORMATS = {"fp16": (16, 0), "int8": (8, 0), "q4 group128": (4, 128), "q4 group32": (4, 32)}

def weights_gb(params_b: float, bits: int, group: int) -> float:
    return params_b * (bits + (16 / group if group else 0)) / 8

def kv_gb(layers: int, kv_heads: int, head_dim: int, tokens: int, bytes_per: int = 2) -> float:
    return 2 * layers * kv_heads * head_dim * bytes_per * tokens / 1e9

if __name__ == "__main__":
    for name, params in (("8B", 8), ("70B", 70)):
        print(name, {f: round(weights_gb(params, *spec), 1) for f, spec in FORMATS.items()})
    kv = kv_gb(layers=32, kv_heads=8, head_dim=128, tokens=8192)
    print("8B KV per 8k-token request: %.2f GB (fp16), %.2f GB (fp8)" % (kv, kv / 2))
    print("requests that fit in 24 GB after q4 weights:",
          int((24 - weights_gb(8, 4, 128) - 2) // kv))
`,
      explain: [['5-6', 'The formula from the lesson: bits plus one 16-bit scale per group, divided by 8.'], ['8-9', 'KV cache per token is 2 (K and V) x layers x KV heads x head dim x bytes. It scales with tokens in flight, not with model size.'], ['13-17', 'On a 24 GB card the 4-bit 8B model leaves room for a handful of 8k-token requests; halving KV precision doubles that.']] },
  ],
  pitfalls: [
    ['One outlier ruins a per-tensor scale', 'Per-tensor absmax maps almost every normal weight onto 2-3 levels. Use group-wise scales (or per-channel at minimum) and keep embedding/output layers in higher precision.'],
    ['Calibration data mismatch', 'GPTQ/AWQ tune to the calibration samples. Calibrating on English Wikipedia and serving code or Hindi support tickets gives disproportionately bad degradation. Use production-like text.'],
    ['Trusting perplexity', 'A model can keep its perplexity yet lose long-context recall, tool-calling accuracy or arithmetic. Run your own task eval before and after.'],
    ['Kernel mismatch erases the speed-up', 'A 4-bit checkpoint served by a runtime without a fused kernel for your GPU dequantises through slow paths and can be <i>slower</i> than fp16. Benchmark tokens/s at your real batch size.'],
    ['Merging and quantising in the wrong order', 'LoRA merge then quantise, not the other way round. And always re-evaluate the quantised merged model, not just the adapter.'],
  ],
  prod: [
    'The quantised artifact records method, bits, group size, calibration set and library versions.',
    'Quality is compared on the production eval against the fp16 model and against a smaller fp16 model of similar size.',
    'Throughput and latency are measured at production batch size and context length, not batch 1.',
    'Memory headroom is checked under peak concurrency (KV cache), not just at idle.',
    'Embedding and lm_head layers, and any layer that shows outsized error, are exempted if needed.',
    'The serving image pins the runtime version that the kernels were validated against.',
  ],
  debug: { title: 'Find the scale bug', lang: 'python', desc: 'The group size is 32, but SNR on tensors with outliers is no better than per-tensor quantisation. Click the line that defeats the groups.',
    src: String.raw`import numpy as np

def quantize(w, bits=4, group=32):
    qmax = 2 ** (bits - 1) - 1
    g = w.reshape(-1, group)
    scale = np.abs(w).max() / qmax
    q = np.clip(np.round(g / scale), -qmax, qmax).astype(np.int8)
    return q, np.float16(scale)

def dequantize(q, scale):
    return (q.astype(np.float32) * np.float32(scale)).reshape(-1)
`,
    bad: 6, why: '<code>np.abs(w).max()</code> takes the maximum over the <b>whole tensor</b>, so every group shares one scale and an outlier ruins all of them. It needs a per-group maximum: <code>np.abs(g).max(axis=1, keepdims=True) / qmax</code>, and the scale array must be stored (one per group).', hint: 'How many scales does this function produce? How many should a group-wise scheme produce?' },
});

/* ===================================================== distillation */
LML.addImpl('distillation', {
  deep: `<p><b>The loss.</b> With teacher logits <code>z_t</code> and student logits <code>z_s</code>, the soft loss is <code>T^2 KL(softmax(z_t/T) || softmax(z_s/T))</code>. Differentiating with respect to a student logit gives <code>(1/T) (p_s - p_t)</code>, so gradients shrink as <code>1/T</code> in the logit and <code>1/T^2</code> overall; multiplying by <code>T^2</code> (Hinton et al.) keeps the soft and hard terms comparable when you change <code>T</code>. In PyTorch <code>F.kl_div(input, target)</code> expects <b>log-probabilities as input and probabilities as target</b>; swapping those is the classic bug.</p>
<p><b>Forward vs reverse KL.</b> Forward KL (teacher || student, above) makes the student cover every mode of the teacher ("mass-covering") and tends to produce hedged, high-entropy generations from a small model. Reverse KL (student || teacher), used by on-policy methods such as MiniLLM and GKD, is "mode-seeking" and trains on the student's <i>own</i> samples scored by the teacher, which reduces the train/inference mismatch of teacher forcing.</p>
<p><b>Three flavours for LLMs.</b> (1) <i>Logit distillation</i>: needs the teacher's logits and a shared tokenizer; you can store only the top-k logits (k about 20-100) per position to cut storage by 1,000x. (2) <i>Sequence-level / synthetic data</i>: the teacher writes answers, the student is fine-tuned with ordinary SFT. Needs only API access and works across tokenizers; it is what most teams do. (3) <i>Reasoning distillation</i>: the teacher's chain-of-thought traces are part of the target; filter by final-answer correctness (rejection sampling) before training.</p>
<p><b>Data matters more than the loss.</b> Student quality is bounded by coverage of the real input distribution, so sample prompts from production logs (deduplicated, PII-scrubbed) rather than inventing them. Add a verifier (schema check, unit test, exact match, or an independent judge) and drop failures. Diversity matters: 20k varied examples usually beat 100k near-duplicates. Watch the <b>capacity gap</b>: a 1B student cannot absorb everything a frontier teacher knows, so distil a <i>task</i>, not the whole model.</p>
<p><b>Legal.</b> Many API terms restrict using outputs to train competing models. Check the teacher's terms (or use an open-weight teacher whose licence allows it) before generating a training set.</p>`,
  diagrams: [
    { type: 'flow', title: 'Synthetic-data distillation pipeline',
      caption: 'Teacher labelling is an offline batch job (cheap, async). The filter stage is where quality is decided: only verified outputs reach the dataset. The student is evaluated against the teacher on a held-out set <b>before</b> it replaces anything.',
      cols: [
        [{ id: 'pool', label: 'Prompt pool', sub: 'deduped, PII-free logs', kind: 'store' }],
        [{ id: 'tea', label: 'Teacher LLM', sub: 'Batch API, async', kind: 'external' }],
        [{ id: 'flt', label: 'Filter + verify', sub: 'schema, judge, dedupe', kind: 'worker' }],
        [{ id: 'ds', label: 'Distill dataset', sub: 'JSONL + held-out split', kind: 'store' }, { id: 'tr', label: 'Student SFT', sub: 'LoRA on small model', kind: 'worker' }],
        [{ id: 'ev', label: 'Eval vs teacher', sub: 'paired, with CI', kind: 'service' }]],
      edges: [['pool', 'tea', 'prompts'], ['tea', 'flt', 'raw outputs'], ['flt', 'ds', 'verified rows'], ['ds', 'tr', ''], ['tr', 'ev', 'candidate'], ['ds', 'ev', 'held-out', 'dashed']] },
    { type: 'seq', title: 'One logit-distillation training step',
      caption: 'The teacher is frozen and runs without gradients, so its memory cost is weights plus activations only. Tokenizers (or at least vocabularies) must match for logit-level losses.',
      actors: ['Trainer', 'Teacher', 'Student', 'Loss'],
      msgs: [['Trainer', 'Teacher', 'batch tokens (no_grad)'], ['Teacher', 'Trainer', 'logits z_t', 'dashed'], ['Trainer', 'Student', 'same batch'], ['Student', 'Trainer', 'logits z_s', 'dashed'], ['Trainer', 'Loss', 'z_s, z_t, labels'], ['Loss', 'Trainer', 'a*CE + (1-a)*T^2*KL', 'dashed'], ['Trainer', 'Student', 'backward + optimizer step'], ['Trainer', 'Teacher', 'teacher never updates: no grads or optimizer', 'note']] },
  ],
  steps: [
    'Define the task and the metric (exact match, rubric score, schema validity), and build a held-out eval set from real traffic <b>before</b> generating anything.',
    'Pick the teacher (best model you are allowed to use for this) and the student (smallest model that could plausibly do the task); confirm licence terms.',
    'Sample a diverse prompt pool from production logs; dedupe and scrub PII.',
    'Label with the teacher through a batch API. Record model id, prompt version and sampling settings with every row.',
    'Filter: schema validation, programmatic checks, optional LLM-judge pass, drop refusals and truncated outputs, dedupe.',
    'Train the student (SFT on teacher outputs, optionally with a logit-distillation term if you have logits), reusing the LoRA recipe.',
    'Evaluate student vs teacher on the held-out set with a paired comparison; ship only if the drop is within the budget, then monitor for drift.',
  ],
  code: [
    { title: 'Distillation loss in PyTorch', file: 'kd_loss.py', desc: 'Token-level logit distillation: hard cross-entropy plus temperature-scaled forward KL, with padding masked out. Assumes teacher and student share a vocabulary.',
      src: String.raw`import torch
import torch.nn.functional as F


def distill_loss(student_logits, teacher_logits, labels, T=2.0, alpha=0.3, ignore_index=-100):
    """alpha * CE(hard labels) + (1 - alpha) * T^2 * KL(teacher_T || student_T), per token."""
    V = student_logits.size(-1)
    s = student_logits.reshape(-1, V)
    t = teacher_logits.reshape(-1, V)
    y = labels.reshape(-1)
    keep = y != ignore_index                              # drop prompt and padding positions
    s, t, y = s[keep], t[keep], y[keep]

    hard = F.cross_entropy(s, y)
    log_p_student = F.log_softmax(s / T, dim=-1)          # kl_div wants log-probs as input...
    p_teacher = F.softmax(t / T, dim=-1)                  # ...and probabilities as target
    soft = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * T * T
    return alpha * hard + (1 - alpha) * soft


def train_step(student, teacher, batch, optimizer, **kw):
    with torch.no_grad():
        t_logits = teacher(**batch["inputs"]).logits
    s_logits = student(**batch["inputs"]).logits
    # next-token prediction: logits at position i predict the label at i + 1
    loss = distill_loss(s_logits[:, :-1], t_logits[:, :-1], batch["labels"][:, 1:], **kw)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item()
`,
      explain: [['5-12', 'Flatten (batch, seq, vocab) to (tokens, vocab) and keep only positions that have a label (not prompt, not padding).'], ['14', 'Ordinary cross-entropy against the hard label at temperature 1.'], ['15-18', 'Both distributions are softened with the same T. <code>batchmean</code> divides by the number of tokens, and T squared restores the gradient scale.'], ['19', 'alpha balances ground truth against teacher imitation. With synthetic data (no real labels) use alpha = 0 and let the teacher be the label.'], ['22-30', 'The teacher runs under <code>no_grad</code>. Logits are shifted by one position so position i is compared with the label at i + 1.']] },
    { title: 'Teacher labelling with the Message Batches API', file: 'gen_dataset.py', desc: 'Claude as teacher, labelling prompts asynchronously at half price. Results arrive in any order, so rows are keyed by <code>custom_id</code>; refusals, truncations and off-schema answers are counted and dropped. <code>pip install anthropic</code> and set <code>ANTHROPIC_API_KEY</code>.',
      src: String.raw`import json
import os
import time

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

TEACHER = os.environ.get("TEACHER_MODEL", "claude-sonnet-5-5")
LABELS = {"billing", "bug", "how_to", "account", "other"}
SYSTEM = "Classify the support ticket. Reply with exactly one word: " + ", ".join(sorted(LABELS)) + "."
client = anthropic.Anthropic()


def submit(prompts: dict[str, str]) -> str:
    batch = client.messages.batches.create(requests=[
        Request(custom_id=pid, params=MessageCreateParamsNonStreaming(
            model=TEACHER, max_tokens=2048, system=SYSTEM,
            output_config={"effort": "low"},               # simple task: keep thinking cheap
            messages=[{"role": "user", "content": text}]))
        for pid, text in prompts.items()])
    return batch.id


def wait(batch_id: str, poll_s: int = 30) -> None:
    while client.messages.batches.retrieve(batch_id).processing_status != "ended":
        time.sleep(poll_s)


def collect(batch_id: str, prompts: dict[str, str], out_path: str) -> dict[str, int]:
    stats = {"kept": 0, "invalid": 0, "failed": 0}
    with open(out_path, "w", encoding="utf-8") as f:
        for r in client.messages.batches.results(batch_id):       # any order: key by custom_id
            msg = r.result.message if r.result.type == "succeeded" else None
            if msg is None or msg.stop_reason != "end_turn":      # errored, expired, refusal, cut off
                stats["failed"] += 1
                continue
            label = next((b.text.strip().lower() for b in msg.content if b.type == "text"), "")
            if label not in LABELS:
                stats["invalid"] += 1
                continue
            row = {"id": r.custom_id, "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompts[r.custom_id]},
                {"role": "assistant", "content": label}]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["kept"] += 1
    return stats


if __name__ == "__main__":
    prompts = {"t1": "I was charged twice this month.", "t2": "The export button does nothing."}
    bid = submit(prompts)
    wait(bid)
    print(collect(bid, prompts, "teacher_labels.jsonl"))
`,
      explain: [['9-11', 'The teacher id comes from the environment so you can swap it. The label set doubles as the validator.'], ['15-22', 'One request per prompt inside a single batch (up to 100,000). <code>effort: low</code> keeps adaptive thinking short for an easy classification; <code>max_tokens</code> must leave room for it.'], ['25-27', 'Batches usually finish within an hour; poll with a generous interval.'], ['30-47', 'Stream results, drop anything that is not a clean <code>end_turn</code> (errors, expiry, refusals, truncation), extract the text block, validate against the label set, and write chat-format rows for SFT.'], ['50-54', 'Smoke test with two tickets. The returned counters tell you how much teacher output was unusable.']] },
    { title: 'Ship gate: paired comparison of student vs teacher', file: 'eval_student.py', desc: 'Compares per-example correctness of student and teacher on the same held-out items and ships only if the bootstrap confidence interval of the difference stays above the allowed drop. Pure Python.',
      src: String.raw`"""Paired bootstrap ship gate. Run: python eval_student.py"""
import random


def bootstrap_ci(diffs: list[int], iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters)]


def ship_gate(student_ok: list[bool], teacher_ok: list[bool], max_drop: float = 0.03) -> dict:
    diffs = [int(s) - int(t) for s, t in zip(student_ok, teacher_ok)]     # paired: same item
    lo, hi = bootstrap_ci(diffs)
    return {"mean_diff": round(sum(diffs) / len(diffs), 3), "ci95": (round(lo, 3), round(hi, 3)),
            "ship": lo >= -max_drop}                                      # worst plausible drop is acceptable


if __name__ == "__main__":
    rng = random.Random(42)
    n = 1000
    teacher = [rng.random() < 0.93 for _ in range(n)]
    student = [t if rng.random() < 0.97 else (rng.random() < 0.5) for t in teacher]   # mostly agrees
    print("teacher acc", sum(teacher) / n, " student acc", sum(student) / n)
    print(ship_gate(student, teacher))
`,
      explain: [['5-9', 'Percentile bootstrap: resample the paired differences with replacement and read off the 2.5% and 97.5% quantiles of the mean.'], ['12-16', 'Pairing matters: both models are scored on the same items, so item difficulty cancels out and the interval is much tighter than comparing two independent accuracies.'], ['16', 'The gate compares the <b>lower</b> bound of the interval with the allowed drop, so small test sets cannot sneak through on luck.'], ['19-24', 'A simulated student that mostly copies the teacher; replace with real per-item results.']] },
  ],
  pitfalls: [
    ['Distilling the teacher\'s mistakes', 'The student inherits teacher errors and confidently so. Verify teacher outputs (schema, tests, judge, majority vote) and measure the student against ground truth, not only against the teacher.'],
    ['Prompt distribution mismatch', 'Synthetic prompts written by an LLM are cleaner and more uniform than real traffic. A student trained only on them fails on typos, mixed languages and long messy inputs. Sample from production logs.'],
    ['Reasoning traces without verification', 'Chain-of-thought from a teacher can be fluent and wrong. Keep only traces whose final answer is verifiably correct, otherwise the student learns to imitate persuasive nonsense.'],
    ['Licence and ToS violations', 'Some provider terms forbid training competing models on their outputs. Legal review comes before the first API call, and the dataset should record which teacher produced each row.'],
    ['Student evaluated on teacher-labelled data only', 'If the held-out set is also teacher-labelled you measure agreement, not accuracy. Keep a human-labelled gold subset.'],
  ],
  prod: [
    'Every training row records teacher model id, prompt version and generation date; the dataset is immutable and hashed.',
    'A human-labelled gold set exists and is never produced by the teacher.',
    'The ship gate uses a paired confidence interval and an explicit, agreed maximum quality drop.',
    'Refusals, truncations and invalid outputs from the teacher are counted per batch; a spike halts the pipeline.',
    'The student is monitored in production with the same metrics as the teacher (drift lesson), and a fallback to the teacher exists.',
    'Re-distillation is scheduled for when the task, prompts or the teacher model change.',
  ],
  debug: { title: 'Find the KL bug', lang: 'python', desc: 'The distillation loss is finite and decreasing, but the student never picks up the teacher\'s behaviour, and PyTorch printed a warning about "reduction". Click the faulty line.',
    src: String.raw`import torch.nn.functional as F

def soft_loss(student_logits, teacher_logits, T=2.0):
    p_teacher = F.softmax(teacher_logits / T, dim=-1)
    log_p_student = F.softmax(student_logits / T, dim=-1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * T * T
`,
    bad: 5, why: '<code>F.kl_div</code> expects its <i>input</i> as <b>log</b>-probabilities. Passing plain probabilities silently computes the wrong quantity (sum of p_t * (log p_t - p_s)), which has no useful gradient towards the teacher. Use <code>F.log_softmax(student_logits / T, dim=-1)</code>.', hint: 'Look at the name of the variable and then at the function that produces it.' },
});

})();
