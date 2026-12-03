/* Module 3 - implementation layer ("Build it") for the How LLMs work lessons. */
(function () {
'use strict';

LML.addImpl('pretraining', {
  deep: `<p><b>The objective, precisely.</b> A batch is a matrix of token ids <code>(B, T)</code>. A causal transformer returns logits <code>(B, T, V)</code>, and position <i>t</i> is scored against token <i>t+1</i>, so one forward pass yields B&times;T training examples. The loss is mean cross-entropy in nats. <b>Perplexity</b> is <code>exp(loss)</code>; bits per token is <code>loss / ln 2</code>. A freshly initialised model should start near <code>ln V</code> (about 10.8 for V = 50k). Far above that suggests broken initialisation; far below suggests leaked targets.</p>
<p><b>Compute and memory.</b> Training costs roughly <code>6 &times; N &times; D</code> FLOPs for N parameters and D tokens. The Chinchilla result (compute-optimal D &asymp; 20 N) is a starting point: labs that care about serving cost deliberately train smaller models on far more tokens, because inference is paid forever and training once. State is large too: weights, gradients, an fp32 master copy and two Adam moments come to about 16 bytes per parameter before activations, so anything past a couple of billion parameters is sharded (FSDP or tensor, pipeline and data parallelism).</p>
<p><b>What makes long runs work.</b> AdamW with linear warm-up and cosine (or similar) decay; gradient clipping; bf16 mixed precision; pre-norm blocks; gradient accumulation when the batch does not fit; activation checkpointing to trade about a third more compute for much less memory. At cluster scale, hardware faults are routine, so checkpoints must capture weights, optimiser, scheduler, RNG state <i>and data-loader position</i> to resume without repeating or skipping data.</p>
<p><b>The data pipeline is most of the quality.</b> Raw crawl goes through text extraction, language identification, quality classifiers, exact and near-duplicate removal (MinHash with locality-sensitive hashing, close to linear instead of the O(n&sup2;) of pairwise comparison), PII and licence filtering, and removal of evaluation-set overlap. The result is tokenised once into flat binary shards that GPUs stream with memory-mapping. Think of it as an idempotent, versioned batch ETL job: every model should be traceable to a data manifest.</p>`,
  diagrams: [
    { type: 'flow', title: 'From raw text to a base model', caption: 'Offline data jobs (left) produce immutable token shards; the GPU job only reads shards and writes checkpoints. That boundary lets you re-run either side independently.',
      cols: [
        [{ id: 'raw', label: 'Raw corpora', sub: 'web, code, books, papers', kind: 'external' }],
        [{ id: 'clean', label: 'Clean + filter', sub: 'extract, language, quality', kind: 'worker' }, { id: 'dedup', label: 'Dedup + scrub', sub: 'MinHash LSH, PII, evals', kind: 'worker' }],
        [{ id: 'shards', label: 'Token shards', sub: 'uint32 files + manifest', kind: 'store' }],
        [{ id: 'train', label: 'Distributed trainer', sub: 'FSDP, bf16, AdamW', kind: 'model' }],
        [{ id: 'ckpt', label: 'Checkpoints', sub: 'weights + optim + cursor', kind: 'store' }, { id: 'eval', label: 'Eval jobs', sub: 'held-out loss, benchmarks', kind: 'service' }],
      ],
      edges: [['raw', 'clean'], ['clean', 'dedup'], ['dedup', 'shards', 'tokenise'], ['shards', 'train', 'stream'], ['train', 'ckpt', 'save'], ['ckpt', 'eval', 'score']],
      groups: [{ label: 'CPU batch jobs', ids: ['clean', 'dedup'] }] },
    { type: 'seq', title: 'One data-parallel training step', actors: ['Loader', 'GPU rank k', 'All ranks', 'Storage'],
      caption: 'Every rank computes gradients on different data, then they are averaged before an identical optimiser step. The synchronisation point means the slowest GPU sets the pace.',
      msgs: [['Loader', 'GPU rank k', 'tokens (B, T+1)'], ['GPU rank k', 'GPU rank k', 'forward: logits, loss'], ['GPU rank k', 'GPU rank k', 'backward: gradients'], ['GPU rank k', 'All ranks', 'all-reduce gradients'], ['All ranks', 'GPU rank k', 'averaged gradients', 'dashed'], ['GPU rank k', 'GPU rank k', 'clip, AdamW step, LR'], ['GPU rank k', 'Storage', 'checkpoint every N steps'], ['Loader', 'Storage', 'data cursor is saved too', 'note']] },
  ],
  steps: [
    '<b>Prove the objective on something tiny.</b> Train the bigram model below and confirm the loss starts at <code>ln V</code> and approaches the count-based optimum.',
    '<b>Build a versioned data pipeline:</b> extract, filter, deduplicate, remove evaluation overlap, tokenise into shards, write a manifest with hashes.',
    '<b>Hold out validation data by document</b> (not by random token window) before any training.',
    '<b>Train a small GPT</b> end to end. Overfit a single batch first: if the loss does not go to about 0, there is a bug.',
    '<b>Budget the run</b> with the FLOPs and memory formulas, then pick parallelism and sequence length.',
    '<b>Operate it like a long-running job:</b> resumable checkpoints, loss and gradient-norm dashboards, alerts on NaN or spikes, periodic evals.',
  ],
  code: [
    { title: 'Next-token training from scratch (NumPy)', file: 'bigram_lm.py', desc: 'The smallest honest language model: a V&times;V weight table trained by gradient descent on cross-entropy. The printed output was produced by running this file.', src: { python: String.raw`# bigram_lm.py - the whole "pre-training" idea with 2-D weights instead of a transformer
import numpy as np

text = "the cat sat on the mat. the dog sat on the rug. the cat chased the dog. "
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)
ids = np.array([stoi[c] for c in text])
x, y = ids[:-1], ids[1:]            # the target is the input shifted by ONE position

W = np.zeros((V, V))                # logits[prev_char] -> scores for next char
lr = 10.0
for step in range(301):
    logits = W[x]                                       # (N, V)
    logits = logits - logits.max(axis=1, keepdims=True)  # stable softmax
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y]).mean()      # cross-entropy = -log p(correct)
    if step in (0, 50, 300):
        print(f"step {step:3d}  loss {loss:.3f}  perplexity {np.exp(loss):.2f}")
    g = p.copy()
    g[np.arange(len(y)), y] -= 1                        # d loss / d logits = p - onehot
    g /= len(y)
    np.add.at(W, x, -lr * g)                            # SGD step on the rows that were used

# The best any bigram model can do is the empirical conditional entropy:
counts = np.zeros((V, V))
np.add.at(counts, (x, y), 1)
probs = counts / counts.sum(axis=1, keepdims=True)
best = -np.log(probs[x, y]).mean()
print(f"count-based optimum {best:.3f} (ln V = {np.log(V):.3f})")` + '\n\n# Output:\n# step   0  loss 2.708  perplexity 15.00\n# step  50  loss 0.879  perplexity 2.41\n# step 300  loss 0.823  perplexity 2.28\n# count-based optimum 0.814 (ln V = 2.708)' },
      explain: [['4-9', 'Character-level data. <code>y</code> is <code>x</code> shifted by one: that is the only "label" pre-training needs.'], ['14-18', 'Row lookup gives logits; subtracting the max keeps <code>exp</code> from overflowing; loss is the average <code>-log p(correct)</code>.'], ['21-24', 'The gradient of cross-entropy is <code>p - onehot</code>. <code>np.add.at</code> accumulates correctly when the same row appears many times.'], ['27-31', 'Counting bigrams gives the exact optimum for this model family; gradient descent converges towards it.']] },
    { title: 'A tiny GPT with a real training loop (PyTorch)', file: 'tiny_gpt.py', desc: 'Same objective, with attention, so the context is 64 characters instead of 1. Put any plain-text file in <code>input.txt</code>; a few hundred kilobytes trains on a CPU in minutes. (A shortened 201-step run on a tiny repetitive file went from loss 2.8 to 0.03 and reproduced the sentences: memorisation, as expected.)', src: { python: String.raw`# tiny_gpt.py - character-level GPT, same objective as a frontier model (pip install torch)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)  # True = hidden
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, ctx: int = 64, d: int = 128, heads: int = 4, layers: int = 4):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        logits = self.head(self.ln(self.blocks(x)))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n: int, temperature: float = 0.8):
        for _ in range(n):
            logits, _ = self(idx[:, -self.ctx:])
            probs = F.softmax(logits[:, -1] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx


def get_batch(data: torch.Tensor, bs: int, ctx: int):
    ix = torch.randint(len(data) - ctx - 1, (bs,))
    x = torch.stack([data[i : i + ctx] for i in ix])
    y = torch.stack([data[i + 1 : i + ctx + 1] for i in ix])  # target = input shifted by one
    return x, y


def lr_at(step: int, total: int, peak: float = 3e-3, warmup: int = 100) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup                                  # linear warm-up
    cos = 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
    return 0.1 * peak + 0.9 * peak * cos                                   # cosine down to 10%


if __name__ == "__main__":
    text = open("input.txt", encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text])
    cut = int(0.9 * len(data))
    train, val = data[:cut], data[cut:]

    model = TinyGPT(len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
    total = 2000
    for step in range(total):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total)
        x, y = get_batch(train, 32, model.ctx)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            model.eval()
            with torch.no_grad():
                _, vloss = model(*get_batch(val, 64, model.ctx))
            model.train()
            print(f"step {step:4d} train {loss.item():.3f} val {vloss.item():.3f}")
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), 200)[0].tolist()
    print("".join(chars[i] for i in out))` },
      explain: [['8-20', 'A pre-norm transformer block. The boolean mask marks future positions as hidden, which is what makes it a next-token predictor.'], ['31-35', 'Flattening to <code>(B*T, V)</code> trains every position at once.'], ['46-50', 'Random windows; targets are the same window moved right by one.'], ['53-57', 'Warm-up then cosine decay, the usual schedule.'], ['76-79', 'The core of every training run: zero, backward, clip, step.'], ['80-85', 'Validation loss on held-out text: the first thing to watch for memorisation.']] },
    { title: 'Budget a pre-training run', file: 'budget.py', desc: 'Order-of-magnitude planning (estimates: real utilisation varies a lot).', src: { python: String.raw`# budget.py - back-of-envelope pre-training maths (order-of-magnitude estimates)
from math import sqrt

H100_BF16_PEAK = 989e12          # dense bf16 FLOP/s per GPU (datasheet peak)

def train_flops(params: float, tokens: float) -> float:
    return 6 * params * tokens   # ~2 FLOPs/param/token forward + ~4 backward

def compute_optimal(flops: float) -> tuple[float, float]:
    """Chinchilla rule of thumb: tokens ~= 20 x params, so C = 6*N*20N = 120*N^2."""
    n = sqrt(flops / 120)
    return n, 20 * n

def gpu_days(flops: float, mfu: float = 0.40) -> float:
    return flops / (H100_BF16_PEAK * mfu) / 86_400

def state_gb(params: float) -> float:
    # bf16 weights 2 + bf16 grads 2 + fp32 master copy 4 + Adam m,v 4+4 = 16 bytes/param
    return params * 16 / 1e9

if __name__ == "__main__":
    n, d = 7e9, 2e12
    c = train_flops(n, d)
    print(f"7B params x 2T tokens: {c:.2e} FLOPs = {gpu_days(c):,.0f} H100-days "
          f"= {gpu_days(c) / 1024:.1f} days on 1024 GPUs")
    print(f"optimizer+weights state: {state_gb(n):.0f} GB (before activations) -> must be sharded")
    for budget in (1e21, 1e23, 1e25):
        n_opt, d_opt = compute_optimal(budget)
        print(f"C={budget:.0e}: compute-optimal ~{n_opt / 1e9:,.1f}B params on {d_opt / 1e12:,.2f}T tokens")` + '\n\n# Output:\n# 7B params x 2T tokens: 8.40e+22 FLOPs = 2,458 H100-days = 2.4 days on 1024 GPUs\n# optimizer+weights state: 112 GB (before activations) -> must be sharded\n# C=1e+21: compute-optimal ~2.9B params on 0.06T tokens\n# C=1e+23: compute-optimal ~28.9B params on 0.58T tokens\n# C=1e+25: compute-optimal ~288.7B params on 5.77T tokens' },
      explain: [['6-7', 'The 6ND rule for a dense transformer.'], ['9-12', 'Solve <code>C = 120 N&sup2;</code> for the compute-optimal size.'], ['14-15', 'Peak FLOPs times achieved utilisation (0.3-0.5 is typical for well-tuned jobs).'], ['17-19', 'Why even a 7B model does not fit on one 80 GB GPU for training.']] },
  ],
  pitfalls: [
    ['Evaluation data inside the corpus', 'Benchmarks are copied all over the web. If they leak into training, scores rise while real ability does not. Deduplicate against your eval sets with n-gram overlap, and keep a private eval that was never published.'],
    ['Weak deduplication', 'Licence headers, boilerplate and mirrored pages repeat millions of times. The model memorises and regurgitates them. Use exact hashing plus MinHash near-dedup.'],
    ['Resume that silently repeats data', 'After a crash, restoring only the weights restarts the data stream from the beginning and resets Adam. Save optimiser, scheduler, RNG and loader cursor together, and test a resume against an uninterrupted run.'],
    ['Loss spikes and NaNs', 'Usual causes: learning rate too high after warm-up, a corrupt shard, fp16 overflow. Log gradient norm per step, clip it, prefer bf16, and be able to roll back to the last good checkpoint.'],
    ['Tokenizer changed mid-project', 'Shards, checkpoints and serving must share one tokenizer version. Ids from a different vocabulary produce plausible-looking garbage without any error. Store the tokenizer hash in the manifest.'],
  ],
  prod: [
    'Data manifest with source, licence, filter versions and hashes for every shard',
    'Document-level validation split and a private benchmark checked for overlap',
    'Resume test: kill the job, restart, compare loss curves',
    'Dashboards for loss, gradient norm, learning rate, tokens/s and per-node health',
    'Overfit-one-batch and tiny-model smoke tests in CI before any large launch',
    'Realistic framing for app teams: you will almost always start from an existing base model rather than pre-train one',
  ],
  debug: { title: 'Find the bug: the loss that is too good', desc: 'This training step reaches a loss near zero within a few hundred steps, but generated text is garbage that repeats the last character. Click the wrong line.', lang: 'python', src: String.raw`import torch
import torch.nn.functional as F

def get_batch(data: torch.Tensor, bs: int, ctx: int):
    ix = torch.randint(len(data) - ctx - 1, (bs,))
    x = torch.stack([data[i : i + ctx] for i in ix])
    y = torch.stack([data[i : i + ctx] for i in ix])
    return x, y

def train_step(model, opt, data):
    x, y = get_batch(data, bs=32, ctx=256)
    logits = model(x)                               # (B, T, V), causal model
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()`, bad: 7,
    why: 'The targets must be shifted by one: <code>data[i + 1 : i + ctx + 1]</code>. With targets equal to the inputs the model only has to copy the current token, which is trivially easy.', hint: 'A next-token model must be graded on a token it has not been shown. Compare what x and y contain.' },
});

LML.addImpl('finetuning', {
  deep: `<p><b>SFT is conditional maximum likelihood.</b> Concatenate prompt and answer, run one forward pass, and average cross-entropy only where <code>labels != -100</code>. Labels sit alongside the input ids and the model shifts them internally, so you mask tokens but never shift them yourself in Hugging Face code. Because the loss is a mean over trained tokens, long answers dominate a batch; keep response lengths in your data close to what you want in production.</p>
<p><b>The chat template is part of the model.</b> It is a Jinja program stored with the tokenizer that turns messages into special tokens. Training with one template and serving with another is a distribution shift that degrades quality without raising any error. Render a few examples to text and read them, including the exact end-of-turn token that your server uses as its stop condition. Padding must also be masked, and right padding is normal for training while left padding is needed for batched generation.</p>
<p><b>Full, partial or adapter training.</b> Full fine-tuning updates every weight and needs optimiser memory for all of them. LoRA (Module 5) freezes the base and learns low-rank deltas, typically under 1% of parameters, so a 7B-class model can be tuned on one GPU and you can serve many adapters over one base. Quality for format, tone and narrow tasks is usually close.</p>
<p><b>Schedules that matter.</b> Effective batch = per-device batch &times; accumulation steps &times; devices. Small datasets overfit within a few epochs: watch validation loss, but select checkpoints with a <i>task metric</i> (schema validity, exact match, judge score), because loss can rise while behaviour improves, and the reverse.</p>
<p><b>What can go backwards.</b> Narrow fine-tuning can erode general ability and safety behaviour (catastrophic forgetting). The mitigations are cheap: lower learning rate, fewer steps, LoRA, mixing in some general examples, and a fixed regression suite run against both base and tuned models.</p>`,
  diagrams: [
    { type: 'flow', title: 'Fine-tuning pipeline with a release gate', caption: 'The gate compares the candidate with the current model on the same frozen cases. Nothing reaches the registry by looking good in a few manual chats.',
      cols: [
        [{ id: 'logs', label: 'Prod logs + experts', sub: 'candidate examples', kind: 'user' }],
        [{ id: 'lint', label: 'Curate + lint', sub: 'dedup, PII, secrets', kind: 'worker' }],
        [{ id: 'data', label: 'Versioned dataset', sub: 'train / val / frozen test', kind: 'store' }, { id: 'base', label: 'Base weights', sub: 'pinned revision', kind: 'store' }],
        [{ id: 'train', label: 'SFT job', sub: 'template, mask, LoRA', kind: 'model' }],
        [{ id: 'gate', label: 'Eval gate', sub: 'task + regression suite', kind: 'service' }, { id: 'reg', label: 'Model registry', sub: 'adapter + data hash', kind: 'store' }],
      ],
      edges: [['logs', 'lint'], ['lint', 'data'], ['data', 'train'], ['base', 'train'], ['train', 'gate'], ['gate', 'reg', 'pass']] },
    { type: 'seq', title: 'One SFT step', actors: ['Dataset', 'Tokenizer', 'Model', 'Optimizer'], caption: 'The only SFT-specific parts are the template (step 2) and the label mask (step 3). Everything else is ordinary next-token training.',
      msgs: [['Dataset', 'Tokenizer', 'messages (prompt, answer)'], ['Tokenizer', 'Tokenizer', 'apply chat template'], ['Tokenizer', 'Tokenizer', 'prompt labels = -100'], ['Tokenizer', 'Model', 'input_ids + labels'], ['Model', 'Model', 'loss on answer only'], ['Model', 'Optimizer', 'gradients (LoRA params)'], ['Optimizer', 'Model', 'update every N batches', 'dashed']] },
  ],
  steps: [
    '<b>Prove you need it.</b> Write the eval cases first and record the score of a well-prompted base model. That is the number to beat.',
    '<b>Collect and curate</b> a few hundred examples; lint for duplicates, contradictions, secrets and PII; have a person read a random sample.',
    '<b>Split before augmenting</b> so that paraphrases of a test item cannot land in train.',
    '<b>Render and inspect</b> tokenised examples: template, special tokens, label mask, truncation count.',
    '<b>Train a LoRA adapter</b> on a small model first, then scale up; save checkpoints often.',
    '<b>Gate the release:</b> task metric must improve, general and safety suites must not regress.',
    '<b>Serve with the identical template and tokenizer</b>, canary the traffic, and keep the base model as a rollback.',
  ],
  code: [
    { title: 'Chat template and loss mask from scratch', file: 'sft_data.py', desc: 'A byte-level toy tokenizer makes every id visible. Runs as is.', src: { python: String.raw`# sft_data.py - chat template + loss masking from scratch (toy byte tokenizer, runnable)
IGNORE = -100                        # PyTorch cross_entropy skips labels equal to this
SPECIAL = {"<|im_start|>": 256, "<|im_end|>": 257}


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))                      # 0..255 = raw bytes


def render(messages: list[dict]) -> list[tuple[list[int], bool]]:
    """-> [(token_ids, is_assistant_response)] segments, ChatML style."""
    segs = []
    for m in messages:
        head = [SPECIAL["<|im_start|>"]] + encode(m["role"] + "\n")
        body = encode(m["content"]) + [SPECIAL["<|im_end|>"]] + encode("\n")
        if m["role"] == "assistant":
            segs.append((head, False))                      # header is context, not a target
            segs.append((body, True))                       # content + <|im_end|> are trained on
        else:
            segs.append((head + body, False))
    return segs


def build_example(messages: list[dict], max_len: int = 512) -> dict:
    ids: list[int] = []
    labels: list[int] = []
    for tokens, train in render(messages):
        ids += tokens
        labels += tokens if train else [IGNORE] * len(tokens)
    if len(ids) > max_len:                                  # never silently cut mid-answer
        raise ValueError(f"example is {len(ids)} tokens > {max_len}: drop or split it")
    return {"input_ids": ids, "labels": labels}


if __name__ == "__main__":
    ex = build_example([
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Capital of Peru?"},
        {"role": "assistant", "content": "Lima."},
    ])
    n_train = sum(l != IGNORE for l in ex["labels"])
    print(f"{len(ex['input_ids'])} tokens, {n_train} trained on")
    trained = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != IGNORE]
    print(trained)                                          # bytes of 'Lima.', <|im_end|> id 257, newline` + '\n\n# Output:\n# 63 tokens, 7 trained on\n# [76, 105, 109, 97, 46, 257, 10]' },
      explain: [['2-3', '<code>-100</code> is PyTorch\'s default <code>ignore_index</code>. Special tokens get ids outside the byte range so user text cannot forge them.'], ['13-20', 'The assistant header is context; the content and the closing <code>&lt;|im_end|&gt;</code> are targets.'], ['27-29', 'Ids and labels are built together, so they cannot drift out of alignment.'], ['30-31', 'Fail loudly on over-long rows. Silent right truncation removes the answer or its end token.']] },
    { title: 'LoRA SFT with TRL', file: 'train_sft.py', desc: 'The library applies the chat template and the completion-only mask for you. Not executed here (needs a GPU stack); check argument names against your installed TRL version.', src: { python: String.raw`# train_sft.py - LoRA SFT with Hugging Face TRL
# pip install -U trl peft transformers datasets accelerate   (needs a GPU; bf16 needs Ampere or newer)
import os

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B")   # a small model to iterate on

# Each JSONL row: {"prompt": [{"role": "user", "content": "..."}],
#                  "completion": [{"role": "assistant", "content": "..."}]}
ds = load_dataset("json", data_files={"train": "data/train.jsonl", "test": "data/val.jsonl"})

cfg = SFTConfig(
    output_dir="out/sft",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,        # effective batch = 32 sequences per device
    learning_rate=2e-4,                   # LoRA tolerates ~10x the LR of full fine-tuning
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    max_length=2048,
    completion_only_loss=True,            # loss only on the assistant completion tokens
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=100,
    report_to="none",
)

trainer = SFTTrainer(
    model=BASE,
    args=cfg,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                           target_modules="all-linear", task_type="CAUSAL_LM"),
)
trainer.train()
trainer.save_model("out/sft/final")       # LoRA adapter only; merge later for serving` },
      explain: [['11-13', 'Conversational prompt/completion rows with separate train and validation files.'], ['18-22', 'Gradient accumulation reaches a useful effective batch on a small GPU.'], ['24', 'Masks the prompt tokens, the same idea as the first file.'], ['38-39', 'LoRA: only the small adapter matrices are trained (Module 5 explains them).'], ['42', 'Saves the adapter; record which base revision it belongs to.']] },
    { title: 'Dataset lint and before/after gate', file: 'audit_and_eval.py', desc: 'Cheap checks that prevent the most expensive mistakes. The example uses stub models so it runs anywhere.', src: { python: String.raw`# audit_and_eval.py - lint the dataset, then gate the tuned model against the base model
import hashlib
import re
from collections import defaultdict
from typing import Callable

SECRET = re.compile(r"sk-[A-Za-z0-9_-]{12,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def audit(rows: list[dict]) -> dict[str, list]:
    issues: dict[str, list] = defaultdict(list)
    first_seen: dict[str, int] = {}
    for i, r in enumerate(rows):
        key = hashlib.sha1(" ".join(r["prompt"].lower().split()).encode()).hexdigest()
        if key in first_seen:
            same = rows[first_seen[key]]["response"].strip() == r["response"].strip()
            issues["duplicate" if same else "conflict"].append((first_seen[key], i))
        else:
            first_seen[key] = i
        if SECRET.search(r["response"]):
            issues["secret"].append(i)
        if EMAIL.search(r["response"]):
            issues["pii"].append(i)
        if not r["response"].strip():
            issues["empty"].append(i)
    return dict(issues)


Case = dict  # {"prompt": str, "check": Callable[[str], bool]}


def pass_rate(generate: Callable[[str], str], cases: list[Case]) -> float:
    return sum(bool(c["check"](generate(c["prompt"]))) for c in cases) / len(cases)


def gate(base, tuned, task: list[Case], general: list[Case], min_gain=0.05, max_regress=0.02) -> bool:
    gain = pass_rate(tuned, task) - pass_rate(base, task)
    regress = pass_rate(base, general) - pass_rate(tuned, general)
    print(f"task gain {gain:+.2f}   general regression {regress:+.2f}")
    return gain >= min_gain and regress <= max_regress


if __name__ == "__main__":
    rows = [
        {"prompt": "Reset my password", "response": "Go to Settings > Security."},
        {"prompt": "reset  my password", "response": "Email jane@gmail.com, key sk-live-51HxQ9aTzzzz"},
        {"prompt": "Capital of Peru?", "response": "Lima."},
    ]
    print(audit(rows))
    is_json = lambda s: s.strip().startswith("{")
    task = [{"prompt": f"extract {i}", "check": is_json} for i in range(20)]
    general = [{"prompt": f"q{i}", "check": lambda s: s != ""} for i in range(20)]
    base = lambda p: "sure: ..." if p.startswith("extract") else "answer"
    tuned = lambda p: '{"ok": 1}' if p.startswith("extract") else "answer"
    print("ship:", gate(base, tuned, task, general))` + '\n\n# Output:\n# {\'conflict\': [(0, 1)], \'secret\': [1], \'pii\': [1]}\n# task gain +1.00   general regression +0.00\n# ship: True' },
      explain: [['7-8', 'Starter patterns only; use a real secret scanner and PII detector in production.'], ['15-20', 'Normalised prompt hash finds duplicates, and same-prompt/different-answer conflicts.'], ['37-41', 'Ship only if the target task improves <i>and</i> the general suite does not drop.']] },
  ],
  pitfalls: [
    ['Template mismatch at serving time', 'The server applies a different template, or adds a second BOS token. Answers get worse or never stop. Log the final prompt string in both training and serving and diff them.'],
    ['Missing end-of-turn token', 'If the target never includes the end token, the tuned model rambles until <code>max_tokens</code> and your cost and latency explode.'],
    ['Silent truncation', 'Rows longer than <code>max_length</code> lose their tail, which is the answer. Count truncated rows and fail the job above a threshold.'],
    ['Leaky splits', 'Synthetic data produces near-identical paraphrases. Random row splits put siblings on both sides and inflate scores. Split by source document or seed id.'],
    ['Teaching new facts through SFT', 'Training the model to assert facts it did not learn in pre-training teaches it to assert things confidently. Keep volatile knowledge in retrieval.'],
  ],
  prod: [
    'Frozen test set and a prompting-only baseline recorded before training',
    'Dataset, base model revision, tokenizer, template and hyperparameters versioned together',
    'Automated secret, PII, duplicate and conflict checks that block the job',
    'Truncation count and label-mask spot check printed in the training log',
    'Regression and safety suites run on every candidate adapter',
    'Canary rollout with one-step rollback to the previous model',
  ],
  debug: { title: 'Find the bug: the model that never stops', desc: 'After SFT on this data builder, answers are good but the model keeps generating until it hits the token limit. Click the faulty line.', lang: 'python', src: String.raw`IGNORE = -100

def build_example(tok, messages: list[dict]) -> dict:
    """messages: [..., {"role": "assistant", "content": answer}]"""
    prompt_ids = tok.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True
    )
    answer_ids = tok.encode(messages[-1]["content"], add_special_tokens=False)

    input_ids = prompt_ids + answer_ids
    labels = [IGNORE] * len(prompt_ids) + answer_ids

    assert len(input_ids) == len(labels)
    return {"input_ids": input_ids, "labels": labels}`, bad: [8, 10, 11],
    why: 'The end-of-turn token is never appended to the answer. Write <code>answer_ids = tok.encode(...) + [end_of_turn_id]</code> (line 8), which then flows into both <code>input_ids</code> and <code>labels</code>. As written, the model is never rewarded for stopping.', hint: 'Compare what the model is trained to predict after the last word of the answer. What should come next in a chat template?' },
});

LML.addImpl('rlhf', {
  deep: `<p><b>Reward model.</b> The Bradley-Terry loss <code>-log &sigma;(r<sub>w</sub> - r<sub>l</sub>)</code> is logistic regression on score differences. Only differences are identified, so absolute reward values mean nothing and drift between training runs. Raters disagree on a sizeable share of pairs, which caps achievable pairwise accuracy; a reward model near that ceiling is not improved by more capacity.</p>
<p><b>PPO.</b> Maximise <code>E[r(x,y)] - &beta; KL(&pi; || &pi;<sub>sft</sub>)</code>. The training loop keeps up to four networks in memory (policy, frozen reference, reward model, value network), samples fresh responses, computes advantages, and applies a clipped policy-gradient update. It is powerful but operationally fussy.</p>
<p><b>DPO.</b> The optimum of that KL-regularised objective satisfies <code>r(x,y) = &beta; log(&pi;(y|x) / &pi;<sub>ref</sub>(y|x)) + const(x)</code>. Substituting into Bradley-Terry cancels the constant and leaves a supervised loss on (prompt, chosen, rejected). No sampling and no reward model: only a policy and a frozen reference. Mind the naming: papers write the loss with &beta; multiplying the log-ratio margin (typical 0.01-0.5); here &beta; is the KL strength, so a <i>smaller</i> value lets the policy move further. DPO's limits: it learns only from the pairs you have, and can lower the probability of both answers as long as the margin grows. Variants such as IPO and KTO address some of this.</p>
<p><b>GRPO and verifiable rewards.</b> Sample a group of answers per prompt, score them with a checker (tests, exact answer), and use each score standardised within its group as the advantage. This removes the value network. The reward is now code, so it needs the same care as any security boundary: policies learn to special-case unit tests, edit the tests, or emit whatever the parser accepts.</p>
<p><b>Why guards exist.</b> Optimisation pressure finds errors in the proxy. In practice teams combine a KL penalty, reward clipping, length control, reward-model ensembles, and periodic fresh labels on the <i>current</i> policy's outputs, because those are exactly where the old reward model is least reliable.</p>`,
  diagrams: [
    { type: 'flow', title: 'Two routes from preferences to a policy', caption: 'Top: classic RLHF trains a reward model and then runs RL with samples. Bottom: DPO trains straight from stored pairs. Both are measured by the same independent evals.',
      cols: [
        [{ id: 'sft', label: 'SFT model', sub: 'also frozen reference', kind: 'model' }],
        [{ id: 'pairs', label: 'Preference store', sub: 'prompt, chosen, rejected', kind: 'store' }],
        [{ id: 'rm', label: 'Reward model', sub: 'Bradley-Terry loss', kind: 'model' }, { id: 'dpo', label: 'DPO trainer', sub: 'no sampling needed', kind: 'worker' }],
        [{ id: 'ppo', label: 'RL loop (PPO/GRPO)', sub: 'sample, score, update', kind: 'worker' }, { id: 'pol', label: 'Tuned policy', sub: 'candidate release', kind: 'model' }],
        [{ id: 'ev', label: 'Independent evals', sub: 'humans, tests, safety', kind: 'service' }],
      ],
      edges: [['sft', 'pairs', 'sample'], ['pairs', 'rm'], ['pairs', 'dpo'], ['rm', 'ppo', 'reward'], ['dpo', 'pol'], ['ppo', 'pol', 'update'], ['pol', 'ev']] },
    { type: 'seq', title: 'One online RL step with guards', actors: ['Policy', 'Reward model', 'Reference', 'Trainer'], caption: 'The reward is never used raw: it is penalised by drift from the reference model before it drives an update.',
      msgs: [['Trainer', 'Policy', 'batch of prompts'], ['Policy', 'Reward model', 'G sampled answers each'], ['Reward model', 'Trainer', 'scores (ensemble)', 'dashed'], ['Policy', 'Trainer', 'log-probs of samples', 'dashed'], ['Reference', 'Trainer', 'reference log-probs', 'dashed'], ['Trainer', 'Trainer', 'reward - KL - length'], ['Trainer', 'Trainer', 'group advantages'], ['Trainer', 'Policy', 'clipped gradient update']] },
  ],
  steps: [
    '<b>Write the rating rubric</b> first (what makes A better than B) and measure inter-rater agreement on a pilot batch.',
    '<b>Collect pairs</b> from your own SFT model on realistic prompts; randomise left/right order; keep rater and model metadata.',
    '<b>Start with DPO</b>: cheaper and easier to debug than PPO. Reach for online RL when you have a reliable automatic reward.',
    '<b>Train an independent judge or reward model</b> for evaluation that the policy never optimised against.',
    '<b>Monitor drift signals</b> during training: response length, refusal rate, agreement-with-user rate, KL to the reference.',
    '<b>Release by blind comparison</b> against the previous model, sliced by prompt category.',
  ],
  code: [
    { title: 'A Bradley-Terry reward model, and how bias gets in', file: 'bradley_terry.py', desc: 'Raters with a taste for length produce a reward model that rewards length more than accuracy. Output verified by running the file.', src: { python: String.raw`# bradley_terry.py - fit a linear reward model from pairwise preferences (NumPy)
import numpy as np

rng = np.random.default_rng(0)
FEATS = ["accuracy", "length", "flattery"]


def make_pairs(n: int, rater_length_bias: float):
    a, b = rng.random((n, 3)), rng.random((n, 3))
    # the rater mostly judges accuracy, but also leans toward longer answers
    taste = np.array([1.0, rater_length_bias, 0.0])
    a_wins = ((a - b) @ taste + 0.1 * rng.standard_normal(n)) > 0
    win = np.where(a_wins[:, None], a, b)
    lose = np.where(a_wins[:, None], b, a)
    return win, lose


def fit(win, lose, lr=0.5, epochs=300):
    w = np.zeros(3)
    d = win - lose                                   # only the feature difference matters
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(d @ w)))               # P(winner beats loser) = sigmoid(r_w - r_l)
        w += lr * ((1 - p)[:, None] * d).mean(axis=0)  # gradient ascent on log-likelihood
    loss = -np.log(1 / (1 + np.exp(-(d @ w)))).mean()
    return w, loss


def best_of_n(w, n=8, trials=4000):
    cands = rng.random((trials, n, 3))
    pick = (cands @ w).argmax(axis=1)
    chosen = cands[np.arange(trials), pick]
    return chosen[:, 0].mean(), chosen[:, 1].mean()  # true accuracy, length of the picked answer


for bias in (0.0, 1.5):
    w, loss = fit(*make_pairs(2000, bias))
    acc, length = best_of_n(w)
    print(f"rater length bias {bias}: weights {dict(zip(FEATS, map(float, w.round(2))))} loss {loss:.3f}")
    print(f"   best-of-8 by reward -> accuracy {acc:.2f}, length {length:.2f} (random: 0.50 / 0.50)")` + '\n\n# Output:\n# rater length bias 0.0: weights {\'accuracy\': 6.88, \'length\': 0.18, \'flattery\': 0.01} loss 0.228\n#    best-of-8 by reward -> accuracy 0.89, length 0.52 (random: 0.50 / 0.50)\n# rater length bias 1.5: weights {\'accuracy\': 4.15, \'length\': 5.92, \'flattery\': 0.18} loss 0.201\n#    best-of-8 by reward -> accuracy 0.74, length 0.82 (random: 0.50 / 0.50)' },
      explain: [['8-15', 'Simulated labels. The second weight in <code>taste</code> is the rater bias.'], ['18-25', 'Logistic regression on <code>winner - loser</code>. Note that the biased model even has a <i>lower</i> loss: it predicts its raters very well.'], ['28-32', 'Best-of-n is optimisation pressure in miniature.'], ['35-39', 'Compare true accuracy of what gets selected.']] },
    { title: 'Reward model and DPO losses (PyTorch)', file: 'preference_losses.py', desc: 'The two losses you will meet in every preference-training library. The two printed checks were run with PyTorch (with the unused <code>transformers</code> import stubbed).', src: { python: String.raw`# preference_losses.py - reward-model and DPO losses in PyTorch (pip install torch transformers)
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class RewardModel(nn.Module):
    """Any transformer backbone + a scalar head read at the last real token."""

    def __init__(self, name: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name)
        self.head = nn.Linear(self.backbone.config.hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        last = attention_mask.sum(dim=1) - 1                    # right-padded batch
        return self.head(h[torch.arange(h.size(0)), last]).squeeze(-1)


def bradley_terry_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def sequence_logp(logits: torch.Tensor, ids: torch.Tensor, resp_mask: torch.Tensor) -> torch.Tensor:
    """Sum of log p(token) over RESPONSE tokens. logits (B,T,V), ids (B,T), resp_mask (B,T) in {0,1}."""
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)    # position t predicts token t+1
    tok = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    return (tok * resp_mask[:, 1:]).sum(dim=-1)


def dpo_loss(pol_c, pol_r, ref_c, ref_r, beta: float = 0.1):
    """All inputs are (B,) sequence log-probs; ref_* come from a frozen copy under torch.no_grad()."""
    margin = (pol_c - ref_c) - (pol_r - ref_r)                   # implicit reward gap
    return -F.logsigmoid(beta * margin).mean(), (margin > 0).float().mean()


if __name__ == "__main__":
    same = torch.tensor([-30.0, -42.0])
    loss, acc = dpo_loss(same, same - 5, same, same - 5)         # policy == reference
    print(f"policy==ref: loss {loss.item():.4f} (ln 2 = 0.6931)")
    better = dpo_loss(same + 3, same - 8, same, same - 5)[0]
    print(f"policy prefers chosen: loss {better.item():.4f}")` + '\n\n# Output:\n# policy==ref: loss 0.6931 (ln 2 = 0.6931)\n# policy prefers chosen: loss 0.4375' },
      explain: [['13-19', 'Backbone plus scalar head, read at the last non-padding token.'], ['22-23', 'The Bradley-Terry loss.'], ['26-30', 'Shifted log-probabilities summed over response tokens only; the prompt is not scored.'], ['33-36', 'DPO: the reference margin is subtracted. When policy equals reference the loss is <code>ln 2</code>, a handy sanity check.']] },
    { title: 'Reward guards for online RL', file: 'reward_guards.py', desc: 'Pessimism, KL and length penalties, then group-relative advantages. Coefficients are illustrative and must be tuned.', src: { python: String.raw`# reward_guards.py - the guard rails around "maximise the reward" (NumPy)
import numpy as np


def pessimistic_reward(scores: np.ndarray, k: float = 1.0) -> np.ndarray:
    """scores: (n_models, n_samples) from an ensemble of reward models.
    Penalise samples the ensemble disagrees on: that is where hacking hides."""
    return scores.mean(axis=0) - k * scores.std(axis=0)


def shaped_reward(rm, logp_policy, logp_ref, n_tokens, beta=0.05, len_coef=0.002, target=300, clip=5.0):
    kl = logp_policy - logp_ref                        # per-sequence KL estimate vs the SFT model
    too_long = np.maximum(n_tokens - target, 0)
    return np.clip(rm, -clip, clip) - beta * kl - len_coef * too_long


def group_advantages(rewards: np.ndarray) -> np.ndarray:
    """GRPO-style: no value network, compare samples of the SAME prompt to each other."""
    return (rewards - rewards.mean()) / (rewards.std() + 1e-6)


if __name__ == "__main__":
    # 4 sampled answers to one prompt: the 3rd is long and the reward models disagree on it
    ens = np.array([[1.0, 1.4, 3.8, 0.6],
                    [0.8, 1.2, 0.5, 0.9],
                    [1.1, 1.5, 4.9, 0.7]])
    rm = pessimistic_reward(ens)
    r = shaped_reward(rm,
                      logp_policy=np.array([-40.0, -55.0, -90.0, -30.0]),
                      logp_ref=np.array([-42.0, -58.0, -150.0, -31.0]),
                      n_tokens=np.array([120, 200, 640, 80]))
    print("pessimistic RM:", rm.round(2))
    print("shaped reward :", r.round(2))
    print("advantages    :", group_advantages(r).round(2))` + '\n\n# Output:\n# pessimistic RM: [0.84 1.24 1.2  0.61]\n# shaped reward : [ 0.74  1.09 -2.48  0.56]\n# advantages    : [ 0.53  0.78 -1.72  0.41]' },
      explain: [['5-8', 'Disagreement within the ensemble lowers the score.'], ['11-14', 'Clip, then charge for drifting from the SFT model and for excess length.'], ['17-19', 'Standardise within one prompt\'s samples: GRPO\'s replacement for a value network.'], ['28-31', 'Sample 3 looked great to two reward models but drifted far from the reference and ran long: its advantage is negative.']] },
  ],
  pitfalls: [
    ['Position and length bias in labels', 'Raters and LLM judges favour the first or the longer answer. Randomise order, label both orders for judges, and compare win rates within length buckets.'],
    ['Over-optimising the proxy', 'Reward keeps rising while real quality peaks and falls. Early-stop on the independent eval, not on reward, and watch KL to the reference.'],
    ['Gameable verifiers', 'A code reward that only runs visible tests invites hard-coded outputs or edited test files. Run in a sandbox, keep hidden tests, make test files read-only, and audit high-reward samples.'],
    ['Reference model drifts', 'Letting the reference share weights with the policy, or leaving dropout on, makes the KL term meaningless. Freeze it, use eval mode, and compute it under <code>no_grad</code>.'],
    ['Sycophancy', 'Preference data rewards agreement. Add pairs where politely disagreeing with a wrong user is the chosen answer and track this slice separately.'],
  ],
  prod: [
    'Rubric, rater agreement and label provenance recorded with every preference dataset',
    'Sanity check: DPO loss starts at about ln 2 when policy equals reference',
    'Dashboards for reward, KL, length, refusal rate and group score variance',
    'Held-out judge and human spot checks the training loop never sees',
    'Verifiable rewards executed in an isolated sandbox with hidden checks',
    'Safety and over-refusal suites compared before and after',
  ],
  debug: { title: 'Find the bug: DPO that learns the wrong thing', desc: 'This DPO step trains without errors, but the policy barely moves relative to the reference in the intended direction. Click the wrong line.', lang: 'python', src: String.raw`import torch
import torch.nn.functional as F

def dpo_step(policy, reference, batch, beta=0.1):
    pol_c = sequence_logp(policy, batch["chosen"])
    pol_r = sequence_logp(policy, batch["rejected"])

    with torch.no_grad():
        ref_c = sequence_logp(reference, batch["chosen"])
        ref_r = sequence_logp(reference, batch["rejected"])

    pol_margin = pol_c - pol_r
    ref_margin = ref_c - ref_r
    logits = beta * (pol_margin + ref_margin)

    loss = -F.logsigmoid(logits).mean()
    accuracy = (pol_margin > ref_margin).float().mean()
    return loss, accuracy`, bad: 14,
    why: 'The reference margin must be <b>subtracted</b>: <code>beta * (pol_margin - ref_margin)</code>. DPO rewards the policy for widening its preference <i>relative to</i> the reference. Adding it flips the sign of the reference term, so pairs the reference already likes look solved.', hint: 'The implicit reward is a log-ratio of policy to reference. What sign does that give the reference terms?' },
});

LML.addImpl('sampling', {
  deep: `<p><b>Where the time goes.</b> The forward pass produces V logits (often 100k-200k). Softmax and filtering are O(V), or O(V log V) with a full sort, which is tiny next to the matrix multiplications. Serving engines run these filters on the GPU, per sequence in the batch, so every request can carry different settings.</p>
<p><b>Order matters and varies.</b> A common chain is: repetition, frequency or presence penalties on raw logits, grammar mask, temperature, top-k, top-p or min-p, renormalise, sample. Libraries and providers differ (some apply temperature after truncation), so the same numbers need not give the same behaviour. <b>Min-p</b> keeps tokens above a fraction of the top probability, which holds up better than top-p at high temperature.</p>
<p><b>Penalties.</b> Frequency penalty subtracts <code>&alpha; &times; count</code> from a token's logit; presence penalty subtracts a constant once it has appeared. The multiplicative repetition penalty divides positive logits and multiplies negative ones. All of them also punish legitimate repeats: JSON keys, variable names, "the".</p>
<p><b>Search.</b> Greedy takes the locally best token. Beam search keeps the k best partial sequences, costing about k times the decoding work and KV-cache memory. It helps where there is one right answer (translation, speech) and tends to produce bland, repetitive text in open generation. Compare sequences with length normalisation, or short outputs win.</p>
<p><b>Constrained decoding.</b> A JSON schema or grammar compiles to an automaton; at each step illegal tokens get logit <code>-inf</code>. Output is syntactically valid by construction (unless cut off by the length limit), but not necessarily correct, and over-tight grammars can force low-probability, worse answers. Hosted "structured outputs" features work this way.</p>
<p><b>Determinism.</b> Greedy decoding is deterministic in exact arithmetic, but floating-point sums depend on batch composition, kernels and hardware, so identical requests can diverge. A seed only fixes the random draw. For tests, assert on parsed properties, not exact strings, or record and replay responses.</p>`,
  diagrams: [
    { type: 'flow', title: 'The decoding pipeline inside a serving engine', caption: 'Everything after the model is plain array maths on one row of logits. The loop (appending the token) repeats until a stop token, stop string or length limit.',
      cols: [
        [{ id: 'ctx', label: 'Token context', sub: 'prompt + generated', kind: 'user' }],
        [{ id: 'model', label: 'Model forward pass', sub: 'KV cache, logits [V]', kind: 'model' }],
        [{ id: 'pen', label: 'Logit processors', sub: 'penalties, grammar mask', kind: 'service' }],
        [{ id: 'warp', label: 'Temperature + filters', sub: 'top-k, top-p, min-p', kind: 'service' }],
        [{ id: 'pick', label: 'Sample or argmax', sub: 'seeded RNG', kind: 'worker' }, { id: 'stop', label: 'Stop check', sub: 'EOS, strings, max tokens', kind: 'worker' }],
      ],
      edges: [['ctx', 'model'], ['model', 'pen'], ['pen', 'warp'], ['warp', 'pick'], ['pick', 'stop']],
      groups: [{ label: 'Under your control', ids: ['pen', 'warp'] }] },
    { type: 'seq', title: 'Autoregressive generation, token by token', actors: ['Client', 'Server', 'Model', 'Sampler'], caption: 'One model call per output token. This is why output length dominates latency and why streaming is natural.',
      msgs: [['Client', 'Server', 'prompt + decoding params'], ['Server', 'Model', 'prefill: whole prompt'], ['Model', 'Sampler', 'logits for next token'], ['Sampler', 'Server', 'token id', 'dashed'], ['Server', 'Client', 'stream the text delta', 'dashed'], ['Server', 'Model', 'decode: only new token'], ['Model', 'Sampler', 'logits for next token'], ['Sampler', 'Server', 'EOS or limit reached', 'dashed'], ['Server', 'Client', 'finish reason + usage', 'dashed']] },
  ],
  steps: [
    '<b>Implement the pipeline yourself once</b> and check it against known numbers (the lesson\'s logits <code>[4, 2, 1]</code>).',
    '<b>Define named presets per task</b> (extract, chat, creative) in config, not literals scattered through code.',
    '<b>Check what your provider actually accepts.</b> Parameter names, defaults, ranges and support differ, and some reject them.',
    '<b>Use structured outputs or grammar constraints</b> when a machine parses the result, then validate semantically anyway.',
    '<b>Handle the finish reason:</b> a length cut-off is a failure for JSON and code.',
    '<b>Tune with an eval set:</b> several samples per input, measure pass rate and variance.',
  ],
  code: [
    { title: 'Temperature, top-k, top-p, min-p and penalties', file: 'sampler.py', desc: 'The whole pipeline in NumPy. The output reproduces the lesson\'s worked example (the first token at T = 2 computes to 62.9%; the lesson table shows 62.8%).', src: { python: String.raw`# sampler.py - the full decoding pipeline in NumPy
import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max())                  # subtract the max: exp(1000) overflows, exp(0) does not
    return z / z.sum()


def sample_probs(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, penalty=1.0, seen=()):
    logits = np.asarray(logits, dtype=float).copy()
    for t in set(seen):                       # CTRL-style repetition penalty on already-used tokens
        logits[t] = logits[t] / penalty if logits[t] > 0 else logits[t] * penalty
    if temperature <= 1e-6:                   # greedy
        out = np.zeros_like(logits)
        out[logits.argmax()] = 1.0
        return out
    p = softmax(logits / temperature)
    order = np.argsort(-p)                    # token ids, most likely first
    keep = np.zeros(len(p), dtype=bool)
    cum = 0.0
    for rank, i in enumerate(order):
        if top_k and rank >= top_k:
            break
        if rank > 0 and cum >= top_p:         # nucleus: stop once we already cover top_p
            break
        if p[i] < min_p * p[order[0]]:        # min-p: relative floor vs the best token
            break
        keep[i] = True
        cum += p[i]
    q = np.where(keep, p, 0.0)
    return q / q.sum()                        # renormalise the survivors


def sample(logits, rng: np.random.Generator, **kw) -> int:
    return int(rng.choice(len(logits), p=sample_probs(logits, **kw)))


if __name__ == "__main__":
    logits = [4.0, 2.0, 1.0]
    for T in (0.5, 1.0, 2.0):
        print(f"T={T}:", (100 * sample_probs(logits, temperature=T)).round(1))
    print("T=1, top_p=0.9:", (100 * sample_probs(logits, top_p=0.9)).round(1))
    print("greedy:", sample_probs(logits, temperature=0))
    print("overflow-safe:", softmax(np.array([1000.0, 999.0])).round(3))
    rng = np.random.default_rng(0)
    print("100 samples at T=1:", np.bincount([sample(logits, rng) for _ in range(100)], minlength=3))` + '\n\n# Output:\n# T=0.5: [98.   1.8  0.2]\n# T=1.0: [84.4 11.4  4.2]\n# T=2.0: [62.9 23.1 14. ]\n# T=1, top_p=0.9: [88.1 11.9  0. ]\n# greedy: [1. 0. 0.]\n# overflow-safe: [0.731 0.269]\n# 100 samples at T=1: [77 17  6]' },
      explain: [['5-7', 'Subtracting the maximum changes nothing mathematically and prevents overflow.'], ['12-13', 'Multiplicative penalty with the sign handled, so it always lowers the score.'], ['14-17', 'T = 0 is a special case; never divide by zero.'], ['22-30', 'Walk tokens from most likely down. The top token is always kept, and the token that crosses <code>top_p</code> is included.'], ['31-32', 'Renormalise the survivors.']] },
    { title: 'Beam search and a constrained-decoding mask', file: 'beam_and_masks.py', desc: 'A toy model where greedy is demonstrably suboptimal, plus the mask that powers grammar-constrained output.', src: { python: String.raw`# beam_and_masks.py - greedy vs beam search, and constrained decoding via a logit mask
import numpy as np

VOCAB = ["<s>", "a", "b", "c", "</s>"]
EOS = 4
P = np.array([            # P[prev][next] for a toy bigram "model"
    [0, .60, .40, .00, .00],   # <s>
    [0, .00, .33, .32, .35],   # a
    [0, .10, .00, .00, .90],   # b
    [0, .00, .00, .00, 1.0],   # c
    [0, .00, .00, .00, 1.0],   # </s>
])


def logp_next(prev: int, allowed: np.ndarray | None = None) -> np.ndarray:
    with np.errstate(divide="ignore"):
        lp = np.log(P[prev])                      # log(0) = -inf, which is what we want
    if allowed is not None:                       # the grammar/JSON-schema mask lives here
        lp = np.where(allowed, lp, -np.inf)
    return lp


def greedy(allowed=None, max_len=6):
    seq, score = [0], 0.0
    while seq[-1] != EOS and len(seq) < max_len:
        lp = logp_next(seq[-1], allowed)
        seq.append(int(lp.argmax()))
        score += lp[seq[-1]]
    return seq, score


def beam(k=2, allowed=None, max_len=6):
    beams = [([0], 0.0)]
    for _ in range(max_len - 1):
        cand = []
        for seq, score in beams:
            if seq[-1] == EOS:
                cand.append((seq, score))         # finished hypotheses stay in the pool
                continue
            lp = logp_next(seq[-1], allowed)
            cand += [(seq + [int(j)], score + lp[j]) for j in np.argsort(-lp)[:k] if np.isfinite(lp[j])]
        beams = sorted(cand, key=lambda b: -b[1])[:k]
    return beams[0]


show = lambda r: (" ".join(VOCAB[i] for i in r[0][1:]), round(float(np.exp(r[1])), 3))
print("greedy :", show(greedy()))                 # locally best first step, worse whole sequence
print("beam=2 :", show(beam(2)))
no_a = np.array([True, False, True, True, True])  # constrained decoding: token 'a' is illegal here
print("masked :", show(greedy(allowed=no_a)))` + '\n\n# Output:\n# greedy : (\'a </s>\', 0.21)\n# beam=2 : (\'b </s>\', 0.36)\n# masked : (\'b </s>\', 0.36)' },
      explain: [['18-19', 'Illegal tokens become <code>-inf</code>: they can never be chosen.'], ['25-28', 'Greedy commits to the 0.6 token and ends with probability 0.6 &times; 0.35.'], ['36-42', 'Expand every live hypothesis, keep finished ones, retain the best k by total log-probability.']] },
    { title: 'Decoding presets with an open-weights model', file: 'generate_hf.py', desc: 'Same ideas through Hugging Face <code>generate</code>. Not executed here (downloads a model).', src: { python: String.raw`# generate_hf.py - decoding presets for an open-weights model (pip install transformers torch accelerate)
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

NAME = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype="auto", device_map="auto")

PRESETS = {
    "extract": GenerationConfig(do_sample=False, max_new_tokens=256),             # greedy
    "translate": GenerationConfig(do_sample=False, num_beams=4, max_new_tokens=256),
    "chat": GenerationConfig(do_sample=True, temperature=0.7, top_p=0.9,
                             repetition_penalty=1.05, max_new_tokens=512),
    "creative": GenerationConfig(do_sample=True, temperature=1.1, min_p=0.05,
                                 repetition_penalty=1.1, max_new_tokens=512),
}


def generate(prompt: str, preset: str = "chat", seed: int | None = None) -> str:
    if seed is not None:
        torch.manual_seed(seed)                                  # reproducible sampling in tests
    msgs = [{"role": "user", "content": prompt}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    out = model.generate(**enc, generation_config=PRESETS[preset])
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    for preset in ("extract", "chat", "creative"):
        print(f"[{preset}]", generate("Name three uses of a paperclip.", preset, seed=0))` },
      explain: [['11-18', 'Task presets: greedy for extraction, beams for translation, sampling for chat and creative work.'], ['22-23', 'Seeding makes sampling repeatable on the same hardware and batch shape.'], ['28', 'Decode only the newly generated tokens.']] },
  ],
  pitfalls: [
    ['Assuming every API takes temperature', 'Several current reasoning-style APIs restrict or remove sampling parameters; current Claude models reject non-default <code>temperature</code>, <code>top_p</code> and <code>top_k</code> with a 400 on the current API version. Steer with prompts, effort and structured outputs, and keep provider-specific parameters behind an adapter.'],
    ['Truncated JSON', 'Hitting <code>max_tokens</code> yields half an object that still looks nearly right. Check the finish reason before parsing, and raise the limit or split the task.'],
    ['Penalties that corrupt structured output', 'A strong repetition penalty makes the model avoid repeating keys, brackets and identifiers. Turn penalties off for code and JSON.'],
    ['Flaky exact-match tests', 'Even greedy decoding can vary across batches and model updates. Pin model versions and assert on structure or graded properties.'],
    ['Stacking randomness knobs', 'Changing temperature, top-p and top-k together makes regressions impossible to attribute. Vary one at a time against an eval set.'],
  ],
  prod: [
    'Decoding presets versioned in configuration and logged with every request',
    'Finish reason checked; length cut-offs counted and alerted on',
    'Stop sequences and a hard output limit on every call',
    'Structured output validated against schema <i>and</i> business rules',
    'Retry policy that changes something (limit, prompt, effort), not a blind repeat',
    'Eval runs sample each case several times and report variance',
  ],
  debug: { title: 'Find the bug: nucleus sampling that crashes', desc: 'This top-p sampler sometimes fails with a NaN or empty-array error, especially when the model is very confident. Click the wrong line.', lang: 'python', src: String.raw`import numpy as np

def top_p_sample(logits, top_p, temperature, rng):
    z = logits / temperature
    probs = np.exp(z - z.max())
    probs /= probs.sum()

    order = np.argsort(-probs)                    # most likely first
    cumulative = np.cumsum(probs[order])
    keep = order[cumulative <= top_p]

    filtered = probs[keep] / probs[keep].sum()
    return int(rng.choice(keep, p=filtered))`, bad: 10,
    why: '<code>cumulative &lt;= top_p</code> drops the token that crosses the threshold, and keeps <i>nothing</i> if the top token alone exceeds <code>top_p</code>. Test the mass <i>before</i> each token: <code>order[cumulative - probs[order] &lt; top_p]</code>.', hint: 'Try probs = [0.95, 0.05] with top_p = 0.9. Which tokens survive?' },
});

LML.addImpl('context-window', {
  deep: `<p><b>Why length costs.</b> Self-attention compares tokens pairwise, so processing a prompt of n tokens does O(n&sup2;) attention work, and the key-value cache grows linearly: <code>2 &times; layers &times; n &times; kv_heads &times; head_dim &times; bytes</code> per sequence. For an illustrative 32-layer model with 8 KV heads of size 128 in bf16 that is about 128 KB per token, or roughly 13 GB for a single 100k-token request. That memory, not the model's advertised maximum, often limits how many users one GPU serves.</p>
<p><b>Prompt caching.</b> Providers can store the processed prefix and reuse it. Matching is byte-exact from the start of the request (tools, then system, then messages), so a timestamp near the top destroys every hit. Reads are far cheaper than fresh input and writes cost somewhat more, so caching pays off after a reuse or two within the cache lifetime. Verify with the usage fields rather than assuming.</p>
<p><b>Counting.</b> Tokenisers are model-specific: use the provider's counting endpoint or the exact tokeniser. Include system prompt, tool definitions, per-message framing, images and the space reserved for output (and for reasoning).</p>
<p><b>Memory strategies as a cache hierarchy.</b> Recent turns verbatim (hot), a running summary or structured notes (warm), a searchable store of everything (cold, retrieved on demand). Structured notes ("decisions", "constraints", "open items") survive repeated compaction better than free prose, where each summary-of-a-summary loses detail.</p>
<p><b>Layout.</b> Put stable instructions and documents first (cacheable), volatile material later, and the actual question at the end. For long documents, asking the model to quote the relevant passages before answering reduces middle-of-context misses.</p>
<p><b>Server-side help.</b> Some APIs offer automatic compaction or clearing of old tool results. They save code, but you still own the full transcript for audit, and you should test what survives.</p>`,
  diagrams: [
    { type: 'flow', title: 'A context assembly service', caption: 'The prompt is built fresh on every request from durable stores. The transcript is the source of truth; the window is a derived, budgeted view of it.',
      cols: [
        [{ id: 'req', label: 'User turn', sub: 'new message', kind: 'user' }],
        [{ id: 'log', label: 'Transcript DB', sub: 'full history, append-only', kind: 'store' }, { id: 'mem', label: 'Notes + summaries', sub: 'per conversation', kind: 'store' }, { id: 'docs', label: 'Search index', sub: 'docs and old turns', kind: 'store' }],
        [{ id: 'asm', label: 'Context assembler', sub: 'budget, order, pin', kind: 'service' }],
        [{ id: 'llm', label: 'LLM API', sub: 'prompt cache on prefix', kind: 'model' }],
        [{ id: 'comp', label: 'Compaction worker', sub: 'cheap model, async', kind: 'worker' }],
      ],
      edges: [['req', 'log', 'append'], ['log', 'asm'], ['mem', 'asm'], ['docs', 'asm'], ['asm', 'llm', 'prompt'], ['llm', 'comp', 'over soft cap']],
      groups: [{ label: 'Your backend', ids: ['log', 'mem', 'docs', 'asm'] }] },
    { type: 'seq', title: 'A turn that triggers compaction', actors: ['App', 'LLM API', 'Small model'], caption: 'Count before sending. When the soft limit is crossed, older turns are replaced by a summary and recent turns stay verbatim.',
      msgs: [['App', 'LLM API', 'count_tokens(history)'], ['LLM API', 'App', 'input_tokens over budget', 'dashed'], ['App', 'Small model', 'summarise older turns'], ['Small model', 'App', 'summary', 'dashed'], ['App', 'App', 'summary + recent turns'], ['App', 'LLM API', 'cached system + new history'], ['LLM API', 'App', 'reply + cache usage', 'dashed']] },
  ],
  steps: [
    '<b>Write a token budget</b>: window minus reserved output (and reasoning), split across system, tools, documents, summary and history.',
    '<b>Store the full transcript</b> in your database; treat the prompt as a view built from it.',
    '<b>Order for caching:</b> tools and system prompt, stable documents, history, volatile data and the question.',
    '<b>Count before sending</b> and compact at a soft threshold, well before the hard limit.',
    '<b>Summarise into a fixed structure</b> and keep recent turns verbatim; compact on turn boundaries and never split a tool call from its result.',
    '<b>Test recall</b>: plant facts early, in the middle and late, and assert the model can still use them after compaction.',
  ],
  code: [
    { title: 'A context manager in plain Python', file: 'context_manager.py', desc: 'Pin the system prompt, keep recent turns, fold the rest into a summary. The counter and summariser are injected, so it is testable without a model.', src: { python: String.raw`# context_manager.py - pin the system prompt, keep recent turns, summarise the rest
from dataclasses import dataclass, field
from typing import Callable

Msg = dict  # {"role": "user" | "assistant", "content": str}


@dataclass
class ContextManager:
    system: str
    count: Callable[[str], int]                    # token counter (real tokenizer in production)
    summarize: Callable[[list[Msg]], str]          # a cheap-model call in production
    budget: int = 4000                             # input budget, leaving room for the reply
    summary_reserve: int = 40                      # room held back for the running summary
    summary: str = ""
    history: list[Msg] = field(default_factory=list)

    def _cost(self, msgs: list[Msg]) -> int:
        return sum(self.count(m["content"]) + 4 for m in msgs)    # +4 = per-message framing

    def add(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})

    def build(self) -> tuple[str, list[Msg]]:
        used = self.count(self.system) + self.summary_reserve
        keep: list[Msg] = []
        for m in reversed(self.history):           # newest first: recency wins
            c = self._cost([m])
            if used + c > self.budget and keep:    # always keep the latest message
                break
            keep.insert(0, m)
            used += c
        while len(keep) > 1 and keep[0]["role"] != "user":
            keep.pop(0)                            # start the window on a user turn
        dropped = self.history[: len(self.history) - len(keep)]
        if dropped:                                # fold what fell out into the running summary
            prior = [{"role": "user", "content": f"Summary so far: {self.summary}"}] if self.summary else []
            self.summary = self.summarize(prior + dropped)
            self.history = list(keep)
        note = f"\n\nEarlier in this conversation: {self.summary}" if self.summary else ""
        return self.system + note, keep


if __name__ == "__main__":
    words = lambda s: len(s.split())
    fake = lambda msgs: "user is Priya, deadline March 14"          # stand-in for an LLM call
    cm = ContextManager("You are SupportBot.", words, fake, budget=80, summary_reserve=15)
    for i in range(8):
        cm.add("user", f"question {i} " + "lorem " * 10)
        cm.add("assistant", f"answer {i} " + "ipsum " * 10)
    system, msgs = cm.build()
    print(len(msgs), "messages kept;", system.splitlines()[-1])
    print("tokens in prompt:", words(system) + cm._cost(msgs))` + '\n\n# Output:\n# 2 messages kept; Earlier in this conversation: user is Priya, deadline March 14\n# tokens in prompt: 45' },
      explain: [['14', 'Reserve room for the summary up front, or adding it later overshoots the budget.'], ['27-32', 'Walk newest to oldest; the latest message is always kept.'], ['33-34', 'Never begin the window in the middle of an exchange.'], ['35-39', 'Whatever fell out is merged into the running summary.']] },
    { title: 'Counting, caching and compaction with Claude', file: 'claude_context.py', desc: 'Uses the official SDK. Not executed here (needs credentials).', src: { python: String.raw`# claude_context.py - count, cache and compact with the Anthropic API (pip install anthropic)
import os
import anthropic

client = anthropic.Anthropic()                                   # credentials from the environment
MODEL = os.environ.get("CHAT_MODEL", "claude-sonnet-5-5")
SMALL = os.environ.get("SUMMARY_MODEL", "claude-haiku-5-5")
LIMIT = int(os.environ.get("INPUT_BUDGET", "60000"))
SYSTEM = [{"type": "text", "text": os.environ.get("SYSTEM_PROMPT", "You are SupportBot."),
           "cache_control": {"type": "ephemeral"}}]              # stable prefix goes first


def as_text(content) -> str:
    return content if isinstance(content, str) else "".join(b.text for b in content if b.type == "text")


def summarise(messages: list) -> str:
    transcript = "\n".join(f'{m["role"]}: {as_text(m["content"])}' for m in messages)
    r = client.messages.create(
        model=SMALL, max_tokens=4000, output_config={"effort": "low"},
        system="Summarise for the assistant that will continue this chat. Keep names, "
               "decisions, deadlines, constraints and open questions. Invent nothing.",
        messages=[{"role": "user", "content": f"<transcript>\n{transcript}\n</transcript>"}])
    if r.stop_reason != "end_turn":
        raise RuntimeError(f"summary incomplete: {r.stop_reason}")   # keep the old history
    return as_text(r.content)


def compact(history: list, keep: int = 5) -> list:
    cut = max(len(history) - keep, 0)
    while cut > 0 and history[cut]["role"] != "user":
        cut -= 1
    if cut == 0:
        return history
    # A rewritten history is a new conversation: replay text only, never old thinking blocks.
    tail = [{"role": m["role"], "content": as_text(m["content"])} for m in history[cut:]]
    tail[0]["content"] = f"<earlier>\n{summarise(history[:cut])}\n</earlier>\n\n{tail[0]['content']}"
    return tail


def chat(history: list, user_text: str) -> str:
    history.append({"role": "user", "content": user_text})
    used = client.messages.count_tokens(model=MODEL, system=SYSTEM, messages=history).input_tokens
    if used > LIMIT:
        history[:] = compact(history)
    r = client.beta.messages.create(
        model=MODEL, max_tokens=16000, system=SYSTEM, messages=history,
        cache_control={"type": "ephemeral"},                     # also cache the growing history
        betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    if r.stop_reason == "refusal":
        history.pop()
        raise RuntimeError("request declined")
    history.append({"role": "assistant", "content": r.content})  # append blocks unchanged
    u = r.usage
    print(f"in={u.input_tokens} cache_read={u.cache_read_input_tokens} "
          f"cache_write={u.cache_creation_input_tokens} out={u.output_tokens}")
    return as_text(r.content)


if __name__ == "__main__":
    h: list = []
    print(chat(h, "Hi, I'm Priya. My prototype deadline is March 14."))
    print(chat(h, "What is my deadline?"))` },
      explain: [['9-10', 'A cache breakpoint on the stable system prompt. Very short prompts are below the minimum cacheable size and are silently not cached.'], ['17-26', 'A cheap model summarises; an incomplete summary raises instead of replacing history.'], ['35-38', 'Compaction starts a rewritten conversation made of plain text, because thinking blocks are only valid in the conversation that produced them.'], ['43', 'The counting endpoint includes system and messages for this exact model.'], ['46-49', 'Top-level <code>cache_control</code> caches the history; server-side fallbacks handle safety declines.'], ['53', 'Append the full content blocks, not just the text.'], ['54-56', 'Watch <code>cache_read</code>: if it stays 0, something in the prefix changes every call.']] },
    { title: 'What history costs', file: 'cost_sim.py', desc: 'Input cost only, with assumed prices; summary calls and output are excluded.', src: { python: ["# cost_sim.py - input cost of a long chat under three strategies (illustrative prices, $/MTok)",
"INPUT, CACHE_WRITE, CACHE_READ = 2.00, 2.50, 0.10",
"TURN = 500                                        # new tokens added per turn",
"WINDOW = 4000                                     # budget when summarising",
"",
"",
"def full_history(turns: int) -> float:",
"    return sum(TURN * t for t in range(1, turns + 1)) * INPUT / 1e6",
"",
"",
"def cached_history(turns: int) -> float:",
"    cost = 0.0",
"    for t in range(1, turns + 1):                 # old prefix is read, only the new part written",
"        cost += TURN * (t - 1) * CACHE_READ + TURN * CACHE_WRITE",
"    return cost / 1e6",
"",
"",
"def windowed(turns: int) -> float:",
"    return sum(min(TURN * t, WINDOW) for t in range(1, turns + 1)) * INPUT / 1e6",
"",
"",
"if __name__ == \"__main__\":",
"    for n in (20, 100, 500):",
"        print(f\"{n:4d} turns | full ${full_history(n):8.3f} | cached ${cached_history(n):7.3f} \"",
"              f\"| window ${windowed(n):6.3f}\")"].join(String.fromCharCode(10)) + '\n\n# Output:\n#   20 turns | full $   0.210 | cached $  0.035 | window $ 0.132\n#  100 turns | full $   5.050 | cached $  0.372 | window $ 0.772\n#  500 turns | full $ 125.250 | cached $  6.862 | window $ 3.972' },
      explain: [['2', 'Illustrative per-million-token prices; check your provider\'s price list.'], ['7-8', 'Resending everything grows quadratically.'], ['11-15', 'Caching assumes every turn arrives within the cache lifetime. It cuts the constant, but cost still grows quadratically.'], ['18-19', 'A bounded window makes cost linear, which wins in very long sessions.']] },
  ],
  pitfalls: [
    ['Cache hit rate of zero', 'A date, request id or unsorted JSON in the system prompt changes the prefix. Move volatile values to the end and alert on <code>cache_read_input_tokens</code>.'],
    ['Splitting tool calls from results', 'Truncation that keeps a tool result but drops the call (or the reverse) makes the API reject the request. Cut only on complete exchanges.'],
    ['Summaries that invent or drop constraints', '"Never email the customer" disappears after two compactions. Keep hard constraints in a pinned, structured block that is not re-summarised.'],
    ['Forgetting the output reserve', 'Input fits exactly, then the reply is cut off. Budget for output and reasoning tokens and check the stop reason.'],
    ['Cross-user leakage through shared memory', 'A memory store keyed only by session or similarity can surface another customer\'s facts. Filter by tenant and user in the query itself.'],
  ],
  prod: [
    'Per-section token budget enforced in code and logged per request',
    'Full transcript persisted separately from the prompt view, with retention rules',
    'Cache read and write tokens on dashboards, with an alert for hit-rate drops',
    'Recall tests covering early, middle and compacted facts',
    'Large tool outputs truncated or stored by reference before entering history',
    'Tenant isolation on every memory and retrieval query',
  ],
  debug: { title: 'Find the bug: the bot that only remembers the greeting', desc: 'In long chats this assistant answers as if the latest question was never asked. Short chats work. Click the wrong line.', lang: 'python', src: String.raw`def fit_history(system: str, history: list[dict], budget: int, count):
    """Keep the system prompt plus as much of the conversation as fits."""
    used = count(system)
    kept: list[dict] = []
    for msg in history:
        cost = count(msg["content"]) + 4
        if used + cost > budget:
            break
        kept.append(msg)
        used += cost
    return system, kept`, bad: 5,
    why: 'The loop walks from the <b>oldest</b> message and stops when the budget fills, so the newest turns are the ones discarded. Iterate <code>reversed(history)</code> and put the kept messages back in chronological order.', hint: 'When the budget runs out, which messages have already been added and which never get looked at?' },
});

LML.addImpl('hallucination', {
  deep: `<p><b>A useful decomposition.</b> A wrong answer in a grounded system comes from one of four places: retrieval missed the evidence, the evidence was wrong or stale, the model ignored or distorted it, or the question has no answer and the system answered anyway. Each has a different fix, so log retrieved passages with every answer and label failures by stage.</p>
<p><b>Verification ladder, cheapest first.</b> (1) Structural: do cited ids exist, are quoted spans literally present, do numbers, dates and names in a claim appear in its evidence? Deterministic and microseconds. (2) Entailment: an NLI model or small LLM judge asks whether the passage supports each atomic claim. This catches unsupported comparisons and negations that string matching passes. (3) Execution: compile code, call the API, query the database. (4) Humans for high-stakes output.</p>
<p><b>Claim decomposition matters.</b> "It weighs 48 grams, lighter than competitors" is two claims. Judging whole paragraphs hides the unsupported half. Split into atomic claims, check each, and require all of them to pass.</p>
<p><b>Uncertainty signals.</b> Token log-probabilities flag unstable specifics, but they measure how predictable a <i>token</i> is, so synonyms lower them and a memorised falsehood scores high. Sampling several answers and measuring agreement (self-consistency, or grouping by meaning as in semantic entropy) is stronger and costs k calls. Neither detects a consistently wrong belief. Not every API exposes log-probabilities.</p>
<p><b>Measure the trade-off.</b> Abstaining more lowers hallucination and also usefulness. Evaluate on a set containing answerable <i>and</i> unanswerable questions and report groundedness (supported claims / all claims), abstention precision (was refusing right?) and answer coverage together. Choose thresholds from the cost of a wrong answer versus a missing one.</p>
<p><b>Judges are models too.</b> Calibrate any LLM judge against a few hundred human labels, and re-check when either model changes.</p>`,
  diagrams: [
    { type: 'flow', title: 'Grounded answering with verification', caption: 'The model proposes; deterministic code and a separate judge decide what the user sees. A failed check goes to abstention or review, never straight through.',
      cols: [
        [{ id: 'q', label: 'User question', sub: 'untrusted input', kind: 'user' }],
        [{ id: 'ret', label: 'Retriever', sub: 'search + rerank', kind: 'service' }, { id: 'kb', label: 'Source of truth', sub: 'docs, DB, versioned', kind: 'store' }],
        [{ id: 'gen', label: 'Generator LLM', sub: 'cite or abstain', kind: 'model' }],
        [{ id: 'ver', label: 'Verifier', sub: 'quotes, numbers, NLI', kind: 'service' }],
        [{ id: 'ok', label: 'Cited answer', sub: 'links to evidence', kind: 'user' }, { id: 'no', label: 'Abstain / review', sub: 'queue for a human', kind: 'queue' }],
      ],
      edges: [['q', 'ret'], ['kb', 'ret'], ['ret', 'gen', 'passages'], ['gen', 'ver', 'claims'], ['ver', 'ok', 'pass'], ['ver', 'no', 'fail']],
      groups: [{ label: 'Your backend', ids: ['ret', 'kb'] }] },
    { type: 'seq', title: 'Request flow with a failed claim', actors: ['App', 'Retriever', 'LLM', 'Verifier'], caption: 'One bounded repair attempt, then abstain. Unbounded "try again" loops cost money and eventually let a bad answer through.',
      msgs: [['App', 'Retriever', 'question'], ['Retriever', 'App', 'passages + ids', 'dashed'], ['App', 'LLM', 'question + documents'], ['LLM', 'App', 'answer + citations', 'dashed'], ['App', 'Verifier', 'check each claim'], ['Verifier', 'App', '1 claim unsupported', 'dashed'], ['App', 'LLM', 'revise: remove or cite it'], ['LLM', 'App', 'revised answer', 'dashed'], ['App', 'Verifier', 're-check once'], ['Verifier', 'App', 'pass, else abstain', 'dashed']] },
  ],
  steps: [
    '<b>Build the eval set first</b>, including questions your sources cannot answer.',
    '<b>Ground:</b> retrieve or query the facts and pass them with stable ids and versions.',
    '<b>Constrain the contract:</b> answer only from sources, cite them, and give an explicit way to say "not stated".',
    '<b>Verify deterministically:</b> cited ids, quoted spans, numbers and names.',
    '<b>Add an entailment judge</b> for claims that string checks cannot settle.',
    '<b>Decide the failure behaviour</b> (one repair, abstain, human queue) and show users the evidence.',
    '<b>Sample production traffic</b> for human review and feed failures back into the eval set.',
  ],
  code: [
    { title: 'Deterministic quote and number checks', file: 'groundedness.py', desc: 'Catches invented quotes and changed numbers. Note the last row: a real quote passes although the comparison with rivals is unsupported, so an entailment check is still needed.', src: { python: String.raw`# groundedness.py - verify that every claim is backed by a real quote (pure Python)
import re
import unicodedata

NUMBER = re.compile(r"\d+(?:\.\d+)?")


def norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).lower().split())


def check_claim(claim: dict, sources: dict[str, str]) -> str:
    src = sources.get(claim["source_id"])
    if src is None:
        return "unknown_source"
    quote = norm(claim["quote"])
    if len(quote) < 12:
        return "quote_too_short"
    if quote not in norm(src):
        return "quote_not_found"
    extra = set(NUMBER.findall(claim["text"])) - set(NUMBER.findall(quote))
    if extra:
        return f"unsupported_number {sorted(extra)}"
    return "quote_verified"


def verify(claims: list[dict], sources: dict[str, str]) -> tuple[bool, list]:
    results = [(c["text"], check_claim(c, sources)) for c in claims]
    ok = bool(results) and all(v == "quote_verified" for _, v in results)
    return ok, results


if __name__ == "__main__":
    sources = {"s1": "Orbit Labs released the Nimbus-3 sensor in March 2024. It weighs 48 grams "
                     "and its battery lasts 14 days per charge. It is priced at 129 euros."}
    claims = [
        {"text": "Battery lasts 14 days.", "source_id": "s1", "quote": "battery lasts 14 days per charge"},
        {"text": "It costs 149 dollars.", "source_id": "s1", "quote": "priced at 129 euros"},
        {"text": "It supports Wi-Fi.", "source_id": "s1", "quote": "supports Wi-Fi and Bluetooth"},
        {"text": "It is lighter than rivals.", "source_id": "s1", "quote": "It weighs 48 grams"},
    ]
    ok, results = verify(claims, sources)
    for text, verdict in results:
        print(f"{verdict:28s} {text}")
    print("release answer:", ok)` + '\n\n# Output:\n# quote_verified               Battery lasts 14 days.\n# unsupported_number [\'149\']   It costs 149 dollars.\n# quote_not_found              It supports Wi-Fi.\n# quote_verified               It is lighter than rivals.\n# release answer: False' },
      explain: [['8-9', 'Normalise Unicode, case and whitespace before comparing.'], ['16-20', 'A very short "quote" like <code>the</code> proves nothing; the span must really occur in the named source.'], ['21-23', 'Every number in the claim must appear in the quoted evidence.'], ['28-29', '<b>All</b> claims must pass, and an empty claim list does not count as success.']] },
    { title: 'Grounded Q&A with Claude citations', file: 'grounded_qa.py', desc: 'The API returns cited spans tied to your documents. Not executed here (needs credentials).', src: { python: String.raw`# grounded_qa.py - answer only from documents, with API citations (pip install anthropic)
import os
import anthropic

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-sonnet-5-5")
SYSTEM = ("Answer only from the provided documents. If they do not contain the answer, "
          "reply exactly NOT_STATED. Do not fill gaps from general knowledge.")


def answer(question: str, docs: list[tuple[str, str]]) -> dict:
    blocks = [{"type": "document", "title": title, "citations": {"enabled": True},
               "source": {"type": "text", "media_type": "text/plain", "data": text}}
              for title, text in docs]
    r = client.beta.messages.create(
        model=MODEL, max_tokens=16000, system=SYSTEM,
        messages=[{"role": "user", "content": [*blocks, {"type": "text", "text": question}]}],
        betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    if r.stop_reason != "end_turn":
        raise RuntimeError(f"no complete answer: {r.stop_reason}")
    text, cites = "", []
    for block in r.content:
        if block.type != "text":
            continue
        text += block.text
        for c in block.citations or []:
            cites.append({"claim": block.text, "quote": c.cited_text, "doc": c.document_title})
    if "NOT_STATED" in text:
        status = "abstained"
    elif not cites:
        status = "uncited"                      # do not show as verified: block or escalate
    else:
        status = "cited"
    return {"status": status, "answer": text.strip(), "citations": cites}


if __name__ == "__main__":
    doc = ("Nimbus-3 spec", "Nimbus-3 battery lasts 14 days per charge. Supports Bluetooth 5.3.")
    print(answer("How long does the battery last?", [doc]))
    print(answer("Does it support Wi-Fi?", [doc]))` },
      explain: [['7-8', 'An explicit abstention token that code can detect.'], ['12-14', 'Each source is a document block with citations enabled.'], ['15-20', 'Safety declines are handled by server-side fallback; anything but a normal finish is an error.'], ['22-27', 'The reply is split into text blocks, some carrying citations with the exact source text.'], ['28-33', 'Uncited prose is not treated as verified. A citation proves the source says something, not that the sentence follows from it.']] },
    { title: 'Uncertainty signals', file: 'uncertainty.py', desc: 'Weakest-token confidence and agreement across samples, shown on illustrative numbers.', src: { python: ["# uncertainty.py - two cheap warning signals (pure Python)",
"import math",
"import re",
"from collections import Counter",
"from typing import Callable",
"",
"",
"def span_confidence(tokens: list[tuple[str, float]]) -> dict:",
"    \"\"\"tokens: (text, logprob) pairs, e.g. from vLLM `logprobs` or HF transition scores.\"\"\"",
"    mean = sum(lp for _, lp in tokens) / len(tokens)",
"    weakest = min(tokens, key=lambda t: t[1])",
"    return {\"geo_mean_p\": round(math.exp(mean), 2),",
"            \"min_p\": round(math.exp(weakest[1]), 2), \"weakest\": weakest[0]}",
"",
"",
"def canonical(answer: str) -> str:",
"    return \" \".join(w for w in re.findall(r\"[a-z0-9]+\", answer.lower()) if w not in {\"the\", \"a\", \"in\"})",
"",
"",
"def self_consistency(sample: Callable[[str], str], question: str, n: int = 5, need: float = 0.8) -> dict:",
"    votes = Counter(canonical(sample(question)) for _ in range(n))   # sample() must be stochastic",
"    best, count = votes.most_common(1)[0]",
"    return {\"answer\": best if count / n >= need else None, \"agreement\": count / n, \"distinct\": len(votes)}",
"",
"",
"if __name__ == \"__main__\":",
"    cite = [(\"Smith\", math.log(.31)), (\",\", math.log(.97)), (\" 2019\", math.log(.12))]",
"    print(span_confidence(cite))",
"    stable = iter([\"Canberra.\", \"canberra\", \"Canberra\", \"The Canberra\", \"Canberra!\"])",
"    shaky = iter([\"2017\", \"2019\", \"2018\", \"2019\", \"2021\"])",
"    print(self_consistency(lambda q: next(stable), \"Capital of Australia?\"))",
"    print(self_consistency(lambda q: next(shaky), \"Year of the Smith paper?\"))"].join(String.fromCharCode(10)) + '\n\n# Output:\n# {\'geo_mean_p\': 0.33, \'min_p\': 0.12, \'weakest\': \' 2019\'}\n# {\'answer\': \'canberra\', \'agreement\': 1.0, \'distinct\': 1}\n# {\'answer\': None, \'agreement\': 0.4, \'distinct\': 4}' },
      explain: [['10-13', 'The geometric mean summarises the span; the minimum points at the shaky token.'], ['16-17', 'Normalise before voting so formatting differences do not look like disagreement.'], ['21-23', 'Return no answer when samples disagree.'], ['29-32', 'A stable fact agrees with itself; an invented one scatters.']] },
  ],
  pitfalls: [
    ['Trusting citations because they look right', 'A free-text "[3]" can point to nothing or to an unrelated passage. Validate ids against what you actually sent and check the span.'],
    ['Blaming the model for retrieval misses', 'If the answer was never retrieved, prompt tweaks cannot help. Track retrieval recall separately from answer faithfulness.'],
    ['Asking the same model "are you sure?"', 'It often flips correct answers or confidently defends wrong ones. Verify against evidence, tools or an independent judge.'],
    ['Stale or conflicting sources', 'A perfectly faithful answer quoting last year\'s policy is still wrong. Version documents, filter by validity date and surface conflicts.'],
    ['Invented identifiers acted upon', 'Package names, URLs, order ids or case numbers that were made up can be registered by attackers or cause wrong writes. Look them up before use.'],
  ],
  prod: [
    'Every answer logged with source ids, versions and verification verdicts',
    'Eval set with answerable and unanswerable questions, run on each prompt or model change',
    'Groundedness, abstention rate and coverage tracked together',
    'Bounded repair loop with a defined abstain or human-review path',
    'Identifiers and references validated against real systems before any action',
    'Users can open the cited evidence and report a wrong answer',
  ],
  debug: { title: 'Find the bug: the checker that approves fabrications', desc: 'Reviewers found answers with invented claims that the groundedness gate had approved. Click the wrong line.', lang: 'python', src: String.raw`def is_grounded(answer: dict, sources: dict[str, str]) -> bool:
    """answer = {"claims": [{"source_id": "...", "quote": "..."}, ...]}"""
    claims = answer.get("claims", [])
    if not claims:
        return False
    checks = []
    for c in claims:
        source = " ".join(sources.get(c["source_id"], "").split()).lower()
        quote = " ".join(c["quote"].split()).lower()
        found = len(quote) >= 12 and quote in source
        checks.append(found)
    return any(checks)`, bad: 12,
    why: '<code>any(checks)</code> passes an answer if a <b>single</b> claim has a real quote. Groundedness requires <code>all(checks)</code>.', hint: 'Imagine five claims, one genuine and four invented. What does the function return?' },
});

LML.addImpl('reasoning', {
  deep: `<p><b>What the API gives you.</b> On current Claude models, thinking is <b>adaptive</b>: the model decides how much to reason, and you steer depth with <code>output_config.effort</code>. Older fixed token budgets for thinking are not accepted on current models. Thinking is billed as output tokens even when the text is hidden; <code>display: "summarized"</code> returns a readable summary, not the raw chain. <code>max_tokens</code> caps thinking and answer together. In multi-turn or tool-use conversations, return thinking blocks unchanged.</p>
<p><b>Training, briefly.</b> Reasoning models are shaped with RL where a program can score the result: sample several solutions, reward the ones that pass, and update. Longer chains are not the goal; they appear because checking and backtracking raise the pass rate. Written reasoning is also not a guaranteed faithful account of why the answer was produced, so do not use it as an audit proof.</p>
<p><b>Voting maths.</b> With independent chains that are each correct with probability p and errors split over W wrong answers, plurality accuracy rises with k when correct is the most likely single outcome. With one shared wrong answer and p &lt; 0.5, voting makes things <i>worse</i>. Real chains share a model and a prompt, so errors are correlated and gains are smaller than the independent model predicts.</p>
<p><b>Verification.</b> The lever depends on the verifier. Tests, type checkers, constraint solvers and recomputation are strong. A model grading itself is weak and tends to approve. False rejections matter too: they burn budget and can push a right answer toward a wrong one.</p>
<p><b>Budgets and routing.</b> Treat reasoning like any expensive downstream dependency: a per-request limit on tokens, attempts and wall-clock time; streaming to avoid timeouts; escalation from low effort to high only when a check fails; and a defined answer when the budget is exhausted. Measure cost per <i>solved</i> task, not per call.</p>`,
  diagrams: [
    { type: 'flow', title: 'Escalating compute only when checks fail', caption: 'Most requests finish on the cheap path. The verifier, not the model\'s own confidence, decides whether to spend more.',
      cols: [
        [{ id: 'task', label: 'Task', sub: 'with a checkable result', kind: 'user' }],
        [{ id: 'low', label: 'Fast attempt', sub: 'low effort, 1 sample', kind: 'model' }],
        [{ id: 'ver', label: 'Verifier', sub: 'tests, rules, recompute', kind: 'service' }],
        [{ id: 'high', label: 'Deeper attempt', sub: 'high effort + feedback', kind: 'model' }, { id: 'vote', label: 'k samples + vote', sub: 'when no hard verifier', kind: 'worker' }],
        [{ id: 'done', label: 'Result', sub: 'answer or "unresolved"', kind: 'user' }, { id: 'budget', label: 'Budget ledger', sub: 'tokens, attempts, time', kind: 'store' }],
      ],
      edges: [['task', 'low'], ['low', 'ver'], ['ver', 'high', 'fail'], ['ver', 'vote'], ['high', 'done'], ['vote', 'done'], ['high', 'budget', '', 'dashed']] },
    { type: 'seq', title: 'Verify-and-retry loop', actors: ['Orchestrator', 'Reasoning LLM', 'Sandbox'], caption: 'Feedback from a real execution is what makes a retry worth paying for. Retrying with the same input is only resampling.',
      msgs: [['Orchestrator', 'Reasoning LLM', 'task + effort'], ['Reasoning LLM', 'Orchestrator', 'thinking + candidate', 'dashed'], ['Orchestrator', 'Sandbox', 'run tests'], ['Sandbox', 'Orchestrator', 'failure output', 'dashed'], ['Orchestrator', 'Orchestrator', 'check budget left'], ['Orchestrator', 'Reasoning LLM', 'task + failure output'], ['Reasoning LLM', 'Orchestrator', 'new candidate', 'dashed'], ['Orchestrator', 'Sandbox', 'run tests'], ['Sandbox', 'Orchestrator', 'all pass', 'dashed']] },
  ],
  steps: [
    '<b>Define "correct" in code</b> wherever possible: tests, schema plus business rules, recomputation.',
    '<b>Measure a baseline</b> at low effort on a task set, with cost and latency.',
    '<b>Sweep effort</b> and keep the cheapest level that meets the quality target.',
    '<b>Add verify-and-retry</b> with concrete failure feedback and a hard attempt limit.',
    '<b>Use self-consistency</b> only where answers can be normalised and compared, and stop early on a majority.',
    '<b>Enforce a budget</b> per request and per user, and return an explicit unresolved result when it runs out.',
  ],
  code: [
    { title: 'Check the compute-for-accuracy arithmetic', file: 'compute_vs_accuracy.py', desc: 'An independent NumPy version of the lesson\'s illustrative model. Assumes independent errors and a verifier that never rejects a good step.', src: { python: String.raw`# compute_vs_accuracy.py - check the arithmetic behind test-time compute (NumPy)
import numpy as np


def chain(n_steps: int, s: float, catch: float = 0.0, retries: int = 0) -> tuple[float, float]:
    """-> (P(chain correct), expected attempts per step) with a verifier that never rejects good steps."""
    again = (1 - s) * catch                               # step was wrong AND the verifier noticed
    attempts = sum(again**i for i in range(retries + 1))
    return (s * attempts) ** n_steps, attempts


def vote(p: float, k: int, wrong: int = 3, trials: int = 200_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    probs = [p] + [(1 - p) / wrong] * wrong               # column 0 = the correct answer
    counts = rng.multinomial(k, probs, size=trials)
    winner = (counts + 0.5 * rng.random(counts.shape)).argmax(axis=1)   # random tie-break
    return float((winner == 0).mean())


if __name__ == "__main__":
    plain, _ = chain(8, 0.95)
    checked, attempts = chain(8, 0.95, catch=0.6, retries=1)
    cost = 1.5 * attempts                                 # each verified attempt costs 1.5x
    print(f"plain chain      {plain:.3f}  cost 1.0x")
    print(f"verified chain   {checked:.3f}  cost {cost:.2f}x")
    for k in (1, 3, 5, 9):
        print(f"k={k}: vote only {vote(plain, k):.3f} ({k:.1f}x) | "
              f"verify+vote {vote(checked, k):.3f} ({k * cost:.1f}x)")
    print(f"k=5, all wrong chains agree: {vote(plain, 5, wrong=1):.3f}; weak model p=0.4: {vote(0.4, 5, wrong=1):.3f}")` + '\n\n# Output:\n# plain chain      0.663  cost 1.0x\n# verified chain   0.840  cost 1.54x\n# k=1: vote only 0.665 (1.0x) | verify+vote 0.841 (1.5x)\n# k=3: vote only 0.786 (3.0x) | verify+vote 0.946 (4.6x)\n# k=5: vote only 0.879 (5.0x) | verify+vote 0.984 (7.7x)\n# k=9: vote only 0.963 (9.0x) | verify+vote 0.999 (13.9x)\n# k=5, all wrong chains agree: 0.788; weak model p=0.4: 0.317' },
      explain: [['7-9', 'A step is retried only when it was wrong and the verifier noticed; the geometric series sums those paths.'], ['14-17', 'Sample k votes per trial and take the plurality with random tie-breaks.'], ['21-23', 'Cost here is an upper bound that assumes every step is attempted.'], ['29', 'Correlated errors reduce the gain; below 50% with one shared wrong answer, voting hurts.']] },
    { title: 'Adaptive thinking with Claude', file: 'think.py', desc: 'Effort sweep with streaming. Not executed here (needs credentials).', src: { python: String.raw`# think.py - adaptive thinking and effort control with Claude (pip install anthropic)
import os
import time
import anthropic

client = anthropic.Anthropic()
MODEL = os.environ.get("MODEL", "claude-sonnet-5-5")


def solve(problem: str, effort: str = "high", max_tokens: int = 32_000):
    with client.beta.messages.stream(                       # stream: long thinking, no HTTP timeout
        model=MODEL,
        max_tokens=max_tokens,                              # hard cap: thinking + answer
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": effort},                   # low | medium | high | xhigh | max
        messages=[{"role": "user", "content": problem}],
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    ) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError("request declined")
    if msg.stop_reason == "max_tokens":
        raise RuntimeError("cut off: raise max_tokens or lower effort")
    summary = "".join(b.thinking for b in msg.content if b.type == "thinking")
    answer = "".join(b.text for b in msg.content if b.type == "text")
    return answer, summary, msg.usage


if __name__ == "__main__":
    q = ("A job takes 6 workers 10 days. After 4 days, 2 workers leave. "
         "How many days does the whole job take? End with the number.")
    for effort in ("low", "medium", "high"):                # measure, do not guess
        start = time.perf_counter()
        answer, _, usage = solve(q, effort)
        print(f"{effort:6s} out={usage.output_tokens} {time.perf_counter() - start:.1f}s  {answer[-60:]!r}")` },
      explain: [['11-19', 'Adaptive thinking with a summarised display; effort is the depth control and <code>max_tokens</code> the hard ceiling.'], ['20', 'The final accumulated message, without handling individual events.'], ['21-24', 'A declined or cut-off response is not an answer.'], ['25-26', 'Thinking and text arrive as different block types.'], ['33-36', 'Compare effort levels on your own tasks, recording output tokens and latency.']] },
    { title: 'Budgeted verification and voting', file: 'vote_and_verify.py', desc: 'Model-independent control logic, exercised with scripted answers.', src: { python: String.raw`# vote_and_verify.py - budgeted verify/retry and self-consistency (pure Python)
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable

Generate = Callable[[str], tuple[str, int]]            # prompt -> (answer, tokens used)


@dataclass
class Budget:
    max_tokens: int
    used: int = 0

    def ok(self) -> bool:
        return self.used < self.max_tokens


def verified(generate: Generate, check, prompt: str, budget: Budget, max_attempts: int = 3):
    feedback = ""
    for _ in range(max_attempts):                      # bounded twice: attempts AND tokens
        if not budget.ok():
            break
        answer, used = generate(prompt + feedback)
        budget.used += used
        passed, why = check(answer)
        if passed:
            return answer
        feedback = f"\n\nA previous attempt was rejected: {why}. Fix that."
    return None                                        # caller escalates or says "unsure"


def final_number(answer: str) -> str | None:
    found = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
    return f"{float(found[-1]):g}" if found else None


def self_consistent(generate: Generate, prompt: str, budget: Budget, k: int = 5):
    votes: Counter = Counter()
    for _ in range(k):
        if not budget.ok():
            break
        answer, used = generate(prompt)
        budget.used += used
        if (n := final_number(answer)) is not None:
            votes[n] += 1
        if votes and max(votes.values()) > k // 2:     # majority reached: stop paying
            break
    if not votes:
        return None, 0.0
    best, count = votes.most_common(1)[0]
    return best, count / sum(votes.values())


if __name__ == "__main__":
    script = iter(["so 13 days", "I get 14.0", "answer: 13", "13.0 days", "15"])
    b = Budget(5000)
    print(self_consistent(lambda p: (next(script), 700), "q", b), "tokens:", b.used)
    tries = iter(["12", "13"])
    check = lambda a: (a == "13", "worker-days do not add up to 60")
    b = Budget(5000)
    print(verified(lambda p: (next(tries), 900), check, "q", b), "tokens:", b.used)` + '\n\n# Output:\n# (\'13\', 0.75) tokens: 2800\n# 13 tokens: 1800' },
      explain: [['10-16', 'A shared ledger. It is checked before each call, so the last call can overshoot: also cap <code>max_tokens</code>.'], ['21-30', 'Bounded retries that feed the failure reason back; <code>None</code> means unresolved.'], ['33-35', 'Normalise to a canonical number so "13", "13.0 days" and "answer: 13" vote together.'], ['47-48', 'Stop sampling once a majority of k is reached.']] },
  ],
  pitfalls: [
    ['Voting on raw strings', 'Differently phrased identical answers split the vote. Extract and normalise the final answer, or ask for it in a structured field.'],
    ['Weak verifiers', 'A judge that shares the generator\'s blind spots approves the same mistake. Prefer executable checks and measure the verifier\'s own false accept and reject rates.'],
    ['Thinking eats the output limit', 'A low <code>max_tokens</code> can be consumed by reasoning, leaving a truncated or empty answer. Check the stop reason and budget for both.'],
    ['Paying for reasoning everywhere', 'Extraction, classification and lookups gain little and get slower and dearer. Route by task type and escalate on failure.'],
    ['Timeouts and retry storms', 'Long reasoning calls exceed ordinary HTTP timeouts, and client retries multiply cost. Stream, set deadlines, and run long jobs through a queue with idempotency keys.'],
  ],
  prod: [
    'Per-request caps on tokens, attempts and wall-clock time, enforced in code',
    'Effort level chosen from a measured sweep and logged with each call',
    'Streaming or async job execution for long requests',
    'Stop reason handled, including refusal and truncation',
    'Cost per solved task and verifier pass rate on dashboards',
    'An explicit "could not solve" path that callers must handle',
  ],
  debug: { title: 'Find the bug: the bill that ran all night', desc: 'This verify-and-retry helper occasionally runs for hours on one impossible request. Click the wrong line.', lang: 'python', src: String.raw`def solve_with_retries(generate, verify, problem: str, max_attempts: int = 4):
    """Regenerate until the verifier accepts the answer."""
    answer = generate(problem)
    passed, why = verify(answer)
    attempts = 1
    while not passed:
        feedback = f"Previous answer was rejected: {why}"
        answer = generate(problem + "\n" + feedback)
        passed, why = verify(answer)
        attempts += 1
    return answer, passed, attempts`, bad: 6,
    why: 'The loop ignores <code>max_attempts</code>. Use <code>while not passed and attempts &lt; max_attempts:</code> and let the caller handle <code>passed == False</code>.', hint: 'Which parameter is accepted but never used?' },
});
})();
