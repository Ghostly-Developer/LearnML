/* Module 2 implementation layer: neural nets, embeddings, tokenization, attention, CNN/RNN. */
(function () {

LML.addImpl('neural-nets', {
  deep: "<p><b>Training is reverse-mode automatic differentiation.</b> The forward pass records a graph of operations and keeps the intermediate activations. The backward pass walks that graph from the loss to the inputs, multiplying each upstream gradient by the local derivative. For a linear layer <code>z = X·W + b</code>, that gives <code>dW = Xᵀ·dz</code>, <code>db = Σ dz</code> and <code>dX = dz·Wᵀ</code>. One backward pass yields the gradient of <i>every</i> parameter for roughly 1-3× the compute of the forward pass, whereas finite differences would need two forward passes <i>per weight</i>.</p><p><b>Cost model.</b> A dense layer with <code>n_in × n_out</code> weights costs about that many multiply-adds per example. Inference memory is mostly weights. Training memory is weights + gradients + optimiser state (Adam keeps two extra tensors per weight) + saved activations, which grow with batch size. An fp32 model with 10M parameters is 40 MB of weights and about 160 MB while training with Adam, before activations. <b>Gradient checkpointing</b> trades recomputation for activation memory; <b>mixed precision</b> (bf16/fp16 for the maths) shrinks activations and speeds up matmuls.</p><p><b>Why initialisation and normalisation matter.</b> Each layer multiplies the variance of its input by a factor; compounded over dozens of layers, activations and gradients explode or vanish. Xavier/Glorot (variance <code>2/(n_in+n_out)</code>) suits tanh, He (<code>2/n_in</code>) suits ReLU. <b>BatchNorm</b> normalises each feature across the batch and keeps running statistics, so it behaves differently in train and eval mode and degrades with tiny batches. <b>LayerNorm/RMSNorm</b> normalise across features of one example, with no batch dependence, which is why transformers use them. <b>Dropout</b> zeroes random activations during training only, scaling the survivors by <code>1/(1−p)</code>.</p><p><b>Optimisers.</b> <b>AdamW</b> applies weight decay directly to the weights instead of mixing it into the gradient that Adam rescales; it is the usual default. Clipping the global gradient norm bounds the damage of one pathological batch.</p>",
  diagrams: [
    {
      type: "flow",
      title: "Training job architecture",
      caption: "Data flows left to right; the dashed return edge is the weight update. Validation and checkpoints sit outside the gradient path: they read the model but never train on it.",
      cols: [
        [
          { id: "ds", label: "Dataset", sub: "train / val split", kind: "store" }
        ],
        [
          { id: "dl", label: "DataLoader", sub: "shuffle, batch, collate", kind: "worker" }
        ],
        [
          { id: "ev", label: "Eval loop", sub: "eval mode, no_grad", kind: "service" },
          { id: "m", label: "Model (nn.Module)", sub: "forward → logits", kind: "model" }
        ],
        [
          { id: "ck", label: "Checkpoint store", sub: "weights + optimiser state", kind: "store" },
          { id: "l", label: "Loss", sub: "cross-entropy on logits", kind: "service" }
        ],
        [
          { id: "o", label: "Autograd + AdamW", sub: "backward, clip, step", kind: "service" }
        ]
      ],
      edges: [
        ["ds", "dl", "rows"],
        ["dl", "ev", "val batches"],
        ["dl", "m", "train batches"],
        ["ev", "ck", "save if best"],
        ["m", "l", "logits"],
        ["l", "o", "scalar loss"],
        ["o", "m", "weight update", "dashed"]
      ]
    },
    {
      type: "seq",
      title: "One optimisation step",
      actors: ["Train loop", "Model", "Autograd", "Optimizer"],
      msgs: [
        ["Train loop", "Model", "forward(batch)"],
        ["Model", "Autograd", "record ops, save activations"],
        ["Model", "Train loop", "logits", "dashed"],
        ["Train loop", "Train loop", "loss = cross_entropy"],
        ["Train loop", "Optimizer", "zero_grad()"],
        ["Train loop", "Autograd", "loss.backward()"],
        ["Autograd", "Model", "accumulate into p.grad", "dashed"],
        ["Train loop", "Model", "clip_grad_norm_(1.0)"],
        ["Train loop", "Optimizer", "step()"],
        ["Optimizer", "Model", "update p in place"],
        ["Train loop", "Optimizer", "Gradients ADD UP until zeroed", "note"]
      ]
    }
  ],
  steps: [
    "Fix seeds and split data into train, validation and test <b>before</b> computing any statistics from it.",
    "Write forward, loss and backward in NumPy for a tiny network and verify the gradients with finite differences.",
    "Port to <code>nn.Module</code>; keep the output as raw logits and let the loss apply softmax/sigmoid.",
    "Sanity check: the model must be able to overfit a single batch to near-zero loss. If it cannot, the bug is in the code, not the hyperparameters.",
    "Add the full loop: mini-batches, AdamW, a learning-rate schedule, gradient clipping and an eval pass in <code>eval()</code> + <code>no_grad()</code>.",
    "Checkpoint model, optimiser, scheduler and epoch together so a killed job resumes exactly; ship the weights with the preprocessing config."
  ],
  code: [
    {
      title: "A 2-layer network with hand-written backprop",
      file: "mlp_numpy.py",
      desc: "NumPy only. Solves XOR, which no linear model can. The last line printed by <code>python mlp_numpy.py</code> is <code>epoch 500  loss 0.0504  acc 0.988</code>.",
      src: [
        "import numpy as np",
        "",
        "def make_xor(n: int, rng: np.random.Generator):",
        "    \"\"\"Label is 1 when both coordinates share a sign: not linearly separable.\"\"\"",
        "    X = rng.normal(size=(n, 2))",
        "    y = (X[:, 0] * X[:, 1] > 0).astype(np.float64)[:, None]",
        "    return X, y",
        "",
        "def init(n_in: int, n_hidden: int, rng: np.random.Generator) -> dict:",
        "    # He init for ReLU keeps activation variance roughly constant across layers",
        "    return {",
        "        \"W1\": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)), \"b1\": np.zeros(n_hidden),",
        "        \"W2\": rng.normal(0, np.sqrt(1 / n_hidden), (n_hidden, 1)), \"b2\": np.zeros(1),",
        "    }",
        "",
        "def forward(p: dict, X: np.ndarray):",
        "    z1 = X @ p[\"W1\"] + p[\"b1\"]",
        "    a1 = np.maximum(z1, 0)                       # ReLU",
        "    z2 = a1 @ p[\"W2\"] + p[\"b2\"]",
        "    return z1, a1, 1 / (1 + np.exp(-z2))         # sigmoid -> probability",
        "",
        "def loss_and_grads(p: dict, X: np.ndarray, y: np.ndarray):",
        "    z1, a1, prob = forward(p, X)",
        "    n, eps = len(X), 1e-12",
        "    loss = -np.mean(y * np.log(prob + eps) + (1 - y) * np.log(1 - prob + eps))",
        "    dz2 = (prob - y) / n                         # sigmoid + BCE collapse to (p - y)",
        "    g = {\"W2\": a1.T @ dz2, \"b2\": dz2.sum(0)}",
        "    dz1 = (dz2 @ p[\"W2\"].T) * (z1 > 0)           # chain rule through the ReLU gate",
        "    g[\"W1\"], g[\"b1\"] = X.T @ dz1, dz1.sum(0)",
        "    return loss, g",
        "",
        "if __name__ == \"__main__\":",
        "    rng = np.random.default_rng(0)",
        "    X, y = make_xor(400, rng)",
        "    p = init(2, 16, rng)",
        "    for epoch in range(1, 501):",
        "        loss, g = loss_and_grads(p, X, y)",
        "        for k in p:",
        "            p[k] -= 0.5 * g[k]                   # plain full-batch gradient descent",
        "        if epoch % 100 == 0:",
        "            acc = ((forward(p, X)[2] > 0.5) == y).mean()",
        "            print(f\"epoch {epoch:3d}  loss {loss:.4f}  acc {acc:.3f}\")"
      ].join('\n'),
      explain: [
        ["3-7", "Synthetic XOR data with targets shaped (n, 1) to match the output column."],
        ["9-14", "He-initialised weights. Zero initialisation would make every hidden neuron identical forever."],
        ["16-20", "Forward pass; returns the intermediates because backprop needs them."],
        ["25-26", "Binary cross-entropy, and its gradient with respect to the output logit, averaged over the batch."],
        ["27-29", "Chain rule, layer by layer, backwards. Each gradient has the same shape as its parameter."],
        ["36-42", "Full-batch gradient descent."]
      ]
    },
    {
      title: "Gradient check as a unit test",
      file: "test_mlp_grad.py",
      desc: "The cheapest way to catch a wrong derivative. Run with <code>pytest test_mlp_grad.py</code>.",
      src: [
        "import numpy as np",
        "from mlp_numpy import init, loss_and_grads, make_xor",
        "",
        "def test_backprop_matches_finite_differences():",
        "    rng = np.random.default_rng(1)",
        "    X, y = make_xor(32, rng)",
        "    p = init(2, 5, rng)",
        "    _, analytic = loss_and_grads(p, X, y)",
        "    h = 1e-6",
        "    for name, w in p.items():",
        "        for idx in np.ndindex(w.shape):",
        "            old = w[idx]",
        "            w[idx] = old + h; plus, _ = loss_and_grads(p, X, y)",
        "            w[idx] = old - h; minus, _ = loss_and_grads(p, X, y)",
        "            w[idx] = old",
        "            numeric = (plus - minus) / (2 * h)",
        "            denom = max(1e-8, abs(numeric) + abs(analytic[name][idx]))",
        "            assert abs(numeric - analytic[name][idx]) / denom < 1e-5, (name, idx)"
      ].join('\n'),
      explain: [
        ["5-9", "A small network and batch, so that perturbing every single weight stays fast."],
        ["11-16", "Central difference: nudge one weight up and down and measure the change in loss. Use float64."],
        ["17-18", "Compare with <i>relative</i> error; an absolute tolerance hides mistakes in small gradients."]
      ]
    },
    {
      title: "The same task as a PyTorch training job",
      file: "train_torch.py",
      desc: "Mini-batches, AdamW, schedule, clipping, evaluation and a saved checkpoint. On CPU with torch 2.15 and this seed, the last line was <code>epoch 30  val loss 0.0612  val acc 0.995</code> (exact digits vary by version and device).",
      src: [
        "import torch",
        "from torch import nn",
        "from torch.utils.data import DataLoader, TensorDataset, random_split",
        "",
        "torch.manual_seed(0)",
        "device = \"cuda\" if torch.cuda.is_available() else \"cpu\"",
        "",
        "# Same XOR task as the NumPy version",
        "X = torch.randn(2000, 2)",
        "y = ((X[:, 0] * X[:, 1]) > 0).long()",
        "train_ds, val_ds = random_split(TensorDataset(X, y), [1600, 400])",
        "train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)",
        "val_dl = DataLoader(val_ds, batch_size=256)",
        "",
        "class MLP(nn.Module):",
        "    def __init__(self, d_in: int = 2, d_hidden: int = 32, n_classes: int = 2, p_drop: float = 0.1):",
        "        super().__init__()",
        "        self.net = nn.Sequential(",
        "            nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Dropout(p_drop),",
        "            nn.Linear(d_hidden, d_hidden), nn.ReLU(), nn.Dropout(p_drop),",
        "            nn.Linear(d_hidden, n_classes),            # raw logits: no softmax here",
        "        )",
        "",
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:",
        "        return self.net(x)",
        "",
        "@torch.no_grad()",
        "def evaluate(model: nn.Module, dl: DataLoader) -> tuple[float, float]:",
        "    model.eval()                                       # disables dropout, freezes batch-norm stats",
        "    total, correct, loss_sum = 0, 0, 0.0",
        "    for xb, yb in dl:",
        "        logits = model(xb.to(device))",
        "        loss_sum += nn.functional.cross_entropy(logits, yb.to(device), reduction=\"sum\").item()",
        "        correct += (logits.argmax(1).cpu() == yb).sum().item()",
        "        total += len(yb)",
        "    return loss_sum / total, correct / total",
        "",
        "model = MLP().to(device)",
        "opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)",
        "sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)",
        "",
        "for epoch in range(1, 31):",
        "    model.train()",
        "    for xb, yb in train_dl:",
        "        xb, yb = xb.to(device), yb.to(device)",
        "        loss = nn.functional.cross_entropy(model(xb), yb)   # takes logits, applies log-softmax itself",
        "        opt.zero_grad(set_to_none=True)",
        "        loss.backward()",
        "        nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
        "        opt.step()",
        "    sched.step()",
        "    if epoch % 10 == 0:",
        "        v_loss, v_acc = evaluate(model, val_dl)",
        "        print(f\"epoch {epoch:2d}  val loss {v_loss:.4f}  val acc {v_acc:.3f}\")",
        "",
        "torch.save(model.state_dict(), \"mlp.pt\")"
      ].join('\n'),
      explain: [
        ["9-13", "Data, a held-out split and loaders. Shuffle only the training set."],
        ["15-25", "The network returns logits."],
        ["27-36", "Evaluation: eval mode, no autograd graph, loss summed per example so the last short batch is weighted correctly."],
        ["38-40", "AdamW plus a cosine learning-rate schedule."],
        ["42-50", "The canonical step: forward, loss, zero, backward, clip, step."],
        ["56", "Save the <code>state_dict</code>, not the pickled module object."]
      ]
    }
  ],
  pitfalls: [
    [
      "Train/eval mode confusion",
      "Forgetting <code>model.eval()</code> at inference leaves dropout active (random outputs) and BatchNorm updating on live traffic. Forgetting <code>model.train()</code> after validation silently disables both. <code>torch.no_grad()</code> is a separate switch: you want both at inference."
    ],
    [
      "Silent broadcasting",
      "Predictions of shape <code>(n, 1)</code> minus targets of shape <code>(n,)</code> broadcast to <code>(n, n)</code>. The loss still decreases a bit and nothing crashes. Assert shapes at the loss boundary."
    ],
    [
      "Training/serving skew",
      "The service normalises inputs differently from the training job (other mean, other column order). Package preprocessing with the model and test one golden input end to end."
    ],
    [
      "NaN loss",
      "Usual causes: learning rate too high, <code>log(0)</code>, fp16 overflow, bad input rows. Use the logits-based losses, clip gradients, and fail the job on the first non-finite loss instead of training on garbage."
    ],
    [
      "Unsafe checkpoints",
      "A pickled checkpoint from an untrusted source can execute code when loaded. Keep <code>torch.load(..., weights_only=True)</code> or distribute weights as <code>safetensors</code>."
    ]
  ],
  prod: [
    "Beat a baseline first: logistic regression or gradient-boosted trees for tabular data.",
    "Log loss, validation metric, learning rate and gradient norm per step; alert on non-finite values.",
    "Record data snapshot, code commit, seed and library versions with every checkpoint.",
    "Make training resumable: preemptible GPUs <i>will</i> kill jobs. Write checkpoints atomically (temp file, then rename).",
    "Serve with <code>model.eval()</code> and <code>torch.inference_mode()</code>; micro-batch concurrent requests, because one matmul of 32 rows is far cheaper than 32 matmuls of one row.",
    "Validate input shape, dtype and range at the API boundary; a network returns a confident number for nonsense."
  ],
  debug: {
    title: "Find the bug: the loss that plateaus",
    desc: "This training loop runs without errors, but the loss falls very slowly and never gets close to zero, even on a tiny dataset. Click the faulty line.",
    lang: "python",
    src: [
      "import torch",
      "import torch.nn.functional as F",
      "",
      "def train_epoch(model, loader, opt, device):",
      "    model.train()",
      "    total = 0.0",
      "    for x, y in loader:",
      "        x, y = x.to(device), y.to(device)",
      "        loss = F.cross_entropy(F.softmax(model(x), dim=1), y)",
      "        opt.zero_grad(set_to_none=True)",
      "        loss.backward()",
      "        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
      "        opt.step()",
      "        total += loss.item() * len(y)",
      "    return total / len(loader.dataset)"
    ].join('\n'),
    bad: 9,
    why: "<code>F.cross_entropy</code> expects <b>raw logits</b> and applies log-softmax itself. Softmaxing first squeezes the inputs into [0, 1], so the second softmax is nearly flat, gradients are tiny, and with two classes the loss cannot fall below about 0.31. Pass <code>model(x)</code> directly.",
    hint: "What does the loss function expect as its first argument?"
  }
});

LML.addImpl('embeddings', {
  deep: "<p><b>What happens inside <code>encode()</code>.</b> The text is tokenized and run through a transformer encoder, producing one vector per token. A <b>pooling</b> step (usually the mean over non-padding tokens) collapses them into one vector, which is then L2-normalised. The model is trained <b>contrastively</b>: given matching pairs (question, answer passage), an InfoNCE loss pulls each pair together and pushes it away from the other items in the batch. So \"similar\" means \"similar in the way the training pairs were\". A model trained on web search may rank poorly on legal clauses or source code.</p><p><b>Truncation is silent.</b> Every model has a maximum input length; <code>all-MiniLM-L6-v2</code> truncates at 256 word pieces by default. Text beyond that does not affect the vector at all, which is the real reason for chunking.</p><p><b>Maths worth knowing.</b> For unit vectors, <code>‖a−b‖² = 2 − 2·cos(a,b)</code>, so cosine, dot product and Euclidean distance produce the <i>same ranking</i>. Raw float32 storage is <code>N × d × 4</code> bytes: 1M vectors at 1536 dims is about 6.1 GB before index overhead. Brute force costs <code>O(N·d)</code> per query and is exact; it is often fine up to the low hundreds of thousands of vectors. Beyond that, <b>approximate nearest neighbour</b> indexes such as HNSW (a layered proximity graph, roughly logarithmic search) trade a little recall for large speed-ups and extra RAM.</p><p><b>Shrinking vectors.</b> <b>Matryoshka</b>-trained models front-load information, so you can keep the first 256 of 1024 dims and re-normalise. On a model not trained that way, truncation just throws information away. Other levers: half precision (<code>halfvec</code> in pgvector), int8 or binary quantisation with a full-precision re-ranking pass over the top candidates.</p><p>Claude has no embeddings endpoint: run an open model locally (sentence-transformers) or use a hosted one such as Voyage AI or OpenAI.</p>",
  diagrams: [
    {
      type: "flow",
      title: "Semantic search: indexing and query paths",
      caption: "Both paths go through the <b>same</b> embedding model and revision. Indexing is an asynchronous, batched, idempotent job; querying is a latency-sensitive request.",
      cols: [
        [
          { id: "src", label: "Source documents", sub: "CMS, tickets, wiki", kind: "external" },
          { id: "cli", label: "Search client", sub: "query text", kind: "user" }
        ],
        [
          { id: "idx", label: "Indexer worker", sub: "chunk, hash, batch", kind: "worker" },
          { id: "emb", label: "Embedding model", sub: "pinned name + revision", kind: "model" },
          { id: "api", label: "Search API", sub: "authz, cache, threshold", kind: "service" }
        ],
        [
          { id: "db", label: "Postgres + pgvector", sub: "HNSW, cosine ops", kind: "store" }
        ]
      ],
      edges: [
        ["src", "idx", "changed docs"],
        ["cli", "api", "query"],
        ["idx", "emb"],
        ["api", "emb"],
        ["idx", "db", "upsert vectors"],
        ["api", "db", "top-k + filters"]
      ]
    },
    {
      type: "seq",
      title: "One search request",
      actors: ["Client", "Search API", "Embedder", "Postgres"],
      msgs: [
        ["Client", "Search API", "POST /search {q, k}"],
        ["Search API", "Search API", "check query cache"],
        ["Search API", "Embedder", "embed_query(q)"],
        ["Embedder", "Search API", "unit vector [384]", "dashed"],
        ["Search API", "Embedder", "Same model and revision as the index", "note"],
        ["Search API", "Postgres", "ORDER BY embedding <=> $1"],
        ["Postgres", "Search API", "k rows + similarity", "dashed"],
        ["Search API", "Search API", "drop weak matches"],
        ["Search API", "Client", "results with sources", "dashed"]
      ]
    }
  ],
  steps: [
    "Collect 30-100 real queries with the documents that <i>should</i> match. This is the eval set you will use to choose a model and a chunk size.",
    "Pick a model by measured recall@k on that set, then pin its name and revision.",
    "Build the indexer: chunk within the model's token limit, hash each chunk, embed only changed chunks in batches, normalise.",
    "Store vectors next to their text, source id, permissions and model tag.",
    "Start with exact search; add an HNSW index when latency demands it and measure its recall against the exact results.",
    "Expose search behind an API that applies access-control filters in the query, caches repeated query embeddings and logs scores.",
    "Plan the model upgrade path: add rows under a new model tag (or a new column), backfill, compare on the eval set, then switch reads."
  ],
  code: [
    {
      title: "Exact vector search in NumPy",
      file: "vecsearch.py",
      desc: "Random vectors with one planted neighbour. Verified output: <code>top ids: [1234, 5597, 6214] scores: [0.894, 0.264, 0.216]</code>, then <code>index size: 154 MB, flops/query: 77 M</code> and <code>float16 index: 76.8 MB</code>.",
      src: [
        "import numpy as np",
        "",
        "def normalize(x: np.ndarray) -> np.ndarray:",
        "    \"\"\"L2-normalise rows so that dot product == cosine similarity.\"\"\"",
        "    norms = np.linalg.norm(x, axis=-1, keepdims=True)",
        "    return x / np.maximum(norms, 1e-12)",
        "",
        "def top_k(index: np.ndarray, query: np.ndarray, k: int = 5):",
        "    \"\"\"Exact (brute-force) cosine search. index: (N, d) unit rows, query: (d,) unit.\"\"\"",
        "    scores = index @ query                              # one GEMV: N*d multiply-adds",
        "    part = np.argpartition(-scores, k)[:k]              # O(N) partial selection, not a full sort",
        "    order = part[np.argsort(-scores[part])]",
        "    return order, scores[order]",
        "",
        "def truncate(x: np.ndarray, dim: int) -> np.ndarray:",
        "    \"\"\"Matryoshka-style truncation: keep the first `dim` coords, then RE-normalise.\"\"\"",
        "    return normalize(x[..., :dim])",
        "",
        "if __name__ == \"__main__\":",
        "    rng = np.random.default_rng(42)",
        "    docs = normalize(rng.normal(size=(100_000, 384)).astype(np.float32))",
        "    query = normalize(docs[1234] + 0.5 * normalize(rng.normal(size=384)).astype(np.float32))",
        "",
        "    ids, sc = top_k(docs, query, k=3)",
        "    print(\"top ids:\", ids.tolist(), \"scores:\", [round(float(s), 3) for s in sc])",
        "",
        "    exact = np.argsort(-(docs @ query))[:3]             # full sort as a reference",
        "    assert ids.tolist() == exact.tolist()",
        "",
        "    # Cost model: 100k docs x 384 dims x 4 bytes",
        "    print(f\"index size: {docs.nbytes / 1e6:.0f} MB, flops/query: {2 * docs.size / 1e6:.0f} M\")",
        "    print(\"float16 index:\", docs.astype(np.float16).nbytes / 1e6, \"MB\")"
      ].join('\n'),
      explain: [
        ["3-6", "Normalise once, at write time. The <code>1e-12</code> floor avoids dividing a zero vector by zero."],
        ["8-13", "One matrix-vector product, then partial selection: only the top k get sorted."],
        ["15-17", "Truncating dimensions breaks unit length, so normalise again."],
        ["21-22", "The query is document 1234 plus noise, so we know the right answer."],
        ["27-28", "Keep a full-sort reference to test any faster search against."]
      ]
    },
    {
      title: "Embedding module (sentence-transformers)",
      file: "embedder.py",
      desc: "<code>pip install sentence-transformers</code>. Downloads a small 384-dimension model on first run.",
      src: [
        "from __future__ import annotations",
        "",
        "import os",
        "from functools import lru_cache",
        "",
        "import numpy as np",
        "from sentence_transformers import SentenceTransformer",
        "",
        "MODEL_NAME = os.getenv(\"EMBED_MODEL\", \"sentence-transformers/all-MiniLM-L6-v2\")  # 384 dims",
        "BATCH_SIZE = int(os.getenv(\"EMBED_BATCH\", \"64\"))",
        "",
        "@lru_cache(maxsize=1)",
        "def _model() -> SentenceTransformer:",
        "    # Loaded once per process; pin the revision in production so vectors never silently change.",
        "    return SentenceTransformer(MODEL_NAME, device=os.getenv(\"EMBED_DEVICE\", \"cpu\"))",
        "",
        "def embed(texts: list[str]) -> np.ndarray:",
        "    \"\"\"Return float32 unit vectors, shape (len(texts), dim).\"\"\"",
        "    if not texts:",
        "        return np.empty((0, _model().get_sentence_embedding_dimension()), dtype=np.float32)",
        "    vecs = _model().encode(",
        "        texts,",
        "        batch_size=BATCH_SIZE,            # sorted-by-length batching is done internally",
        "        normalize_embeddings=True,        # cosine == dot product from here on",
        "        convert_to_numpy=True,",
        "        show_progress_bar=False,",
        "    )",
        "    return vecs.astype(np.float32, copy=False)",
        "",
        "def embed_query(q: str) -> np.ndarray:",
        "    # Some models (E5, BGE, Nomic) need different prefixes for queries and documents.",
        "    # MiniLM does not; keep the hook so swapping models stays a one-file change.",
        "    return embed([q])[0]",
        "",
        "if __name__ == \"__main__\":",
        "    docs = [\"Reset your password from the login page.\", \"Invoices are emailed on the 1st.\", \"The cat sat on the mat.\"]",
        "    d = embed(docs)",
        "    q = embed_query(\"how do I change my password?\")",
        "    print(d.shape, float(np.linalg.norm(d[0])))   # 384 columns; norm ~1 (unit vectors)",
        "    print((d @ q).round(3))"
      ].join('\n'),
      explain: [
        ["9-10", "Model and batch size come from the environment."],
        ["12-15", "Load once per process: loading per request is the classic latency bug."],
        ["19-20", "Handle the empty batch with the right shape."],
        ["21-28", "Batched encoding with unit-length float32 output."],
        ["30-33", "A separate query function is the place for asymmetric prefixes."]
      ]
    },
    {
      title: "pgvector schema, index and query",
      file: "schema.sql",
      lang: "sql",
      desc: "Run with <code>psql -f schema.sql</code> on Postgres with the pgvector extension installed.",
      src: [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        "",
        "CREATE TABLE IF NOT EXISTS chunks (",
        "    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,",
        "    doc_id      text        NOT NULL,",
        "    chunk_no    int         NOT NULL,",
        "    content     text        NOT NULL,",
        "    content_sha text        NOT NULL,                 -- skip re-embedding unchanged text",
        "    embed_model text        NOT NULL,                 -- never mix vector spaces in one index",
        "    embedding   vector(384) NOT NULL,",
        "    created_at  timestamptz NOT NULL DEFAULT now(),",
        "    UNIQUE (doc_id, chunk_no, embed_model)",
        ");",
        "",
        "-- HNSW with cosine distance; the operator class must match the query operator (<=>)",
        "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw",
        "    ON chunks USING hnsw (embedding vector_cosine_ops)",
        "    WITH (m = 16, ef_construction = 64);",
        "",
        "-- Query-time recall/latency knob (per session or per transaction)",
        "SET hnsw.ef_search = 40;",
        "",
        "-- Nearest neighbours: similarity = 1 - cosine distance. Run: EXECUTE nearest('[...]');",
        "PREPARE nearest (vector) AS",
        "SELECT doc_id, chunk_no, content, 1 - (embedding <=> $1) AS similarity",
        "FROM chunks",
        "WHERE embed_model = 'all-MiniLM-L6-v2'",
        "ORDER BY embedding <=> $1",
        "LIMIT 5;"
      ].join('\n'),
      explain: [
        ["3-13", "Text, hash and model tag live beside the vector. The column dimension is fixed by the model."],
        ["15-18", "<code>m</code> is graph degree, <code>ef_construction</code> build-time effort. Higher means better recall, slower builds, more memory."],
        ["20-21", "<code>ef_search</code> is the candidate list size at query time."],
        ["23-29", "<code>&lt;=&gt;</code> is cosine <i>distance</i>. The <code>ORDER BY ... LIMIT</code> shape is what lets the index be used."]
      ]
    },
    {
      title: "Idempotent indexing and search",
      file: "store.py",
      desc: "<code>pip install \"psycopg[binary]\" pgvector</code>, set <code>DATABASE_URL</code>, apply the schema first.",
      src: [
        "from __future__ import annotations",
        "",
        "import hashlib",
        "import os",
        "",
        "import numpy as np",
        "import psycopg",
        "from pgvector.psycopg import register_vector",
        "",
        "from embedder import MODEL_NAME, embed, embed_query",
        "",
        "MODEL_TAG = MODEL_NAME.rsplit(\"/\", 1)[-1]",
        "",
        "def connect() -> psycopg.Connection:",
        "    conn = psycopg.connect(os.environ[\"DATABASE_URL\"], autocommit=True)   # explicit transactions below",
        "    register_vector(conn)                       # numpy arrays <-> vector columns",
        "    return conn",
        "",
        "def upsert_chunks(conn: psycopg.Connection, doc_id: str, chunks: list[str]) -> int:",
        "    \"\"\"Idempotent re-index of one document. Returns how many chunks were (re)embedded.\"\"\"",
        "    shas = [hashlib.sha256(c.encode()).hexdigest() for c in chunks]",
        "    have = dict(conn.execute(",
        "        \"SELECT chunk_no, content_sha FROM chunks WHERE doc_id = %s AND embed_model = %s\",",
        "        (doc_id, MODEL_TAG)).fetchall())",
        "    todo = [i for i, sha in enumerate(shas) if have.get(i) != sha]",
        "    vecs = embed([chunks[i] for i in todo])             # slow model call: outside the transaction",
        "    with conn.transaction(), conn.cursor() as cur:",
        "        cur.executemany(",
        "            \"\"\"INSERT INTO chunks (doc_id, chunk_no, content, content_sha, embed_model, embedding)",
        "               VALUES (%s, %s, %s, %s, %s, %s)",
        "               ON CONFLICT (doc_id, chunk_no, embed_model)",
        "               DO UPDATE SET content = EXCLUDED.content, content_sha = EXCLUDED.content_sha,",
        "                             embedding = EXCLUDED.embedding\"\"\",",
        "            [(doc_id, i, chunks[i], shas[i], MODEL_TAG, v) for i, v in zip(todo, vecs)],",
        "        )",
        "        cur.execute(\"DELETE FROM chunks WHERE doc_id = %s AND embed_model = %s AND chunk_no >= %s\",",
        "                    (doc_id, MODEL_TAG, len(chunks)))   # the document got shorter",
        "    return len(todo)",
        "",
        "def search(conn: psycopg.Connection, query: str, k: int = 5, ef_search: int = 40):",
        "    qvec: np.ndarray = embed_query(query)",
        "    with conn.transaction(), conn.cursor() as cur:",
        "        cur.execute(\"SELECT set_config('hnsw.ef_search', %s, true)\", (str(ef_search),))  # true = this transaction only",
        "        cur.execute(",
        "            \"\"\"SELECT doc_id, chunk_no, content, 1 - (embedding <=> %s) AS similarity",
        "               FROM chunks WHERE embed_model = %s",
        "               ORDER BY embedding <=> %s LIMIT %s\"\"\",",
        "            (qvec, MODEL_TAG, qvec, k),",
        "        )",
        "        return cur.fetchall()"
      ].join('\n'),
      explain: [
        ["14-17", "Register the vector type so NumPy arrays can be passed as parameters."],
        ["21-26", "Compare content hashes and embed only new or changed chunks, outside any transaction."],
        ["27-36", "Upsert and delete leftover chunks atomically."],
        ["39-42", "Scope <code>ef_search</code> to this transaction so pooled connections are not affected."],
        ["43-49", "Filter by model tag, order by distance, return similarity."]
      ]
    }
  ],
  pitfalls: [
    [
      "Mixed vector spaces",
      "A model or revision upgrade that only re-embeds new documents leaves two incompatible spaces in one index. Nothing errors; relevance just rots. Tag every row and backfill before switching reads."
    ],
    [
      "Filtered search returns too few rows",
      "With an HNSW index, a selective <code>WHERE</code> is applied to the candidates the index returns, so you can get fewer than k results. Raise <code>ef_search</code>, enable pgvector's iterative index scans, use partial indexes or partitions, or let exact search handle small tenants."
    ],
    [
      "No score threshold",
      "Nearest neighbour search <i>always</i> returns something, even for gibberish. Calibrate a cut-off per model on labelled queries; similarity values are not comparable across models."
    ],
    [
      "Similar is not correct",
      "Negations, numbers, error codes and product ids often embed almost identically. Combine with keyword search (hybrid) and, for top results, a re-ranker."
    ],
    [
      "Leaking across tenants",
      "Vectors are derived from the text and can reveal it. Apply the same access control and deletion rules to embeddings as to the source records."
    ]
  ],
  prod: [
    "Pin model name and revision; store a model tag with every vector.",
    "Keep a labelled query set and track recall@k in CI whenever chunking, model or index settings change.",
    "Batch on the write path; cache query embeddings keyed by model tag and normalised text.",
    "Monitor index size against RAM: HNSW performance falls sharply once it no longer fits in memory.",
    "Propagate deletes and permission changes to the vector table in the same pipeline as the source of truth.",
    "Log query, top scores and chosen ids so bad results can be reproduced."
  ],
  debug: {
    title: "Find the bug: strange rankings",
    desc: "Search returns plausible-looking scores, but the ranking is badly wrong and some \"cosine similarities\" are far outside what you expect. Click the faulty line.",
    lang: "python",
    src: [
      "import numpy as np",
      "",
      "def build_index(vectors: np.ndarray) -> np.ndarray:",
      "    norms = np.linalg.norm(vectors, axis=0, keepdims=True)",
      "    return vectors / norms",
      "",
      "def search(index: np.ndarray, q: np.ndarray, k: int = 5):",
      "    q = q / np.linalg.norm(q)",
      "    scores = index @ q",
      "    top = np.argsort(-scores)[:k]",
      "    return top, scores[top]"
    ].join('\n'),
    bad: 4,
    why: "<code>vectors</code> has shape <code>(N, d)</code>. <code>axis=0</code> computes one norm per <i>dimension</i> (column), distorting every vector. Each <i>row</i> must have unit length: <code>axis=1</code>.",
    hint: "What is the shape of <code>norms</code>, and what should there be one of per document?"
  }
});

LML.addImpl('tokenization', {
  deep: "<p><b>Byte-level BPE.</b> The base vocabulary is the 256 possible byte values, so there is no \"unknown token\": any UTF-8 string (emoji, binary junk, a new script) can be encoded, just inefficiently. A regex <b>pre-tokeniser</b> first splits text into word-like pieces so merges never cross boundaries. Each learned merge gets a rank, and encoding must apply merges in rank order, not left to right. A token's bytes need not form valid UTF-8: one Chinese character or emoji can span several tokens.</p><p><b>Complexity.</b> The naive trainer below recounts every pair after every merge, roughly <code>O(merges × corpus words)</code>. Real trainers count unique words once, update only the pairs a merge touched and keep a priority queue. Encoding is cached per word and fast implementations are written in Rust.</p><p><b>Other families.</b> WordPiece (BERT) picks merges by a likelihood-style score and encodes by greedy longest match. Unigram language-model tokenizers (often shipped via SentencePiece) start large and prune. They produce different ids from the same text, so a tokenizer is part of the model artefact: swapping it is like reading a database with the wrong character set.</p><p><b>Special tokens and chat templates.</b> Turn boundaries, tool calls and end-of-sequence are reserved ids added by the serving layer. In self-hosted stacks, make sure user text that merely <i>spells</i> a special token is encoded as ordinary text; otherwise users can forge turn boundaries.</p><p><b>Counting in practice.</b> For open models load the model's own tokenizer (Hugging Face <code>AutoTokenizer</code>); for OpenAI models use <code>tiktoken</code>; for Claude use the <code>count_tokens</code> endpoint, because <code>tiktoken</code> numbers are wrong for it. Counts for a full request also include the system prompt, tool schemas and message framing, which a count of your raw strings misses. Images and documents consume tokens too.</p>",
  diagrams: [
    {
      type: "flow",
      title: "Train once, encode on every request",
      caption: "Training is a one-off offline job that produces a versioned file. Encoding at request time only replays that file, and it must match the model weights exactly.",
      cols: [
        [
          { id: "c", label: "Training corpus", sub: "large text sample", kind: "store" }
        ],
        [
          { id: "p", label: "Pre-tokeniser", sub: "regex word boundaries", kind: "worker" }
        ],
        [
          { id: "t", label: "BPE trainer", sub: "greedy pair merges", kind: "worker" }
        ],
        [
          { id: "f", label: "tokenizer.json", sub: "vocab + ranked merges", kind: "store" },
          { id: "u", label: "Request text", sub: "plus special tokens", kind: "user" }
        ],
        [
          { id: "e", label: "Encoder + model", sub: "text → ids → logits", kind: "model" }
        ]
      ],
      edges: [
        ["c", "p", "raw text"],
        ["p", "t", "word counts"],
        ["t", "f", "publish"],
        ["f", "e", "load at start"],
        ["u", "e", "encode"]
      ]
    },
    {
      type: "seq",
      title: "Token budget guard in front of an LLM API",
      actors: ["Your app", "Budget guard", "Token counter", "Messages API"],
      msgs: [
        ["Your app", "Budget guard", "system + history + question"],
        ["Budget guard", "Budget guard", "rough estimate from length"],
        ["Budget guard", "Token counter", "count_tokens (near limit)"],
        ["Token counter", "Budget guard", "input_tokens", "dashed"],
        ["Budget guard", "Budget guard", "trim oldest turns"],
        ["Budget guard", "Messages API", "create(max_tokens=N)"],
        ["Messages API", "Budget guard", "content, stop_reason, usage", "dashed"],
        ["Budget guard", "Your app", "reply + cost from usage", "dashed"],
        ["Budget guard", "Messages API", "Bill and meter from usage, not estimates", "note"]
      ]
    }
  ],
  steps: [
    "Build a byte-level BPE once to understand ranks, boundaries and round-tripping; in production use the model's own tokenizer.",
    "Add property tests: <code>decode(encode(s)) == s</code> for empty strings, whitespace, CJK, emoji and very long input.",
    "Write one token-counting function per model provider and make every caller use it.",
    "Define a budget per request: window = system + tools + history + retrieved context + <code>max_tokens</code> for the answer.",
    "Decide the trimming policy (drop oldest turns, summarise, cut lowest-ranked chunks) and what is never dropped.",
    "Record input and output tokens from every response, tagged by feature and tenant, and alert on cost anomalies."
  ],
  code: [
    {
      title: "Byte-level BPE trainer, encoder and decoder",
      file: "bpe.py",
      desc: "Standard library only. On the lesson's corpus it learns <code>at, th, the, \" c\", \" cat\", \" the\"</code> and the last line printed is <code>[261, 260, 32, 115, 256] [b' the', b' cat', b' ', b's', b'at']</code>.",
      src: [
        "import re",
        "from collections import Counter",
        "",
        "# Pre-tokeniser: words keep their leading space; merges never cross these boundaries",
        "PRETOK = re.compile(r\" ?[^\\W\\d_]+| ?\\d+| ?_+| ?[^\\s\\w]+|\\s+\")",
        "",
        "def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:",
        "    out, i = [], 0",
        "    while i < len(ids):",
        "        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:",
        "            out.append(new_id)",
        "            i += 2",
        "        else:",
        "            out.append(ids[i])",
        "            i += 1",
        "    return out",
        "",
        "class BPE:",
        "    def __init__(self) -> None:",
        "        self.merges: dict[tuple[int, int], int] = {}          # pair -> new id, in training order",
        "        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}",
        "",
        "    def train(self, text: str, vocab_size: int) -> None:",
        "        words = Counter(m.group() for m in PRETOK.finditer(text))",
        "        seqs = {w: list(w.encode(\"utf-8\")) for w in words}    # start from raw bytes",
        "        for new_id in range(256, vocab_size):",
        "            stats: Counter = Counter()",
        "            for w, ids in seqs.items():",
        "                for p in zip(ids, ids[1:]):",
        "                    stats[p] += words[w]                      # weight by word frequency",
        "            best, count = max(stats.items(), key=lambda kv: kv[1], default=(None, 0))  # ties: first wins",
        "            if count < 2:",
        "                break",
        "            self.merges[best] = new_id",
        "            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]",
        "            seqs = {w: merge(ids, best, new_id) for w, ids in seqs.items()}",
        "",
        "    def encode(self, text: str) -> list[int]:",
        "        out: list[int] = []",
        "        for m in PRETOK.finditer(text):",
        "            ids = list(m.group().encode(\"utf-8\"))",
        "            while len(ids) >= 2:",
        "                # apply the earliest-learned merge present (lowest new id = highest priority)",
        "                best = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float(\"inf\")))",
        "                if best not in self.merges:",
        "                    break",
        "                ids = merge(ids, best, self.merges[best])",
        "            out.extend(ids)",
        "        return out",
        "",
        "    def decode(self, ids: list[int]) -> str:",
        "        return b\"\".join(self.vocab[i] for i in ids).decode(\"utf-8\", errors=\"replace\")",
        "",
        "if __name__ == \"__main__\":",
        "    corpus = \"the cat sat on the mat the cat\"",
        "    tok = BPE()",
        "    tok.train(corpus, vocab_size=256 + 6)",
        "    for (a, b), nid in tok.merges.items():",
        "        print(nid, tok.vocab[a], \"+\", tok.vocab[b], \"->\", tok.vocab[nid])",
        "    ids = tok.encode(\" the cat sat\")",
        "    print(ids, [tok.vocab[i] for i in ids])"
      ].join('\n'),
      explain: [
        [
          "4-5",
          "Simplified GPT-2 style split: letters, digits, underscores and punctuation runs, each keeping one leading space. Every character must match some branch, or text is silently lost."
        ],
        ["7-16", "Replace every non-overlapping occurrence of a pair. Note the jump of 2."],
        ["23-30", "Count pairs over unique words, weighted by how often each word occurs."],
        ["31-36", "Take the most frequent pair, give it the next id, rewrite all words."],
        ["38-49", "Encoding replays merges by rank: the lowest id present goes first."],
        ["51-52", "Join the bytes first, decode once: single tokens may be partial characters."]
      ]
    },
    {
      title: "Round-trip tests",
      file: "test_bpe.py",
      desc: "Run with <code>pytest test_bpe.py</code>.",
      src: [
        "import pytest",
        "from bpe import BPE",
        "",
        "CORPUS = \"the cat sat on the mat. the cat ate 12 fish, 345 times! \" * 20",
        "",
        "@pytest.fixture(scope=\"module\")",
        "def tok() -> BPE:",
        "    t = BPE()",
        "    t.train(CORPUS, vocab_size=300)",
        "    return t",
        "",
        "@pytest.mark.parametrize(\"text\", [\"\", \" \", \"the cat\", \"héllo wörld\", \"日本語のテキスト\", \"tab\\tand\\nnewline\", \"🙂 12345\", \"snake_case __init__\"])",
        "def test_roundtrip(tok: BPE, text: str) -> None:",
        "    assert tok.decode(tok.encode(text)) == text",
        "",
        "def test_training_compresses(tok: BPE) -> None:",
        "    assert len(tok.encode(CORPUS)) < len(CORPUS.encode()) / 2",
        "",
        "def test_leading_space_is_part_of_token(tok: BPE) -> None:",
        "    assert tok.encode(\"cat\") != tok.encode(\" cat\")"
      ].join('\n'),
      explain: [
        ["4-10", "Train once per test module."],
        ["12-14", "Round-trip over awkward inputs, including characters never seen in training."],
        ["16-20", "Compression actually happens, and leading spaces change the ids."]
      ]
    },
    {
      title: "Token budget guard and cost meter (Claude API)",
      file: "budget.py",
      desc: "<code>pip install anthropic</code> and set <code>ANTHROPIC_API_KEY</code>. Uses the token-counting endpoint only when a cheap estimate says the prompt might be close to the limit. Assumes plain text turns.",
      src: [
        "from __future__ import annotations",
        "",
        "import math",
        "import os",
        "from dataclasses import dataclass",
        "",
        "import anthropic",
        "",
        "MODEL = os.getenv(\"CLAUDE_MODEL\", \"claude-sonnet-5-5\")",
        "CONTEXT_WINDOW = int(os.getenv(\"CONTEXT_WINDOW\", \"200000\"))   # your own cap; may be below the model's",
        "MAX_OUTPUT = 4_096",
        "# USD per million tokens: (input, output). Illustrative: load from config, prices change.",
        "PRICES = {\"claude-sonnet-5-5\": (2.00, 10.00), \"claude-haiku-5-5\": (0.10, 0.50)}",
        "",
        "client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY",
        "",
        "def rough_tokens(text: str) -> int:",
        "    \"\"\"Free pre-filter: ~3.5 chars/token is conservative for English, pessimistic for code.\"\"\"",
        "    return math.ceil(len(text) / 3.5)",
        "",
        "def exact_tokens(messages: list[dict], system: str | None = None) -> int:",
        "    kwargs = {\"system\": system} if system else {}",
        "    resp = client.messages.count_tokens(model=MODEL, messages=messages, **kwargs)",
        "    return resp.input_tokens            # model-specific: never reuse another model's count",
        "",
        "def trim_history(messages: list[dict], system: str, budget: int) -> list[dict]:",
        "    \"\"\"Drop the oldest user/assistant pairs until the prompt fits `budget` input tokens.\"\"\"",
        "    msgs = list(messages)",
        "    while len(msgs) > 1:",
        "        approx = rough_tokens(system) + sum(rough_tokens(str(m[\"content\"])) for m in msgs)",
        "        if approx < budget * 0.8:       # clearly fits: skip the network round trip",
        "            break",
        "        if exact_tokens(msgs, system) <= budget:",
        "            break",
        "        msgs = msgs[2:] if len(msgs) > 2 else msgs[-1:]   # keep roles alternating, newest turn last",
        "    return msgs",
        "",
        "@dataclass",
        "class Cost:",
        "    input_tokens: int",
        "    output_tokens: int",
        "",
        "    @property",
        "    def usd(self) -> float:",
        "        pin, pout = PRICES[MODEL]",
        "        return self.input_tokens * pin / 1e6 + self.output_tokens * pout / 1e6",
        "",
        "def ask(messages: list[dict], system: str) -> tuple[str, Cost]:",
        "    budget = CONTEXT_WINDOW - MAX_OUTPUT                      # input + output must share the window",
        "    messages = trim_history(messages, system, budget)",
        "    resp = client.messages.create(model=MODEL, max_tokens=MAX_OUTPUT, system=system, messages=messages)",
        "    text = \"\".join(b.text for b in resp.content if b.type == \"text\")",
        "    # Bill from usage on the response: the source of truth, not your estimate",
        "    return text, Cost(resp.usage.input_tokens, resp.usage.output_tokens)",
        "",
        "if __name__ == \"__main__\":",
        "    reply, cost = ask([{\"role\": \"user\", \"content\": \"Explain BPE in two sentences.\"}], \"Be concise.\")",
        "    print(reply, f\"\\n{cost.input_tokens} in / {cost.output_tokens} out = ${cost.usd:.5f}\")"
      ].join('\n'),
      explain: [
        ["9-15", "Configuration from the environment; prices belong in config."],
        ["17-19", "A heuristic is acceptable only as a pre-filter with a safety margin."],
        ["21-24", "The provider counts with the right tokenizer, including message framing."],
        ["26-36", "Drop old pairs until the exact count fits. The newest question always survives."],
        ["38-46", "Input and output are priced separately."],
        ["48-54", "Reserve room for the answer, call the model, compute cost from <code>usage</code>."]
      ]
    }
  ],
  pitfalls: [
    [
      "Counting with the wrong tokenizer",
      "A count borrowed from another model family can be off by tens of percent, more on code or non-English text. Requests then fail at the limit or budgets drift from the invoice."
    ],
    [
      "Broken characters when streaming",
      "If you decode a self-hosted model token by token, a multi-byte character split across tokens shows up as replacement characters. Use an incremental UTF-8 decoder and hold back incomplete bytes."
    ],
    [
      "Naive truncation",
      "Cutting a token list or character string at the limit can slice through a JSON document, a tool result or the closing tag around untrusted content. Truncate at structural boundaries and mark that you did."
    ],
    [
      "Trimming that breaks the conversation",
      "Dropping a <code>tool_use</code> turn but keeping its <code>tool_result</code> makes the API reject the request. Trim whole exchanges."
    ],
    [
      "Ignoring the stop reason",
      "When output hits <code>max_tokens</code> the text just ends mid-sentence or mid-JSON. Check <code>stop_reason</code> before parsing."
    ]
  ],
  prod: [
    "Pin the tokenizer together with the model version; re-measure token counts on every model upgrade.",
    "Set <code>max_tokens</code> deliberately and handle truncated answers.",
    "Cap request body size at your API edge before you spend CPU tokenizing a 50 MB string.",
    "Meter input and output tokens per tenant and enforce quotas, just like rate limits.",
    "Keep the stable part of the prompt first and byte-identical so provider prompt caching can reuse it.",
    "Test cost and limits with your real language mix, not only English samples."
  ],
  debug: {
    title: "Find the bug: tokens that multiply",
    desc: "After adding this merge step, decoding an encoded string returns text with duplicated characters. Click the faulty line.",
    lang: "python",
    src: [
      "def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:",
      "    out: list[int] = []",
      "    i = 0",
      "    while i < len(ids):",
      "        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:",
      "            out.append(new_id)",
      "            i += 1",
      "        else:",
      "            out.append(ids[i])",
      "            i += 1",
      "    return out"
    ].join('\n'),
    bad: 7,
    why: "A merge consumes <b>two</b> symbols, so the index must advance by 2. Advancing by 1 emits the merged token and then processes the second half of the pair again, duplicating its bytes.",
    hint: "How many input ids does one merged id replace?"
  }
});

LML.addImpl('attention', {
  deep: "<p><b>Shapes first.</b> With batch <code>B</code>, <code>H</code> heads, <code>T</code> tokens and head size <code>d_h</code>, Q, K and V are each <code>(B, H, T, d_h)</code> and the score tensor is <code>(B, H, T, T)</code>. A block also normalises before each sub-layer (pre-norm) and adds the input back (residual). The feed-forward sub-layer is typically around four times wider than the model, or about 2.7× with gated variants such as SwiGLU.</p><p><b>Cost.</b> Each layer spends <code>O(T·d²)</code> on projections and the MLP and <code>O(T²·d)</code> on attention, so short prompts are dominated by the former and very long ones by the latter. Materialising the score matrix is also <code>O(T²)</code> memory: 100k tokens means 10<sup>10</sup> scores per head. <b>FlashAttention</b> computes exactly the same result in tiles that fit in on-chip SRAM, keeping a running max and sum (online softmax), so the full matrix is never written to GPU memory. Compute stays quadratic; memory becomes linear.</p><p><b>Prefill and decode.</b> Prefill processes the whole prompt in parallel and is compute-bound. Decode generates one token at a time; with a <b>KV cache</b> each step costs <code>O(T·d)</code> per layer for attention, but must read all weights and the cache from memory to produce one token, so it is bound by memory bandwidth. Servers therefore batch many users' decode steps together.</p><p><b>Shrinking the cache.</b> <b>Grouped-query attention</b> lets several query heads share one K/V head. Quantised caches, paged allocation (vLLM) and sliding-window layers reduce memory further. <b>Position</b> usually comes from <b>RoPE</b>, which rotates Q and K by an angle proportional to the token index, so a cached implementation must pass the correct absolute offsets.</p>",
  diagrams: [
    {
      type: "flow",
      title: "Inside a decoder-only LLM",
      caption: "The boxed part repeats dozens of times. Attention is the only place where tokens exchange information; the MLP works on each position independently. Each layer keeps its own K/V cache.",
      cols: [
        [
          { id: "ids", label: "Token ids", sub: "from the tokenizer", kind: "user" }
        ],
        [
          { id: "emb", label: "Embedding table", sub: "id → vector", kind: "store" }
        ],
        [
          { id: "att", label: "Causal attention", sub: "Q·K, RoPE, softmax, V", kind: "model" },
          { id: "kv", label: "KV cache", sub: "past keys and values", kind: "store" }
        ],
        [
          { id: "mlp", label: "MLP block", sub: "norm, feed-forward, add", kind: "model" }
        ],
        [
          { id: "head", label: "LM head + sampler", sub: "logits → next token", kind: "service" }
        ]
      ],
      edges: [
        ["ids", "emb", "lookup"],
        ["emb", "att", "vectors"],
        ["att", "kv"],
        ["att", "mlp", "mixed"],
        ["mlp", "head", "after N layers"]
      ],
      groups: [
        {
          label: "One layer (× N)",
          ids: ["att", "kv", "mlp"]
        }
      ]
    },
    {
      type: "seq",
      title: "Generating a reply with a KV cache",
      actors: ["Client", "Inference server", "Model (GPU)", "KV cache"],
      msgs: [
        ["Client", "Inference server", "prompt"],
        ["Inference server", "Model (GPU)", "prefill: all prompt tokens"],
        ["Model (GPU)", "KV cache", "store K, V for every layer"],
        ["Model (GPU)", "Inference server", "first new token", "dashed"],
        ["Inference server", "Client", "stream token", "dashed"],
        ["Inference server", "Model (GPU)", "Decode loop: one token per step", "note"],
        ["Inference server", "Model (GPU)", "newest token only"],
        ["KV cache", "Model (GPU)", "past K, V", "dashed"],
        ["Model (GPU)", "KV cache", "append its K, V"],
        ["Model (GPU)", "Inference server", "next token", "dashed"],
        ["Inference server", "Client", "stream until stop", "dashed"],
        ["Inference server", "KV cache", "free or keep for reuse"]
      ]
    }
  ],
  steps: [
    "Implement single-head attention in NumPy and reproduce a hand-computed example.",
    "Add the causal mask and prove that changing or removing later tokens never changes earlier outputs.",
    "Make it multi-head by reshaping, not looping, and write down the shape after every line.",
    "Add a KV cache and test that incremental decoding equals a full forward pass.",
    "Port to PyTorch with <code>scaled_dot_product_attention</code> so optimised kernels are used.",
    "Before deploying a model, budget GPU memory: weights + KV bytes per token × context × concurrent sequences + headroom."
  ],
  code: [
    {
      title: "Scaled dot-product and multi-head attention",
      file: "attention_np.py",
      desc: "NumPy only. The first output line, <code>weights [[0.734 0.178 0.088]] output [[0.822 0.266]]</code>, reproduces the worked example above. The script also prints <code>True</code> for both checks and <code>[0.269 0.731]</code> for the large logits.",
      src: [
        "import numpy as np",
        "",
        "def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:",
        "    x = x - x.max(axis=axis, keepdims=True)         # subtract the max: exp() can never overflow",
        "    e = np.exp(x)",
        "    return e / e.sum(axis=axis, keepdims=True)",
        "",
        "def attention(q, k, v, causal: bool = False):",
        "    \"\"\"q, k, v: (..., T, d). Returns (output, weights).\"\"\"",
        "    d = q.shape[-1]",
        "    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)   # (..., T_q, T_k)",
        "    if causal:",
        "        T_q, T_k = scores.shape[-2:]",
        "        mask = np.triu(np.ones((T_q, T_k), dtype=bool), k=1)   # True above the diagonal = future",
        "        scores = np.where(mask, -np.inf, scores)",
        "    w = softmax(scores)",
        "    return w @ v, w",
        "",
        "def multi_head(x, Wq, Wk, Wv, Wo, n_heads: int, causal: bool = True):",
        "    \"\"\"x: (T, d_model); W*: (d_model, d_model).\"\"\"",
        "    T, d_model = x.shape",
        "    dh = d_model // n_heads",
        "    split = lambda t: t.reshape(T, n_heads, dh).transpose(1, 0, 2)    # (H, T, dh)",
        "    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)",
        "    out, w = attention(q, k, v, causal)                                # all heads in one batched matmul",
        "    out = out.transpose(1, 0, 2).reshape(T, d_model)                   # concat heads",
        "    return out @ Wo, w",
        "",
        "if __name__ == \"__main__\":",
        "    # The worked example from the lesson: q=(1,0), keys (2,0),(0,2),(-1,0)",
        "    q = np.array([[1.0, 0.0]])",
        "    k = np.array([[2.0, 0.0], [0.0, 2.0], [-1.0, 0.0]])",
        "    v = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])",
        "    out, w = attention(q, k, v)",
        "    print(\"weights\", w.round(3), \"output\", out.round(3))",
        "",
        "    rng = np.random.default_rng(0)",
        "    T, d_model, H = 5, 16, 4",
        "    x = rng.normal(size=(T, d_model))",
        "    Ws = [rng.normal(0, d_model ** -0.5, (d_model, d_model)) for _ in range(4)]",
        "    y, w = multi_head(x, *Ws, n_heads=H)",
        "    print(\"out\", y.shape, \"weights\", w.shape, \"rows sum to 1:\", np.allclose(w.sum(-1), 1))",
        "    print(\"head 0 weights, causal:\\n\", w[0].round(2))",
        "    y2, _ = multi_head(x[:3], *Ws, n_heads=H)",
        "    print(\"prefix unaffected by later tokens:\", np.allclose(y[:3], y2))",
        "    print(\"softmax of [1000, 1001]:\", softmax(np.array([1000.0, 1001.0])).round(3))"
      ].join('\n'),
      explain: [
        ["3-6", "Subtracting the max changes nothing mathematically and prevents overflow."],
        ["8-11", "All queries against all keys in one matrix product, scaled by √d."],
        ["12-15", "Future positions get <code>-inf</code> <i>before</i> the softmax, so their weight is exactly zero and the rows still sum to 1."],
        ["21-27", "Project once, split into heads, attend in a batch, concatenate and mix with <code>Wo</code>."],
        ["44-45", "The causality test: the first 3 outputs do not depend on tokens 4 and 5."]
      ]
    },
    {
      title: "Incremental decoding with a KV cache",
      file: "kv_cache.py",
      desc: "Imports <code>softmax</code> from the file above. Verified output: <code>cached == full recompute: True</code>, <code>128 KiB per token, 1.0 GiB for one 8k-token sequence</code>, <code>without GQA (32 KV heads): 4.0 GiB</code>.",
      src: [
        "import numpy as np",
        "from attention_np import softmax",
        "",
        "class CachedHead:",
        "    \"\"\"One attention head that decodes incrementally, reusing past keys and values.\"\"\"",
        "    def __init__(self, Wq, Wk, Wv, max_len: int):",
        "        self.Wq, self.Wk, self.Wv = Wq, Wk, Wv",
        "        d = Wq.shape[1]",
        "        self.K = np.empty((max_len, d))          # preallocate: appending by concat is O(T^2) copying",
        "        self.V = np.empty((max_len, d))",
        "        self.n = 0",
        "",
        "    def step(self, x_new: np.ndarray) -> np.ndarray:",
        "        \"\"\"x_new: (T_new, d_model). Prefill when T_new > 1, decode when T_new == 1.\"\"\"",
        "        t0, t1 = self.n, self.n + len(x_new)",
        "        if t1 > len(self.K):",
        "            raise ValueError(\"context window exceeded\")",
        "        self.K[t0:t1] = x_new @ self.Wk",
        "        self.V[t0:t1] = x_new @ self.Wv",
        "        self.n = t1",
        "        q = x_new @ self.Wq",
        "        scores = q @ self.K[:t1].T / np.sqrt(q.shape[-1])",
        "        cols = np.arange(t1)[None, :]",
        "        rows = np.arange(t0, t1)[:, None]",
        "        scores = np.where(cols > rows, -np.inf, scores)      # causal, in absolute positions",
        "        return softmax(scores) @ self.V[:t1]",
        "",
        "def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, dtype_bytes: int = 2) -> int:",
        "    return 2 * layers * kv_heads * head_dim * dtype_bytes    # 2 = keys and values",
        "",
        "if __name__ == \"__main__\":",
        "    rng = np.random.default_rng(0)",
        "    d_model, T = 32, 20",
        "    Wq, Wk, Wv = (rng.normal(0, d_model ** -0.5, (d_model, d_model)) for _ in range(3))",
        "    x = rng.normal(size=(T, d_model))",
        "",
        "    full = CachedHead(Wq, Wk, Wv, T).step(x)                 # everything at once",
        "    inc = CachedHead(Wq, Wk, Wv, T)",
        "    parts = [inc.step(x[:12])] + [inc.step(x[t:t + 1]) for t in range(12, T)]",
        "    print(\"cached == full recompute:\", np.allclose(np.vstack(parts), full))",
        "",
        "    # Llama-3-8B-like shape: 32 layers, 8 KV heads (grouped-query attention), head dim 128, fp16",
        "    per_tok = kv_bytes_per_token(32, 8, 128)",
        "    print(f\"{per_tok / 1024:.0f} KiB per token, {per_tok * 8192 / 2**30:.1f} GiB for one 8k-token sequence\")",
        "    print(f\"without GQA (32 KV heads): {kv_bytes_per_token(32, 32, 128) * 8192 / 2**30:.1f} GiB\")"
      ].join('\n'),
      explain: [
        ["6-11", "Preallocated buffers with a fill pointer."],
        ["15-20", "Compute keys and values only for the new tokens and append them."],
        ["21-26", "New queries attend to everything cached, with the mask expressed in absolute positions."],
        ["28-29", "The sizing formula to put in your capacity planning."],
        ["37-40", "Prefill 12 tokens, then decode one by one; results must match."]
      ]
    },
    {
      title: "A production-style PyTorch module",
      file: "attention_torch.py",
      desc: "PyTorch 2.x. Verified on CPU with torch 2.15: shape <code>(2, 10, 256)</code>, incremental matches full: <code>True</code>, <code>262144</code> parameters. Position encoding is left out to keep the focus on attention.",
      src: [
        "import torch",
        "import torch.nn.functional as F",
        "from torch import nn",
        "",
        "class CausalSelfAttention(nn.Module):",
        "    def __init__(self, d_model: int = 256, n_heads: int = 8, dropout: float = 0.0):",
        "        super().__init__()",
        "        assert d_model % n_heads == 0",
        "        self.h, self.dh = n_heads, d_model // n_heads",
        "        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)   # one matmul for Q, K and V",
        "        self.proj = nn.Linear(d_model, d_model, bias=False)",
        "        self.dropout = dropout",
        "",
        "    def forward(self, x: torch.Tensor, cache: tuple | None = None):",
        "        B, T, C = x.shape",
        "        q, k, v = self.qkv(x).split(C, dim=-1)",
        "        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))  # (B, H, T, dh)",
        "        past = 0",
        "        if cache is not None:",
        "            past = cache[0].shape[2]",
        "            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)",
        "        mask = None",
        "        if past and T > 1:                       # chunked decode: build the mask in absolute positions",
        "            mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(diagonal=past)",
        "        out = F.scaled_dot_product_attention(    # picks FlashAttention / mem-efficient kernels if it can",
        "            q, k, v, attn_mask=mask, is_causal=(past == 0 and T > 1),",
        "            dropout_p=self.dropout if self.training else 0.0,",
        "        )",
        "        out = out.transpose(1, 2).reshape(B, T, C)",
        "        return self.proj(out), (k, v)",
        "",
        "if __name__ == \"__main__\":",
        "    torch.manual_seed(0)",
        "    attn = CausalSelfAttention().eval()",
        "    x = torch.randn(2, 10, 256)",
        "    with torch.no_grad():",
        "        full, _ = attn(x)",
        "        a, cache = attn(x[:, :6])                # prefill",
        "        b, cache = attn(x[:, 6:9], cache)        # chunk of 3",
        "        c, cache = attn(x[:, 9:], cache)         # single-token decode",
        "    print(\"shape:\", tuple(full.shape), \"cache keys:\", tuple(cache[0].shape))",
        "    print(\"incremental matches full:\", torch.allclose(torch.cat([a, b, c], 1), full, atol=1e-5))",
        "    print(\"parameters:\", sum(p.numel() for p in attn.parameters()))"
      ].join('\n'),
      explain: [
        ["10-11", "One fused projection for Q, K and V; one output projection."],
        ["15-17", "Split channels into heads: <code>(B, H, T, dh)</code>."],
        ["18-21", "With a cache, prepend the past keys and values."],
        [
          "22-24",
          "<code>is_causal</code> assumes queries and keys start at the same position, so chunked decoding needs an explicit mask. In a boolean mask here, True means \"may attend\"."
        ],
        ["25-28", "The fused kernel; dropout only while training."],
        ["36-40", "Prefill, a chunk and a single token must reproduce the full pass."]
      ]
    }
  ],
  pitfalls: [
    [
      "Mask polarity",
      "In <code>scaled_dot_product_attention</code> a boolean <code>True</code> means <i>attend</i>; in <code>nn.MultiheadAttention</code>'s masks <code>True</code> means <i>ignore</i>. Getting it backwards often still trains, then fails at generation. Keep a causality test."
    ],
    [
      "Padding in batches",
      "Padding tokens must be masked. For batched generation with right padding, the \"last position\" is a pad token: use left padding or index each sequence's true last token."
    ],
    [
      "Wrong positions with a cache",
      "The first decoded token after a 500-token prompt is at position 500, not 0. A reset offset produces fluent-looking nonsense."
    ],
    [
      "Running out of KV memory",
      "Memory grows with context × concurrency, not just model size. A server that fits at 10 short requests can OOM at 10 long ones. Cap context and admit requests by token budget."
    ],
    [
      "Reading attention as explanation",
      "Attention weights show where one head mixed information from, not why the model answered. Do not present them to users as reasons."
    ]
  ],
  prod: [
    "Use fused attention kernels (SDPA, FlashAttention) or a serving engine that does; do not ship a naive loop.",
    "Size KV memory per token for your exact model config before choosing a GPU.",
    "Enforce maximum prompt and output length at the API gateway.",
    "Share the cache for common prefixes (long system prompts) and keep those prefixes byte-identical.",
    "Never share cached prefixes across trust boundaries without considering timing side channels.",
    "Track time to first token (prefill) separately from tokens per second (decode); they have different bottlenecks."
  ],
  debug: {
    title: "Find the bug: attention returns NaN",
    desc: "Every output of this causal attention function contains NaN in at least the first row. Click the faulty line.",
    lang: "python",
    src: [
      "import numpy as np",
      "",
      "def causal_attention(q, k, v):",
      "    T, d = q.shape",
      "    scores = q @ k.T / np.sqrt(d)",
      "    future = np.triu(np.ones((T, T), dtype=bool), k=0)",
      "    scores = np.where(future, -np.inf, scores)",
      "    scores -= scores.max(axis=-1, keepdims=True)",
      "    w = np.exp(scores)",
      "    w /= w.sum(axis=-1, keepdims=True)",
      "    return w @ v"
    ].join('\n'),
    bad: 6,
    why: "<code>k=0</code> includes the diagonal, so a token cannot attend to itself and the first row is entirely <code>-inf</code>; <code>-inf − (-inf)</code> is NaN. Use <code>k=1</code> to mask strictly future positions.",
    hint: "What is the first token allowed to look at?"
  }
});

LML.addImpl('cnn-rnn', {
  deep: "<p><b>Convolution arithmetic.</b> Output size per spatial axis is <code>⌊(n + 2p − k) / s⌋ + 1</code> for size <code>n</code>, padding <code>p</code>, kernel <code>k</code> and stride <code>s</code>. A layer has <code>C_out × C_in × k²</code> weights (plus biases) and does that many multiply-adds <i>per output position</i>: few parameters, but plenty of compute on large images. Stacking 3×3 layers grows the <b>receptive field</b> (two see 5×5, three see 7×7) with fewer weights than one big kernel. Depthwise-separable convolutions split spatial filtering from channel mixing and are far cheaper, which is why mobile networks use them. Libraries implement convolution as cross-correlation (no kernel flip) and hand it to tuned GPU kernels.</p><p><b>Residual connections</b> (<code>y = x + f(x)</code>) give gradients a direct path and made very deep CNNs trainable. Transformers reuse the same idea.</p><p><b>Recurrence and gradients.</b> Backprop through time multiplies one Jacobian <code>diag(1 − h²)·W_h</code> per step, so the product shrinks or grows roughly exponentially. An <b>LSTM</b> adds a cell state updated by <code>c = f·c + i·g</code>: when the forget gate is near 1, gradient passes through almost unchanged. Initialising its bias positive helps. <b>GRU</b> merges the gates and state into a smaller cell. <b>Truncated BPTT</b> carries state forward across chunks but cuts the gradient, bounding memory. Clipping handles explosions.</p><p><b>Why this still matters.</b> A recurrent model has constant memory and constant work per new element, ideal for endless streams on small devices. Its weakness is that step <i>t</i> must wait for step <i>t−1</i>, so training cannot parallelise over time, and everything about the past must fit in a fixed-size state. <b>State-space models</b> such as Mamba keep the constant-state inference while restructuring the recurrence so training runs efficiently on GPUs.</p>",
  diagrams: [
    {
      type: "flow",
      title: "Image classification service with a CNN",
      caption: "Preprocessing is part of the model contract: it must match training exactly. Low-confidence results go to a person instead of being silently accepted.",
      cols: [
        [
          { id: "u", label: "Client", sub: "image upload", kind: "user" }
        ],
        [
          { id: "pre", label: "Preprocess", sub: "decode, resize, normalise", kind: "service" }
        ],
        [
          { id: "conv", label: "Conv backbone", sub: "conv, BN, ReLU, pool", kind: "model" }
        ],
        [
          { id: "head", label: "Classifier head", sub: "global pool + linear", kind: "model" }
        ],
        [
          { id: "ok", label: "API response", sub: "label + score", kind: "service" },
          { id: "rv", label: "Review queue", sub: "low confidence", kind: "queue" }
        ]
      ],
      edges: [
        ["u", "pre", "bytes"],
        ["pre", "conv", "NCHW tensor"],
        ["conv", "head", "feature maps"],
        ["head", "ok", "confident"],
        ["head", "rv", "unsure"]
      ],
      groups: [
        {
          label: "GPU model server",
          ids: ["conv", "head"]
        }
      ]
    },
    {
      type: "flow",
      title: "Stateful recurrent scoring on an event stream",
      caption: "A recurrent model needs its previous state for every key. Partitioning the queue by device keeps events ordered and gives each state a single writer.",
      cols: [
        [
          { id: "dev", label: "Devices", sub: "sensor events", kind: "external" }
        ],
        [
          { id: "q", label: "Event log", sub: "partitioned by device id", kind: "queue" }
        ],
        [
          { id: "w", label: "Stream worker", sub: "one LSTM step per event", kind: "worker" }
        ],
        [
          { id: "st", label: "State store", sub: "h, c and model version", kind: "store" },
          { id: "al", label: "Alerting", sub: "threshold on score", kind: "service" }
        ]
      ],
      edges: [
        ["dev", "q", "events"],
        ["q", "w", "in order"],
        ["w", "st", "load / save"],
        ["w", "al", "anomaly score"]
      ]
    }
  ],
  steps: [
    "Write convolution with loops, check output shapes against the formula, then compare with a vectorised version.",
    "Build a small CNN, print the tensor shape after each block and confirm it can overfit one batch.",
    "For images, start from a pretrained backbone and replace the head: far less data than training from scratch.",
    "Add augmentation to the training set only, and evaluate on data from the cameras or users you will actually serve.",
    "For sequences, pick the baseline deliberately: 1-D CNN, GRU/LSTM or a small transformer, compared on the same split (by time for time series).",
    "If you serve a recurrent model, design where per-key state lives, how it expires and how it is reset on a model upgrade."
  ],
  code: [
    {
      title: "Convolution from scratch and vectorised",
      file: "conv2d_np.py",
      desc: "NumPy only. Verified output: <code>lesson example response: 3.0</code>, <code>shape: (16, 16, 16) loops == vectorised: True</code>, <code>conv params 448 vs dense layer with the same shapes 12,587,008</code>, <code>multiply-adds: 110,592</code>.",
      src: [
        "import numpy as np",
        "from numpy.lib.stride_tricks import sliding_window_view",
        "",
        "def out_size(n: int, k: int, stride: int = 1, pad: int = 0) -> int:",
        "    return (n + 2 * pad - k) // stride + 1",
        "",
        "def conv2d_loops(x, w, stride: int = 1, pad: int = 0):",
        "    \"\"\"x: (C_in, H, W), w: (C_out, C_in, K, K). Cross-correlation, like PyTorch.\"\"\"",
        "    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))          # pad H and W only",
        "    c_out, _, k, _ = w.shape",
        "    H, W = (out_size(n, k, stride) for n in x.shape[1:])",
        "    y = np.zeros((c_out, H, W))",
        "    for o in range(c_out):",
        "        for i in range(H):",
        "            for j in range(W):",
        "                patch = x[:, i * stride:i * stride + k, j * stride:j * stride + k]",
        "                y[o, i, j] = np.sum(patch * w[o])",
        "    return y",
        "",
        "def conv2d_fast(x, w, stride: int = 1, pad: int = 0):",
        "    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))",
        "    k = w.shape[-1]",
        "    win = sliding_window_view(x, (k, k), axis=(1, 2))[:, ::stride, ::stride]   # a view, no copy",
        "    return np.einsum(\"cijkl,ockl->oij\", win, w, optimize=True)",
        "",
        "if __name__ == \"__main__\":",
        "    patch = np.array([[[0, 0, 1], [0, 0, 1], [0, 0, 1]]], dtype=float)",
        "    edge = np.array([[[[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]]], dtype=float)",
        "    print(\"lesson example response:\", conv2d_loops(patch, edge).item())",
        "",
        "    rng = np.random.default_rng(0)",
        "    x, w = rng.normal(size=(3, 32, 32)), rng.normal(size=(16, 3, 3, 3))",
        "    a, b = conv2d_loops(x, w, stride=2, pad=1), conv2d_fast(x, w, stride=2, pad=1)",
        "    print(\"shape:\", a.shape, \"loops == vectorised:\", np.allclose(a, b))",
        "",
        "    conv_params = w.size + 16                              # + one bias per output channel",
        "    dense_params = (3 * 32 * 32) * (16 * 16 * 16) + 16 * 16 * 16",
        "    print(f\"conv params {conv_params:,} vs dense layer with the same shapes {dense_params:,}\")",
        "    print(f\"multiply-adds: {w.size * a.shape[1] * a.shape[2]:,}\")"
      ].join('\n'),
      explain: [
        ["4-5", "The output size formula. The <code>+ 1</code> is easy to lose."],
        ["9-12", "Pad only height and width, never channels."],
        ["13-17", "Every output value is a weighted sum over all input channels in one window."],
        ["20-24", "<code>sliding_window_view</code> exposes all windows without copying; one <code>einsum</code> does the maths."],
        ["36-39", "Weight sharing: hundreds of parameters instead of millions."]
      ]
    },
    {
      title: "A small CNN in PyTorch",
      file: "cnn_torch.py",
      desc: "Verified on CPU with torch 2.15: shapes <code>(64, 32, 14, 14)</code>, <code>(64, 64, 7, 7)</code>, <code>(64, 128, 3, 3)</code>, <code>94186</code> parameters, and loss on one repeated batch of random data fell from <code>2.48</code> to <code>0.06</code>.",
      src: [
        "import torch",
        "from torch import nn",
        "",
        "class SmallCNN(nn.Module):",
        "    def __init__(self, n_classes: int = 10):",
        "        super().__init__()",
        "        def block(c_in: int, c_out: int) -> nn.Sequential:",
        "            return nn.Sequential(",
        "                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),  # BN supplies the bias",
        "                nn.BatchNorm2d(c_out),",
        "                nn.ReLU(inplace=True),",
        "                nn.MaxPool2d(2),                      # halves H and W",
        "            )",
        "        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))",
        "        self.head = nn.Sequential(",
        "            nn.AdaptiveAvgPool2d(1), nn.Flatten(),    # works for any input size >= 8x8",
        "            nn.Dropout(0.2), nn.Linear(128, n_classes),",
        "        )",
        "",
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:",
        "        return self.head(self.features(x))",
        "",
        "def train_step(model, x, y, opt, scaler, device: str) -> float:",
        "    model.train()",
        "    opt.zero_grad(set_to_none=True)",
        "    with torch.autocast(device_type=device, enabled=device == \"cuda\"):   # mixed precision on GPU",
        "        loss = nn.functional.cross_entropy(model(x), y)",
        "    scaler.scale(loss).backward()",
        "    scaler.step(opt)",
        "    scaler.update()",
        "    return loss.item()",
        "",
        "if __name__ == \"__main__\":",
        "    torch.manual_seed(0)",
        "    device = \"cuda\" if torch.cuda.is_available() else \"cpu\"",
        "    model = SmallCNN().to(device)",
        "    x = torch.randn(64, 1, 28, 28, device=device)         # (N, C, H, W): an MNIST-shaped batch",
        "    y = torch.randint(0, 10, (64,), device=device)",
        "    h = x",
        "    for i, block in enumerate(model.features, 1):",
        "        h = block(h)",
        "        print(f\"after block {i}: {tuple(h.shape)}\")",
        "    print(\"parameters:\", sum(p.numel() for p in model.parameters()))",
        "    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)",
        "    scaler = torch.amp.GradScaler(enabled=device == \"cuda\")",
        "    losses = [train_step(model, x, y, opt, scaler, device) for _ in range(20)]",
        "    print(f\"overfit one batch: loss {losses[0]:.2f} -> {losses[-1]:.2f}\")"
      ].join('\n'),
      explain: [
        ["7-13", "The classic block. Padding 1 with a 3×3 kernel preserves size; pooling halves it."],
        ["14-18", "Channels grow as resolution shrinks; global pooling removes the dependence on input size."],
        ["23-31", "One training step with optional mixed precision (loss scaling is for fp16)."],
        ["37-42", "Always print shapes once: most CNN bugs are shape bugs."],
        ["44-47", "Overfitting a single batch is the wiring test, not a quality measure."]
      ]
    },
    {
      title: "RNN vs LSTM: how far back can they see?",
      file: "rnn_np.py",
      desc: "Measures how strongly the first input still affects the final state. Verified output, as vanilla / LSTM: T=1 <code>1.5e+00 / 2.0e-01</code>, T=10 <code>4.2e-02 / 1.6e-01</code>, T=25 <code>6.5e-05 / 3.5e-01</code>, T=50 <code>1.3e-08 / 2.8e-01</code>. Random, untrained weights: it shows the mechanism, not a benchmark.",
      src: [
        "import numpy as np",
        "",
        "def sigmoid(z):",
        "    return 1 / (1 + np.exp(-z))",
        "",
        "def rnn_forward(x, Wx, Wh, b):",
        "    \"\"\"x: (T, d_in) -> final hidden state. h_t = tanh(Wx x_t + Wh h_{t-1} + b).\"\"\"",
        "    h = np.zeros(len(b))",
        "    for x_t in x:",
        "        h = np.tanh(Wx @ x_t + Wh @ h + b)",
        "    return h",
        "",
        "def lstm_forward(x, W, b):",
        "    \"\"\"W: (4*H, d_in + H) holds the forget, input, output and candidate weights.\"\"\"",
        "    H = len(b) // 4",
        "    h, c = np.zeros(H), np.zeros(H)",
        "    for x_t in x:",
        "        z = W @ np.concatenate([x_t, h]) + b",
        "        f, i, o = (sigmoid(z[n * H:(n + 1) * H]) for n in range(3))",
        "        g = np.tanh(z[3 * H:])",
        "        c = f * c + i * g                        # additive path: gradient flows through f, not tanh(Wh h)",
        "        h = o * np.tanh(c)",
        "    return h",
        "",
        "def first_input_influence(fn, x, eps: float = 1e-5) -> float:",
        "    \"\"\"||d h_T / d x_1|| by central differences (autograd does this analytically).\"\"\"",
        "    cols = []",
        "    for j in range(x.shape[1]):",
        "        hi, lo = x.copy(), x.copy()",
        "        hi[0, j] += eps",
        "        lo[0, j] -= eps",
        "        cols.append((fn(hi) - fn(lo)) / (2 * eps))",
        "    return float(np.linalg.norm(np.stack(cols)))",
        "",
        "if __name__ == \"__main__\":",
        "    rng = np.random.default_rng(0)",
        "    d, H = 4, 16",
        "    Wx = rng.normal(0, 0.3, (H, d))",
        "    Wh = 0.9 * np.linalg.qr(rng.normal(size=(H, H)))[0]       # all singular values = 0.9",
        "    rb = np.zeros(H)",
        "    W = rng.normal(0, 0.1, (4 * H, d + H))",
        "    lb = np.zeros(4 * H)",
        "    lb[:H] = 5.0                                              # forget-gate bias: remember by default",
        "",
        "    for T in (1, 10, 25, 50):",
        "        x = rng.normal(size=(T, d))",
        "        r = first_input_influence(lambda s: rnn_forward(s, Wx, Wh, rb), x)",
        "        l = first_input_influence(lambda s: lstm_forward(s, W, lb), x)",
        "        print(f\"T={T:2d}  vanilla {r:.1e}   lstm {l:.1e}\")",
        "    print(\"linear reference, 0.5**9 =\", round(0.5 ** 9, 4))"
      ].join('\n'),
      explain: [
        ["6-11", "The vanilla recurrence: the state is rewritten through a squashing function each step."],
        ["13-23", "LSTM gates: forget, input, output, plus an additive cell state."],
        ["25-33", "Numerical sensitivity of the final state to the first input."],
        ["39", "A recurrent matrix that shrinks vectors, so the influence must decay."],
        ["42-43", "A large forget-gate bias keeps the gate open."]
      ]
    }
  ],
  pitfalls: [
    [
      "Preprocessing mismatch",
      "BGR instead of RGB, 0-255 instead of 0-1, a different resize method or ignored EXIF rotation: accuracy drops with no error. Ship preprocessing code with the model and test a golden image."
    ],
    [
      "Shortcut learning",
      "The network learns the watermark, the scanner or the background that correlates with the label. Split by source (patient, site, camera) and inspect failures on new sources."
    ],
    ["Shuffled time series", "Randomly splitting overlapping windows puts near-copies of test data into training. Split by time and by entity."],
    [
      "State bleeding between users",
      "Reusing a hidden state across unrelated sequences or batch slots mixes histories. Reset or index state by key, and invalidate it when the model version changes."
    ],
    [
      "Untrusted images",
      "A tiny compressed file can decode into gigabytes. Limit bytes and pixel dimensions before decoding, and keep image libraries patched."
    ]
  ],
  prod: [
    "Version the preprocessing, label map and weights as one artefact.",
    "Limit upload size and decoded dimensions; decode in an isolated worker.",
    "Micro-batch requests on the GPU with a maximum wait time to protect latency.",
    "Calibrate confidence on held-out data before using it to route to human review.",
    "Export (ONNX or a compiled graph) only with a parity test against the original model outputs.",
    "Monitor input statistics (brightness, size, sensor range) and prediction mix to catch drift early."
  ],
  debug: {
    title: "Find the bug: the second batch crashes",
    desc: "A GRU is trained on consecutive chunks of long sequences. The first batch works; the second raises <code>RuntimeError: Trying to backward through the graph a second time</code>. Click the faulty line.",
    lang: "python",
    src: [
      "import torch",
      "",
      "def train_stream(rnn, head, loader, opt, hidden: int):",
      "    \"\"\"Truncated BPTT: each batch continues the previous sequences.\"\"\"",
      "    h = torch.zeros(1, loader.batch_size, hidden)",
      "    for x, y in loader:                      # x: (B, T, features)",
      "        out, h_next = rnn(x, h)",
      "        loss = torch.nn.functional.mse_loss(head(out), y)",
      "        opt.zero_grad()",
      "        loss.backward()",
      "        opt.step()",
      "        h = h_next"
    ].join('\n'),
    bad: 12,
    why: "<code>h_next</code> is still attached to the previous batch's autograd graph, which <code>backward()</code> has already freed. Carry only the values: <code>h = h_next.detach()</code>. This truncates backpropagation at the chunk boundary, which is the intent.",
    hint: "What does the carried state still reference besides its numbers?"
  }
});
})();
