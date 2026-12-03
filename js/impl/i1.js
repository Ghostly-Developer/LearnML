/* Implementation layer - Module 1 (ML foundations) */
(function () {

/* ------------------------------------------------------------------ vectors */
LML.addImpl('vectors', {
  deep: `<p><b>Shapes are the type system.</b> Embeddings are stored as an <code>(N, D)</code> matrix <code>M</code>: N rows, D features. Scoring a query <code>q</code> of shape <code>(D,)</code> is <code>M @ q → (N,)</code>, and a batch of Q queries is <code>(Q, D) @ (D, N) → (Q, N)</code>. Multiplying <code>(n, m) @ (m, p)</code> costs about <code>n·m·p</code> multiply-adds, so exact search is <b>O(N·D)</b> per query. For 1M vectors of 384 dimensions that is 384M multiply-adds: tens of milliseconds on a CPU (an estimate that depends heavily on BLAS and threads).</p>
<p><b>Why vectorised code is far faster than a loop.</b> NumPy hands the whole matrix to a BLAS routine that runs SIMD instructions on several cores over contiguous memory. A Python loop pays interpreter overhead per element, often 100× slower or worse. The same idea is why GPUs matter: they run huge matrix products in parallel.</p>
<p><b>Broadcasting</b> aligns shapes from the right; two dimensions are compatible when they are equal or one of them is 1. It is convenient and also dangerous: <code>(N,) - (N, 1)</code> silently produces an <code>(N, N)</code> matrix instead of raising.</p>
<p><b>Why normalise.</b> For unit vectors, dot product equals cosine, and <code>|a−b|² = 2 − 2·cos</code>. Cosine, dot product and Euclidean distance then give the same ranking, so you do the division once at write time and each query is a plain matrix-vector product. Do not normalise if vector length carries meaning (for example some recommender models that encode popularity in the norm).</p>
<p><b>Memory and precision.</b> float32 costs 4 bytes per value: <code>N·D·4</code>, so 1M × 384 is about 1.5 GB and 1M × 1536 about 6.1 GB. float16 halves it and int8 quarters it, trading some recall. NumPy defaults to float64, which doubles memory for no retrieval benefit. Past a few million vectors, approximate indexes (HNSW, IVF) give up exactness for sub-linear query time; keep a brute-force path to measure their recall.</p>`,
  diagrams: [
    { type: 'flow', title: 'Exact vector search service', caption: 'The offline path (top) writes unit-length vectors once; the online path (bottom) must use the <b>same embedding model and version</b>. The query vector returns to the API, which scores it against the matrix (second diagram). Row i of the matrix and of the metadata must always refer to the same document.', cols: [
      [{ id: 'src', label: 'Source documents', sub: 'DB rows, files', kind: 'store' }, { id: 'cli', label: 'Client', sub: 'search query', kind: 'user' }],
      [{ id: 'wrk', label: 'Index worker', sub: 'batch, normalise', kind: 'worker' }, { id: 'api', label: 'Search API', sub: 'validate, top-k', kind: 'service' }],
      [{ id: 'emb', label: 'Embedding model', sub: 'text to (D,) float32', kind: 'model' }],
      [{ id: 'mat', label: 'Vector matrix', sub: '(N, D) unit rows', kind: 'store' }, { id: 'meta', label: 'Metadata table', sub: 'id, text, model ver', kind: 'store' }]],
      edges: [['src', 'wrk', 'changes'], ['cli', 'api', 'query'], ['wrk', 'emb', 'texts'], ['api', 'emb', 'text'], ['emb', 'mat', 'vectors'], ['api', 'meta', 'ids']],
      groups: [{ label: 'Your backend', ids: ['wrk', 'api', 'emb', 'mat', 'meta'] }] },
    { type: 'seq', title: 'One query, with shapes', actors: ['Client', 'Search API', 'Embedder', 'Vector index'], msgs: [
      ['Client', 'Search API', 'POST /search {q, k}'], ['Search API', 'Embedder', 'embed(q)'], ['Embedder', 'Search API', '(384,) float32', 'dashed'],
      ['Search API', 'Search API', 'q /= norm(q)'], ['Search API', 'Vector index', 'scores = M @ q'], ['Vector index', 'Vector index', 'top-k select'],
      ['Search API', 'Vector index', 'O(N·D) work per query, no index', 'note'], ['Vector index', 'Search API', 'k ids + scores', 'dashed'], ['Search API', 'Client', 'results', 'dashed']] }
  ],
  steps: [
    'Fix the contract first: embedding model name and version, dimension <code>D</code>, dtype <code>float32</code>, and whether vectors are normalised. Store these next to the data.',
    'Implement cosine from scratch and test it on the lesson numbers (0.98 and 0.21) before using any library.',
    'Normalise at write time, reject zero or wrong-shaped vectors, and keep ids aligned with matrix rows.',
    'Score with one matrix-vector product, then select top-k with <code>argpartition</code> and sort only those k.',
    'Process large matrices in chunks so peak memory stays bounded; memory-map the file if it does not fit comfortably in RAM.',
    'Measure latency at your expected N. Move to an ANN index (pgvector HNSW, FAISS) only when exact search misses the budget, and keep exact search as the recall baseline.'
  ],
  code: [
    { title: 'Cosine and top-k search from scratch', file: 'cosine_search.py', desc: 'Reproduces the lesson example, then scores 100,000 random 384-d vectors with one matrix-vector product. Needs only NumPy.', lang: 'python', src: String.raw`import numpy as np

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """cos(theta) = a.b / (|a||b|) -- direction only, length divided out."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

q = np.array([0.9, 0.1, 0.0])
a = np.array([0.8, 0.2, 0.1])
b = np.array([0.1, 0.9, 0.3])
print(round(cosine(q, a), 2), round(cosine(q, b), 2))  # 0.98 0.21
print(round(cosine(q, 10 * a), 2))                      # 0.98  (scale does not matter)

# One query against N documents: a single matrix-vector product.
rng = np.random.default_rng(0)
docs = rng.normal(size=(100_000, 384)).astype(np.float32)   # (N, D)
query = rng.normal(size=384).astype(np.float32)             # (D,)

docs /= np.linalg.norm(docs, axis=1, keepdims=True)         # normalise ONCE, at write time
query /= np.linalg.norm(query)

scores = docs @ query                                       # (N, D) @ (D,) -> (N,)
k = 5
top = np.argpartition(-scores, k)[:k]                       # O(N) selection, unordered
top = top[np.argsort(-scores[top])]                         # sort only the k winners
print(scores.shape, top.shape)                              # (100000,) (5,)
print(np.array_equal(top, np.argsort(-scores)[:k]))         # True`,
      explain: [['3-5', 'Cosine: dot product divided by both lengths.'], ['7-11', 'The lesson vectors; scaling a document by 10 leaves the score unchanged.'], ['18-19', 'Divide each <b>row</b> (<code>axis=1</code>) by its own length; <code>keepdims</code> keeps shape (N, 1) so it broadcasts.'], ['21', 'All N cosine scores in one BLAS call.'], ['23-24', '<code>argpartition</code> finds the k best in O(N); only those are sorted, instead of O(N log N) for everything.']] },
    { title: 'Broadcasting without blowing up memory', file: 'pairwise.py', desc: 'All-pairs distances between 1,000 queries and 5,000 documents, written so that no (Q, N, D) intermediate is ever allocated.', lang: 'python', src: String.raw`import numpy as np

rng = np.random.default_rng(1)
A = rng.normal(size=(1_000, 128)).astype(np.float32)   # 1,000 queries
B = rng.normal(size=(5_000, 128)).astype(np.float32)   # 5,000 documents

# Naive broadcasting: (1000,1,128) - (1,5000,128) -> (1000,5000,128) = 2.5 GB of float32!
# d2_naive = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)

# Expand |a-b|^2 = |a|^2 + |b|^2 - 2 a.b  -> one matmul, result is only (1000, 5000)
a2 = (A * A).sum(axis=1, keepdims=True)                # (1000, 1)
b2 = (B * B).sum(axis=1)[None, :]                      # (1, 5000)
d2 = a2 + b2 - 2.0 * (A @ B.T)                         # broadcasts to (1000, 5000)
d2 = np.maximum(d2, 0.0)                               # rounding can give tiny negatives

# Check against the memory-hungry version on a small slice.
d2_ref = ((A[:50, None, :] - B[None, :, :]) ** 2).sum(-1)
print(d2.shape, np.abs(d2[:50] - d2_ref).max() < 1e-2)  # (1000, 5000) True

# On unit vectors the two metrics agree: |a-b|^2 = 2 - 2 cos(a, b)
An = A / np.linalg.norm(A, axis=1, keepdims=True)
Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
cos = An @ Bn.T
d2u = 2 - 2 * cos
nearest_cos, nearest_l2 = cos.argmax(axis=1), d2u.argmin(axis=1)
print((nearest_cos == nearest_l2).all())               # True`,
      explain: [['7-8', 'The tempting one-liner materialises every pairwise difference: 1000 × 5000 × 128 × 4 bytes.'], ['11-13', 'Column vector (1000, 1) plus row vector (1, 5000) broadcasts to a full grid; the cross term is a single matmul.'], ['14', 'Float cancellation can leave values like -1e-6, which would become NaN under a square root.'], ['21-26', 'On unit vectors, highest cosine and smallest distance pick the same neighbour.']] },
    { title: 'A small exact-search index', file: 'vector_index.py', desc: 'The production-shaped version: input validation, normalise-on-write, chunked scoring and persistence.', lang: 'python', src: String.raw`from __future__ import annotations
import numpy as np

class VectorIndex:
    """Exact (brute-force) cosine index. Fine up to ~1M x 384 float32 (1.5 GB)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.vecs = np.empty((0, dim), dtype=np.float32)
        self.ids: list[str] = []

    def add(self, ids: list[str], vecs: np.ndarray) -> None:
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape != (len(ids), self.dim):
            raise ValueError(f"expected ({len(ids)}, {self.dim}), got {vecs.shape}")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        if not (np.isfinite(norms) & (norms > 0)).all():
            raise ValueError("zero or non-finite vector cannot be normalised")
        self.vecs = np.vstack([self.vecs, vecs / norms])   # unit length at write time
        self.ids.extend(ids)

    def search(self, query: np.ndarray, k: int = 5, chunk: int = 200_000):
        q = np.asarray(query, dtype=np.float32)
        q = q / np.linalg.norm(q)
        best: list[tuple[float, int]] = []
        for start in range(0, len(self.ids), chunk):       # bounded memory per pass
            s = self.vecs[start:start + chunk] @ q
            kk = min(k, len(s))
            idx = np.argpartition(-s, kk - 1)[:kk]
            best += [(float(s[i]), start + int(i)) for i in idx]
        best.sort(reverse=True)
        return [(self.ids[i], score) for score, i in best[:k]]

    def save(self, path: str) -> None:
        np.save(path + ".npy", self.vecs)
        with open(path + ".ids", "w", encoding="utf-8") as f:
            f.write("\n".join(self.ids))

if __name__ == "__main__":
    idx = VectorIndex(3)
    idx.add(["match-report", "stock-news"], np.array([[0.8, 0.2, 0.1], [0.1, 0.9, 0.3]]))
    for doc_id, score in idx.search(np.array([0.9, 0.1, 0.0]), k=2):
        print(f"{doc_id:14s} {score:.2f}")
    # match-report   0.98
    # stock-news     0.21`,
      explain: [['12-20', 'Validate shape and values at the boundary, then store unit vectors. <code>vstack</code> copies the whole matrix, so add in batches.'], ['26-30', 'Score one chunk at a time and keep only each chunk\'s top candidates.'], ['31-32', 'Merge the candidates: the global top-k is always among the per-chunk top-k.'], ['34-37', 'Persist matrix and ids together; in a real system write atomically and record the model version.']] }
  ],
  pitfalls: [
    ['Mixing embedding models', 'Vectors from different models (or versions) live in unrelated spaces. Same dimension means no error, just nonsense results. Store a <code>model_version</code> with every row, filter on it, and re-embed everything when you upgrade (dual-write, then switch reads).'],
    ['Silent broadcasting', 'Subtracting a <code>(N, 1)</code> array from a <code>(N,)</code> array yields <code>(N, N)</code>: wrong numbers and sudden memory spikes. Assert shapes at function boundaries and prefer <code>keepdims=True</code>.'],
    ['float64 by accident', '<code>np.array</code> of Python floats and many JSON loaders give float64: double the memory and noticeably slower matmuls. Cast to float32 on ingest.'],
    ['Zero vectors and NaN', 'Empty text or a failed embedding call can produce a zero vector; normalising it gives NaN, and NaN scores corrupt sorting. Reject it at write time.'],
    ['Row/id drift', 'Deleting from the matrix but not from the id list (or reordering one) returns the wrong documents with confident scores. Keep them in one transaction, or use a database that stores id and vector in the same row.']
  ],
  prod: [
    'Every stored vector carries <b>model name, version, dimension</b>; queries are rejected if they do not match.',
    'Vectors are float32, L2-normalised on write, validated for NaN, infinity and zero length.',
    'Memory budget computed up front: <code>N × D × 4</code> bytes plus headroom for copies during rebuilds.',
    'Index updates are idempotent (upsert by document id) and driven by a queue, so retries do not duplicate rows.',
    'A fixed set of queries with expected results runs in CI to catch model or preprocessing changes.',
    'p95 search latency and result score distribution are exported as metrics.'
  ],
  debug: { title: 'Find the bug: odd search results', desc: 'This index builds and runs without errors, but the rankings make no sense. Click the faulty line.', lang: 'python', src: String.raw`import numpy as np

def build_index(vectors: np.ndarray) -> np.ndarray:
    """Return the (N, D) embeddings as unit-length float32 rows."""
    v = vectors.astype(np.float32)
    return v / np.linalg.norm(v, axis=0, keepdims=True)

def search(index: np.ndarray, query: np.ndarray, k: int = 5) -> np.ndarray:
    q = query / np.linalg.norm(query)
    scores = index @ q
    return np.argsort(-scores)[:k]`, bad: 6, why: '<code>axis=0</code> divides each <i>column</i> (feature) by its norm across all documents. The result still has shape (N, D), so nothing fails, but rows are not unit vectors. It must be <code>axis=1</code>.', hint: 'In an (N, D) matrix, which axis do you reduce to get one length per document?' }
});

/* -------------------------------------------------------------- probability */
LML.addImpl('probability', {
  deep: `<p><b>Floating point is the real enemy of softmax.</b> <code>exp(z)</code> overflows float32 once z passes about 88.7 (float64 about 709), giving <code>inf/inf = NaN</code>. Softmax is unchanged when the same constant is subtracted from every logit, so subtract the maximum first. The same shift gives <b>log-sum-exp</b>: <code>log Σ e^z = m + log Σ e^(z−m)</code>, and therefore <code>log_softmax(z) = z − logsumexp(z)</code>. Libraries compute the loss straight from logits for this reason: taking <code>log(softmax(z))</code> in two steps turns tiny probabilities into <code>log(0) = −inf</code>.</p>
<p><b>Multiply probabilities by adding logs.</b> The probability of a 500-token sequence is a product of 500 numbers below 1, which underflows quickly. Summing log-probabilities is stable, and <code>exp(−mean log p)</code> is <i>perplexity</i>.</p>
<p><b>Sampling from a categorical</b> is inverse-CDF sampling: build the cumulative sum, draw <code>u ∈ [0,1)</code>, find the first index whose cumulative value exceeds u. That is O(V) for a vocabulary of V tokens. The Gumbel-max trick (add Gumbel noise to logits, take the argmax) draws from the same distribution and is easy to vectorise. A fixed seed makes runs repeatable on one setup; across hardware, batching or library versions, hosted model APIs do not generally guarantee identical outputs, even at temperature 0.</p>
<p><b>Calibration is separate from accuracy.</b> A model is calibrated if predictions made with 80% confidence are right about 80% of the time. Modern networks are often overconfident. Measure it with a reliability table or <b>expected calibration error</b> (ECE) on held-out data. <b>Temperature scaling</b> fixes much of it with one parameter fitted on validation data; it never changes the argmax, so accuracy stays the same. Refit after retraining or when the input mix shifts.</p>
<p><b>Thresholds are business decisions.</b> Precision depends on the base rate (Bayes), so a threshold tuned on a balanced dataset will flood you with false alarms in production traffic where positives are rare.</p>`,
  diagrams: [
    { type: 'flow', title: 'From logits to a decision, with calibration', caption: 'The request path (top) turns logits into probabilities using a temperature <b>T</b> that an offline job (bottom) fits on labelled holdout data. T is versioned configuration tied to one model version.', cols: [
      [{ id: 'cli', label: 'Client', sub: 'request', kind: 'user' }, { id: 'hold', label: 'Labelled holdout', sub: 'recent, real mix', kind: 'store' }],
      [{ id: 'api', label: 'API service', sub: 'validate input', kind: 'service' }, { id: 'cal', label: 'Calibration job', sub: 'minimise NLL over T', kind: 'worker' }],
      [{ id: 'mod', label: 'Classifier model', sub: 'outputs logits', kind: 'model' }, { id: 'cfg', label: 'Model config', sub: 'T, thresholds', kind: 'store' }],
      [{ id: 'sm', label: 'Stable softmax', sub: 'softmax(z / T)', kind: 'service' }, { id: 'log', label: 'Prediction log', sub: 'p, label later', kind: 'store' }],
      [{ id: 'dec', label: 'Decision policy', sub: 'act / review / drop', kind: 'service' }]],
      edges: [['cli', 'api', 'input'], ['api', 'mod', 'features'], ['mod', 'sm', 'logits'], ['sm', 'dec', 'probs'], ['sm', 'log', 'record'], ['hold', 'cal', 'logits, y'], ['cal', 'cfg', 'fit T'], ['cfg', 'sm', 'T']] },
    { type: 'seq', title: 'One generated token in a language model', actors: ['Client', 'Server', 'Model', 'Sampler'], msgs: [
      ['Client', 'Server', 'prompt, temperature'], ['Server', 'Model', 'token ids'], ['Model', 'Sampler', 'logits, one per token'],
      ['Sampler', 'Sampler', 'z / T, softmax'], ['Sampler', 'Sampler', 'draw from p'], ['Sampler', 'Server', 'token id, logprob', 'dashed'],
      ['Server', 'Sampler', 'Repeats once per token until stop or limit', 'note'], ['Server', 'Client', 'stream text', 'dashed']] }
  ],
  steps: [
    'Write <code>logsumexp</code>, <code>log_softmax</code> and <code>softmax</code> once, with an explicit <code>axis</code>, and test them on logits near ±1000.',
    'Keep everything in log space for losses and sequence scores; exponentiate only when you need to display or sample.',
    'Sample with a seeded <code>np.random.Generator</code> and verify empirical frequencies against the theoretical ones.',
    'Collect a labelled holdout set that matches production class balance, and compute a reliability table and ECE.',
    'Fit a temperature on one half, report ECE on the other half, and store T next to the model version.',
    'Choose decision thresholds from the cost of false positives and false negatives at the real base rate.'
  ],
  code: [
    { title: 'Numerically stable softmax and cross-entropy', file: 'softmax.py', desc: 'Shows the naive version failing and the log-sum-exp version working. Reproduces the lesson probabilities.', lang: 'python', src: String.raw`import numpy as np

def softmax_naive(z: np.ndarray) -> np.ndarray:
    e = np.exp(z)
    return e / e.sum()

def logsumexp(z: np.ndarray, axis: int = -1) -> np.ndarray:
    m = z.max(axis=axis, keepdims=True)             # shift so the largest exponent is 0
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)

def log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    return z - np.expand_dims(logsumexp(z, axis), axis)

def softmax(z: np.ndarray, T: float = 1.0, axis: int = -1) -> np.ndarray:
    return np.exp(log_softmax(z / T, axis))

z = np.array([2.0, 1.0, 0.0])
print(softmax(z).round(3))                          # [0.665 0.245 0.09 ]
print(softmax(z, T=0.5).round(3), softmax(z, T=3).round(3))
# [0.867 0.117 0.016] [0.448 0.321 0.23 ]

big = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(all="ignore"):
    print(softmax_naive(big))                       # [nan nan nan]  (exp overflows to inf)
print(softmax(big).round(3))                        # [0.09  0.245 0.665]

# Cross-entropy of the true class straight from logits -- never softmax then log.
y = 0
print(round(float(-log_softmax(z)[y]), 3))          # 0.408`,
      explain: [['7-9', 'Log-sum-exp: after subtracting the max, the largest term is exactly e⁰ = 1, so nothing overflows.'], ['11-15', 'Everything else is built on it. Temperature divides the logits before normalising.'], ['17-20', 'T below 1 sharpens, above 1 flattens; the ranking never changes.'], ['22-25', 'Same relative logits, shifted by 1000: naive gives NaN, stable gives the right answer.'], ['27-29', 'Loss for true class 0 is −log p₀.']] },
    { title: 'Bayes over base rates, and three ways to sample', file: 'bayes_sampling.py', desc: 'Vectorised posterior for several priors, then categorical sampling by <code>choice</code>, inverse CDF and Gumbel-max.', lang: 'python', src: String.raw`import numpy as np

# --- Bayes with natural frequencies, vectorised over priors -----------------
def posterior(prior: np.ndarray, sens: float, fpr: float) -> np.ndarray:
    """P(sick | positive) = sens*prior / (sens*prior + fpr*(1-prior))."""
    tp = sens * prior
    fp = fpr * (1.0 - prior)
    return tp / (tp + fp)

priors = np.array([0.001, 0.01, 0.10, 0.30])
print(posterior(priors, sens=0.90, fpr=0.05).round(3))   # [0.018 0.154 0.667 0.885]

# --- Sampling from a categorical distribution -------------------------------
rng = np.random.default_rng(42)
p = np.array([0.665, 0.245, 0.090])                      # mat, sofa, moon

draws = rng.choice(len(p), size=100_000, p=p)
print(np.bincount(draws, minlength=3) / draws.size)      # close to p (sampling noise)

# Inverse-CDF sampling: the idea behind choice() and behind top-p code.
cdf = np.cumsum(p)
u = rng.random(100_000)
draws2 = np.minimum(np.searchsorted(cdf, u, side="right"), len(p) - 1)
print(np.bincount(draws2, minlength=3) / u.size)         # close to p again

# Gumbel-max trick: sample directly from logits, no softmax needed.
logits = np.log(p)
g = rng.gumbel(size=(100_000, 3))
print(np.bincount((logits + g).argmax(axis=1), minlength=3) / 100_000)`,
      explain: [['4-8', 'True positives over all positives. Works for a scalar or an array of priors.'], ['11', 'The 1% prior gives the lesson\'s 15.4%; at 0.1% fewer than 2% of positives are real.'], ['17-18', 'Empirical frequencies should match p to within sampling noise.'], ['21-24', 'Binary search in the cumulative sum; the clamp guards against a CDF that ends at 0.9999999.'], ['27-29', 'argmax of logits plus Gumbel noise is an exact categorical sample.']] },
    { title: 'Measure and fix calibration', file: 'calibration.py', desc: 'A synthetic overconfident classifier, ECE before and after temperature scaling. T is fitted on validation data and reported on separate test data.', lang: 'python', src: String.raw`import numpy as np

def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

def nll(logits, y, T=1.0):
    return float(-log_softmax(logits / T)[np.arange(len(y)), y].mean())

def ece(probs, y, bins=10):
    """Expected calibration error: |accuracy - confidence| averaged over bins."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    hit = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return total

rng = np.random.default_rng(7)
n, C = 5000, 4
true_logits = rng.normal(size=(n, C))
true_logits[np.arange(n), rng.integers(0, C, n)] += 1.5
probs_true = np.exp(log_softmax(true_logits))
y = np.array([rng.choice(C, p=pr) for pr in probs_true])   # labels follow probs_true
logits = 3.0 * true_logits                                  # the overconfident model

val, test = slice(0, 2500), slice(2500, None)
grid = np.linspace(0.5, 5, 91)
T = grid[np.argmin([nll(logits[val], y[val], t) for t in grid])]  # validation only

p_before = np.exp(log_softmax(logits[test]))
p_after = np.exp(log_softmax(logits[test] / T))
print(f"T = {T:.2f}")                                       # T = 3.05
print(f"ECE before {ece(p_before, y[test]):.3f}  after {ece(p_after, y[test]):.3f}")
# ECE before 0.248  after 0.027
print((p_before.argmax(1) == p_after.argmax(1)).all())     # True: same predictions`,
      explain: [['10-20', 'Group predictions by confidence; in each bin compare actual hit rate with average confidence, weighted by bin size.'], ['22-28', 'Build data where the honest probabilities are known, then triple the logits to make the model overconfident.'], ['30-32', 'One-parameter search for the T with lowest negative log-likelihood. A grid is enough.'], ['34-39', 'Report on data not used to fit T. Dividing by T cannot change the argmax.']] }
  ],
  pitfalls: [
    ['Softmax along the wrong axis', 'On a <code>(batch, classes)</code> array, summing over everything still returns plausible-looking numbers and the same argmax, so it survives demos. Always pass <code>axis</code> and assert that rows sum to 1.'],
    ['Treating softmax as confidence', 'A top probability of 0.98 does not mean 98% correct, especially on inputs unlike the training data: softmax must sum to 1 over the classes it knows, even for garbage. Calibrate, and add an explicit reject or human-review path.'],
    ['Ignoring the base rate', 'A model evaluated on 50/50 data and deployed where positives are 0.1% will have far lower precision. Evaluate on the production mix, or reweight with Bayes before setting thresholds.'],
    ['Epsilon patches', '<code>log(p + 1e-9)</code> hides the instability and caps the loss at an arbitrary value. Work from logits with <code>log_softmax</code> instead.'],
    ['Assuming determinism', 'Retries of a sampled call can return different answers. If a request must be idempotent, store the first result under an idempotency key instead of re-sampling.']
  ],
  prod: [
    'Losses and scores are computed from logits in log space; no <code>log(softmax(x))</code> anywhere.',
    'Calibration (ECE and a reliability table) is measured per model version and per important segment.',
    'Temperature and thresholds live in versioned config next to the model, not hard-coded.',
    'Predictions and probabilities are logged so they can be joined with late-arriving labels.',
    'Non-finite values in logits or probabilities raise an alert instead of flowing downstream.',
    'Random seeds are set and recorded for offline experiments.'
  ],
  debug: { title: 'Find the bug: batch probabilities', desc: 'The argmax looks right on every test, but downstream thresholds almost never fire. Click the faulty line.', lang: 'python', src: String.raw`import numpy as np

def softmax_batch(logits: np.ndarray) -> np.ndarray:
    """logits: (batch, classes) -> probabilities for each row."""
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum()

probs = softmax_batch(np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 5.0]]))
flagged = probs.max(axis=1) > 0.6`, bad: 7, why: '<code>e.sum()</code> normalises over the whole batch, so all probabilities in the batch sum to 1 and each shrinks as the batch grows. Use <code>e.sum(axis=1, keepdims=True)</code>.', hint: 'What should each row of the output add up to?' }
});

/* ----------------------------------------------------------- learning-types */
LML.addImpl('learning-types', {
  deep: `<p><b>The estimator contract.</b> In scikit-learn, <code>fit(X, y)</code> learns state, <code>predict</code> or <code>transform</code> applies it. Unsupervised estimators take only X. A <code>Pipeline</code> chains preprocessing and model into one object, so the statistics learned from training data (means, standard deviations, centroids) travel with the model to serving. Treat that fitted pipeline as the deployable artifact.</p>
<p><b>k-NN costs.</b> Training is free (store the data); prediction is O(N·D) per query, and memory grows with the dataset. It is the same operation as vector search, so ANN indexes apply. Small k gives a jagged, high-variance boundary; large k smooths it and eventually just predicts the majority class. Distances are only meaningful when features share a scale: an <code>income</code> column in the tens of thousands would drown <code>age</code>.</p>
<p><b>k-means internals.</b> Lloyd's algorithm lowers <i>inertia</i> (sum of squared distances to the assigned centre) at every step, costing O(N·k·D) per iteration. It converges to a <i>local</i> optimum, so libraries use k-means++ seeding and several restarts (<code>n_init</code>). It assumes roughly round, similar-sized clusters.</p>
<p><b>Judging clusters without labels.</b> Inertia always falls as k grows, so it cannot choose k alone. The <b>silhouette</b> score compares each point's mean distance to its own cluster (a) with that to the nearest other cluster (b): <code>(b − a) / max(a, b)</code>, from −1 to 1. It costs O(N²), so score a sample on large data. A good score does not prove the segments are useful.</p>
<p><b>Labels are the budget.</b> A learning curve (accuracy against labelled examples) tells you whether buying more labels will help. <b>Active learning</b> asks humans to label the cases the model is least sure about, which often reaches a target accuracy with fewer labels. Keep the evaluation set randomly sampled, otherwise your metrics describe only the hard cases. LLM-assisted pre-labelling can cut cost, but spot-check it against human labels.</p>`,
  diagrams: [
    { type: 'flow', title: 'Supervised and unsupervised paths over the same data', caption: 'Top: labels are bought through a queue and train a model. Bottom: clustering needs no labels, but a person must still interpret the segments. Clusters often become the first draft of a label taxonomy.', cols: [
      [{ id: 'data', label: 'Raw events', sub: 'rows, documents', kind: 'store' }],
      [{ id: 'q', label: 'Labelling queue', sub: 'sampled items', kind: 'queue' }, { id: 'clu', label: 'Clustering job', sub: 'scale + k-means', kind: 'worker' }],
      [{ id: 'ann', label: 'Annotators', sub: 'guidelines, review', kind: 'user' }, { id: 'seg', label: 'Segment table', sub: 'id, cluster, version', kind: 'store' }],
      [{ id: 'tr', label: 'Training job', sub: 'fit pipeline', kind: 'worker' }, { id: 'an', label: 'Analyst', sub: 'names the segments', kind: 'user' }],
      [{ id: 'reg', label: 'Model registry', sub: 'pipeline artifact', kind: 'store' }]],
      edges: [['data', 'q', 'sample'], ['q', 'ann', 'tasks'], ['ann', 'tr', 'labels'], ['tr', 'reg', 'publish'], ['data', 'clu', 'features'], ['clu', 'seg', 'assign'], ['seg', 'an', 'review']] },
    { type: 'seq', title: 'Serving a supervised model without skew', actors: ['Client', 'API', 'Pipeline', 'Registry'], msgs: [
      ['API', 'Registry', 'load pipeline v7'], ['Registry', 'API', 'scaler + model', 'dashed'], ['Client', 'API', 'POST /predict'],
      ['API', 'Pipeline', 'raw features'], ['Pipeline', 'Pipeline', 'scale (stored)'], ['Pipeline', 'Pipeline', 'k-NN vote'],
      ['API', 'Pipeline', 'Never call fit at request time', 'note'], ['Pipeline', 'API', 'label, score', 'dashed'], ['API', 'Client', 'prediction', 'dashed']] }
  ],
  steps: [
    'Write down the decision the output will drive. If you can define a correct answer and obtain examples of it, go supervised; if you are exploring structure, start unsupervised.',
    'Split off a test set <b>before</b> looking at statistics; split by time or by customer if rows are related.',
    'Put preprocessing and model in one <code>Pipeline</code> and tune hyper-parameters with cross-validation on the training part only.',
    'Compare against a trivial baseline (majority class) so you know the model adds value.',
    'For clustering, scale features, try a range of k, check silhouette and stability across seeds, then inspect real members of each cluster.',
    'Plot a learning curve to decide whether more labels are worth their price, and which items to label next.'
  ],
  code: [
    { title: 'k-NN and k-means from scratch', file: 'knn_kmeans.py', desc: 'The two playground algorithms in NumPy. Only k-NN receives labels.', lang: 'python', src: String.raw`import numpy as np

def knn_predict(X, y, Xnew, k=3):
    """Supervised: vote among the k closest labelled points. 'Training' = storing X, y."""
    d2 = ((Xnew[:, None, :] - X[None, :, :]) ** 2).sum(-1)   # (n_new, n_train)
    near = np.argsort(d2, axis=1)[:, :k]
    return np.array([np.bincount(y[row]).argmax() for row in near])

def kmeans(X, k, iters=100, seed=0):
    """Unsupervised: alternate assign / update until the centres stop moving."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        labels = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1).argmin(1)
        new = np.array([X[labels == j].mean(0) if (labels == j).any() else C[j]
                        for j in range(k)])
        if np.allclose(new, C):
            break
        C = new
    inertia = float(((X - C[labels]) ** 2).sum())
    return C, labels, inertia

rng = np.random.default_rng(0)
centres = np.array([[0, 0], [5, 5], [0, 5]])
y = np.repeat([0, 1, 2], 100)
X = centres[y] + rng.normal(scale=0.8, size=(300, 2))

print(knn_predict(X, y, np.array([[4.5, 4.8], [0.2, 0.1]])))   # [1 0]

# k-means depends on its random start: run several and keep the lowest inertia.
C, labels, inertia = min((kmeans(X, 3, seed=s) for s in range(10)), key=lambda r: r[2])
print(C[np.lexsort((C[:, 0], C[:, 1]))].round(1))   # close to (0,0), (5,5), (0,5)
print(round(inertia, 1))                            # 379.1`,
      explain: [['3-7', 'All distances at once, take the k smallest per row, majority vote.'], ['9-12', 'Initial centres are k random data points. No labels anywhere.'], ['13-19', 'Assign each point to its nearest centre, move each centre to the mean of its points; an empty cluster keeps its old centre.'], ['30-31', 'Several restarts, keep the best: the same idea as <code>n_init</code>.']] },
    { title: 'scikit-learn: pipeline, split and silhouette', file: 'pipeline.py', desc: 'k-NN with scaling inside cross-validation, then k-means with k chosen by silhouette. Requires scikit-learn.', lang: 'python', src: String.raw`import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --- Supervised: scale -> k-NN, k chosen by cross-validation on train only ---
X, y = make_moons(n_samples=600, noise=0.25, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

pipe = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier())])
search = GridSearchCV(pipe, {"knn__n_neighbors": [1, 3, 5, 9, 15, 31]}, cv=5)
search.fit(X_tr, y_tr)                      # the scaler is re-fitted inside every fold
print(search.best_params_, round(search.best_score_, 3))   # {'knn__n_neighbors': 5} 0.951
print("test accuracy", round(search.score(X_te, y_te), 3))  # 0.913

# --- Unsupervised: pick k with the silhouette score, no labels used ----------
Xb, _ = make_blobs(n_samples=600, centers=4, cluster_std=0.9, random_state=3)
Xb = StandardScaler().fit_transform(Xb)
scores = {}
for k in range(2, 8):
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xb)
    scores[k] = silhouette_score(Xb, labels)
print({k: round(float(v), 2) for k, v in scores.items()})
# {2: 0.64, 3: 0.63, 4: 0.76, 5: 0.65, 6: 0.55, 7: 0.45}
print("best k:", max(scores, key=scores.get))               # 4

# k-means assumes round blobs: on two moons it cannot recover the true groups.
moon_labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(X)
print("moons ARI", round(adjusted_rand_score(y, moon_labels), 2))   # 0.26 (1.0 = perfect)`,
      explain: [['12', 'The test set is carved off first and stratified to keep class proportions.'], ['14-16', 'Because the scaler is inside the pipeline, each CV fold learns mean and std from its own training portion.'], ['17-18', 'Cross-validation score picks k; the test score is the honest estimate.'], ['21-29', 'Silhouette peaks at the true number of blobs.'], ['32-33', 'Adjusted Rand index against the hidden truth shows k-means failing on non-round shapes.']] },
    { title: 'Spending a label budget', file: 'label_budget.py', desc: 'Learning curves for random labelling versus uncertainty sampling, averaged over 10 seeds. Requires scikit-learn.', lang: 'python', src: String.raw`import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=6000, n_features=30, n_informative=8,
                           class_sep=0.8, random_state=0)
X_pool, X_test, y_pool, y_test = train_test_split(X, y, test_size=2000, random_state=0)

def run(strategy: str, budget: int = 400, step: int = 40, seed: int = 0) -> list[float]:
    """Buy labels in batches and record test accuracy after each purchase."""
    rng = np.random.default_rng(seed)
    labelled = list(rng.choice(len(X_pool), step, replace=False))
    history = []
    while True:
        model = LogisticRegression(max_iter=1000).fit(X_pool[labelled], y_pool[labelled])
        history.append(model.score(X_test, y_test))
        if len(labelled) >= budget:
            return history
        rest = np.setdiff1d(np.arange(len(X_pool)), labelled)
        if strategy == "random":
            pick = rng.choice(rest, step, replace=False)
        else:                                      # uncertainty sampling
            p = model.predict_proba(X_pool[rest])[:, 1]
            pick = rest[np.argsort(np.abs(p - 0.5))[:step]]
        labelled.extend(pick)

curves = {s: np.mean([run(s, seed=i) for i in range(10)], axis=0)
          for s in ("random", "uncertain")}
for n, r, u in zip(range(40, 401, 40), curves["random"], curves["uncertain"]):
    print(f"labels={n:3d}  random={r:.3f}  uncertainty={u:.3f}")
# labels=120  random=0.844  uncertainty=0.863
# labels=400  random=0.878  uncertainty=0.892`,
      explain: [['6-8', 'A large unlabelled pool (labels hidden until bought) and a fixed random test set.'], ['15-19', 'Retrain after each batch and record the learning-curve point.'], ['20-26', 'Random baseline versus picking the items whose predicted probability is closest to 0.5.'], ['28-33', 'Average over seeds; one run is too noisy to compare strategies.']] }
  ],
  pitfalls: [
    ['Train/serve skew', 'Re-implementing feature scaling in the API (or calling <code>fit</code> on request batches) yields different inputs from training. Serialise the whole fitted pipeline, and load only artifacts you trust: pickle can execute code.'],
    ['Rows that are not independent', 'A random split puts the same customer or near-duplicate document on both sides. Use group or time-based splits.'],
    ['Accuracy on imbalanced data', 'With 1% fraud, predicting "never fraud" scores 99%. Report precision, recall and the confusion matrix against a baseline.'],
    ['Cluster ids that move', 'Retraining k-means can renumber or redraw clusters, silently breaking anything keyed on "segment 2". Version the model and map new clusters to stable business names.'],
    ['Noisy labels', 'Annotators disagreeing puts a ceiling on achievable accuracy. Measure inter-annotator agreement and fix the guidelines before tuning models.']
  ],
  prod: [
    'The deployed artifact is the full fitted pipeline plus library versions, data snapshot id and metrics.',
    'A baseline (majority class or simple rule) is reported next to every model metric.',
    'The evaluation set is randomly sampled from production traffic and refreshed on a schedule.',
    'Labelling has written guidelines, agreement checks and an audit trail.',
    'Feature distributions at serving time are monitored against training statistics.',
    'Ground-truth feedback (outcomes, corrections) is captured so the next model has fresh labels.'
  ],
  debug: { title: 'Find the bug: preprocessing', desc: 'Offline accuracy swings wildly depending on which rows land in the test set. Click the faulty line.', lang: 'python', src: String.raw`from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

def evaluate(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.fit_transform(X_te)
    model = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
    return model.score(X_te, y_te)`, bad: 9, why: 'The test set is re-fitted with its own mean and std, so train and test live in different coordinate systems. In production, with one row per request, it would zero every feature. Use <code>scaler.transform(X_te)</code>.', hint: 'Which data is allowed to teach the scaler its statistics?' }
});

/* --------------------------------------------------------------------- loss */
LML.addImpl('loss', {
  deep: `<p><b>Most losses are negative log-likelihoods in disguise.</b> Assume targets are your prediction plus Gaussian noise and maximising the likelihood gives <b>MSE</b>; assume Laplacian noise and you get <b>MAE</b>; model a class label as a categorical draw and you get <b>cross-entropy</b>. Choosing a loss is choosing an assumption about errors. The best constant prediction under MSE is the <i>mean</i>, under MAE the <i>median</i>, which explains their different outlier behaviour.</p>
<p><b>Huber</b> is quadratic for residuals below <code>δ</code> and linear above. Its gradient is the residual clipped to <code>±δ</code>, so one bad row cannot dominate a batch, yet it stays smooth at zero. δ is in the units of the target.</p>
<p><b>Why cross-entropy for classification.</b> With softmax outputs <code>p</code> and one-hot target <code>y</code>, the gradient with respect to the logits is simply <code>p − y</code>: large when the model is confidently wrong, near zero when right. MSE applied to softmax outputs multiplies that error by the softmax derivative, which vanishes when probabilities saturate near 0 or 1, so a badly wrong model barely learns.</p>
<p><b>Numerics.</b> Framework functions such as <code>cross_entropy</code> and <code>binary_cross_entropy_with_logits</code> take raw logits and apply log-sum-exp internally.</p>
<p><b>Reduction matters.</b> Mean reduction keeps gradient scale independent of batch size; sum does not, so switching silently changes your effective learning rate. With padded sequences, average over <i>real</i> tokens only.</p>
<p><b>Reading the number.</b> A classifier guessing uniformly over C classes has loss <code>ln C</code>: about 0.69 for two classes and 10.8 for a 50,000-token vocabulary. That is a free sanity check at step 0. <b>Perplexity</b> is <code>exp(mean cross-entropy)</code>. Losses are only comparable on the same data, tokenizer and reduction.</p>`,
  diagrams: [
    { type: 'flow', title: 'Where loss lives in a training system', caption: 'The training loss drives weight updates; the validation loss, computed by a separate job on data that never produces gradients, drives decisions such as which checkpoint to ship.', cols: [
      [{ id: 'tr', label: 'Training data', sub: 'shuffled batches', kind: 'store' }, { id: 'va', label: 'Validation data', sub: 'frozen snapshot', kind: 'store' }],
      [{ id: 'fwd', label: 'Model', sub: 'forward pass', kind: 'model' }, { id: 'ev', label: 'Eval job', sub: 'no gradients', kind: 'worker' }],
      [{ id: 'loss', label: 'Loss function', sub: 'logits + targets', kind: 'service' }, { id: 'ms', label: 'Metric store', sub: 'loss + business KPIs', kind: 'store' }],
      [{ id: 'opt', label: 'Backward + update', sub: 'optimiser step', kind: 'worker' }, { id: 'dash', label: 'Dashboards, alerts', sub: 'NaN, spikes, drift', kind: 'service' }]],
      edges: [['tr', 'fwd', 'batch'], ['fwd', 'loss', 'logits'], ['loss', 'opt', 'scalar'], ['va', 'ev', 'batch'], ['fwd', 'ev', 'checkpoint'], ['ev', 'ms', 'val loss'], ['ms', 'dash', 'curves']] },
    { type: 'seq', title: 'Measuring loss in production, when labels arrive late', actors: ['Client', 'API', 'Event log', 'Eval job'], msgs: [
      ['Client', 'API', 'predict(features)'], ['API', 'Event log', 'id, p, model version'], ['API', 'Client', 'decision', 'dashed'],
      ['API', 'Eval job', 'Hours or weeks pass before the truth is known', 'note'], ['Client', 'Event log', 'outcome for id'],
      ['Eval job', 'Event log', 'join p with outcome'], ['Event log', 'Eval job', 'pairs', 'dashed'], ['Eval job', 'Eval job', 'slice loss']] }
  ],
  steps: [
    'State what a mistake costs: is a big miss disproportionately bad, are there outliers, are classes imbalanced?',
    'Implement the loss from scratch on a three-row example and check it against the framework function.',
    'Pass raw logits to classification losses; apply softmax or sigmoid only for display and decisions.',
    'Check the step-0 loss against <code>ln C</code> and make sure the model can drive loss near zero on a single small batch.',
    'Mask padding and other ignored positions, and add class or sample weights only with a held-out comparison.',
    'Track the training loss for optimisation and a business metric (cost, precision at a threshold) for the ship decision.'
  ],
  code: [
    { title: 'MSE, MAE, Huber and cross-entropy from scratch', file: 'losses.py', desc: 'Checks the lesson numbers, then fits a line to data with one outlier under each loss.', lang: 'python', src: String.raw`import numpy as np

def mse(p, y): return float(np.mean((p - y) ** 2))
def mae(p, y): return float(np.mean(np.abs(p - y)))

def huber(p, y, delta=1.0):
    """Quadratic near zero, linear in the tails: gradient is capped at delta."""
    r = np.abs(p - y)
    return float(np.mean(np.where(r <= delta, 0.5 * r**2, delta * (r - 0.5 * delta))))

def cross_entropy(logits, y):
    """logits (N, C), integer labels (N,). Stable: log-sum-exp on raw logits."""
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(y)), y].mean())

x, y = np.array([1.0, 2, 3]), np.array([3.0, 5, 6])
print(round(mse(2 * x, y), 3), round(mae(2 * x, y), 3))    # 0.667 0.667
print(round(mse(1.5 * x + 1.5, y), 3))                     # 0.083

# Seven clean points on y = 2x + 1, plus one wild outlier. Best line under each loss:
xo = np.arange(1.0, 9.0)
yo = 2 * xo + 1
yo[-1] = 60.0                                             # should have been 17
grid = [(m / 20, c / 20) for m in range(0, 161) for c in range(-200, 101)]
for name, f in [("mse", mse), ("mae", mae), ("huber", huber)]:
    m, c = min(grid, key=lambda g: f(g[0] * xo + g[1], yo))
    print(f"{name:5s} slope={m:.2f} intercept={c:.2f}")
# mse   slope=5.60 intercept=-9.85
# mae   slope=2.00 intercept=1.00   (ignores the outlier)
# huber slope=2.15 intercept=0.55

print(round(cross_entropy(np.array([[2.0, 1.0, 0.0]]), np.array([0])), 3))  # 0.408
print(round(cross_entropy(np.array([[2.0, 1.0, 0.0]]), np.array([2])), 3))  # 2.408`,
      explain: [['3-4', 'Mean of squared and of absolute residuals.'], ['6-9', 'Huber switches from quadratic to linear at <code>delta</code>.'], ['11-15', 'Cross-entropy from logits using the max shift, then pick the true class per row.'], ['17-19', 'The hand-computed values from the lesson.'], ['21-31', 'One bad point drags the MSE line far away; the MAE fit stays on the clean data and Huber stays close.'], ['33-34', 'The more probability on the wrong class, the higher the loss.']] },
    { title: 'The PyTorch equivalents, and why not MSE', file: 'torch_losses.py', desc: 'Same quantities using <code>torch.nn.functional</code>, plus the gradient comparison on a confidently wrong prediction. Requires PyTorch.', lang: 'python', src: String.raw`import torch
import torch.nn.functional as F

pred = torch.tensor([2.0, 4.0, 6.0])
target = torch.tensor([3.0, 5.0, 6.0])
print(F.mse_loss(pred, target).item())                    # 0.6667
print(F.l1_loss(pred, target).item())                     # 0.6667 (MAE)
print(F.huber_loss(pred, target, delta=1.0).item())       # 0.3333

# Classification: pass raw LOGITS. cross_entropy applies log_softmax itself.
logits = torch.tensor([[2.0, 1.0, 0.0]])
label = torch.tensor([0])
print(round(F.cross_entropy(logits, label).item(), 3))    # 0.408
# Yes/no or multi-label: one logit per question.
print(round(F.binary_cross_entropy_with_logits(
    torch.tensor([2.0]), torch.tensor([1.0])).item(), 3))  # 0.127

# Why not MSE for classification? Compare gradients when confidently WRONG.
z = torch.tensor([[-8.0, 8.0]], requires_grad=True)       # true class is 0
F.cross_entropy(z, torch.tensor([0])).backward()
g_ce = z.grad[0, 0].item()
z.grad = None
F.mse_loss(z.softmax(-1), torch.tensor([[1.0, 0.0]])).backward()
g_mse = z.grad[0, 0].item()
print(f"cross-entropy grad {g_ce:.3f}   mse-on-softmax grad {g_mse:.2e}")
# cross-entropy grad -1.000   mse-on-softmax grad -2.25e-07

# Imbalanced classes: weight the rare class up.
w = torch.tensor([1.0, 20.0])
batch = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
labels = torch.tensor([0, 1])
print(round(F.cross_entropy(batch, labels).item(), 3),
      round(F.cross_entropy(batch, labels, weight=w).item(), 3))
# 1.127 2.032`,
      explain: [['6-8', 'Regression losses on the same three points.'], ['11-13', 'Logits in, integer class id as target.'], ['15-16', 'Binary or multi-label: the sigmoid is applied inside the loss.'], ['19-26', 'Confidently wrong: cross-entropy still pushes with gradient -1, MSE on probabilities gives almost nothing.'], ['28-34', 'Class weights make mistakes on the rare class count more.']] },
    { title: 'Next-token loss with padding masked', file: 'lm_loss.py', desc: 'The loss used to train language models: shift by one position, ignore padding, report perplexity. Requires PyTorch.', lang: 'python', src: String.raw`import math
import torch
import torch.nn.functional as F

IGNORE = -100  # positions with this target do not count

def next_token_loss(logits: torch.Tensor, ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """logits (B, T, V), ids (B, T). Position t predicts token t+1."""
    shift_logits = logits[:, :-1, :]                       # predictions for t = 0..T-2
    targets = ids[:, 1:].clone()                           # the tokens that came next
    targets[targets == pad_id] = IGNORE                    # never learn to predict padding
    return F.cross_entropy(shift_logits.reshape(-1, logits.size(-1)),
                           targets.reshape(-1), ignore_index=IGNORE)

if __name__ == "__main__":
    torch.manual_seed(0)
    V, PAD = 1000, 0
    ids = torch.tensor([[5, 8, 13, 21, 34],
                        [7, 9, PAD, PAD, PAD]])
    uniform = torch.zeros(2, 5, V)                         # a model that knows nothing
    loss = next_token_loss(uniform, ids, PAD)
    print(round(loss.item(), 3), round(math.log(V), 3))    # 6.908 6.908: ln(V)
    print("perplexity", round(math.exp(loss.item())))      # 1000 = V

    perfect = torch.full((2, 5, V), -20.0)
    for b in range(2):
        for t in range(4):
            perfect[b, t, ids[b, t + 1]] = 20.0
    print(next_token_loss(perfect, ids, PAD).item() < 1e-6)   # True`,
      explain: [['9-11', 'Logits at position t are scored against token t+1; pad targets are replaced with the ignore value.'], ['12-13', 'Flatten batch and time; the mean is over non-ignored positions only.'], ['18-23', 'A uniform model scores ln V and perplexity V: the sanity check for step 0.'], ['25-29', 'Putting all mass on the true next token drives the loss to zero.']] }
  ],
  pitfalls: [
    ['Double softmax', '<code>CrossEntropyLoss</code> expects logits. Feeding it probabilities raises no error and the loss still falls, but slowly and never close to zero.'],
    ['Shape broadcasting in regression', 'Predictions of shape <code>(B, 1)</code> against targets of shape <code>(B,)</code> broadcast to <code>(B, B)</code>. PyTorch only warns. Make the shapes identical.'],
    ['Averaging over padding', 'Counting pad tokens makes loss look better for batches with more padding and teaches the model to predict padding. Use <code>ignore_index</code> and average over real tokens.'],
    ['Optimising the wrong thing', 'Lower cross-entropy does not guarantee higher precision at your operating threshold or lower business cost. Evaluate the metric you care about separately.'],
    ['Comparing unlike losses', 'Different tokenizers, class weights or reductions change the scale. Compare models on the same unweighted held-out metric.']
  ],
  prod: [
    'Loss functions receive logits; shapes and dtypes are asserted.',
    'Training halts and alerts on NaN or infinite loss, keeping the offending batch for inspection.',
    'Validation loss is computed on a frozen, versioned snapshot in eval mode without gradients.',
    'Metrics are broken down by slice (language, customer tier, class), not only averaged.',
    'Class weights and the delta of Huber loss are recorded in the experiment config.',
    'The checkpoint selection rule (which metric, which direction) is written down before training.'
  ],
  debug: { title: 'Find the bug: the loss that plateaus', desc: 'This classifier trains, but its loss never drops much below 0.55 even on a tiny dataset. Click the faulty line.', lang: 'python', src: String.raw`import torch
from torch import nn

model = nn.Linear(20, 3)
loss_fn = nn.CrossEntropyLoss()

def training_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x (B, 20) features, y (B,) integer class labels."""
    logits = model(x)
    probs = torch.softmax(logits, dim=-1)
    return loss_fn(probs, y)`, bad: [10, 11], why: '<code>nn.CrossEntropyLoss</code> applies log-softmax itself. Passing probabilities applies softmax twice; because the inputs are then confined to [0, 1], with 3 classes the loss cannot go below about 0.55. Pass <code>logits</code>.', hint: 'What does CrossEntropyLoss expect as its first argument?' }
});

/* --------------------------------------------------------- gradient-descent */
LML.addImpl('gradient-descent', {
  deep: `<p><b>Reverse-mode autodiff.</b> The forward pass records a graph: each operation stores its inputs and how to compute local derivatives. <code>backward()</code> visits nodes in reverse topological order and accumulates <code>parent.grad += local_grad × node.grad</code>. With one scalar loss and billions of parameters, one backward sweep yields every gradient for a small constant multiple of the forward cost. The price is <b>memory</b>: activations are kept until backward uses them, which is why training needs far more memory than inference. <i>Gradient checkpointing</i> stores fewer of them and recomputes the rest.</p>
<p><b>Gradients accumulate.</b> PyTorch adds into <code>.grad</code>, so clear it each step. Used deliberately, this gives <i>gradient accumulation</i>: backward over k micro-batches (loss divided by k), then one optimiser step, simulating a larger batch.</p>
<p><b>Optimisers.</b> Mini-batch SGD uses a noisy estimate of the true gradient. Momentum keeps a running average of past gradients, damping zig-zags. Adam also tracks squared gradients and scales each parameter's step; <b>AdamW</b> applies weight decay separately from that scaling. Adam keeps two extra values per parameter, so optimiser state can outweigh the model itself.</p>
<p><b>Schedules and clipping.</b> Linear <b>warmup</b> avoids early instability while Adam's statistics are unreliable, then cosine or linear decay lets the weights settle. <b>Gradient-norm clipping</b> rescales the whole gradient when its norm exceeds a threshold, preserving direction and limiting damage from a rare bad batch. It treats the symptom: frequent clipping suggests the learning rate or data needs attention.</p>
<p><b>Precision.</b> Mixed precision runs most maths in bf16 or fp16. fp16 needs loss scaling so small gradients do not round to zero; bf16 has a wider exponent range and usually does not.</p>`,
  diagrams: [
    { type: 'flow', title: 'The lesson network as a computation graph', caption: 'Values flow left to right in the forward pass; the backward pass revisits the same nodes right to left, multiplying local derivatives. <b>grad</b> is ∂L/∂node for x = 2, w₁ = 0.5, w₂ = 1.5, target 4.', cols: [
      [{ id: 'x', label: 'x = 2', sub: 'input', kind: 'user' }, { id: 'w1', label: 'w1 = 0.5', sub: 'grad -15', kind: 'store' }],
      [{ id: 'z', label: 'z = w1·x = 1', sub: 'grad -7.5', kind: 'service' }],
      [{ id: 'h', label: 'h = ReLU(z) = 1', sub: 'grad -7.5', kind: 'service' }, { id: 'w2', label: 'w2 = 1.5', sub: 'grad -5', kind: 'store' }],
      [{ id: 'y', label: 'y = w2·h = 1.5', sub: 'grad -5', kind: 'service' }],
      [{ id: 'l', label: 'L = (y - 4)² = 6.25', sub: 'grad 1 (start here)', kind: 'model' }]],
      edges: [['x', 'z'], ['w1', 'z'], ['z', 'h'], ['h', 'y'], ['w2', 'y'], ['y', 'l']] },
    { type: 'seq', title: 'One optimisation step', actors: ['Train loop', 'Model', 'Loss', 'Optimiser', 'Scheduler'], msgs: [
      ['Train loop', 'Optimiser', 'zero_grad()'], ['Train loop', 'Model', 'forward(batch)'], ['Model', 'Loss', 'logits'], ['Loss', 'Train loop', 'scalar loss', 'dashed'],
      ['Train loop', 'Loss', 'loss.backward()'], ['Loss', 'Model', 'fills p.grad'], ['Train loop', 'Model', 'clip_grad_norm_'],
      ['Train loop', 'Optimiser', 'step()'], ['Optimiser', 'Model', 'update weights'], ['Train loop', 'Scheduler', 'step()'], ['Train loop', 'Scheduler', 'Repeat; evaluate and checkpoint periodically', 'note']] },
    { type: 'flow', title: 'A restartable training job', caption: 'A checkpoint must hold weights, optimiser state, scheduler state and step number; with weights alone, a resumed run behaves differently.', cols: [
      [{ id: 'data', label: 'Data shards', sub: 'versioned', kind: 'store' }, { id: 'cfg', label: 'Run config', sub: 'seed, lr, batch', kind: 'store' }],
      [{ id: 'dl', label: 'Data loader', sub: 'shuffle, prefetch', kind: 'worker' }, { id: 'sch', label: 'LR schedule', sub: 'warmup + decay', kind: 'service' }],
      [{ id: 'gpu', label: 'GPU training loop', sub: 'forward, backward, step', kind: 'worker' }],
      [{ id: 'ck', label: 'Checkpoint store', sub: 'weights + optim state', kind: 'store' }, { id: 'met', label: 'Metrics tracker', sub: 'loss, grad norm, lr', kind: 'service' }],
      [{ id: 'ev', label: 'Eval + registry', sub: 'pick best checkpoint', kind: 'service' }]],
      edges: [['data', 'dl', 'read'], ['cfg', 'sch', 'lr'], ['dl', 'gpu', 'batches'], ['sch', 'gpu', 'lr(step)'], ['gpu', 'ck', 'save'], ['gpu', 'met', 'log'], ['ck', 'ev', 'candidate']] }
  ],
  steps: [
    'Reproduce one gradient step by hand, then with code; the numbers must match (x: 3 → 2.4 → 1.92).',
    'Write analytic gradients for a tiny model and verify them against finite differences.',
    'Build a minimal autograd to see that backward is a reverse topological walk with <code>+=</code>.',
    'Move to PyTorch: zero_grad, forward, loss, backward, clip, optimiser step, scheduler step.',
    'Overfit a single batch first. If loss cannot approach zero, there is a bug.',
    'Sweep the learning rate on a log scale, then add warmup, decay and checkpointing of the complete state.'
  ],
  code: [
    { title: 'Gradient descent from scratch', file: 'gd.py', desc: 'The lesson steps, then mini-batch SGD on a line with three learning rates. NumPy only.', lang: 'python', src: String.raw`import numpy as np

# The lesson example: f(x) = x^2, f'(x) = 2x
x = 3.0
for _ in range(3):
    x -= 0.1 * (2 * x)
    print(round(x, 3), end=" ")                      # 2.4 1.92 1.536
print()

def train(lr: float, steps: int = 200, batch: int = 32, seed: int = 0):
    """Mini-batch SGD for y = m*x + b with hand-derived gradients."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, 500)
    y = 3.0 * X - 1.0 + rng.normal(0, 0.1, 500)
    m = b = 0.0
    for step in range(steps):
        i = rng.integers(0, len(X), batch)
        err = m * X[i] + b - y[i]
        loss = np.mean(err ** 2)
        if not np.isfinite(loss) or loss > 1e6:
            return f"diverged at step {step}"
        dm = 2 * np.mean(err * X[i])                 # dL/dm
        db = 2 * np.mean(err)                        # dL/db
        m, b = m - lr * dm, b - lr * db
    full = np.mean((m * X + b - y) ** 2)
    return f"m={m:.2f} b={b:.2f} mse={full:.3f}"

for lr in (0.001, 0.1, 1.2):
    print(lr, train(lr))
# 0.001 m=1.21 b=-0.25 mse=4.554      (too small: nowhere near yet)
# 0.1 m=3.00 b=-1.01 mse=0.009        (converged to the noise floor)
# 1.2 diverged at step 7              (too large)`,
      explain: [['3-8', 'The hand-worked example: each step multiplies x by 0.8.'], ['16-18', 'Sample a mini-batch and compute residuals.'], ['19-21', 'Detect divergence and stop instead of producing NaN.'], ['22-24', 'Analytic gradients of MSE, then the update rule.'], ['28-32', 'Same code, three learning rates: crawling, converging, exploding.']] },
    { title: 'A tiny autograd engine', file: 'autograd.py', desc: 'About 40 lines that reproduce the lesson backprop numbers. Pure Python.', lang: 'python', src: String.raw`class Value:
    """A scalar that remembers how it was computed, so gradients can flow back."""
    def __init__(self, data, parents=(), local_grads=()):
        self.data, self.grad = float(data), 0.0
        self._parents, self._local = parents, local_grads

    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data + o.data, (self, o), (1.0, 1.0))

    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data * o.data, (self, o), (o.data, self.data))

    def __sub__(self, o):
        return self + (o * -1 if isinstance(o, Value) else -o)

    def relu(self):
        return Value(max(0.0, self.data), (self,), (1.0 if self.data > 0 else 0.0,))

    def backward(self):
        order, seen = [], set()
        def visit(v):                       # topological order: parents before children
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):           # chain rule, from the loss backwards
            for p, g in zip(v._parents, v._local):
                p.grad += g * v.grad        # += because a value can be used twice

x, t = Value(2.0), Value(4.0)
w1, w2 = Value(0.5), Value(1.5)
err = w2 * (w1 * x).relu() - t
loss = err * err
loss.backward()
print(loss.data, w1.grad, w2.grad)          # 6.25 -15.0 -5.0

# Finite-difference check: the test to run on any hand-written gradient.
f = lambda a: (1.5 * max(0.0, a * 2.0) - 4.0) ** 2
eps = 1e-5
print(round((f(0.5 + eps) - f(0.5 - eps)) / (2 * eps), 4))   # -15.0`,
      explain: [['3-5', 'Each value keeps its data, gradient, parents and the local derivative towards each parent.'], ['7-13', 'Addition passes the gradient through; multiplication swaps the inputs.'], ['18-19', 'ReLU passes gradient only when active.'], ['22-30', 'Order the graph so a node is processed only after everything that uses it.'], ['31-33', 'Chain rule in reverse, accumulating with <code>+=</code>.'], ['43-45', 'Numerical gradient check agrees with backprop.']] },
    { title: 'A production-shaped PyTorch loop', file: 'train.py', desc: 'AdamW, warmup plus cosine schedule, gradient clipping and a non-finite guard. Requires PyTorch.', lang: 'python', src: String.raw`import math
import torch
from torch import nn

def lr_lambda(step: int, warmup: int, total: int) -> float:
    """Linear warmup, then cosine decay to zero (multiplier on the base lr)."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

def main() -> None:
    torch.manual_seed(0)
    X = torch.randn(2048, 10)
    y = (X[:, :3].sum(dim=1) > 0).long()                    # a learnable rule
    model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
    total, warmup = 300, 30
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, warmup, total))
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for step in range(total):
        i = torch.randint(0, len(X), (64,))
        opt.zero_grad(set_to_none=True)                     # gradients accumulate otherwise
        loss = loss_fn(model(X[i]), y[i])                   # forward
        loss.backward()                                     # backward: fill p.grad
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if not torch.isfinite(norm):
            raise RuntimeError(f"non-finite gradient at step {step}")
        opt.step()                                          # update weights
        sched.step()                                        # then advance the schedule
        if step % 100 == 0 or step == total - 1:
            print(f"step {step:3d} loss {loss.item():.3f} grad_norm {norm.item():.2f}")

    model.eval()
    with torch.no_grad():
        acc = (model(X).argmax(1) == y).float().mean().item()
    print(f"train accuracy {acc:.3f}")

if __name__ == "__main__":
    main()                 # final step loss 0.027, train accuracy 0.996 (CPU)`,
      explain: [['5-10', 'The schedule returns a multiplier for the base learning rate.'], ['17-20', 'Optimiser, scheduler and a loss that takes logits.'], ['25-27', 'Clear old gradients, forward, backward.'], ['28-30', '<code>clip_grad_norm_</code> returns the norm before clipping: log it and refuse non-finite values.'], ['31-32', 'Optimiser first, then scheduler.'], ['36-39', 'Evaluation: <code>eval()</code> mode and no gradient tracking.']] }
  ],
  pitfalls: [
    ['Forgetting zero_grad', 'Gradients from every previous step pile up, giving erratic, growing updates with no error. Clear them once per optimiser step.'],
    ['Holding the graph alive', 'Accumulating <code>total += loss</code> (a tensor) keeps every step\'s graph in memory until you run out. Use <code>loss.item()</code> or <code>loss.detach()</code>.'],
    ['Loss turns NaN', 'Usual causes: learning rate too high, bad input rows, <code>log(0)</code>, or fp16 overflow. Log gradient norm and learning rate, fail fast, and save the batch that triggered it.'],
    ['Incomplete checkpoints', 'Restoring only weights resets Adam statistics and the schedule, so loss jumps after a restart. Save and restore all state, and test resume before you need it.'],
    ['Scheduler units', 'Stepping a per-step schedule once per epoch (or the reverse) leaves the learning rate far from what you intended. Plot the actual lr you log.']
  ],
  prod: [
    'Learning rate, gradient norm, loss and throughput are logged every N steps.',
    'Checkpoints include model, optimiser, scheduler, step and RNG state, written atomically.',
    'Jobs resume automatically after pre-emption, and resume is tested.',
    'A single-batch overfit test runs in CI for the training code.',
    'Non-finite loss or gradients stop the job and alert.',
    'Seeds, data version, code commit and config are stored with every run (exact bit-for-bit repeatability on GPUs needs extra settings and may cost speed).'
  ],
  debug: { title: 'Find the bug: the model never learns', desc: 'This epoch loop runs cleanly, yet the weights never change. Click the faulty line.', lang: 'python', src: String.raw`import torch

def train_epoch(model, loader, loss_fn, opt) -> float:
    model.train()
    total = 0.0
    for x, y in loader:
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.zero_grad()
        opt.step()
        total += loss.item()
    return total / len(loader)`, bad: 9, why: '<code>zero_grad()</code> sits between <code>backward()</code> and <code>step()</code>, so the freshly computed gradients are wiped before they are used. Call it before the forward pass (or after <code>step()</code>).', hint: 'Follow the life of <code>p.grad</code> through one iteration.' }
});

/* -------------------------------------------------------------- overfitting */
LML.addImpl('overfitting', {
  deep: `<p><b>Bias and variance.</b> For squared error, expected test error splits into bias² (the model family cannot express the truth), variance (the fit swings with the particular sample) and irreducible noise. Flexibility trades bias for variance. Very large neural networks complicate the classic U-shaped curve (test error can fall again beyond the interpolation point, "double descent"), but the practical rule holds: <b>only held-out data tells you how well you generalise</b>.</p>
<p><b>Ridge, concretely.</b> Minimising <code>|Xw − y|² + λ|w|²</code> has the solution <code>(XᵀX + λI)⁻¹Xᵀy</code>. Solve it as least squares on augmented rows rather than forming an inverse; that is better conditioned. L1 (lasso) instead drives many weights exactly to zero. Penalties depend on feature scale, so standardise first. In scikit-learn's LogisticRegression, <code>C</code> is the <i>inverse</i> strength.</p>
<p><b>Cross-validation.</b> k-fold trains k models and averages the held-out scores, which is valuable when data is scarce; cost is k × the grid size. Use stratified folds for imbalance, group folds when rows share a user or document, and forward-chaining splits for time series. If you need an unbiased estimate of the whole tuning procedure, nest the CV or keep a final test set.</p>
<p><b>How noisy is a score?</b> Accuracy p measured on n examples has a standard error of about <code>√(p(1−p)/n)</code>: at p = 0.8 and n = 150 that is ±3.3 points, so a 2-point "improvement" may be luck. Trying many configurations against one validation set inflates the winner.</p>
<p><b>Early stopping</b> treats training length as a hyper-parameter. <b>Leakage</b> is any path by which information unavailable at prediction time reaches training: preprocessing fitted on all rows, duplicates across splits, future timestamps, or columns recorded after the outcome.</p>`,
  diagrams: [
    { type: 'flow', title: 'Data splits with a locked test set', caption: 'Split first, fit everything on train only, choose on validation, and let the test set pass the gate once per release. The arrows that are <b>absent</b> matter most: nothing flows from test back into training or selection.', cols: [
      [{ id: 'raw', label: 'Raw dataset', sub: 'versioned snapshot', kind: 'store' }],
      [{ id: 'sp', label: 'Dedupe and split', sub: 'by group or time', kind: 'worker' }],
      [{ id: 'tr', label: 'Train set', sub: 'fit weights, scalers', kind: 'store' }, { id: 'va', label: 'Validation set', sub: 'make choices', kind: 'store' }, { id: 'te', label: 'Test set', sub: 'restricted access', kind: 'store' }],
      [{ id: 'job', label: 'Training job', sub: 'many configs', kind: 'worker' }, { id: 'sel', label: 'Model selection', sub: 'early stop, tune', kind: 'service' }, { id: 'gate', label: 'Release gate', sub: 'winner vs current', kind: 'service' }],
      [{ id: 'reg', label: 'Model registry', sub: 'with test report', kind: 'store' }]],
      edges: [['raw', 'sp', 'rows'], ['sp', 'tr'], ['sp', 'va'], ['sp', 'te'], ['tr', 'job', 'fit'], ['va', 'sel', 'score'], ['job', 'sel', 'candidates'], ['te', 'gate', 'once'], ['sel', 'gate', 'winner'], ['gate', 'reg', 'promote']] },
    { type: 'seq', title: 'Cross-validation without leakage', actors: ['Tuner', 'Pipeline', 'Dev data', 'Test set'], msgs: [
      ['Tuner', 'Dev data', 'split into k folds'], ['Dev data', 'Pipeline', 'k-1 folds: fit all'], ['Dev data', 'Pipeline', 'held fold: transform'],
      ['Pipeline', 'Tuner', 'fold score', 'dashed'], ['Tuner', 'Pipeline', 'Repeat per fold and per config', 'note'], ['Tuner', 'Tuner', 'pick best mean'],
      ['Tuner', 'Pipeline', 'refit on all dev'], ['Pipeline', 'Test set', 'predict once'], ['Test set', 'Tuner', 'final estimate', 'dashed']] }
  ],
  steps: [
    'Decide the split unit (row, user, document, time) from how the model will meet new data, and remove duplicates across it.',
    'Set the test set aside and restrict who and what can read it.',
    'Establish a baseline, then plot train and validation error against complexity or training steps.',
    'Put every data-dependent step (scaling, selection, imputation, resampling) inside the pipeline that is fitted on training folds only.',
    'Tune regularisation and stopping on validation or by cross-validation.',
    'Score the test set once, report an uncertainty range, and monitor the same metric on fresh production data.'
  ],
  code: [
    { title: 'Train, validation, test and ridge from scratch', file: 'ridge.py', desc: 'Polynomial regression on 20 noisy points (a different sample from the lesson example). NumPy only.', lang: 'python', src: String.raw`import numpy as np

rng = np.random.default_rng(0)
def make(n):
    x = rng.uniform(-1, 1, n)
    return x, np.sin(3 * x) + rng.normal(0, 0.25, n)

(x_tr, y_tr), (x_va, y_va), (x_te, y_te) = make(20), make(200), make(2000)

def features(x, degree):
    return np.vander(x, degree + 1, increasing=True)       # 1, x, x^2, ...

def fit_ridge(X, y, lam):
    """Minimise |Xw - y|^2 + lam * |w|^2 (the intercept is not penalised)."""
    penalty = np.sqrt(lam) * np.eye(X.shape[1])
    penalty[0, 0] = 0.0
    A = np.vstack([X, penalty])                            # least squares on stacked rows:
    b = np.concatenate([y, np.zeros(X.shape[1])])          # better than inverting X'X
    return np.linalg.lstsq(A, b, rcond=None)[0]

def rmse(w, x, y):
    return float(np.sqrt(np.mean((features(x, len(w) - 1) @ w - y) ** 2)))

print("degree  lambda   train    val")
results = []
for degree, lam in [(1, 0), (4, 0), (15, 0), (15, 1e-3), (15, 10.0)]:
    w = fit_ridge(features(x_tr, degree), y_tr, lam)
    results.append((rmse(w, x_va, y_va), degree, lam, w))
    print(f"{degree:6d} {lam:7g} {rmse(w, x_tr, y_tr):7.3f} {rmse(w, x_va, y_va):7.3f}")

val, degree, lam, w = min(results, key=lambda r: r[0])     # choose on validation
print(f"chosen degree={degree} lambda={lam:g}")
print(f"test rmse {rmse(w, x_te, y_te):.3f}")              # touched exactly once
# degree  lambda   train    val
#      1       0   0.324   0.528
#      4       0   0.128   0.291
#     15       0   0.092  20.104
#     15   0.001   0.119   0.397
#     15      10   0.424   0.635
# chosen degree=4 lambda=0
# test rmse 0.290`,
      explain: [['4-8', 'Three independent samples; train is deliberately small.'], ['13-19', 'Ridge as least squares with extra rows that pull weights towards zero.'], ['26-29', 'Compare plain fits of different degree with two strengths of regularisation on degree 15.'], ['31-33', 'Choose on validation, then use the test set once.']] },
    { title: 'Leakage demo and a clean scikit-learn protocol', file: 'protocol.py', desc: 'Selecting features before cross-validation makes pure noise look predictive. Requires scikit-learn.', lang: 'python', src: String.raw`import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Pure noise: 100 rows, 5,000 random features, random labels. Honest accuracy = 0.5.
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, 100)
cv = StratifiedKFold(5, shuffle=True, random_state=0)

# WRONG: features were chosen using the labels of the rows we later "test" on.
X_leaked = SelectKBest(f_classif, k=20).fit_transform(X, y)
leaked = cross_val_score(LogisticRegression(), X_leaked, y, cv=cv).mean()

# RIGHT: selection lives inside the pipeline, so it is re-fitted within each fold.
pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=20), LogisticRegression())
honest = cross_val_score(pipe, X, y, cv=cv).mean()
print(f"leaked {leaked:.2f}   honest {honest:.2f}")            # leaked 0.87   honest 0.50

# Full protocol: hold out test, tune regularisation by CV on the rest, score once.
rng = np.random.default_rng(1)
X = rng.normal(size=(600, 50))
y = (X[:, :5].sum(axis=1) + rng.normal(0, 1.5, 600) > 0).astype(int)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

search = GridSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10, 100]},   # small C = strong L2
    cv=cv, return_train_score=True,
)
search.fit(X_dev, y_dev)
r = search.cv_results_
for params, tr, va in zip(r["params"], r["mean_train_score"], r["mean_test_score"]):
    print(f"C={params['logisticregression__C']:<7g} train={tr:.3f} val={va:.3f}")
print("best", search.best_params_, "test", round(search.score(X_test, y_test), 3))
# best C=1, test 0.767`,
      explain: [['8-12', 'Random features and random labels: nothing to learn.'], ['14-16', 'The leak: labels of held-out rows influenced which features were kept.'], ['18-21', 'Inside the pipeline, the same selection gives an honest chance-level score.'], ['27-33', 'Hold out test first, then grid-search L2 strength on the rest.'], ['36-39', 'Read the train and validation columns together, then report test once.']] },
    { title: 'Early stopping with best-weight restore', file: 'early_stop.py', desc: 'A reusable PyTorch fit function. With 20 points and a large network, validation loss is best long before training ends. Requires PyTorch.', lang: 'python', src: String.raw`import copy
import torch
from torch import nn

def fit(model, train, val, max_epochs=500, patience=30, lr=1e-2, weight_decay=1e-2):
    """Train until validation loss stops improving; return the best weights."""
    (X, y), (Xv, yv) = train, val
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    best, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(max_epochs):
        model.train()                                   # dropout, batchnorm on
        opt.zero_grad()
        train_loss = loss_fn(model(X), y)
        train_loss.backward()
        opt.step()

        model.eval()                                    # inference behaviour
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), yv).item()
        if val_loss < best - 1e-4:
            best, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())   # a real copy, not a view
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)                   # roll back to the best epoch
    return {"best_epoch": best_epoch, "stopped": epoch, "best_val": best,
            "last_val": val_loss, "last_train": train_loss.item()}

if __name__ == "__main__":
    torch.manual_seed(0)
    def make(n):
        x = torch.rand(n, 1) * 2 - 1
        return x, torch.sin(3 * x) + 0.4 * torch.randn(n, 1)
    net = nn.Sequential(nn.Linear(1, 128), nn.ReLU(),
                        nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
    stats = fit(net, make(20), make(500), max_epochs=3000, patience=300, weight_decay=0.0)
    print({k: round(v, 3) for k, v in stats.items()})
    # {'best_epoch': 20, 'stopped': 320, 'best_val': 0.169, 'last_val': 0.2, 'last_train': 0.071}`,
      explain: [['12-16', 'One full-batch training step in train mode.'], ['18-20', 'Validation in eval mode without gradients.'], ['21-25', 'Keep a deep copy of the best weights; stop after <code>patience</code> epochs without improvement.'], ['26', 'Without this you ship the last weights, not the best ones.']] }
  ],
  pitfalls: [
    ['Preprocessing before the split', 'Scalers, vocabularies, imputers or feature selection fitted on all rows leak test information. Fit inside the pipeline, on training folds only.'],
    ['Duplicates and groups across splits', 'Near-identical tickets or many images of one patient on both sides reward memorisation. Deduplicate (hashing or embedding similarity) and split by group.'],
    ['Random split on time-ordered data', 'The model gets to see the future. Train on the past, validate on a later window, and leave a gap if labels take time to settle.'],
    ['Wearing out the validation set', 'After hundreds of experiments the best score is partly luck. Refresh validation data and keep a test set that rarely gets read.'],
    ['Features that know the answer', 'A column such as <code>refund_issued</code> when predicting complaints gives spectacular offline results and fails live. Ask of each feature: is it available at prediction time?']
  ],
  prod: [
    'Split logic is code, deterministic (hash of a stable id) and versioned with the data snapshot.',
    'Automated checks fail the run on id or content overlap between splits.',
    'Every reported metric comes with the sample size and a confidence interval.',
    'The release gate compares the candidate with the current model on the same test snapshot.',
    'For LLM applications, prompt-tuning examples are kept separate from the eval set.',
    'Live performance is tracked after release, because the data distribution moves.'
  ],
  debug: { title: 'Find the bug: too good to be true', desc: 'A fraud model with 1% positives reports excellent test accuracy offline and disappoints in production. Click the faulty line.', lang: 'python', src: String.raw`import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def oversample(X, y):
    """Duplicate rare positive rows until the classes are balanced."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    extra = np.random.choice(pos, len(neg) - len(pos))
    idx = np.concatenate([neg, pos, extra])
    return X[idx], y[idx]

def evaluate(X, y):
    X, y = oversample(X, y)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
    model = LogisticRegression().fit(X_tr, y_tr)
    return model.score(X_te, y_te)`, bad: 13, why: 'Oversampling before the split puts copies of the same positive rows in both train and test, and also changes the test class balance so it no longer resembles production. Split first, then oversample only <code>X_tr, y_tr</code>.', hint: 'Can one original row end up on both sides of the split?' }
});

})();
