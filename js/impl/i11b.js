/* Implementation layer - Module 11 (classic machine learning): decision trees */
(function () {
'use strict';

LML.addImpl('decision-trees', {
  deep: `<p><b>CART, the algorithm behind most libraries.</b> For each node and each candidate feature, sort the node's rows by that feature, sweep left to right while updating class counts, and score every boundary between distinct values. Sorting dominates: about <code>O(m &middot; n log n)</code> per node for m features and n rows. Libraries avoid repeated work, and histogram-based variants (used by LightGBM and by scikit-learn's <code>HistGradientBoosting</code>) first bucket each feature into at most a few hundred bins, which is much faster on large tables.</p>
<p><b>Criteria.</b> Gini <code>1 &minus; &Sigma;p&sup2;</code> and entropy <code>&minus;&Sigma;p log p</code> usually choose very similar splits. For regression the same search minimises the squared error inside the children, and a leaf predicts the mean of its rows.</p>
<p><b>Greedy, not optimal.</b> A split that is useless alone but powerful in combination (XOR-like data) can be missed or found only by luck deeper down. Finding the globally smallest tree is computationally hard, so nobody does it for large data.</p>
<p><b>Why forests work.</b> If B trees each have prediction variance <code>&sigma;&sup2;</code> and pairwise correlation <code>&rho;</code>, the variance of their average is <code>&rho;&sigma;&sup2; + (1 &minus; &rho;)&sigma;&sup2;/B</code>. More trees shrink only the second term. Random feature subsets lower <code>&rho;</code>, at the price of slightly weaker individual trees. Averaging does little for bias, so trees in a forest are usually grown deep.</p>
<p><b>Out-of-bag rows.</b> A bootstrap sample of n rows misses any given row with probability <code>(1 &minus; 1/n)&#8319; &asymp; 0.37</code>. Scoring each row with only the trees that missed it gives an honest estimate without a separate fold. It is not honest when rows are related (same customer, neighbouring days): then split by group or time instead.</p>
<p><b>Serving cost.</b> One prediction is about <code>trees &times; depth</code> comparisons, but model size grows with the total number of leaves. Fully grown forests on large data can reach hundreds of megabytes; <code>min_samples_leaf</code> and <code>ccp_alpha</code> shrink them.</p>`,
  diagrams: [
    { type: 'flow', title: 'Training and serving a tabular model', caption: 'Training runs offline and publishes the model <b>together with its metadata</b> (feature order, library version, threshold). The API loads that pair at start-up, builds features with the same code as training, and logs every call so that drift and later outcomes can be joined back.', cols: [
      [{ id: 'wh', label: 'Warehouse tables', sub: 'rows with outcomes', kind: 'store' }, { id: 'app', label: 'Product backend', sub: 'needs a decision', kind: 'user' }],
      [{ id: 'feat', label: 'Feature code', sub: 'shared by both paths', kind: 'service' }],
      [{ id: 'train', label: 'Training job', sub: 'CV, test gate', kind: 'worker' }, { id: 'reg', label: 'Model registry', sub: 'model + metadata', kind: 'store' }, { id: 'api', label: 'Scoring API', sub: 'validate, predict', kind: 'service' }],
      [{ id: 'log', label: 'Score log', sub: 'inputs, score, version', kind: 'store' }]],
      edges: [['wh', 'feat', 'history'], ['app', 'feat', 'live row'], ['feat', 'train', 'train matrix'], ['train', 'reg'], ['reg', 'api'], ['feat', 'api', 'one row'], ['api', 'log', 'every call']],
      groups: [{ label: 'Offline path', ids: ['train', 'reg'] }] },
    { type: 'seq', title: 'One scoring request', actors: ['Backend', 'Scoring API', 'Forest', 'Score log'], msgs: [
      ['Backend', 'Scoring API', 'POST /score {values}'], ['Scoring API', 'Scoring API', 'validate names, finite'],
      ['Scoring API', 'Forest', 'row in training order'], ['Forest', 'Forest', 'walk every tree'], ['Forest', 'Scoring API', 'mean leaf probability', 'dashed'],
      ['Scoring API', 'Score log', 'inputs + score'], ['Scoring API', 'Backend', 'score + flag', 'dashed'],
      ['Backend', 'Scoring API', 'Threshold is a business rule', 'note']] },
  ],
  steps: [
    'Define the target and the moment of prediction. Keep only columns that are really known at that moment, otherwise you leak the answer.',
    'Split before looking: by time or by customer if rows are related, with a test set you touch once.',
    'Fit a single shallow tree and print it. Surprising top splits usually reveal leaks or broken data.',
    'Fit a random forest, tune <code>min_samples_leaf</code> and <code>max_features</code> with cross-validation on the development data only.',
    'Choose the decision threshold from the cost of each kind of error (see <a href="#/lesson/metrics">metrics</a>), not by leaving it at 0.5.',
    'Check permutation importance on held-out rows and remove columns that should not be used.',
    'Publish the model with feature names, library version and threshold; serve it behind input validation and log every call.',
  ],
  code: [
    { title: 'A tree and a forest from scratch', file: 'tree_from_scratch.py', desc: 'Pure Python, no packages. It reproduces the two weighted Gini values of the worked example (the 41.5 threshold produces the same groups as "below 40k"), then lets 25 bootstrapped trees vote.', lang: 'python', src: String.raw`import random
from collections import Counter

def gini(labels):
    n = len(labels)
    return 1.0 - sum((c / n) ** 2 for c in Counter(labels).values()) if n else 0.0

def best_split(X, y, features):
    best = None                      # (score, feature, threshold)
    for f in features:
        values = sorted({row[f] for row in X})
        for lo, hi in zip(values, values[1:]):
            t = (lo + hi) / 2
            left = [c for row, c in zip(X, y) if row[f] <= t]
            right = [c for row, c in zip(X, y) if row[f] > t]
            score = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
            if best is None or score < best[0]:
                best = (score, f, t)
    return best

def grow(X, y, depth, mtry, rng):
    split = None
    if depth > 0 and len(set(y)) > 1:
        split = best_split(X, y, rng.sample(range(len(X[0])), mtry))
    if split is None:
        return Counter(y).most_common(1)[0][0]          # leaf: majority class
    _, f, t = split
    sides = [[i for i, row in enumerate(X) if (row[f] <= t) == keep] for keep in (True, False)]
    return (f, t, *[grow([X[i] for i in s], [y[i] for i in s], depth - 1, mtry, rng) for s in sides])

def predict(node, row):
    while isinstance(node, tuple):
        f, t, left, right = node
        node = left if row[f] <= t else right
    return node

def forest(X, y, trees=25, depth=3, mtry=1, seed=0):
    rng = random.Random(seed)
    bags = [[rng.randrange(len(y)) for _ in y] for _ in range(trees)]   # bootstrap
    return [grow([X[i] for i in b], [y[i] for i in b], depth, mtry, rng) for b in bags]

# Ten loans: [income in thousands, never missed a payment]; 1 = repaid
X = [[25,1],[30,0],[35,0],[38,0],[45,1],[50,1],[60,1],[70,1],[80,1],[55,0]]
y = [1, 0, 0, 0, 1, 1, 1, 1, 0, 0]
for f, name in enumerate(["income", "paid"]):
    score, _, t = best_split(X, y, [f])
    print(name, round(t, 1), round(score, 3))
model = forest(X, y)
votes = Counter(predict(tree, [40, 1]) for tree in model)
print("votes for an applicant on 40k with a clean record:", dict(votes))

# Output:
# income 41.5 0.417
# paid 0.5 0.167
# votes for an applicant on 40k with a clean record: {1: 16, 0: 9}`,
      explain: [['4-6', 'Gini impurity for any number of classes; with two classes it equals 2p(1-p).'], ['8-19', 'Exhaustive split search: every feature, every midpoint between neighbouring values, children weighted by size.'], ['21-29', 'Recursive growth. <code>rng.sample</code> picks the random feature subset used at this node.'], ['31-35', 'Prediction is just a walk down nested conditions.'], ['37-40', 'Each tree gets its own bootstrap sample, drawn with replacement.']] },
    { title: 'Training with scikit-learn', file: 'train_forest.py', desc: 'Synthetic table with 3 useful and 7 noise columns. Needs <code>scikit-learn</code> and <code>joblib</code>. Output comments are from scikit-learn 1.9.1; other versions may differ slightly.', lang: 'python', src: String.raw`import json
import joblib
import sklearn
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

# 3 useful columns, 7 pure noise, 8% of labels flipped
X, y = make_classification(n_samples=3000, n_features=10, n_informative=3, n_redundant=0,
                           flip_y=0.08, class_sep=1.0, shuffle=False, random_state=0)
names = [f"signal_{i}" for i in range(3)] + [f"noise_{i}" for i in range(7)]
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

full = DecisionTreeClassifier(random_state=0).fit(X_dev, y_dev)
print("full tree  train", full.score(X_dev, y_dev), "test", round(full.score(X_test, y_test), 3))

search = GridSearchCV(
    RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    {"min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5]},
    scoring="roc_auc", cv=5,
).fit(X_dev, y_dev)                      # tune on dev folds only
model = search.best_estimator_
print("best params", search.best_params_)
print("forest cv AUC", round(search.best_score_, 3))
print("forest test AUC", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 3))
print("forest test accuracy", round(model.score(X_test, y_test), 3))

# importance measured on held-out rows, not on the rows the trees memorised
imp = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                             n_repeats=10, random_state=0)
for i in imp.importances_mean.argsort()[::-1][:4]:
    print(f"{names[i]:10s} {imp.importances_mean[i]:.3f}")

joblib.dump(model, "forest.joblib", compress=3)
with open("forest.meta.json", "w") as f:
    json.dump({"sklearn": sklearn.__version__, "features": names, "threshold": 0.5}, f)

# Output:
# full tree  train 1.0 test 0.858
# best params {'max_features': 0.5, 'min_samples_leaf': 1}
# forest cv AUC 0.944
# forest test AUC 0.954
# forest test accuracy 0.91
# signal_1   0.365
# signal_0   0.264
# signal_2   0.129
# noise_1    0.001`,
      explain: [['11-15', 'Known ground truth, so you can check that the importance method finds the right columns.'], ['17-18', 'The unlimited tree scores 100% on its own training data.'], ['20-24', 'Cross-validated search over the two settings that matter most; the test set is not involved.'], ['31-35', 'Permutation importance: shuffle one column in held-out data and measure how much the score drops.'], ['37-39', 'Save the model with the facts needed to use it correctly.']] },
    { title: 'Serving the forest', file: 'serve.py', desc: 'FastAPI service for the files written above. Run with <code>uvicorn serve:app</code>.', lang: 'python', src: String.raw`import json
import logging
import os

import joblib
import numpy as np
import sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

MODEL = os.environ.get("MODEL_PATH", "forest.joblib")
META = os.environ.get("META_PATH", "forest.meta.json")

with open(META) as f:
    meta = json.load(f)
if meta["sklearn"] != sklearn.__version__:
    raise RuntimeError(f"model trained on sklearn {meta['sklearn']}, running {sklearn.__version__}")
model = joblib.load(MODEL)          # pickle underneath: load only files your pipeline built
model.n_jobs = 1                    # one request, one core; scale out with workers instead
features: list[str] = meta["features"]

class Row(BaseModel):
    model_config = ConfigDict(extra="forbid")
    values: dict[str, float]

app = FastAPI()
log = logging.getLogger("scores")

@app.post("/score")
def score(row: Row) -> dict:
    missing = [n for n in features if n not in row.values]
    unknown = [n for n in row.values if n not in features]
    bad = [n for n, v in row.values.items() if not np.isfinite(v)]
    if missing or unknown or bad:
        raise HTTPException(422, {"missing": missing, "unknown": unknown, "not_finite": bad})
    x = np.array([[row.values[n] for n in features]])     # order comes from the metadata
    p = float(model.predict_proba(x)[0, 1])
    log.info(json.dumps({"x": row.values, "p": p}))       # keep inputs to detect drift later
    return {"score": round(p, 4), "flag": p >= meta["threshold"]}`,
      explain: [['14-17', 'Refuse to start on a library version mismatch: pickled estimators are not guaranteed to load correctly across versions.'], ['18-19', 'Loading a joblib file can execute code. Parallelism is set to one core per request.'], ['22-24', 'Strict request schema.'], ['31-35', 'Missing, unknown and non-finite features are rejected instead of silently guessed.'], ['36-39', 'Columns are rebuilt in the training order, and the input is logged with the score.']] },
  ],
  pitfalls: [
    ['A column that knows the answer', 'A field filled in <b>after</b> the outcome (for example "collections agent assigned") makes validation look superb and production fail. Trees find such columns immediately. Inspect the top splits and ask when each value becomes available.'],
    ['Trusting impurity importance', '<code>feature_importances_</code> is computed on training data and favours columns with many distinct values, so a random ID can look useful. Use permutation importance on held-out rows, and remember that two correlated columns can both look unimportant.'],
    ['Reading scores as probabilities', 'Averaged leaf fractions are often poorly calibrated, typically squeezed away from 0 and 1. If the number feeds pricing or expected cost, check a reliability curve and calibrate (<code>CalibratedClassifierCV</code>) on data not used for fitting.'],
    ['No extrapolation', 'A regression tree predicts an average of training targets, so a forest can never forecast above the largest value it saw. For trends, model differences or ratios, or use a model that can extrapolate.'],
    ['Training and serving skew', 'Features rebuilt separately in SQL for training and in application code for serving drift apart: other units, other time windows, other category codes. Share one implementation, and test it with the same input rows.'],
  ],
  prod: [
    'Model artefact stores feature names and order, library versions, training data snapshot and threshold.',
    'Load model files only from your own pipeline (checksummed or signed); consider <code>skops</code> or ONNX instead of pickle-based formats.',
    'Request validation rejects unknown, missing or non-finite features; any imputation is done by the same code as in training.',
    'Offline gate before release: test metric not worse than the live model, overall and on important segments.',
    'Inputs, score and model version are logged so outcomes can be joined later; alert on <a href="#/lesson/drift">drift</a>.',
    'Model size and p99 latency measured with the real number of trees.',
  ],
  debug: {
    title: 'Find the bug: the strange split',
    desc: 'This split search runs without errors, but on noisy data it keeps choosing thresholds that peel off one or two rows. Click the wrong line.',
    lang: 'python',
    src: ['def gini(labels):',
      '    p = sum(labels) / len(labels)',
      '    return 2 * p * (1 - p)',
      '',
      'def best_threshold(xs, ys):',
      '    best_t, best_score = None, float("inf")',
      '    pairs = sorted(zip(xs, ys))',
      '    for i in range(1, len(pairs)):',
      '        if pairs[i - 1][0] == pairs[i][0]:',
      '            continue',
      '        t = (pairs[i - 1][0] + pairs[i][0]) / 2',
      '        left = [y for x, y in pairs if x <= t]',
      '        right = [y for x, y in pairs if x > t]',
      '        score = (gini(left) + gini(right)) / 2',
      '        if score < best_score:',
      '            best_t, best_score = t, score',
      '    return best_t'].join('\n'),
    bad: 14,
    why: 'The children must be weighted by their size: <code>(len(left) * gini(left) + len(right) * gini(right)) / len(pairs)</code>. A plain average gives a one-row pure leaf as much say as the other 999 rows.',
    hint: 'Compare a split into 1 and 999 rows with a split into 500 and 500. Does the score know the difference?',
  },
});
})();
