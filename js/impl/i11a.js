/* Implementation layer: classic machine learning (part a) */
(function () {

LML.addImpl('regression', {
  deep: `<p><b>Where the two losses come from.</b> Assume the target is a linear function plus Gaussian noise and maximum likelihood gives squared error. Assume it is a coin flip with probability <code>sigmoid(w·x + b)</code> and you get log loss. Their gradients have the same shape, <code>Xᵀ(prediction − y) / n</code> (times 2 for MSE), and both losses are convex, so there are no bad local minima.</p>
<p><b>Solving linear regression.</b> The normal equations <code>XᵀXw = Xᵀy</code> cost about O(n·d² + d³) for n rows and d features. Libraries prefer QR or SVD on X, because forming XᵀX squares the condition number. Logistic regression has no closed form: it is solved iteratively, with L-BFGS or Newton steps for moderate data and stochastic gradients for very large or sparse data.</p>
<p><b>Conditioning.</b> Gradient descent speed depends on the ratio of the largest to the smallest curvature. A raw feature around 90 beside a constant 1 makes that ratio huge. Standardising brings it near 1 for one feature. Highly correlated features cause the same trouble and make individual weights unstable, even when predictions are fine.</p>
<p><b>Regularisation.</b> L2 (ridge) shrinks weights smoothly; L1 (lasso) sets some exactly to zero. Both depend on feature scale. On perfectly separable data, unpenalised logistic weights grow without limit. scikit-learn's <code>LogisticRegression</code> applies L2 by default with <code>C=1.0</code>, where C is the <i>inverse</i> strength. Since 1.8 the <code>penalty</code> argument is deprecated in favour of <code>l1_ratio</code> and <code>C</code>.</p>
<p><b>Reading weights.</b> A weight on a standardised feature is the effect of one standard deviation; divide by the scale for the effect per unit. In logistic regression <code>e^w</code> is an odds ratio. For several classes, softmax regression learns one weight vector per class.</p>
<p><b>Probabilities.</b> Logistic regression is often reasonably calibrated when the model fits. Resampling or class weights shift the probabilities, so recalibrate or move the threshold deliberately.</p>`,
  diagrams: [
    { type: 'flow', title: 'Train offline, serve a small artifact', caption: 'A linear model is a list of numbers. The feature definitions and scaling statistics ship <b>with</b> the weights, and both paths build features the same way.', cols: [
      [{ id: 'db', label: 'History table', sub: 'features + outcome', kind: 'store' }],
      [{ id: 'feat', label: 'Feature code', sub: 'shared library', kind: 'service' }],
      [{ id: 'train', label: 'Training job', sub: 'split, fit, evaluate', kind: 'worker' }],
      [{ id: 'art', label: 'Model artifact', sub: 'mean, scale, weights', kind: 'store' }],
      [{ id: 'api', label: 'Prediction API', sub: 'validate, score', kind: 'service' }, { id: 'log', label: 'Prediction log', sub: 'inputs, version, score', kind: 'store' }]],
      edges: [['db', 'feat', 'rows'], ['feat', 'train', 'matrix'], ['train', 'art', 'publish'], ['art', 'api', 'load'], ['api', 'log', 'append']] },
    { type: 'seq', title: 'One prediction request', actors: ['Client', 'API', 'Feature store', 'Model', 'Log'], msgs: [
      ['Client', 'API', 'customer id'], ['API', 'Feature store', 'fetch features'], ['Feature store', 'API', 'raw values', 'dashed'],
      ['API', 'API', 'check types, gaps'], ['API', 'Model', 'raw row'], ['Model', 'Model', 'scale, sum'],
      ['Model', 'API', 'probability', 'dashed'], ['API', 'Log', 'row, version, p'], ['API', 'Client', 'score + decision', 'dashed']] },
  ],
  steps: [
    'Define the target and the moment of prediction; keep only features that are known at that moment.',
    'Split by time or by customer before fitting anything.',
    'Record a baseline: predict the mean, or the most common class.',
    'Put imputation, encoding, scaling and the model in one pipeline fitted on training rows.',
    'Tune the regularisation strength with cross-validation, then evaluate once on the test set.',
    'Inspect residuals and weights; add transformed or interaction features where errors show a pattern.',
    'Export the whole pipeline with a version, and verify that serving reproduces training predictions.',
  ],
  code: [
    { title: 'Linear regression: exact and gradient descent', file: 'linreg.py', desc: 'NumPy. Prints: exact w=1.9620 b=52.225 mse=234.48 r2=0.937; gradient descent reaches the same values; without scaling the same number of steps ends at w=2.4535 b=0.121 mse=488.93.', lang: 'python', src: String.raw`"""Linear regression two ways: exact least squares and gradient descent."""
import numpy as np

rng = np.random.default_rng(0)
size = rng.uniform(40, 140, 200)                 # square metres
price = 2.0 * size + 50 + rng.normal(0, 15, 200)  # thousands


def mse(w: float, b: float) -> float:
    return float(np.mean((w * size + b - price) ** 2))


# 1. Exact: least squares through QR/SVD, never by inverting X'X
X = np.column_stack([size, np.ones_like(size)])
(w_exact, b_exact), *_ = np.linalg.lstsq(X, price, rcond=None)


# 2. Gradient descent on a standardised feature
def fit_gd(x: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 100):
    mean, std = x.mean(), x.std()
    z = (x - mean) / std
    w, b = 0.0, 0.0
    for _ in range(steps):
        error = w * z + b - y
        w -= lr * 2 * np.mean(error * z)
        b -= lr * 2 * np.mean(error)
    return w / std, b - w * mean / std           # back to original units


w_gd, b_gd = fit_gd(size, price)
r2 = 1 - mse(w_exact, b_exact) / float(np.var(price))
print(f"exact  w={w_exact:.4f} b={b_exact:.3f} mse={mse(w_exact, b_exact):.2f} r2={r2:.3f}")
print(f"gd     w={w_gd:.4f} b={b_gd:.3f} mse={mse(w_gd, b_gd):.2f}")

# Same number of steps without scaling: the intercept barely moves
w, b = 0.0, 0.0
for _ in range(100):
    error = w * size + b - price
    w -= 1e-4 * 2 * np.mean(error * size)
    b -= 1e-4 * 2 * np.mean(error)
print(f"raw    w={w:.4f} b={b:.3f} mse={mse(w, b):.2f}")`,
      explain: [['13-15', 'Least squares with an intercept column.'], ['19-27', 'Standardise, descend, then convert the weights back to original units.'], ['35-41', 'The unscaled run: stable only with a tiny learning rate, and the intercept hardly moves.']] },
    { title: 'Logistic regression from scratch', file: 'logreg.py', desc: 'NumPy. On a held-out ring: linear features give accuracy 0.55 (loss 0.694); adding squares gives 1.00 (loss 0.011).', lang: 'python', src: String.raw`"""Logistic regression from scratch, with L2, on data a straight line cannot separate."""
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0, -z))  # no overflow for large |z|


def log_loss(z: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0, z) - y * z))  # computed from logits


def fit(X: np.ndarray, y: np.ndarray, lr=0.5, steps=2000, l2=1e-3):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        error = sigmoid(X @ w + b) - y               # prediction minus label
        w -= lr * (X.T @ error / len(y) + l2 * w)
        b -= lr * error.mean()                       # intercept is not penalised
    return w, b


def make_ring(n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    radius = np.where(y == 1, rng.uniform(0, 1.0, n), rng.uniform(1.6, 2.5, n))
    angle = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]), y


if __name__ == "__main__":
    X, y = make_ring()
    X_test, y_test = make_ring(seed=1)
    for name, features in [("linear ", lambda a: a), ("squared", lambda a: np.hstack([a, a**2]))]:
        w, b = fit(features(X), y)
        z = features(X_test) @ w + b
        accuracy = np.mean((z >= 0) == y_test)
        print(f"{name} accuracy={accuracy:.2f} loss={log_loss(z, y_test):.3f} w={w.round(2)} b={b:.2f}")`,
      explain: [['5-10', 'Numerically safe sigmoid and log loss computed from logits.'], ['13-19', 'Batch gradient descent with an L2 term on the weights only.'], ['33-37', 'Same algorithm, two feature sets, scored on fresh data.']] },
    { title: 'Train with scikit-learn and export', file: 'train.py', desc: 'Run with scikit-learn 1.9. Odds per unit: tenure ×0.943, tickets ×2.048, spend ×1.010. Test accuracy 0.74 against 0.653 for the majority class.', lang: 'python', src: String.raw`"""Train a churn model with scikit-learn and export it as plain JSON."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["tenure_months", "tickets", "monthly_spend"]

rng = np.random.default_rng(0)
n = 5000
X = np.column_stack([rng.uniform(1, 60, n), rng.poisson(1.5, n), rng.normal(40, 12, n)])
true_logit = -0.5 - 0.06 * X[:, 0] + 0.7 * X[:, 1] + 0.01 * X[:, 2]
y = (rng.random(n) < 1 / (1 + np.exp(-true_logit))).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

# The scaler is part of the model: fitted on training rows, saved with the weights.
model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(X_train, y_train)
scaler, clf = model[0], model[1]
for name, coef, std in zip(FEATURES, clf.coef_[0], scaler.scale_):
    print(f"{name:14s} odds x{np.exp(coef / std):.3f} per unit")
print("test accuracy", round(model.score(X_test, y_test), 3), "base", round(1 - y_test.mean(), 3))

artifact = {
    "features": FEATURES,
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "coef": clf.coef_[0].tolist(),
    "intercept": float(clf.intercept_[0]),
}
with open("model.json", "w", encoding="utf-8") as f:
    json.dump(artifact, f, indent=2)
print("sklearn p =", round(model.predict_proba([[6, 4, 55]])[0, 1], 6))`,
      explain: [['12-17', 'Synthetic churn data with a known truth, split before fitting.'], ['19-23', 'One pipeline; weights are divided by the scale to read them per original unit.'], ['26-34', 'The artifact: feature order, scaling statistics, weights and intercept as JSON.']] },
    { title: 'Serve the weights without the library', file: 'predict.py', desc: 'Standard library only. Run after <code>train.py</code>: both print p = 0.92685 for the same customer.', lang: 'python', src: String.raw`"""Serve the exported model with the standard library only."""
import json
import math


class ChurnModel:
    def __init__(self, path: str = "model.json") -> None:
        with open(path, encoding="utf-8") as f:
            self.m = json.load(f)

    def predict(self, row: dict[str, float]) -> float:
        z = self.m["intercept"]
        for name, mean, scale, coef in zip(
            self.m["features"], self.m["mean"], self.m["scale"], self.m["coef"], strict=True
        ):
            value = float(row[name])                  # KeyError if a feature is missing
            if not math.isfinite(value):
                raise ValueError(f"{name} is not a finite number")
            z += coef * (value - mean) / scale        # training statistics, never refitted
        if z >= 0:
            return 1 / (1 + math.exp(-z))
        return math.exp(z) / (1 + math.exp(z))


if __name__ == "__main__":
    model = ChurnModel()
    p = model.predict({"tenure_months": 6, "tickets": 4, "monthly_spend": 55})
    print("plain  p =", round(p, 6))`,
      explain: [['13-19', 'Features are matched by name, validated and scaled with the stored training statistics.'], ['20-22', 'A sigmoid written so that large |z| cannot overflow.']] },
  ],
  pitfalls: [
    ['Refitting the scaler at serving time', 'Calling <code>fit_transform</code> on a live request replaces training statistics. For a single row every standardised value becomes 0. Only <code>transform</code>, with the saved scaler.'],
    ['Training/serving skew', 'The SQL that built training features and the service code that builds live ones drift apart: other units, time windows or null handling. Share the code or compare logged values.'],
    ['Reading weights as causes', 'A weight describes association given the other features. Correlated features can swap or flip signs between retrains.'],
    ['Extrapolating', 'A line continues forever. Outside the training range, predictions can be impossible, such as a negative price. Monitor input ranges.'],
    ['Letting outliers steer the fit', 'Squared error amplifies bad records. Fix the data, or use a robust loss such as Huber.'],
  ],
  prod: [
    'The artifact stores feature names, order, preprocessing statistics, weights, library version and data snapshot.',
    'A parity test scores a fixed set of rows in training and serving and compares the results.',
    'Missing and out-of-range inputs have an explicit policy and a counter.',
    'Predictions are logged with the model version so outcomes can be joined later.',
    'Weights are diffed between retrains, and a large change blocks automatic release.',
    'A baseline stays in the dashboards, to show that the model still earns its place.',
  ],
  debug: { title: 'Find the bug in the churn service', desc: 'Offline the model is good. In production every customer gets exactly the same churn probability. Click the wrong line.', lang: 'python', src: String.raw`import joblib
import numpy as np

scaler = joblib.load("scaler.joblib")    # fitted during training
model = joblib.load("model.joblib")      # LogisticRegression


def predict_churn(tenure_months: float, tickets: int, spend: float) -> float:
    x = np.array([[tenure_months, tickets, spend]])
    x_scaled = scaler.fit_transform(x)
    return float(model.predict_proba(x_scaled)[0, 1])`, bad: 10, why: '<code>fit_transform</code> refits the scaler on the single request: each feature minus its own mean is 0, so the model always sees a row of zeros and returns the same value. Use <code>scaler.transform(x)</code>.', hint: 'What are the mean and standard deviation of a dataset with one row?' },
});

LML.addImpl('metrics', {
  deep: `<p><b>Counts first.</b> Every threshold metric is a ratio of the four confusion-matrix counts, so log the counts, not only the ratios. You can recompute anything from them and add them across batches, while averaging per-batch precision gives wrong answers when batches differ in size.</p>
<p><b>ROC AUC as ranks.</b> Sorting by score and summing the ranks of the positives gives the Mann–Whitney U statistic: <code>AUC = (R₊ − P(P+1)/2) / (P·N)</code>, where R₊ is that rank sum, P the positives and N the negatives. It costs O(n log n) and needs only the order of the scores, so any monotonic rescaling leaves AUC unchanged.</p>
<p><b>Precision depends on the base rate.</b> By Bayes' rule, <code>precision = TPR·π / (TPR·π + FPR·(1−π))</code> with π the share of positives. Recall and FPR can stay fixed while precision collapses because π fell, so a score measured on a balanced sample does not transfer to live traffic. <b>Average precision</b>, <code>Σ (Rₙ − Rₙ₋₁)·Pₙ</code>, summarises the precision–recall curve; a random ranker scores about π, not 0.5.</p>
<p><b>Thresholds from costs.</b> If scores are calibrated probabilities p and correct decisions cost nothing, flag when <code>p ≥ C_FP / (C_FP + C_FN)</code>. If they are not calibrated, search the threshold on validation data. Calibration is a separate property from ranking: check it with a reliability plot, log loss or the Brier score.</p>
<p><b>More than two classes.</b> <i>Macro</i> averaging gives each class equal weight, <i>weighted</i> averaging weights by class size, and <i>micro</i> averaging pools the counts (for single-label multi-class it equals accuracy). Report the per-class table too: one rare class can fail while the averages look fine.</p>
<p><b>Uncertainty.</b> With 50 positives, one case moves recall by 2 points. Report a bootstrap or Wilson interval, and compare two models on the same rows.</p>`,
  diagrams: [
    { type: 'flow', title: 'From scores to a released threshold', caption: 'The model produces scores; the threshold is a separate, versioned setting chosen on validation data. Live metrics arrive late, when the true labels do.', cols: [
      [{ id: 'val', label: 'Validation set', sub: 'labelled, untouched', kind: 'store' }, { id: 'cost', label: 'Error costs', sub: 'from the business', kind: 'user' }],
      [{ id: 'sw', label: 'Threshold sweep', sub: 'counts at every cut', kind: 'worker' }],
      [{ id: 'gate', label: 'Release gate', sub: 'test set, intervals', kind: 'service' }],
      [{ id: 'cfg', label: 'Model + threshold', sub: 'versioned together', kind: 'store' }],
      [{ id: 'api', label: 'Scoring service', sub: 'score, then decide', kind: 'service' }, { id: 'mon', label: 'Live metrics', sub: 'join late labels', kind: 'worker' }]],
      edges: [['val', 'sw', 'scores'], ['cost', 'sw'], ['sw', 'gate', 'candidate'], ['gate', 'cfg', 'pass'], ['cfg', 'api', 'deploy'], ['api', 'mon', 'decisions log']] },
    { type: 'seq', title: 'Measuring precision and recall in production', actors: ['Client', 'Scorer', 'Event log', 'Reviewers', 'Metrics job'], msgs: [
      ['Client', 'Scorer', 'score payment'], ['Scorer', 'Event log', 'id, score, threshold'], ['Scorer', 'Client', 'allow or hold', 'dashed'],
      ['Scorer', 'Reviewers', 'held cases'], ['Reviewers', 'Event log', 'label by id'], ['Scorer', 'Reviewers', 'random sample of allowed'], ['Reviewers', 'Event log', 'label by id'],
      ['Event log', 'Metrics job', 'Labels arrive days later', 'note'], ['Event log', 'Metrics job', 'join on id'], ['Metrics job', 'Event log', 'weighted daily metrics', 'dashed']] },
  ],
  steps: [
    'Write down what a positive is, and what a false alarm and a miss each cost.',
    'Build a labelled validation and test set whose share of positives matches live traffic, or reweight if you oversampled.',
    'Log raw scores, so that any threshold can be evaluated later without rerunning the model.',
    'Choose the threshold on validation data: by cost, or as the best precision at a required recall.',
    'Report the confusion counts, precision, recall, ranking metric and a confidence interval on the test set, overall and per important slice.',
    'In production, label a random sample of unflagged cases as well, or recall cannot be estimated.',
  ],
  code: [
    { title: 'Confusion matrix, F1 and AUC from scratch', file: 'metrics.py', desc: 'No dependencies. The example is the five-item AUC calculation from the lesson, with a threshold of 0.5.', lang: 'python', src: String.raw`"""Binary classification metrics from scratch (standard library only)."""
from typing import NamedTuple


class Confusion(NamedTuple):
    tp: int
    fp: int
    fn: int
    tn: int


def confusion(y: list[int], scores: list[float], threshold: float) -> Confusion:
    pairs = [(t, s >= threshold) for t, s in zip(y, scores, strict=True)]
    return Confusion(
        tp=sum(t == 1 and p for t, p in pairs),
        fp=sum(t == 0 and p for t, p in pairs),
        fn=sum(t == 1 and not p for t, p in pairs),
        tn=sum(t == 0 and not p for t, p in pairs),
    )


def precision_recall_f1(c: Confusion) -> tuple[float, float, float]:
    precision = c.tp / (c.tp + c.fp) if c.tp + c.fp else 0.0  # nothing flagged
    recall = c.tp / (c.tp + c.fn) if c.tp + c.fn else 0.0
    d = 2 * c.tp + c.fp + c.fn
    return precision, recall, 2 * c.tp / d if d else 0.0


def roc_auc(y: list[int], scores: list[float]) -> float:
    """AUC from ranks (Mann-Whitney U). Tied scores share the average rank."""
    order = sorted(range(len(y)), key=scores.__getitem__)
    ranks, i = [0.0] * len(y), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in order[i : j + 1]:
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    pos = sum(y)
    neg = len(y) - pos
    if not pos or not neg:
        raise ValueError("AUC needs both classes")
    rank_sum = sum(r for r, t in zip(ranks, y) if t == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


if __name__ == "__main__":
    y, s = [1, 1, 0, 0, 0], [0.9, 0.6, 0.7, 0.3, 0.2]
    c = confusion(y, s, 0.5)
    print(c)                                          # Confusion(tp=2, fp=1, fn=0, tn=2)
    print([round(v, 3) for v in precision_recall_f1(c)])  # [0.667, 1.0, 0.8]
    print(round(roc_auc(y, s), 3))                    # 0.833`,
      explain: [['12-19', 'Count the four outcomes at one threshold.'], ['22-26', 'The ratios, with the undefined cases handled explicitly.'], ['29-45', 'AUC from average ranks: sort once, share ranks among ties, apply the Mann–Whitney formula.']] },
    { title: 'Cost-based threshold with a confidence interval', file: 'threshold.py', desc: 'Requires NumPy. Prints: threshold 0.406; test cost 9778 against 11986 at 0.5; recall 0.912, 95% CI 0.870 to 0.952 on 182 positives. These toy scores are not calibrated probabilities, so the code searches instead of using the formula.', lang: 'python', src: String.raw`"""Choose a threshold by cost on validation data, then report test metrics with a bootstrap interval."""
import numpy as np

COST_FN = 500.0  # a missed fraud
COST_FP = 2.0   # an analyst reviewing an honest payment


def toy_data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.04).astype(int)
    z = rng.normal(np.where(y == 1, 1.3, -1.3), 1.0)
    return y, 1 / (1 + np.exp(-z))


def cost(y: np.ndarray, s: np.ndarray, t: float) -> float:
    flag = s >= t
    return COST_FN * np.sum(~flag & (y == 1)) + COST_FP * np.sum(flag & (y == 0))


def best_threshold(y: np.ndarray, s: np.ndarray) -> float:
    candidates = np.unique(np.concatenate([s, [1.01]]))  # 1.01 means "flag nothing"
    return float(min(candidates, key=lambda t: cost(y, s, t)))


def recall(y: np.ndarray, s: np.ndarray, t: float) -> float:
    return float(np.mean(s[y == 1] >= t))


def bootstrap_ci(y, s, t, metric, rounds: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))  # resample rows with replacement
        if y[i].sum() == 0:
            continue
        values.append(metric(y[i], s[i], t))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


if __name__ == "__main__":
    y_val, s_val = toy_data(5000, seed=1)
    y_test, s_test = toy_data(5000, seed=2)
    t = best_threshold(y_val, s_val)  # chosen on validation only
    low, high = bootstrap_ci(y_test, s_test, t, recall)
    print(f"threshold {t:.3f}")
    print(f"test cost {cost(y_test, s_test, t):.0f}  at 0.5: {cost(y_test, s_test, 0.5):.0f}")
    print(f"test recall {recall(y_test, s_test, t):.3f}  95% CI {low:.3f} to {high:.3f}  positives {y_test.sum()}")`,
      explain: [['4-5', 'The costs are the real input. Changing them moves the best threshold.'], ['15-22', 'Total cost at a threshold, minimised over every distinct score.'], ['29-38', 'Percentile bootstrap: resample rows and recompute the metric.'], ['42-45', 'Choose on validation, measure on test.']] },
    { title: 'scikit-learn on an imbalanced problem', file: 'report.py', desc: 'Run with scikit-learn 1.9. At 0.5 accuracy is 0.970 but recall only 0.155 (precision 0.900); ROC AUC 0.813, average precision 0.437 against a base rate of 0.035. The F1-tuned threshold is 0.207, with recall 0.408 and precision 0.534.', lang: 'python', src: String.raw`"""The same metrics with scikit-learn, on an imbalanced synthetic problem."""
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV, train_test_split

X, y = make_classification(n_samples=20_000, n_features=20, weights=[0.97], class_sep=0.8, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]  # scores, needed for AUC
pred = model.predict(X_test)               # hard labels at threshold 0.5

print(confusion_matrix(y_test, pred))      # rows: truth 0, 1. columns: predicted 0, 1
print(classification_report(y_test, pred, digits=3))
print("ROC AUC", round(roc_auc_score(y_test, proba), 3))
print("average precision", round(average_precision_score(y_test, proba), 3), "base rate", round(y_test.mean(), 3))

# Let cross-validation on the training data pick the threshold that maximises F1.
tuned = TunedThresholdClassifierCV(
    LogisticRegression(max_iter=1000), scoring="f1", cv=StratifiedKFold(5)
).fit(X_train, y_train)
print("threshold", round(tuned.best_threshold_, 3))
print(confusion_matrix(y_test, tuned.predict(X_test)))`,
      explain: [['7-8', 'About 3% positives. Stratify so both splits keep that share.'], ['11-12', 'Keep probabilities and hard labels apart: ranking metrics need the former.'], ['14-17', 'Confusion matrix, per-class report and the two ranking summaries.'], ['19-22', '<code>TunedThresholdClassifierCV</code> picks the threshold by cross-validation on training data only.']] },
  ],
  pitfalls: [
    ['AUC computed from hard labels', 'Passing 0/1 predictions to <code>roc_auc_score</code> runs without error and returns a different, usually much lower, number. Pass probabilities or decision scores.'],
    ['Evaluating on a balanced sample', 'Precision measured with 50% positives is far higher than live precision at 1%. Keep the natural mix in the test set, or reweight the counts.'],
    ['Only labelling what was flagged', 'You learn precision but never see the misses. Audit a random sample of allowed cases and weight it by the sampling rate.'],
    ['One number for every group', 'Overall recall can hide a segment, language or device type where the model fails. Report slices with their sample sizes.'],
    ['Threshold left behind after retraining', 'A new model has a different score distribution. Release the threshold together with the model and choose it again each time.'],
  ],
  prod: [
    'Raw scores, model version and threshold are logged with each decision.',
    'The release gate fails if recall or precision drops below the agreed floor, using intervals and not single points.',
    'Metrics are computed from summed counts, per day and per slice.',
    'The flagged rate is alerted on immediately, since it is visible long before labels arrive.',
    'Review capacity is an explicit input: alerts per day = traffic × flagged rate.',
    'For LLM judges and safety classifiers, human-labelled samples are refreshed and precision and recall tracked over time.',
  ],
  debug: { title: 'Find the bug in the evaluation', desc: 'The reported ROC AUC is far below what the data science notebook showed, and it changes when someone edits the threshold. Click the wrong line.', lang: 'python', src: String.raw`from sklearn.metrics import precision_score, recall_score, roc_auc_score


def evaluate(model, X_test, y_test, threshold: float = 0.2) -> dict:
    """Metrics for the release report."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, pred),
        "positives": int(y_test.sum()),
        "rows": len(y_test),
    }`, bad: 11, why: '<code>roc_auc_score</code> was given the thresholded labels. That reduces the ROC curve to a single point and makes AUC depend on the threshold. Pass <code>proba</code>.', hint: 'Which metric here is supposed to be independent of the threshold?' },
});

})();
