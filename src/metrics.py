"""Shared evaluation helpers so every model (sklearn or PyTorch) is scored identically."""
import json

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             top_k_accuracy_score)

from . import config as C

LABELS = np.arange(len(C.POSITIONS))

# Scorers used inside cross-validation (refit on macro-F1).
CV_SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy",
              "balanced_accuracy": "balanced_accuracy"}


def classification_scores(y_true, y_pred, proba=None) -> dict:
    s = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0),
    }
    if proba is not None:
        s["top2_accuracy"] = top_k_accuracy_score(y_true, proba, k=2, labels=LABELS)
        s["top3_accuracy"] = top_k_accuracy_score(y_true, proba, k=3, labels=LABELS)
        s["roc_auc_ovr"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=LABELS)
    return s


def class_scores(model, X):
    """Per-class scores for ranking metrics (top-k accuracy, ROC-AUC, PR curves).

    predict_proba when the model has it. For an SVC without Platt scaling: a softmax of the
    one-vs-rest decision function. Platt-scaled SVC probabilities disagree with SVC.predict()
    on ~13% of our test players, whereas the decision-function argmax agrees on ~99%.
    """
    try:
        return model.predict_proba(X)
    except AttributeError:
        d = model.decision_function(X)
        e = np.exp(d - d.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


def corrected_paired_ttest(a, b, test_train_ratio=None):
    """Paired t-test over shared CV folds with the Nadeau-Bengio variance correction
    (training sets of k-fold CV overlap, so the plain paired t-test is too optimistic).
    Returns (mean difference a - b, plain p-value, corrected p-value)."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    d, k = a - b, len(a)
    ratio = test_train_ratio if test_train_ratio is not None else 1 / (k - 1)
    p_plain = stats.ttest_rel(a, b).pvalue
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), p_plain, (1.0 if d.mean() == 0 else 0.0)
    t = d.mean() / np.sqrt((1 / k + ratio) * var)
    return d.mean(), p_plain, 2 * stats.t.sf(abs(t), k - 1)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def save_predictions(name: str, pids, y_true, y_pred, proba, extra: dict | None = None):
    """Test-set predictions, reused by the evaluation / feature-analysis phases."""
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(C.PRED_DIR / f"{name}.npz", pid=np.asarray(pids), y_true=np.asarray(y_true),
             y_pred=np.asarray(y_pred), proba=np.asarray(proba))
    if extra:
        (C.PRED_DIR / f"{name}.json").write_text(json.dumps(extra, indent=2, default=str))


def load_predictions(name: str) -> dict:
    d = np.load(C.PRED_DIR / f"{name}.npz")
    return {k: d[k] for k in d.files}
