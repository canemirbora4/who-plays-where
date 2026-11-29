# %% [markdown]
# # 02 · Classification: classical models (11 positions)
# Every model follows one protocol:
# `StandardScaler -> model` pipeline, hyperparameters tuned with 5-fold stratified CV on the
# training set (refit on macro-F1), best configuration retrained on the full training set,
# then scored once on the held-out test set.
#
# All models share the SAME 5 folds, so fold scores can be compared with a paired test later.
# Trained searches are cached in `models/`; set RETRAIN=1 to re-run them.

# %%
import os
import sys
import json
import time
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src import config as C, data, metrics as M, plotting as P

P.setup()
for d in (C.TAB_DIR, C.MODEL_DIR, C.PRED_DIR):
    d.mkdir(parents=True, exist_ok=True)
RETRAIN = os.environ.get("RETRAIN") == "1"

X_tr, X_te, y_tr, y_te, d_tr, d_te = data.train_test()
CV = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
print(f"train {X_tr.shape}, test {X_te.shape}")

# %% [markdown]
# ## 1. Models and search spaces

# %%
CW = [None, "balanced"]   # every model that supports it is also tried with balanced class weights
SPECS = {
    "Majority": dict(est=DummyClassifier(strategy="most_frequent"), grid=[{}]),
    "LogReg": dict(
        est=LogisticRegression(max_iter=5000),
        grid={"clf__C": [0.01, 0.1, 1, 10, 100], "clf__class_weight": CW}),
    "kNN": dict(
        est=KNeighborsClassifier(),
        grid={"clf__n_neighbors": [1, 3, 5, 9, 15, 25, 35, 50, 75],
              "clf__weights": ["uniform", "distance"]}),
    "DecisionTree": dict(
        est=DecisionTreeClassifier(random_state=C.SEED),
        grid={"clf__criterion": ["gini", "entropy"],                 # impurity measure
              "clf__max_depth": [4, 6, 8, 10, 12, 15, None],         # pre-pruning
              "clf__min_samples_leaf": [1, 5, 10, 20, 50],           # pre-pruning
              "clf__ccp_alpha": [0.0, 0.0005, 0.001, 0.002],         # post-pruning (cost-complexity)
              "clf__class_weight": CW}),
    "RandomForest": dict(
        est=RandomForestClassifier(n_jobs=1, random_state=C.SEED),
        grid={"clf__n_estimators": [300, 500],                       # M trees
              "clf__max_features": ["sqrt", 0.25, 0.4, 0.6],         # d features per split
              "clf__max_depth": [None, 12, 20, 30],
              "clf__min_samples_leaf": [1, 2, 4],
              "clf__class_weight": CW + ["balanced_subsample"]},
        n_iter=25),
    "SVM": dict(
        est=SVC(kernel="rbf"),
        grid={"clf__C": [0.3, 1, 3, 10, 30],
              "clf__gamma": [0.003, 0.01, 0.03, 0.1],
              "clf__class_weight": CW}),
    "HistGB": dict(
        est=HistGradientBoostingClassifier(max_iter=500, early_stopping=True,
                                           validation_fraction=0.1, n_iter_no_change=20,
                                           random_state=C.SEED),
        grid={"clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
              "clf__max_depth": [None, 3, 5, 8],
              "clf__max_leaf_nodes": [15, 31, 63],
              "clf__min_samples_leaf": [10, 20, 50],
              "clf__l2_regularization": [0.0, 0.1, 1.0],
              "clf__class_weight": CW},
        n_iter=25),
}


def make_search(spec):
    pipe = Pipeline([("scale", StandardScaler()), ("clf", spec["est"])])
    common = dict(scoring=M.CV_SCORING, refit="f1_macro", cv=CV, n_jobs=-1,
                  return_train_score=True)
    if "n_iter" in spec:
        return RandomizedSearchCV(pipe, spec["grid"], n_iter=spec["n_iter"],
                                  random_state=C.SEED, **common)
    return GridSearchCV(pipe, spec["grid"], **common)


# %% [markdown]
# ## 2. Tune -> refit -> test

# %%
def run(name, spec):
    path = C.MODEL_DIR / f"{name}.joblib"
    if path.exists() and not RETRAIN:
        print(f"[{name}] loaded from cache")
        return joblib.load(path)

    t0 = time.time()
    search = make_search(spec).fit(X_tr, y_tr)
    search_time = time.time() - t0
    model = search.best_estimator_

    # SVM: no Platt scaling (its probabilities disagree with predict()); ranking metrics use the
    # decision function instead, see metrics.class_scores.
    if name == "RandomForest":   # extra refit: out-of-bag estimate of the test accuracy (slides: RF)
        model = clone(model).set_params(clf__oob_score=True, clf__n_jobs=-1).fit(X_tr, y_tr)

    res = pd.DataFrame(search.cv_results_)
    keep = [c for c in res.columns if c.startswith("param_")] + [
        "mean_test_f1_macro", "std_test_f1_macro", "mean_train_f1_macro",
        "mean_test_accuracy", "std_test_accuracy", "mean_train_accuracy",
        "mean_test_balanced_accuracy", "rank_test_f1_macro", "mean_fit_time"]
    res[keep].sort_values("rank_test_f1_macro").to_csv(C.TAB_DIR / f"clf_cv_{name}.csv", index=False)

    b = search.best_index_
    out = {
        "name": name, "model": model, "best_params": search.best_params_,
        "n_candidates": len(res), "search_time_s": search_time,
        "cv": {m: (res.loc[b, f"mean_test_{m}"], res.loc[b, f"std_test_{m}"]) for m in M.CV_SCORING},
        "cv_train_f1": res.loc[b, "mean_train_f1_macro"],
        "fold_f1": [res.loc[b, f"split{k}_test_f1_macro"] for k in range(C.N_FOLDS)],
        "fold_acc": [res.loc[b, f"split{k}_test_accuracy"] for k in range(C.N_FOLDS)],
    }
    # Best CV macro-F1 with vs. without class weighting
    if "param_clf__class_weight" in res:
        cw = res["param_clf__class_weight"].astype(str)
        out["cw_effect"] = {k: res.loc[cw == k, "mean_test_f1_macro"].max() for k in cw.unique()}
    joblib.dump(out, path)
    print(f"[{name}] {len(res)} candidates in {search_time:.0f}s  best={search.best_params_}")
    return out


results = {name: run(name, spec) for name, spec in SPECS.items()}

# %% [markdown]
# ## 3. Scores: CV (mean ± std), full-train fit, test

# %%
rows, folds, cw_rows = [], [], []
for name, r in results.items():
    model = r["model"]
    p_tr, p_te = model.predict(X_tr), model.predict(X_te)
    proba = M.class_scores(model, X_te)
    test = M.classification_scores(y_te, p_te, proba)
    train = M.classification_scores(y_tr, p_tr)
    M.save_predictions(name, d_te.index, y_te, p_te, proba, extra={"best_params": r["best_params"]})

    row = {"model": name,
           "cv_f1_mean": r["cv"]["f1_macro"][0], "cv_f1_std": r["cv"]["f1_macro"][1],
           "cv_acc_mean": r["cv"]["accuracy"][0], "cv_acc_std": r["cv"]["accuracy"][1],
           "cv_bal_acc_mean": r["cv"]["balanced_accuracy"][0],
           "train_f1": train["macro_f1"], "train_acc": train["accuracy"],
           **{f"test_{k}": v for k, v in test.items()},
           "n_candidates": r["n_candidates"], "search_time_s": r["search_time_s"],
           "best_params": json.dumps({k.replace("clf__", ""): v for k, v in r["best_params"].items()},
                                     default=str)}
    if name == "RandomForest":
        row["oob_accuracy"] = r["model"].named_steps["clf"].oob_score_
    rows.append(row)
    for k in range(C.N_FOLDS):
        folds.append({"model": name, "fold": k, "f1_macro": r["fold_f1"][k], "accuracy": r["fold_acc"][k]})
    # Best CV macro-F1 per class_weight value, from the saved CV table (None is read back as NaN)
    cv_tab = pd.read_csv(C.TAB_DIR / f"clf_cv_{name}.csv")
    if "param_clf__class_weight" in cv_tab:
        cw = cv_tab["param_clf__class_weight"].fillna("None")
        for k in cw.unique():
            cw_rows.append({"model": name, "class_weight": k,
                            "best_cv_f1": cv_tab.loc[cw == k, "mean_test_f1_macro"].max()})

summary = pd.DataFrame(rows).set_index("model")
summary.to_csv(C.TAB_DIR / "classification_summary_classical.csv")
pd.DataFrame(folds).to_csv(C.TAB_DIR / "cv_fold_scores_classical.csv", index=False)
pd.DataFrame(cw_rows).to_csv(C.TAB_DIR / "class_weight_effect.csv", index=False)

show = ["cv_f1_mean", "cv_f1_std", "cv_acc_mean", "train_f1", "test_macro_f1", "test_accuracy",
        "test_balanced_accuracy", "test_top2_accuracy", "test_roc_auc_ovr"]
print(summary[show].round(3).to_string())
print("\nbest params:\n" + summary["best_params"].to_string())
if "oob_accuracy" in summary:
    print(f"\nRandom Forest OOB accuracy: {summary.loc['RandomForest', 'oob_accuracy']:.3f} "
          f"(test accuracy {summary.loc['RandomForest', 'test_accuracy']:.3f})")
print("\nclass weighting (best CV macro-F1):\n",
      pd.DataFrame(cw_rows).pivot(index="model", columns="class_weight", values="best_cv_f1").round(3).to_string())

# %% [markdown]
# ## 4. Model comparison figure (macro-F1: CV mean ± std vs. test)

# %%
order = summary.drop(index="Majority").sort_values("test_macro_f1").index
fig, ax = plt.subplots(figsize=(8, 4.0))
y = np.arange(len(order))
ax.errorbar(summary.loc[order, "cv_f1_mean"], y + 0.12, xerr=summary.loc[order, "cv_f1_std"],
            fmt="o", ms=7, color=P.SERIES[0], ecolor=P.SERIES[0], elinewidth=2, capsize=0,
            mec=P.SURFACE, mew=1.5, label="5-fold CV (mean ± std)")
ax.plot(summary.loc[order, "test_macro_f1"], y - 0.12, "D", ms=7, color=P.SERIES[1],
        mec=P.SURFACE, mew=1.5, ls="none", label="held-out test")
for yi, v in zip(y, summary.loc[order, "test_macro_f1"]):
    ax.text(v + 0.003, yi - 0.12, f"{v:.3f}", va="center", fontsize=8.5, color=P.INK_2)
ax.set_yticks(y, order, color=P.INK)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.44, 0.62)
ax.xaxis.grid(True); ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.set_xlabel(f"macro-F1 (11 classes) · majority-class baseline = {summary.loc['Majority', 'test_macro_f1']:.3f}, off-scale")
ax.set_title("Classical classifiers · macro-F1")
ax.legend(loc="lower right")
P.save(fig, "clf_01_classical_model_comparison")

# %% [markdown]
# ## 5. Decision tree: the first three levels of the tuned tree (thresholds in original units)

# %%
def draw_tree(pipe, X, y, depth=3, name="clf_02_decision_tree_top_levels"):
    tree = pipe.named_steps["clf"].tree_
    sc = pipe.named_steps["scale"]
    # Real (unweighted) class counts per node: the tree was trained with balanced class
    # weights, so tree_.value holds re-weighted fractions that would be misleading here.
    paths = pipe.named_steps["clf"].decision_path(sc.transform(X))
    counts = np.asarray(paths.T @ np.eye(len(C.POSITIONS))[y])
    fig, ax = plt.subplots(figsize=(17, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, depth + 0.6); ax.invert_yaxis(); ax.axis("off")

    def box(node, d, x):
        frac = counts[node] / counts[node].sum()
        top = int(np.argmax(frac)); pos = C.POSITIONS[top]
        leaf = tree.children_left[node] == -1
        lines = [f"n = {tree.n_node_samples[node]:,}", f"top class: {pos} ({100 * frac[top]:.0f}%)"]
        if d < depth and not leaf:
            f = tree.feature[node]
            thr = tree.threshold[node] * sc.scale_[f] + sc.mean_[f]
            lines.insert(0, f"{C.FEATURES[f]} ≤ {thr:.1f}")
        ax.text(x, d, "\n".join(lines), ha="center", va="center", fontsize=8.5 if d < 3 else 7.8,
                color=P.INK, linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.5", facecolor=P.POS_COLOR[pos] + "26",
                          edgecolor=P.POS_COLOR[pos], linewidth=1.2))
        if d < depth and not leaf:
            for child, side, lab in ((tree.children_left[node], -1, "yes"),
                                     (tree.children_right[node], 1, "no")):
                cx = x + side / 2 ** (d + 2)
                ax.annotate("", xy=(cx, d + 1 - 0.28), xytext=(x, d + 0.28),
                            arrowprops=dict(arrowstyle="-", color=P.AXIS, lw=1))
                ax.text((x + cx) / 2, d + 0.5, lab, fontsize=8, color=P.INK_2, ha="center",
                        bbox=dict(facecolor=P.SURFACE, edgecolor="none", pad=0.5))
                box(child, d + 1, cx)

    box(0, 0, 0.5)
    params = pipe.named_steps["clf"].get_params()
    ax.set_title(f"Tuned decision tree · first {depth} levels "
                 f"(full tree: depth {pipe.named_steps['clf'].get_depth()}, "
                 f"{pipe.named_steps['clf'].get_n_leaves()} leaves, criterion = {params['criterion']})",
                 loc="left")
    P.line_legend(ax, loc="lower right", ncols=3, title="colour = line of the top class",
                  title_fontsize=8.5, fontsize=8.5)
    P.save(fig, name)


draw_tree(results["DecisionTree"]["model"], X_tr, y_tr)

# %% [markdown]
# ## 5b. Decision-tree design choices (slides: entropy vs. gini, pre-pruning, post-pruning)
# For each value of one hyperparameter: the best CV macro-F1 over all other settings, and the
# train macro-F1 of that same configuration.

# %%
dt_cv = pd.read_csv(C.TAB_DIR / "clf_cv_DecisionTree.csv")
dt_cv["param_clf__max_depth"] = dt_cv["param_clf__max_depth"].fillna(999).astype(int)   # 999 = unlimited
CHOICES = [("param_clf__criterion", "split criterion"),
           ("param_clf__max_depth", "max_depth (pre-pruning)"),
           ("param_clf__min_samples_leaf", "min_samples_leaf (pre-pruning)"),
           ("param_clf__ccp_alpha", "ccp_alpha (cost-complexity post-pruning)")]
rows = []
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
for ax, (col, lab) in zip(axes, CHOICES):
    best = dt_cv.loc[dt_cv.groupby(col)["mean_test_f1_macro"].idxmax()].sort_values(col)
    vals = best[col].astype(str).str.replace("^999$", "None", regex=True).tolist()
    x = np.arange(len(vals))
    style = "o" if col == "param_clf__criterion" else "o-"     # categorical: no connecting line
    ax.plot(x, best["mean_train_f1_macro"], style, color=P.SERIES[0], ms=6, label="train")
    ax.errorbar(x, best["mean_test_f1_macro"], yerr=best["std_test_f1_macro"], fmt=style, color=P.SERIES[1],
                ms=6, elinewidth=1.5, capsize=0, label="5-fold CV (mean ± std)")
    if col == "param_clf__criterion":
        ax.set_xlim(-0.5, len(vals) - 0.5)
    ax.set_xticks(x, vals, color=P.INK); ax.set_xlabel(lab)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    for v, (_, r) in zip(vals, best.iterrows()):
        rows.append({"hyperparameter": col.replace("param_clf__", ""), "value": v,
                     "best_cv_f1": r["mean_test_f1_macro"], "cv_f1_std": r["std_test_f1_macro"],
                     "train_f1_of_that_config": r["mean_train_f1_macro"]})
axes[0].set_ylabel("macro-F1"); axes[0].legend(loc="lower center", fontsize=8.5)
fig.suptitle("Decision tree choices · best CV macro-F1 per value (other hyperparameters tuned)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "clf_03_decision_tree_choices")
dt_choice = pd.DataFrame(rows)
dt_choice.round(4).to_csv(C.TAB_DIR / "decision_tree_choices.csv", index=False)
print(dt_choice.round(3).to_string())

# %% [markdown]
# ## 6. Per-class F1 of the best classical model (preview; full analysis in 05_evaluation)

# %%
from sklearn.metrics import classification_report
best = summary["cv_f1_mean"].idxmax()     # model selection uses CV only, never the test set
pred = M.load_predictions(best)
print(f"best classical model by 5-fold CV macro-F1: {best}  (test report below)\n")
print(classification_report(pred["y_true"], pred["y_pred"], target_names=C.POSITIONS, digits=3))
