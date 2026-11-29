# %% [markdown]
# # 06 · Feature analysis
# 1. Feature importance: Random Forest impurity importance vs. permutation importance
#    (final MLP ensemble and RF, on the test set), plus *grouped* permutation importance
#    (correlated features such as DEF / Standing Tackle are permuted together).
# 2. Feature subsets: 6 main ratings vs. 29 detailed skills vs. all 41, and "without Left Footed".
# 3. Feature selection: SelectKBest (mutual information) and RFE -> macro-F1 vs. number of features.
# 4. Pairwise questions: which skills separate two positions? (binary logistic regression)

# %%
import os
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = str(ROOT)

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from functools import partial
from sklearn.base import clone
from sklearn.feature_selection import RFECV, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C, data, plotting as P

P.setup()
RETRAIN = os.environ.get("RETRAIN") == "1"
X_tr, X_te, y_tr, y_te, d_tr, d_te = data.train_test()
CV = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
F = np.array(C.FEATURES)


def cached(name, fn):
    path = C.MODEL_DIR / f"fa_{name}.joblib"
    if path.exists() and not RETRAIN:
        return joblib.load(path)
    out = fn(); joblib.dump(out, path); return out


nets = joblib.load(C.MODEL_DIR / "MLP_final.joblib")
mlp_predict = lambda X: np.mean([n.predict_proba(X) for n in nets], 0).argmax(1)
rf = joblib.load(C.MODEL_DIR / "RandomForest.joblib")["model"]

# %% [markdown]
# ## 1. Feature importance

# %%
def perm_importance(predict, X, y, groups, n_repeats=10, seed=C.SEED):
    """Drop in test macro-F1 when the columns of each group are shuffled together."""
    rng = np.random.default_rng(seed)
    base = f1_score(y, predict(X), average="macro")
    out = {}
    for g, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, cols] = X[perm][:, cols]
            drops.append(base - f1_score(y, predict(Xp), average="macro"))
        out[g] = (np.mean(drops), np.std(drops))
    return pd.DataFrame(out, index=["mean", "std"]).T.sort_values("mean", ascending=False)


single = {f: [i] for i, f in enumerate(C.FEATURES)}
GROUPS = {}
for i, f in enumerate(C.FEATURES):
    g = C.SKILL_GROUP[f]
    if f in C.PHYSICAL:           # keep the physical / technical columns separate: they are not redundant
        g = f
    GROUPS.setdefault(g, []).append(i)
# a main rating belongs with its detailed skills (PAC = Pace, DEF = Defending, ...)
MAIN_TO_GROUP = {"PAC": "Pace", "SHO": "Shooting", "PAS": "Passing", "DRI": "Dribbling",
                 "DEF": "Defending", "PHY": "Physical"}
GROUPS.pop("Main rating")
for m, g in MAIN_TO_GROUP.items():
    GROUPS[g].append(C.FEATURES.index(m))
GROUPS = {f"{g} ({len(c)})" if len(c) > 1 else g: c for g, c in GROUPS.items()}

perm_mlp = cached("perm_mlp", lambda: perm_importance(mlp_predict, X_te, y_te, single))
perm_mlp_grp = cached("perm_mlp_groups", lambda: perm_importance(mlp_predict, X_te, y_te, GROUPS))
perm_rf = cached("perm_rf", lambda: perm_importance(rf.predict, X_te, y_te, single, n_repeats=5))
impurity = pd.Series(rf.named_steps["clf"].feature_importances_, index=C.FEATURES).sort_values(ascending=False)

imp = pd.DataFrame({"rf_impurity": impurity, "rf_permutation": perm_rf["mean"],
                    "mlp_permutation": perm_mlp["mean"], "mlp_permutation_std": perm_mlp["std"]})
imp.sort_values("mlp_permutation", ascending=False).round(4).to_csv(C.TAB_DIR / "feature_importance.csv")
perm_mlp_grp.round(4).to_csv(C.TAB_DIR / "feature_importance_groups_mlp.csv")
print(imp.sort_values("mlp_permutation", ascending=False).head(15).round(4).to_string())
print("\ngrouped permutation (MLP):\n", perm_mlp_grp.round(4).to_string())

# %%
TOP = 15
fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
panels = [(impurity.head(TOP), None, "Random Forest · impurity importance", "mean decrease in impurity"),
          (perm_mlp["mean"].head(TOP), perm_mlp["std"].head(TOP), "MLP ensemble · permutation importance (single features)",
           "drop in test macro-F1"),
          (perm_mlp_grp["mean"], perm_mlp_grp["std"], "MLP ensemble · grouped permutation importance",
           "drop in test macro-F1")]
for ax, (vals, err, title, xlab) in zip(axes, panels):
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, height=0.62, color=P.SERIES[0], xerr=err, error_kw=dict(ecolor=P.INK_2, lw=1))
    ax.set_yticks(y, vals.index, color=P.INK, fontsize=9); ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlab); ax.set_title(title, fontsize=10.5)
fig.suptitle("Which features matter? (top 15; groups keep each main rating with its own detailed skills)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "fa_01_feature_importance")

# %% [markdown]
# ## 2. Feature subsets (5-fold CV on the training set, tuned hyperparameters reused)

# %%
SUBSETS = {
    "6 main ratings": C.MAIN,
    "6 main + 6 physical/technical": C.MAIN + C.PHYSICAL,
    "29 detailed skills": C.DETAILED,
    "29 detailed + 6 physical/technical": C.DETAILED + C.PHYSICAL,
    "all 41 features": C.FEATURES,
    "all 41 without Left Footed": [f for f in C.FEATURES if f != "Left Footed"],
}
SUB_MODELS = {"Logistic Regression": joblib.load(C.MODEL_DIR / "LogReg.joblib")["model"],
              "HistGradientBoosting": joblib.load(C.MODEL_DIR / "HistGB.joblib")["model"]}


def run_subsets():
    rows = []
    for sname, feats in SUBSETS.items():
        idx = [C.FEATURES.index(f) for f in feats]
        for mname, model in SUB_MODELS.items():
            cv = cross_validate(clone(model), X_tr[:, idx], y_tr, cv=CV, n_jobs=-1,
                                scoring=["f1_macro", "accuracy"], return_estimator=True)
            # per-class F1 from out-of-fold predictions (for the LB / RB story)
            oof = np.empty_like(y_tr)
            for est, (_, va) in zip(cv["estimator"], CV.split(X_tr, y_tr)):
                oof[va] = est.predict(X_tr[va][:, idx])
            pc = f1_score(y_tr, oof, average=None)
            rows.append({"subset": sname, "n_features": len(feats), "model": mname,
                         "cv_f1_mean": cv["test_f1_macro"].mean(), "cv_f1_std": cv["test_f1_macro"].std(),
                         "cv_acc_mean": cv["test_accuracy"].mean(),
                         **{f"f1_{p}": pc[i] for i, p in enumerate(C.POSITIONS)}})
    return pd.DataFrame(rows)


subs = cached("subsets", run_subsets)
subs.round(4).to_csv(C.TAB_DIR / "feature_subsets.csv", index=False)
print(subs[["subset", "model", "n_features", "cv_f1_mean", "cv_acc_mean", "f1_LB", "f1_RB"]].round(3).to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
order = list(SUBSETS)[::-1]
for i, (mname, col) in enumerate(zip(SUB_MODELS, P.SERIES[:2])):
    v = subs[subs.model == mname].set_index("subset").loc[order]
    yy = np.arange(len(order)) + (0.18 if i == 0 else -0.18)
    ax.barh(yy, v["cv_f1_mean"], height=0.34, color=col, label=mname,
            xerr=v["cv_f1_std"], error_kw=dict(ecolor=P.INK_2, lw=1))
    for yi, m, s in zip(yy, v["cv_f1_mean"], v["cv_f1_std"]):
        ax.text(m + s + 0.008, yi, f"{m:.3f}", va="center", fontsize=8, color=P.INK_2)
ax.set_yticks(np.arange(len(order)), order, color=P.INK); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 0.7); ax.xaxis.grid(True); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.set_xlabel("5-fold CV macro-F1"); ax.legend(loc="lower right", fontsize=8.5)
ax.set_title("Feature subsets", fontsize=11)

ax = axes[1]
v = subs[subs.model == "HistGradientBoosting"].set_index("subset")
pos = ["LB", "RB", "LM", "RM", "LW", "RW"]
x = np.arange(len(pos))
for i, (sname, col) in enumerate([("all 41 features", P.SERIES[0]), ("all 41 without Left Footed", P.SERIES[1])]):
    ax.bar(x + (i - 0.5) * 0.36, [v.loc[sname, f"f1_{p}"] for p in pos], width=0.36, color=col,
           label="all 41 features" if i == 0 else "without Left Footed")
ax.set_xticks(x, pos, color=P.INK); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 1); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_ylabel("CV F1 (HistGB, out-of-fold)"); ax.legend(loc="upper right", fontsize=8.5)
ax.set_title("Left / right positions without the foot", fontsize=11)
hg = subs[subs.model == "HistGradientBoosting"].set_index("subset")
fig.suptitle(f"Feature subsets · the 6 main ratings are redundant once the detailed skills are present; "
             f"without Left Footed, LB/RB F1 falls from {hg.loc['all 41 features', 'f1_LB']:.2f}/"
             f"{hg.loc['all 41 features', 'f1_RB']:.2f} to {hg.loc['all 41 without Left Footed', 'f1_LB']:.2f}/"
             f"{hg.loc['all 41 without Left Footed', 'f1_RB']:.2f}",
             x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.tight_layout()
P.save(fig, "fa_02_feature_subsets")

# %% [markdown]
# ## 3. Feature selection: SelectKBest (mutual information) and RFE

# %%
lr_best = joblib.load(C.MODEL_DIR / "LogReg.joblib")["model"].named_steps["clf"]
K = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 41]


def kbest_curve():
    rows = []
    for k in K:
        pipe = Pipeline([("scale", StandardScaler()),
                         ("select", SelectKBest(partial(mutual_info_classif, random_state=C.SEED), k=k)),
                         ("clf", clone(lr_best))])
        s = cross_val_score(pipe, X_tr, y_tr, cv=CV, scoring="f1_macro", n_jobs=-1)
        rows.append({"k": k, "cv_f1_mean": s.mean(), "cv_f1_std": s.std()})
    return pd.DataFrame(rows)


def rfe_curve():
    # scaler inside the pipeline, so each CV fold standardises with its own training part only
    pipe = Pipeline([("scale", StandardScaler()), ("clf", clone(lr_best))])
    rfecv = RFECV(pipe, step=1, cv=CV, scoring="f1_macro", n_jobs=-1, min_features_to_select=1,
                  importance_getter="named_steps.clf.coef_")
    rfecv.fit(X_tr, y_tr)
    res = pd.DataFrame({"k": rfecv.cv_results_["n_features"], "cv_f1_mean": rfecv.cv_results_["mean_test_score"],
                        "cv_f1_std": rfecv.cv_results_["std_test_score"]})
    return res, pd.Series(rfecv.ranking_, index=C.FEATURES).sort_values()


kb = cached("kbest", kbest_curve)
rfe, _ = cached("rfe_v2", rfe_curve)
# RFECV gives rank 1 to every kept feature; run plain RFE down to 1 feature for the full elimination order
from sklearn.feature_selection import RFE
rfe_rank = cached("rfe_order_v2", lambda: pd.Series(
    RFE(Pipeline([("scale", StandardScaler()), ("clf", clone(lr_best))]), n_features_to_select=1, step=1,
        importance_getter="named_steps.clf.coef_").fit(X_tr, y_tr).ranking_,
    index=C.FEATURES).sort_values())
mi = cached("mi_full", lambda: pd.Series(mutual_info_classif(StandardScaler().fit_transform(X_tr), y_tr,
                                                             random_state=C.SEED), index=C.FEATURES))
mi.sort_values(ascending=False).round(4).to_csv(C.TAB_DIR / "mutual_information.csv")
kb.round(4).to_csv(C.TAB_DIR / "selection_kbest_mi.csv", index=False)
rfe.round(4).to_csv(C.TAB_DIR / "selection_rfe.csv", index=False)
rfe_rank.to_csv(C.TAB_DIR / "selection_rfe_ranking.csv")

full = kb.loc[kb.k == 41, "cv_f1_mean"].item()
k95_mi = kb.loc[kb.cv_f1_mean >= 0.95 * full, "k"].min()
k95_rfe = rfe.loc[rfe.cv_f1_mean >= 0.95 * full, "k"].min()
print(f"full 41-feature LogReg CV F1 {full:.3f}; 95% of it reached with k={k95_mi} (MI) / k={k95_rfe} (RFE)")
mi_rank = mi.rank(ascending=False).astype(int)
print("top 10 by mutual information:", mi.sort_values(ascending=False).head(10).index.tolist())
print("RFE: the 10 features eliminated last (rank 1 = kept longest):", rfe_rank.head(10).index.tolist())
print(f"Left Footed: mutual-information rank {mi_rank['Left Footed']}/41, RFE rank {rfe_rank['Left Footed']}/41")

fig, ax = plt.subplots(figsize=(9, 4.3))
for d, col, lab in ((kb, P.SERIES[0], "SelectKBest (mutual information)"), (rfe, P.SERIES[1], "RFE (logistic regression)")):
    ax.plot(d["k"], d["cv_f1_mean"], color=col, marker="o" if d is kb else None, ms=4, label=lab)
    ax.fill_between(d["k"], d["cv_f1_mean"] - d["cv_f1_std"], d["cv_f1_mean"] + d["cv_f1_std"],
                    color=col, alpha=0.12, lw=0)
ax.axhline(0.95 * full, color=P.INK_2, lw=1)
ax.text(0.5, 0.95 * full + 0.004, "95% of the 41-feature score", ha="left", va="bottom", fontsize=8.5, color=P.INK_2)
k_lf = int(rfe_rank["Left Footed"])
y_lf = rfe.set_index("k").loc[k_lf, "cv_f1_mean"]
ax.annotate(f"RFE adds Left Footed at k = {k_lf}", xy=(k_lf, y_lf), xytext=(k_lf - 1.5, y_lf + 0.014),
            ha="right", va="bottom", fontsize=8.5, color=P.INK_2,
            arrowprops=dict(arrowstyle="-", color=P.INK_2, lw=1))
ax.set_ylim(None, y_lf + 0.045)
ax.set_xlabel("number of selected features"); ax.set_ylabel("5-fold CV macro-F1 (logistic regression)")
ax.grid(True); ax.set_axisbelow(True); ax.legend(loc="lower right")
ax.set_title(f"Feature selection · 95% of the full score with {k95_rfe} features (RFE) vs. {k95_mi} (mutual information)\n"
             f"Left Footed: rank {mi_rank['Left Footed']}/41 by mutual information (univariate), "
             f"rank {rfe_rank['Left Footed']}/41 by RFE (model-based)", fontsize=11)
P.save(fig, "fa_03_feature_selection")

# %% [markdown]
# ## 4. Pairwise questions: which skills separate two positions?
# Binary L2 logistic regression on the 29 detailed skills + 6 physical/technical features
# (main ratings left out: they are near-copies of the detailed skills and would split the weights).

# %%
PAIRS = [("CB", ["LB", "RB"]), (["LB"], ["RB"]), (["CDM"], ["CM"]), (["CM"], ["CAM"]),
         (["LM"], ["LW"]), (["LW", "RW"], ["ST"])]
PF = C.DETAILED + C.PHYSICAL
d_all = pd.concat([d_tr, d_te])


def as_list(a):
    return a if isinstance(a, list) else [a]


pair_rows, pair_coefs = [], {}
for a, b in PAIRS:
    a, b = as_list(a), as_list(b)
    sub = d_tr[d_tr.Position.isin(a + b)]
    Xp, yp = sub[PF].to_numpy(float), sub.Position.isin(b).astype(int).to_numpy()
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))])
    bal = cross_val_score(pipe, Xp, yp, cv=CV, scoring="balanced_accuracy").mean()
    coef = pd.Series(pipe.fit(Xp, yp).named_steps["clf"].coef_[0], index=PF)
    name = f"{'/'.join(a)} vs {'/'.join(b)}"
    pair_coefs[name] = coef
    pair_rows.append({"pair": name, "n": len(sub), "cv_balanced_accuracy": bal,
                      f"top features → {b[0]}": ", ".join(coef.nlargest(4).index),
                      f"top features → {a[0]}": ", ".join(coef.nsmallest(4).index)})
pairs = pd.DataFrame(pair_rows)
pairs.round(3).to_csv(C.TAB_DIR / "pairwise_separability.csv", index=False)
pd.DataFrame(pair_coefs).round(4).to_csv(C.TAB_DIR / "pairwise_coefficients.csv")
print(pairs[["pair", "n", "cv_balanced_accuracy"]].round(3).to_string())

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
for ax, (name, coef), row in zip(axes.flat, pair_coefs.items(), pair_rows):
    a_lab, b_lab = name.split(" vs ")
    top = coef.reindex(coef.abs().sort_values(ascending=False).index[:8])[::-1]
    cols = [P.SERIES[1] if v > 0 else P.SERIES[0] for v in top]
    ax.barh(np.arange(len(top)), top, height=0.62, color=cols)
    ax.axvline(0, color=P.AXIS, lw=1)
    ax.set_yticks(np.arange(len(top)), top.index, color=P.INK, fontsize=9); ax.tick_params(axis="y", length=0)
    lim = np.abs(top).max() * 1.15
    ax.set_xlim(-lim, lim)
    ax.text(-lim, len(top) - 0.35, f"← {a_lab}", fontsize=9, color=P.INK_2, va="bottom")
    ax.text(lim, len(top) - 0.35, f"{b_lab} →", fontsize=9, color=P.INK_2, va="bottom", ha="right")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    for s in ("left",): ax.spines[s].set_visible(False)
    ax.set_title(f"{name} · balanced accuracy {row['cv_balanced_accuracy']:.2f}", fontsize=10.5, pad=16)
    ax.set_xlabel("standardised logistic-regression coefficient", fontsize=8.5)
fig.suptitle("What separates two positions? Top 8 coefficients of a binary logistic regression per pair",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "fa_04_pairwise_coefficients")
