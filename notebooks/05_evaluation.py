# %% [markdown]
# # 05 · Performance evaluation (classification)
# Uses the saved test-set predictions of every model (no retraining for sections 1–6).
#
# 1. Final comparison table + figure (CV mean ± std, train, test)
# 2. Confusion matrix of the final model (counts and row percentages)
# 3. Per-class precision / recall / F1 (+ per-class F1 of every model)
# 4. Precision–recall curves (one-vs-rest)
# 5. Error analysis: lenient accuracies (alternative positions, top-2, line), error types,
#    misclassified well-known players
# 6. Statistical comparison: McNemar (test set) and paired t-test over the shared CV folds
# 7. Overfitting / bias–variance: validation curves, learning curves, single tree vs. random forest
#
# Final model = 5-seed MLP ensemble (its configuration was selected by 5-fold CV, see 03).

# %%
import os
import sys
import json
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, learning_curve, validation_curve

from src import config as C, data, metrics as M, plotting as P

P.setup()
RETRAIN = os.environ.get("RETRAIN") == "1"
X_tr, X_te, y_tr, y_te, d_tr, d_te = data.train_test()
CV = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)

NAMES = {"Majority": "Majority baseline", "DecisionTree": "Decision Tree", "kNN": "k-NN",
         "RandomForest": "Random Forest", "LogReg": "Logistic Regression", "HistGB": "HistGradientBoosting",
         "SVM": "SVM (RBF)", "MLP_single": "MLP (single network, 5-seed mean)", "MLP": "MLP (5-seed ensemble)"}
# The single-network row of the comparison uses the mean over the 5 seeds (CV and test); analyses that
# need one set of predictions (lenient accuracy, McNemar) use the seed-0 network and say so.
SEED0 = "MLP (single network, seed 0)"
FINAL = "MLP"
preds = {k: M.load_predictions(k) for k in NAMES}
assert all((p["pid"] == d_te.index.to_numpy()).all() for p in preds.values())

# %% [markdown]
# ## 1. Final comparison

# %%
cls_sum = pd.read_csv(C.TAB_DIR / "classification_summary_classical.csv", index_col=0)
mlp_sum = pd.read_csv(C.TAB_DIR / "classification_summary_mlp.csv", index_col=0)
rows = []
for k, nice in NAMES.items():
    p = preds[k]
    s = M.classification_scores(p["y_true"], p["y_pred"], p["proba"])
    if k in cls_sum.index:
        src = cls_sum.loc[k]
    elif k == "MLP_single":
        src = mlp_sum.loc["MLP (single, mean of 5 seeds)"]
        s = {m: src[f"test_{m}"] for m in s}          # mean over the 5 seeds, not seed 0
    else:
        src = mlp_sum.loc["MLP (5-seed ensemble)"]
    rows.append({"model": nice, "key": k,
                 "cv_f1_mean": src.get("cv_f1_mean"), "cv_f1_std": src.get("cv_f1_std"),
                 "cv_acc_mean": src.get("cv_acc_mean"), "cv_acc_std": src.get("cv_acc_std"),
                 "train_f1": src.get("train_f1"),
                 **{f"test_{m}": v for m, v in s.items()},
                 "test_macro_f1_std_over_seeds": src.get("test_macro_f1_std")})
comp = pd.DataFrame(rows).set_index("model")
# MLP (single network): CV, train and test are all means over the 5 seeds (test std in the last column)
comp.round(4).to_csv(C.TAB_DIR / "final_model_comparison.csv")
print(comp.drop(columns="key").round(3).to_string())

# %%
plot = comp.drop(index="Majority baseline").sort_values("test_macro_f1")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
y = np.arange(len(plot))
for ax, (cvm, cvs, te, lab, lim) in zip(axes, [
        ("cv_f1_mean", "cv_f1_std", "test_macro_f1", "macro-F1", (0.46, 0.62)),
        ("cv_acc_mean", "cv_acc_std", "test_accuracy", "accuracy", (0.58, 0.74))]):
    has_cv = plot[cvm].notna()
    ax.errorbar(plot.loc[has_cv, cvm], y[has_cv] + 0.13, xerr=plot.loc[has_cv, cvs], fmt="o", ms=7,
                color=P.SERIES[0], elinewidth=2, capsize=0, mec=P.SURFACE, mew=1.5,
                label="5-fold CV (mean ± std)")
    ax.plot(plot[te], y - 0.13, "D", ms=7, color=P.SERIES[1], mec=P.SURFACE, mew=1.5, ls="none",
            label="held-out test")
    for yi, v in zip(y, plot[te]):
        ax.text(v + 0.003, yi - 0.13, f"{v:.3f}", va="center", fontsize=8.3, color=P.INK_2)
    ax.set_xlim(*lim); ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_title(lab, fontsize=11)
axes[0].set_yticks(y, plot.index, color=P.INK)
axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, fontsize=9)
fig.suptitle(f"All classifiers · 11 positions (majority baseline: macro-F1 "
             f"{comp.loc['Majority baseline', 'test_macro_f1']:.3f}, accuracy "
             f"{comp.loc['Majority baseline', 'test_accuracy']:.3f})",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "eval_01_model_comparison")

# %% [markdown]
# ## 2. Confusion matrix of the final model

# %%
fp = preds[FINAL]
cm = confusion_matrix(fp["y_true"], fp["y_pred"], labels=M.LABELS)
cm_pct = 100 * cm / cm.sum(1, keepdims=True)
pd.DataFrame(cm, index=C.POSITIONS, columns=C.POSITIONS).to_csv(C.TAB_DIR / "confusion_matrix_final.csv")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, mat, fmt, title, vmax in [(axes[0], cm, "{:.0f}", "counts", cm.max()),
                                  (axes[1], cm_pct, "{:.0f}", "% of the true class (row)", 100)]:
    im = ax.imshow(cm_pct, cmap=P.SEQ, vmin=0, vmax=100)   # colour = row % in both panels
    for i in range(11):
        for j in range(11):
            v = mat[i, j]
            if v >= 0.5:
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5,
                        color="white" if cm_pct[i, j] > 55 else P.INK)
    ax.set_xticks(range(11), C.POSITIONS); ax.set_yticks(range(11), C.POSITIONS)
    ax.set_xlabel("predicted position"); ax.set_ylabel("true position")
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    for b in (2.5, 7.5):
        ax.axhline(b, color="white", lw=2); ax.axvline(b, color="white", lw=2)
    ax.set_title(title, fontsize=11)
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01); cb.outline.set_visible(False)
cb.set_label("% of the true class (colour in both panels)")
acc = np.trace(cm) / cm.sum()
fig.suptitle(f"Confusion matrix · {NAMES[FINAL]} on the test set ({cm.sum():,} players, accuracy {acc:.1%})",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
P.save(fig, "eval_02_confusion_matrix")

off = pd.DataFrame(cm_pct, index=C.POSITIONS, columns=C.POSITIONS).stack()
off = off[[a != b for a, b in off.index]].sort_values(ascending=False)
print("largest confusions (% of true class):\n", off.head(10).round(1).to_string())

# %% [markdown]
# ## 3. Per-class precision / recall / F1

# %%
rep = pd.DataFrame(classification_report(fp["y_true"], fp["y_pred"], target_names=C.POSITIONS,
                                         output_dict=True, zero_division=0)).T
rep.round(3).to_csv(C.TAB_DIR / "per_class_report_final.csv")
print(rep.round(3).to_string())

f1_tab = pd.DataFrame({NAMES[k]: f1_score(p["y_true"], p["y_pred"], average=None, labels=M.LABELS)
                       for k, p in preds.items() if k not in ("Majority", "MLP_single")}, index=C.POSITIONS).T
order_rows = comp.drop(index="Majority baseline").sort_values("test_macro_f1", ascending=False).index
f1_tab = f1_tab.loc[[r for r in order_rows if r in f1_tab.index]]
f1_tab.round(3).to_csv(C.TAB_DIR / "per_class_f1_all_models.csv")

fig, ax = plt.subplots(figsize=(11, 4.8))
im = ax.imshow(f1_tab, cmap=P.SEQ, vmin=0, vmax=1, aspect="auto")
for i in range(f1_tab.shape[0]):
    for j in range(11):
        v = f1_tab.iat[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if v > 0.55 else P.INK)
ax.set_xticks(range(11), C.POSITIONS); ax.set_yticks(range(len(f1_tab)), f1_tab.index, color=P.INK)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
for b in (2.5, 7.5):
    ax.axvline(b, color="white", lw=3)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.outline.set_visible(False); cb.set_label("F1")
ax.set_title("Per-class F1 on the test set · every model struggles with the same four wide positions")
P.save(fig, "eval_03_per_class_f1")

# %% [markdown]
# ## 4. Precision–recall curves (one-vs-rest, final model)

# %%
fig, axes = plt.subplots(3, 4, figsize=(14, 9.5), sharex=True, sharey=True)
ap = {}
for c, ax in zip(M.LABELS, axes.flat):
    pos = C.POSITIONS[c]
    yt = (fp["y_true"] == c).astype(int)
    prec, rec, _ = precision_recall_curve(yt, fp["proba"][:, c])
    ap[pos] = average_precision_score(yt, fp["proba"][:, c])
    ax.fill_between(rec, prec, color=P.POS_COLOR[pos], alpha=0.10, step="post", lw=0)
    ax.plot(rec, prec, color=P.POS_COLOR[pos], drawstyle="steps-post")
    ax.axhline(yt.mean(), color=P.AXIS, lw=1)
    ax.set_title(f"{pos} · AP {ap[pos]:.2f}", fontsize=10.5)
    ax.grid(True); ax.set_axisbelow(True); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax = axes.flat[-1]; ax.axis("off")
ax.text(0.02, 0.62, "How to read\n\n• curve = precision vs. recall\n  as the decision threshold moves\n"
        "• AP = area under the curve\n• grey line = share of that class\n  (a random classifier)",
        fontsize=9.5, color=P.INK_2, va="center")
for a in axes[-1]: a.set_xlabel("recall")
for a in axes[:, 0]: a.set_ylabel("precision")
fig.suptitle(f"Precision–recall curves · {NAMES[FINAL]}, one class vs. rest (macro AP {np.mean(list(ap.values())):.3f})",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "eval_04_pr_curves")

# %% [markdown]
# ## 5. Error analysis
# ### 5a. Lenient views of accuracy (analysis only, the task stays 11-class)

# %%
WIDE = {"LM", "RM", "LW", "RW"}
CENTRAL_MID = {"CDM", "CM", "CAM"}
alt_sets = [set(filter(None, (s.strip() for s in a.split(",")))) for a in d_te["Alternative positions"]]


def lenient(p):
    t = [C.POSITIONS[i] for i in p["y_true"]]; q = [C.POSITIONS[i] for i in p["y_pred"]]
    top2 = np.argsort(-p["proba"], 1)[:, :2]
    return {
        "strict accuracy (11 classes)": np.mean([a == b for a, b in zip(t, q)]),
        "prediction is main OR listed alternative position": np.mean([b == a or b in s for a, b, s in zip(t, q, alt_sets)]),
        "true position in top-2 predictions": np.mean([yt in row for yt, row in zip(p["y_true"], top2)]),
        "correct line (defense / midfield / attack)": np.mean([C.LINE_OF[a] == C.LINE_OF[b] for a, b in zip(t, q)]),
    }


len_tab = pd.DataFrame({(SEED0 if k == "MLP_single" else NAMES[k]): lenient(preds[k])
                        for k in NAMES if k != "Majority"}).T
len_tab.round(4).to_csv(C.TAB_DIR / "lenient_accuracy.csv")
print(len_tab.round(3).to_string())


DEF_BLOCK = {"CB", "LB", "RB", "CDM"}
ATT_BLOCK = WIDE | {"CAM", "ST"}


def error_type(t, q):
    """Football-meaningful category of a wrong prediction (true t, predicted q)."""
    if t == q:
        return None
    if t in WIDE and q in WIDE:
        return "wide players among themselves (LM/RM/LW/RW)"
    if {t, q} == {"LB", "RB"}:
        return "left back ↔ right back"
    if t in CENTRAL_MID and q in CENTRAL_MID:
        return "central midfielders among themselves (CDM/CM/CAM)"
    if t in DEF_BLOCK and q in DEF_BLOCK:
        return "defensive roles (CB / full back / CDM)"
    if t in ATT_BLOCK and q in ATT_BLOCK:
        return "attacking roles (wide / CAM / ST)"
    if {t, q} & {"LB", "RB"} and {t, q} & WIDE:
        return "full back ↔ wide player"
    if {C.LINE_OF[t], C.LINE_OF[q]} == {"Defense", "Attack"}:
        return "defense ↔ attack (far)"
    return "other"


TYPES = ["wide players among themselves (LM/RM/LW/RW)", "central midfielders among themselves (CDM/CM/CAM)",
         "attacking roles (wide / CAM / ST)", "defensive roles (CB / full back / CDM)",
         "full back ↔ wide player", "left back ↔ right back", "defense ↔ attack (far)", "other"]
t_names = [C.POSITIONS[i] for i in fp["y_true"]]; q_names = [C.POSITIONS[i] for i in fp["y_pred"]]
errs = pd.Series([error_type(a, b) for a, b in zip(t_names, q_names)]).dropna()
err_tab = errs.value_counts().reindex(TYPES, fill_value=0).to_frame("errors")
err_tab["share_of_errors_pct"] = 100 * err_tab["errors"] / err_tab["errors"].sum()
err_tab = pd.concat([err_tab.drop(index="other").sort_values("errors", ascending=False), err_tab.loc[["other"]]])
TYPES = list(err_tab.index)
err_tab.round(1).to_csv(C.TAB_DIR / "error_types_final.csv")
print(err_tab.round(1).to_string())

# alt-position accuracy per class for the final model
alt_hit = np.array([b == a or b in s for a, b, s in zip(t_names, q_names, alt_sets)])
per_cls = pd.DataFrame({"strict": [np.mean(fp["y_pred"][fp["y_true"] == c] == c) for c in M.LABELS],
                        "main or alternative": [alt_hit[fp["y_true"] == c].mean() for c in M.LABELS]},
                       index=C.POSITIONS)
per_cls.round(3).to_csv(C.TAB_DIR / "per_class_lenient_accuracy_final.csv")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
x = np.arange(11)
ax.bar(x - 0.19, 100 * per_cls["strict"], width=0.36, color=P.SERIES[0], label="strict (main position)")
ax.bar(x + 0.19, 100 * per_cls["main or alternative"], width=0.36, color=P.SERIES[1],
       label="main or listed alternative position")
ax.set_xticks(x, C.POSITIONS, color=P.INK); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 105); ax.set_ylabel("% of test players of that position")
ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.legend(loc="lower left", fontsize=8.5, ncols=2, bbox_to_anchor=(0, 1.0))
ax.set_title("Recall per position: strict vs. counting alternative positions", fontsize=11, pad=28)

ax = axes[1]
yy = np.arange(len(TYPES))[::-1]
ax.barh(yy, err_tab["share_of_errors_pct"], height=0.6, color=P.SERIES[0])
for yi, (n, pct) in zip(yy, zip(err_tab["errors"], err_tab["share_of_errors_pct"])):
    ax.text(pct + 1, yi, f"{pct:.0f}%  ({n})" if pct >= 1 else f"{pct:.1f}%  ({n})",
            va="center", fontsize=9, color=P.INK_2)
ax.set_yticks(yy, TYPES, color=P.INK); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, err_tab["share_of_errors_pct"].max() * 1.3)
ax.xaxis.grid(True); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.set_xlabel("% of all misclassified test players")
ax.set_title(f"Where do the {int(err_tab['errors'].sum())} errors go?", fontsize=11, pad=28)
fig.suptitle(f"Error analysis · {NAMES[FINAL]} · strict accuracy "
             f"{len_tab.loc[NAMES[FINAL], 'strict accuracy (11 classes)']:.1%} → main-or-alternative "
             f"{len_tab.loc[NAMES[FINAL], 'prediction is main OR listed alternative position']:.1%}",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "eval_05_error_analysis")

# %% [markdown]
# ### 5a-bis. Is left vs. right the main difficulty? Errors by flank, and the full backs by footedness

# %%
SIDE = {"LB": "L", "LM": "L", "LW": "L", "RB": "R", "RM": "R", "RW": "R"}   # everything else: central


def side_type(t, q):
    st, sq = SIDE.get(t, "C"), SIDE.get(q, "C")
    if C.MIRROR.get(t) == q:
        return "exact mirror (LB↔RB, LM↔RM, LW↔RW)"
    if {st, sq} == {"L", "R"}:
        return "other left ↔ right flip (e.g. LM→RW)"
    if st == sq and st in "LR":
        return "same flank, different role (e.g. LM→LW)"
    if st == sq == "C":
        return "central ↔ central"
    return "flank ↔ central"


SIDE_TYPES = ["exact mirror (LB↔RB, LM↔RM, LW↔RW)", "other left ↔ right flip (e.g. LM→RW)",
              "same flank, different role (e.g. LM→LW)", "flank ↔ central", "central ↔ central"]
side_errs = pd.Series([side_type(a, b) for a, b in zip(t_names, q_names) if a != b])
side_tab = side_errs.value_counts().reindex(SIDE_TYPES, fill_value=0).to_frame("errors")
side_tab["share_of_errors_pct"] = 100 * side_tab["errors"] / side_tab["errors"].sum()
side_tab.round(1).to_csv(C.TAB_DIR / "error_sides_final.csv")
print(side_tab.round(1).to_string())

# Full backs by footedness: do the LB <-> RB errors come from players whose foot "points the other way"?
fb_rows = []
lf = d_te["Left Footed"].to_numpy()
for pos, mirror in (("LB", "RB"), ("RB", "LB")):
    for foot_val, foot_lab in ((1, "left-footed"), (0, "right-footed")):
        m = (np.array(t_names) == pos) & (lf == foot_val)
        q = np.array(q_names)[m]
        fb_rows.append({"group": f"{pos}, {foot_lab}", "n": int(m.sum()),
                        f"predicted {pos} (correct) %": 100 * np.mean(q == pos) if m.any() else np.nan,
                        "predicted the mirror position %": 100 * np.mean(q == mirror) if m.any() else np.nan})
fb_tab = pd.DataFrame(fb_rows).set_index("group")
fb_tab.round(1).to_csv(C.TAB_DIR / "fullbacks_by_foot_final.csv")
print(fb_tab.round(1).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
yy = np.arange(len(SIDE_TYPES))[::-1]
ax.barh(yy, side_tab["share_of_errors_pct"], height=0.6, color=P.SERIES[0])
for yi, (n, pct) in zip(yy, zip(side_tab["errors"], side_tab["share_of_errors_pct"])):
    ax.text(pct + 0.8, yi, f"{pct:.0f}%  ({n})", va="center", fontsize=9, color=P.INK_2)
ax.set_yticks(yy, SIDE_TYPES, color=P.INK); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, side_tab["share_of_errors_pct"].max() * 1.3)
ax.xaxis.grid(True); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.set_xlabel(f"% of all {len(side_errs)} misclassified test players")
ax.set_title("Errors by flank", fontsize=11)
ax = axes[1]
fb_plot = fb_tab[fb_tab["n"] > 0]
yy = np.arange(len(fb_plot))[::-1]
ax.barh(yy, fb_plot["predicted the mirror position %"], height=0.55, color=P.SERIES[1])
for yi, (g, r) in zip(yy, fb_plot.iterrows()):
    ax.text(r["predicted the mirror position %"] + 1.5, yi, f"{r['predicted the mirror position %']:.0f}%  (n = {int(r['n'])})",
            va="center", fontsize=9, color=P.INK_2)
ax.set_yticks(yy, fb_plot.index, color=P.INK); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 100); ax.xaxis.grid(True); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.set_xlabel("% predicted as the mirror full back (LB→RB or RB→LB)")
ax.set_title("Full backs by footedness: the foot decides the side", fontsize=11)
mirror_pct = side_tab.loc[SIDE_TYPES[0], "share_of_errors_pct"]
any_lr = side_tab.loc[SIDE_TYPES[:2], "share_of_errors_pct"].sum()
same_pct = side_tab.loc[SIDE_TYPES[2], "share_of_errors_pct"]
fig.suptitle(f"Left vs. right · exact mirror errors are {mirror_pct:.0f}% of all errors (any left↔right flip "
             f"{any_lr:.0f}%), same-flank role errors {same_pct:.0f}%", x=0.01, ha="left", fontsize=12.5,
             fontweight="bold")
fig.tight_layout()
P.save(fig, "eval_09_left_right")

# %% [markdown]
# ### 5b. Misclassified well-known players (highest OVR in the test set)

# %%
top2 = np.argsort(-fp["proba"], 1)[:, :2]
mis = d_te[["Name", "Gender", "OVR", "Position", "Alternative positions", "Team"]].copy()
mis["predicted"] = q_names
mis["p(predicted)"] = fp["proba"].max(1)
mis["p(true)"] = fp["proba"][np.arange(len(mis)), fp["y_true"]]
mis["2nd guess"] = [C.POSITIONS[r[1]] for r in top2]
mis["pred in alternatives"] = [q in s for q, s in zip(q_names, alt_sets)]
mis = mis[mis["predicted"] != mis["Position"]].sort_values("OVR", ascending=False)
mis.round(3).to_csv(C.TAB_DIR / "misclassified_players_final.csv")
print(mis.head(20).round(2).to_string())

# %% [markdown]
# ## 6. Statistical comparison of the final model (5-seed MLP ensemble) with every other model
# * McNemar's exact test on the test set. It compares paired right / wrong decisions, i.e. ACCURACY,
#   not macro-F1.
# * Paired t-test on macro-F1 over the 5 shared CV folds, with the Nadeau–Bengio correction for
#   overlapping training sets. The ensemble's fold scores come from 03 (5 seeds per fold).
# * Holm correction over the 7 comparisons of each test (the majority baseline is left out).
# "Not significant" means the difference could be noise; it does not prove the models are equal.

# %%
folds = pd.concat([pd.read_csv(C.TAB_DIR / "cv_fold_scores_classical.csv"),
                   pd.read_csv(C.TAB_DIR / "cv_fold_scores_mlp.csv")])
fmat = folds.pivot(index="fold", columns="model", values="f1_macro")
correct_final = fp["y_true"] == fp["y_pred"]
test_rows = []
for k in NAMES:
    if k in (FINAL, "Majority"):
        continue
    ck = preds[k]["y_true"] == preds[k]["y_pred"]
    b, c = int((correct_final & ~ck).sum()), int((~correct_final & ck).sum())
    diff, _, p_cv = M.corrected_paired_ttest(fmat[FINAL], fmat[k])
    test_rows.append({
        "model": "MLP (single network; McNemar uses seed 0)" if k == "MLP_single" else NAMES[k],
        "test acc diff (final − model)": correct_final.mean() - ck.mean(),
        "final right / model wrong": b, "final wrong / model right": c,
        "McNemar p (accuracy)": stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0,
        "CV macro-F1 diff (final − model)": diff, "corrected t p (CV macro-F1)": p_cv})
tests = pd.DataFrame(test_rows).set_index("model")
tests.insert(tests.columns.get_loc("McNemar p (accuracy)") + 1, "McNemar p Holm",
             M.holm(tests["McNemar p (accuracy)"]))
tests["corrected t p Holm"] = M.holm(tests["corrected t p (CV macro-F1)"])
tests.to_csv(C.TAB_DIR / "statistical_tests.csv")
print(tests.round(4).to_string())

sig_test = [m for m, r in tests.iterrows() if r["McNemar p Holm"] < 0.05]
sig_cv = [m for m, r in tests.iterrows() if r["corrected t p Holm"] < 0.05]
top5 = comp.drop(index=["Majority baseline", NAMES[FINAL]]).nlargest(5, "test_macro_f1")
print(f"\nAfter Holm correction (alpha 0.05) the final ensemble is\n"
      f"  significantly more ACCURATE on the test set than: {sig_test or 'none'}\n"
      f"  significantly better in CV macro-F1 than:          {sig_cv or 'none'}\n"
      f"The five best other models are within {top5['test_macro_f1'].max() - top5['test_macro_f1'].min():.3f} "
      f"test macro-F1 of each other ({top5['test_macro_f1'].min():.3f}–{top5['test_macro_f1'].max():.3f}); "
      f"the ensemble scores {comp.loc[NAMES[FINAL], 'test_macro_f1']:.3f}.")

# %% [markdown]
# ## 7. Overfitting and bias–variance
# ### 7a. Validation curves: model complexity vs. train / CV macro-F1

# %%
def vc(estimator, param, values, cache):
    path = C.MODEL_DIR / f"eval_{cache}.joblib"
    if path.exists() and not RETRAIN:
        return joblib.load(path)
    tr, va = validation_curve(estimator, X_tr, y_tr, param_name=param, param_range=values,
                              cv=CV, scoring="f1_macro", n_jobs=-1)
    out = (values, tr, va); joblib.dump(out, path); return out


dt_best = joblib.load(C.MODEL_DIR / "DecisionTree.joblib")["model"]
knn_best = joblib.load(C.MODEL_DIR / "kNN.joblib")["model"]
dt_unpruned = clone(dt_best).set_params(clf__ccp_alpha=0.0, clf__min_samples_leaf=1)
curves = {
    "Decision tree (unpruned): max_depth": vc(dt_unpruned, "clf__max_depth", list(range(1, 26)), "vc_dt_depth"),
    "k-NN (uniform weights): k": vc(clone(knn_best).set_params(clf__weights="uniform"), "clf__n_neighbors",
                                    [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200], "vc_knn_k"),
}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for ax, (lab, (vals, tr, va)) in zip(axes, curves.items()):
    for scores, col, nice in ((tr, P.SERIES[0], "train"), (va, P.SERIES[1], "5-fold CV")):
        m, s = scores.mean(1), scores.std(1)
        ax.plot(vals, m, color=col, marker="o", ms=4, label=nice)
        ax.fill_between(vals, m - s, m + s, color=col, alpha=0.12, lw=0)
    best_i = int(np.argmax(va.mean(1)))
    ax.axvline(vals[best_i], color=P.INK_2, lw=1, label=f"best CV at {vals[best_i]}")
    ax.set_xlabel(lab.split(": ")[1]); ax.set_ylabel("macro-F1")
    if "k-NN" in lab:
        ax.set_xscale("log"); ax.set_xticks(vals, [str(v) for v in vals]); ax.minorticks_off()
    ax.grid(True); ax.set_axisbelow(True)
    ax.set_title(lab.split(":")[0], fontsize=11)
    ax.legend(loc="center right" if "k-NN" in lab else "upper left", fontsize=8.5)
axes[0].text(0.98, 0.62, "deeper → train keeps rising,\nCV peaks then drops: overfitting",
             transform=axes[0].transAxes, ha="right", fontsize=8.5, color=P.INK_2)
axes[1].text(0.97, 0.95, "small k → overfits (high variance)\nlarge k → underfits (high bias)",
             transform=axes[1].transAxes, va="top", ha="right", fontsize=8.5, color=P.INK_2)
fig.suptitle("Validation curves · model complexity vs. train and cross-validation macro-F1",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "eval_06_validation_curves")

# %% [markdown]
# ### 7b. Learning curves: does more data help?

# %%
lc_models = ["LogReg", "RandomForest", "SVM"]
lc_path = C.MODEL_DIR / "eval_learning_curves.joblib"
if lc_path.exists() and not RETRAIN:
    lcs = joblib.load(lc_path)
else:
    lcs = {}
    for k in lc_models:
        est = joblib.load(C.MODEL_DIR / f"{k}.joblib")["model"]
        if k == "SVM":
            est = clone(est).set_params(clf__probability=False)
        if k == "RandomForest":
            est = clone(est).set_params(clf__oob_score=False, clf__n_jobs=1)
        sizes, tr, va = learning_curve(est, X_tr, y_tr, train_sizes=[0.1, 0.25, 0.5, 0.75, 1.0], cv=CV,
                                       scoring="f1_macro", n_jobs=-1, shuffle=True, random_state=C.SEED)
        lcs[k] = (sizes, tr, va)
    joblib.dump(lcs, lc_path)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.1), sharey=True)
for ax, k in zip(axes, lc_models):
    sizes, tr, va = lcs[k]
    for scores, col, nice in ((tr, P.SERIES[0], "train"), (va, P.SERIES[1], "5-fold CV")):
        m, s = scores.mean(1), scores.std(1)
        ax.plot(sizes, m, color=col, marker="o", ms=4, label=nice)
        ax.fill_between(sizes, m - s, m + s, color=col, alpha=0.12, lw=0)
    gap = tr.mean(1)[-1] - va.mean(1)[-1]
    ax.set_title(f"{NAMES[k]} · gap at full size {gap:.2f}", fontsize=11)
    ax.set_xlabel("training examples"); ax.grid(True); ax.set_axisbelow(True)
axes[0].set_ylabel("macro-F1"); axes[0].legend(loc="upper right")
fig.suptitle("Learning curves · small train–CV gap = bias-limited (LogReg), large gap = high variance (RF); CV still rising slowly",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout()
P.save(fig, "eval_07_learning_curves")
for k in lc_models:
    sizes, tr, va = lcs[k]
    print(k, "sizes", sizes, "CV", va.mean(1).round(3), "train", tr.mean(1).round(3))

# %% [markdown]
# ### 7c. Bagging reduces variance: single tree vs. random forest on 10 bootstrap samples

# %%
bag_path = C.MODEL_DIR / "eval_bagging.joblib"
rf_best = joblib.load(C.MODEL_DIR / "RandomForest.joblib")["model"]
if bag_path.exists() and not RETRAIN:
    bag = joblib.load(bag_path)
else:
    rng = np.random.default_rng(C.SEED)
    bag = {"Decision Tree": [], "Random Forest": []}
    for b in range(10):
        idx = rng.integers(0, len(y_tr), len(y_tr))
        for nice, est in (("Decision Tree", dt_unpruned), ("Random Forest", rf_best)):
            m = clone(est)
            if nice == "Random Forest":
                m.set_params(clf__oob_score=False, clf__n_jobs=-1, clf__random_state=b)
            else:
                m.set_params(clf__random_state=b)
            m.fit(X_tr[idx], y_tr[idx])
            bag[nice].append(m.predict(X_te))
    bag = {k: np.array(v) for k, v in bag.items()}
    joblib.dump(bag, bag_path)

bag_rows = []
for nice, P_ in bag.items():
    f1s = [f1_score(y_te, p, average="macro") for p in P_]
    mode = stats.mode(P_, axis=0, keepdims=False).mode
    agree = (P_ == mode).mean(0)
    bag_rows.append({"model": nice, "test_f1_mean": np.mean(f1s), "test_f1_std": np.std(f1s),
                     "pct_players_with_unstable_prediction": 100 * np.mean(agree < 1),
                     "mean_agreement_with_majority_vote": agree.mean(), "f1s": f1s})
bag_tab = pd.DataFrame(bag_rows).set_index("model")
bag_tab.drop(columns="f1s").round(4).to_csv(C.TAB_DIR / "bagging_variance.csv")
print(bag_tab.drop(columns="f1s").round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
ax = axes[0]
for i, (nice, r) in enumerate(bag_tab.iterrows()):
    ax.scatter(r["f1s"], np.full(len(r["f1s"]), i) + np.linspace(-0.12, 0.12, len(r["f1s"])),
               s=40, color=P.SERIES[i], edgecolors=P.SURFACE, linewidths=1.5, zorder=3)
    ax.text(max(r["f1s"]) + 0.004, i, f"{r['test_f1_mean']:.3f} ± {r['test_f1_std']:.3f}",
            va="center", fontsize=9, color=P.INK_2)
ax.set_yticks([0, 1], bag_tab.index, color=P.INK); ax.tick_params(axis="y", length=0)
ax.set_ylim(-0.6, 1.6); ax.set_xlim(None, bag_tab["f1s"].map(max).max() + 0.05)
ax.xaxis.grid(True); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.set_xlabel("test macro-F1"); ax.set_title("10 models trained on 10 bootstrap samples", fontsize=11)
ax = axes[1]
ax.barh([0, 1], bag_tab["pct_players_with_unstable_prediction"], height=0.5, color=[P.SERIES[0], P.SERIES[1]])
for i, v in enumerate(bag_tab["pct_players_with_unstable_prediction"]):
    ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=9, color=P.INK_2)
ax.set_yticks([0, 1], bag_tab.index, color=P.INK); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 100); ax.xaxis.grid(True); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.set_xlabel("% of test players whose predicted position changes across the 10 runs")
ax.set_title("Prediction instability", fontsize=11)
dt_u, rf_u = bag_tab["pct_players_with_unstable_prediction"]
fig.suptitle(f"Bagging reduces variance · across 10 bootstrap samples a single tree changes its prediction for "
             f"{dt_u:.0f}% of test players, the forest for {rf_u:.0f}%",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout()
P.save(fig, "eval_08_bagging_variance")
