# %% [markdown]
# # 03 · Classification: deep learning (PyTorch MLP)
# 1. Random search over 24 MLP configurations, each scored with the SAME 5-fold CV as the
#    classical models (early stopping uses 15% of each fold's training part, never the fold's validation part).
# 2. Ablation of the best configuration (dropout, BatchNorm, weight decay, class weights, early stopping, depth).
# 3. Final model: best configuration trained on the full training set with 5 seeds
#    -> single-network mean ± std, and the 5-network ensemble (averaged probabilities).
# 4. Training curves (accuracy / loss vs. epoch), an overfitting demo, and the learned embedding.
#
# Cached in `models/`; set RETRAIN=1 to re-run.

# %%
import os
import sys
import json
import time
import random
import itertools
from dataclasses import replace, asdict
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = str(ROOT)   # so joblib worker processes can import src

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src import config as C, data, metrics as M, plotting as P
from src.mlp import MLPConfig, TorchMLPClassifier

P.setup()
RETRAIN = os.environ.get("RETRAIN") == "1"
N_SEEDS = 5

X_tr, X_te, y_tr, y_te, d_tr, d_te = data.train_test()
FOLDS = list(StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED).split(X_tr, y_tr))


def cv_task(cfg, k, seed=0):
    torch.set_num_threads(1)
    tr, va = FOLDS[k]
    clf = TorchMLPClassifier(cfg, seed=seed).fit(X_tr[tr], y_tr[tr])
    p = clf.predict(X_tr[va])
    return {"fold": k, "f1": f1_score(y_tr[va], p, average="macro"),
            "acc": accuracy_score(y_tr[va], p), "bal_acc": balanced_accuracy_score(y_tr[va], p),
            "best_epoch": clf.best_epoch, "epochs_run": len(clf.history)}


def cv_eval(named_cfgs):
    """5-fold CV for a list of (label, cfg); all (config, fold) jobs run in parallel."""
    jobs = [(i, k) for i in range(len(named_cfgs)) for k in range(C.N_FOLDS)]
    out = Parallel(n_jobs=-1)(delayed(cv_task)(named_cfgs[i][1], k) for i, k in jobs)
    rows = []
    for i, (label, cfg) in enumerate(named_cfgs):
        r = [o for (j, _), o in zip(jobs, out) if j == i]
        rows.append({"label": label, **asdict(cfg),
                     "cv_f1_mean": np.mean([x["f1"] for x in r]), "cv_f1_std": np.std([x["f1"] for x in r]),
                     "cv_acc_mean": np.mean([x["acc"] for x in r]), "cv_acc_std": np.std([x["acc"] for x in r]),
                     "cv_bal_acc_mean": np.mean([x["bal_acc"] for x in r]),
                     "mean_best_epoch": np.mean([x["best_epoch"] for x in r]),
                     "fold_f1": [x["f1"] for x in r], "fold_acc": [x["acc"] for x in r]})
    return pd.DataFrame(rows)


# %% [markdown]
# ## 1. Random search (24 configurations x 5 folds)

# %%
SPACE = {"n_layers": [2, 3, 4], "width": [128, 256, 512], "dropout": [0.1, 0.3, 0.5],
         "lr": [1e-3, 3e-4], "weight_decay": [1e-4, 1e-3], "class_weight": [None, "balanced"],
         "label_smoothing": [0.0, 0.1]}
search_path = C.MODEL_DIR / "MLP_search.joblib"
if search_path.exists() and not RETRAIN:
    search = joblib.load(search_path)
else:
    combos = [dict(zip(SPACE, v)) for v in itertools.product(*SPACE.values())]
    sampled = random.Random(C.SEED).sample(combos, 23)
    cfgs = [("default", MLPConfig())] + [(f"cfg{i:02d}", MLPConfig(**c)) for i, c in enumerate(sampled, 1)]
    t0 = time.time()
    search = cv_eval(cfgs)
    search.attrs["time_s"] = time.time() - t0
    joblib.dump(search, search_path)
search = search.sort_values("cv_f1_mean", ascending=False).reset_index(drop=True)
cols = ["label", "n_layers", "width", "dropout", "lr", "weight_decay", "class_weight",
        "label_smoothing", "cv_f1_mean", "cv_f1_std", "cv_acc_mean", "mean_best_epoch"]
search[cols].to_csv(C.TAB_DIR / "mlp_search.csv", index=False)
print(f"search time: {search.attrs.get('time_s', float('nan')):.0f}s")
print(search[cols].head(10).round(4).to_string())

best_row = search.iloc[0]
BEST = MLPConfig(**{k: best_row[k] for k in asdict(MLPConfig()).keys()})
BEST = replace(BEST, n_layers=int(BEST.n_layers), width=int(BEST.width), batch_size=int(BEST.batch_size),
               max_epochs=int(BEST.max_epochs), patience=int(BEST.patience), batchnorm=bool(BEST.batchnorm),
               restore_best=bool(BEST.restore_best),
               class_weight=None if pd.isna(BEST.class_weight) else BEST.class_weight)
print("\nbest configuration:", BEST, "\nhidden sizes:", BEST.hidden_sizes())

# %% [markdown]
# ## 2. Ablation of the best configuration (5-fold CV)

# %%
# "No regularisation" = no dropout, no weight decay, no BatchNorm, no early stopping, no label smoothing.
# Balanced class weights are kept: they address class imbalance, they are not a regulariser.
NO_REG = dict(dropout=0.0, weight_decay=0.0, batchnorm=False, label_smoothing=0.0,
              patience=10 ** 9, restore_best=False)
ablation_path = C.MODEL_DIR / "MLP_ablation_v2.joblib"
if ablation_path.exists() and not RETRAIN:
    ablation = joblib.load(ablation_path)
else:
    flip_cw = None if BEST.class_weight == "balanced" else "balanced"
    variants = [
        ("without dropout", replace(BEST, dropout=0.0)),
        ("without BatchNorm", replace(BEST, batchnorm=False)),
        ("without weight decay", replace(BEST, weight_decay=0.0)),
        ("without label smoothing", replace(BEST, label_smoothing=0.0)),
        (f"class_weight = {flip_cw}", replace(BEST, class_weight=flip_cw)),
        ("1 hidden layer", replace(BEST, n_layers=1)),
        ("without early stopping (200 epochs)", replace(BEST, patience=10 ** 9, restore_best=False)),
        ("no regularisation at all", replace(BEST, **NO_REG)),
    ]
    ablation = cv_eval(variants)
    joblib.dump(ablation, ablation_path)
best_as_row = search.iloc[[0]].assign(label=f"best ({search.iloc[0]['label']})")
abl = pd.concat([best_as_row, ablation], ignore_index=True)
abl["delta_f1"] = abl["cv_f1_mean"] - abl.loc[0, "cv_f1_mean"]
# paired comparison with the best configuration on the same 5 folds (Nadeau-Bengio corrected)
abl["p_corrected"] = [np.nan] + [M.corrected_paired_ttest(r["fold_f1"], abl.loc[0, "fold_f1"])[2]
                                 for _, r in abl.iloc[1:].iterrows()]
abl[["label", "cv_f1_mean", "cv_f1_std", "cv_acc_mean", "delta_f1", "p_corrected", "mean_best_epoch"]].to_csv(
    C.TAB_DIR / "mlp_ablation.csv", index=False)
print(abl[["label", "cv_f1_mean", "cv_f1_std", "cv_acc_mean", "delta_f1", "p_corrected"]].round(4).to_string())
print("note: the 'best' row is the maximum of 24 configurations on these same folds, so every variant is "
      "compared against an optimistically selected score.")

# %% [markdown]
# ## 3. Final model: best configuration on the full training set, 5 seeds

# %%
def fit_seed(cfg, seed):
    torch.set_num_threads(1)
    return TorchMLPClassifier(cfg, seed=seed).fit(X_tr, y_tr)


final_path = C.MODEL_DIR / "MLP_final.joblib"
if final_path.exists() and not RETRAIN:
    nets = joblib.load(final_path)
else:
    nets = Parallel(n_jobs=N_SEEDS)(delayed(fit_seed)(BEST, s) for s in range(N_SEEDS))
    joblib.dump(nets, final_path)
print(f"parameters per network: {nets[0].n_params():,}")

seed_rows, probas = [], []
for s, net in enumerate(nets):
    pr = net.predict_proba(X_te); probas.append(pr)
    seed_rows.append({"seed": s, "best_epoch": net.best_epoch,
                      **M.classification_scores(y_te, pr.argmax(1), pr),
                      "train_f1": f1_score(y_tr, net.predict(X_tr), average="macro"),
                      "train_acc": accuracy_score(y_tr, net.predict(X_tr))})
seeds = pd.DataFrame(seed_rows)
seeds.to_csv(C.TAB_DIR / "mlp_seeds.csv", index=False)
print(seeds.round(4).to_string())

ens_proba = np.mean(probas, axis=0)
ens = M.classification_scores(y_te, ens_proba.argmax(1), ens_proba)
M.save_predictions("MLP", d_te.index, y_te, ens_proba.argmax(1), ens_proba,
                   extra={"model": f"ensemble of {N_SEEDS} MLPs", "config": asdict(BEST)})
M.save_predictions("MLP_single", d_te.index, y_te, probas[0].argmax(1), probas[0],
                   extra={"model": "single MLP, seed 0", "config": asdict(BEST)})

# %% [markdown]
# ### 3b. Cross-validated score of the final model itself (5 seeds per fold -> single networks and ensemble)
# The search row above is seed 0 only, and it is the maximum over 24 configurations on the same
# folds; averaging 5 seeds per fold gives a less optimistic single-network CV score, and averaging
# their probabilities gives the CV score of the 5-seed ensemble that is used as the final model.

# %%
def cv_seed_task(cfg, k, seed):
    torch.set_num_threads(1)
    tr, va = FOLDS[k]
    clf = TorchMLPClassifier(cfg, seed=seed).fit(X_tr[tr], y_tr[tr])
    return k, seed, clf.predict_proba(X_tr[va])


ens_cv_path = C.MODEL_DIR / "MLP_ensemble_cv.joblib"
if ens_cv_path.exists() and not RETRAIN:
    cv_probas = joblib.load(ens_cv_path)
else:
    out = Parallel(n_jobs=-1)(delayed(cv_seed_task)(BEST, k, s) for k in range(C.N_FOLDS) for s in range(N_SEEDS))
    cv_probas = {(k, s): p for k, s, p in out}
    joblib.dump(cv_probas, ens_cv_path)

fold_rows = []
for k in range(C.N_FOLDS):
    yv = y_tr[FOLDS[k][1]]
    singles = [cv_probas[(k, s)].argmax(1) for s in range(N_SEEDS)]
    ens_pred = np.mean([cv_probas[(k, s)] for s in range(N_SEEDS)], 0).argmax(1)
    fold_rows.append({"fold": k,
                      "single_f1": np.mean([f1_score(yv, p, average="macro") for p in singles]),
                      "single_acc": np.mean([accuracy_score(yv, p) for p in singles]),
                      "single_bal_acc": np.mean([balanced_accuracy_score(yv, p) for p in singles]),
                      "ens_f1": f1_score(yv, ens_pred, average="macro"),
                      "ens_acc": accuracy_score(yv, ens_pred),
                      "ens_bal_acc": balanced_accuracy_score(yv, ens_pred)})
cvf = pd.DataFrame(fold_rows)
print(cvf.round(4).to_string())
print(f"CV macro-F1 · single network (mean of 5 seeds) {cvf.single_f1.mean():.4f} ± {cvf.single_f1.std(ddof=0):.4f}"
      f" · 5-seed ensemble {cvf.ens_f1.mean():.4f} ± {cvf.ens_f1.std(ddof=0):.4f}"
      f" · (seed 0 alone, from the search: {best_row['cv_f1_mean']:.4f})")

best_params = json.dumps({k: v for k, v in asdict(BEST).items()
                          if k in SPACE or k == "batchnorm"}, default=str)
metric_keys = list(ens.keys())
summary = pd.DataFrame([
    {"model": "MLP (single, mean of 5 seeds)",
     "cv_f1_mean": cvf.single_f1.mean(), "cv_f1_std": cvf.single_f1.std(ddof=0),
     "cv_acc_mean": cvf.single_acc.mean(), "cv_acc_std": cvf.single_acc.std(ddof=0),
     "cv_bal_acc_mean": cvf.single_bal_acc.mean(),
     "train_f1": seeds["train_f1"].mean(), "train_acc": seeds["train_acc"].mean(),
     **{f"test_{k}": seeds[k].mean() for k in metric_keys},
     "test_macro_f1_std": seeds["macro_f1"].std(), "test_accuracy_std": seeds["accuracy"].std(),
     "n_candidates": len(search), "search_time_s": search.attrs.get("time_s"), "best_params": best_params},
    {"model": "MLP (5-seed ensemble)",
     "cv_f1_mean": cvf.ens_f1.mean(), "cv_f1_std": cvf.ens_f1.std(ddof=0),
     "cv_acc_mean": cvf.ens_acc.mean(), "cv_acc_std": cvf.ens_acc.std(ddof=0),
     "cv_bal_acc_mean": cvf.ens_bal_acc.mean(),
     "train_f1": f1_score(y_tr, np.mean([n.predict_proba(X_tr) for n in nets], 0).argmax(1), average="macro"),
     **{f"test_{k}": v for k, v in ens.items()}, "best_params": best_params},
]).set_index("model")
summary.to_csv(C.TAB_DIR / "classification_summary_mlp.csv")
pd.DataFrame([{"model": m, "fold": int(r.fold), "f1_macro": r[f"{p}_f1"], "accuracy": r[f"{p}_acc"]}
              for m, p in (("MLP", "ens"), ("MLP_single", "single")) for _, r in cvf.iterrows()]
             ).to_csv(C.TAB_DIR / "cv_fold_scores_mlp.csv", index=False)
print(summary[["cv_f1_mean", "cv_f1_std", "train_f1", "test_macro_f1", "test_macro_f1_std", "test_accuracy",
               "test_top2_accuracy", "test_roc_auc_ovr"]].round(4).to_string())

# %% [markdown]
# ## 4. Training curves: accuracy vs. epoch and loss vs. epoch (seed 0)

# %%
def curves(history, best_epoch, title, name, mark="kept epoch"):
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (key, lab) in zip(axes, [("loss", "cross-entropy loss"), ("acc", "accuracy")]):
        for split, col, nice in (("train", P.SERIES[0], "train"), ("val", P.SERIES[1], "validation")):
            ax.plot(h["epoch"], h[f"{split}_{key}"], color=col, label=nice)
            ax.text(h["epoch"].iloc[-1] + 1.5, h[f"{split}_{key}"].iloc[-1], nice, va="center",
                    fontsize=8.5, color=P.INK_2)
        ax.axvline(best_epoch, color=P.INK_2, lw=1, label=f"{mark} {best_epoch}")
        ax.set_xlabel("epoch"); ax.set_ylabel(lab)
        ax.set_xlim(0, h["epoch"].iloc[-1] * 1.12)
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        ax.set_title(f"{lab.capitalize()} vs. epoch", fontsize=11)
    axes[0].legend(loc="upper right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    P.save(fig, name)


curves(nets[0].history, nets[0].best_epoch,
       f"MLP training (best configuration, hidden layers {BEST.hidden_sizes()}) · early stopping on validation macro-F1",
       "dl_01_training_curves")

# Overfitting demo: same network without any regulariser (no dropout / weight decay / BatchNorm /
# label smoothing / early stopping), 200 epochs
over_path = C.MODEL_DIR / "MLP_overfit_demo_v2.joblib"
if over_path.exists() and not RETRAIN:
    over = joblib.load(over_path)
else:
    over = fit_seed(replace(BEST, **NO_REG), 0)
    joblib.dump(over, over_path)
peak = int(pd.DataFrame(over.history)["val_loss"].idxmin()) + 1
curves(over.history, peak,
       f"Without regularisation the MLP overfits · train accuracy climbs to {over.history[-1]['train_acc']:.2f}, "
       f"validation stays at {over.history[-1]['val_acc']:.2f}",
       "dl_02_overfitting_demo", mark="lowest validation loss: epoch")
print(f"overfitting demo: val loss minimum at epoch {peak}; final train acc "
      f"{over.history[-1]['train_acc']:.3f} vs val acc {over.history[-1]['val_acc']:.3f}")

# %% [markdown]
# ## 5. Ablation figure

# %%
a = abl.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9.5, 4.6))
y = np.arange(len(a))
colors = [P.SERIES[1] if lab.startswith("best") else P.SERIES[0] for lab in a["label"]]
ax.errorbar(a["cv_f1_mean"], y, xerr=a["cv_f1_std"], fmt="none", ecolor=P.AXIS, elinewidth=2)
ax.scatter(a["cv_f1_mean"], y, s=60, c=colors, edgecolors=P.SURFACE, linewidths=1.5, zorder=3)
for yi, (v, dlt, p) in enumerate(zip(a["cv_f1_mean"], a["delta_f1"], a["p_corrected"])):
    txt = f"{v:.3f}" if np.isnan(p) else f"{v:.3f}  ({dlt:+.3f}, p = {p:.2f})"
    ax.text(v + a["cv_f1_std"].max() + 0.004, yi, txt, va="center", fontsize=8.5, color=P.INK_2)
ax.set_yticks(y, a["label"], color=P.INK)
ax.tick_params(axis="y", length=0)
lo, hi = a["cv_f1_mean"].min(), a["cv_f1_mean"].max()
ax.set_xlim(lo - 0.03, hi + 0.075)
ax.xaxis.grid(True); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.set_xlabel("5-fold CV macro-F1 (mean ± std) · p = corrected paired t-test vs. best on the same folds")
n_sig = int((a["p_corrected"] < 0.05).sum())
ax.set_title(f"MLP ablation · {n_sig} of {len(a) - 1} changes are significant at p < 0.05 "
             f"(the best row is the top of 24 configurations, so slightly optimistic)", fontsize=11)
P.save(fig, "dl_03_ablation")

# %% [markdown]
# ## 6. Learned embedding (last hidden layer) for every player -> used in 07_visualization

# %%
all_df = data.load_clean().set_index("pid")
emb = nets[0].embed(all_df[C.FEATURES].to_numpy(float))
np.savez(C.PRED_DIR / "mlp_embedding.npz", pid=all_df.index.to_numpy(), embedding=emb,
         is_test=all_df.index.isin(d_te.index))
print(f"embedding shape: {emb.shape}")
