# %% [markdown]
# # 04 · Regression: predicting the overall rating (OVR)
# Same fixed train/test split, 5-fold CV tuning on the training set, single test evaluation.
#
# Two scenarios:
# - **A**: the 41 attributes only
# - **B**: the 41 attributes + the player's position (one-hot)
#
# Hypothesis: EA computes OVR as a *position-specific* weighted sum of attributes, so knowing
# the position should make even a linear model almost exact. We then fit one linear model per
# position to recover those hidden weights.

# %%
import os
import sys
import time
import json
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import config as C, data, plotting as P
from src.regression import PerPositionLinear

P.setup()
RETRAIN = os.environ.get("RETRAIN") == "1"
CV = KFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

_, _, _, _, d_tr, d_te = data.train_test()
y_tr, y_te = d_tr["OVR"].to_numpy(float), d_te["OVR"].to_numpy(float)
SCENARIOS = {"A: attributes": C.FEATURES, "B: attributes + position": C.FEATURES + ["Position"]}

# %% [markdown]
# ## 1. Target distribution

# %%
ovr = pd.concat([d_tr, d_te])["OVR"]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.hist(ovr, bins=np.arange(ovr.min() - 0.5, ovr.max() + 1.5), color=P.SERIES[0], edgecolor=P.SURFACE, lw=0.6)
ax.axvline(ovr.mean(), color=P.INK, lw=1)
ax.text(0.98, 0.95, f"mean {ovr.mean():.1f} (vertical line)\nstd {ovr.std():.1f}", transform=ax.transAxes,
        ha="right", va="top", fontsize=9, color=P.INK_2)
ax.set_xlabel("OVR"); ax.set_ylabel("players")
ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_title(f"Target: overall rating (OVR) · {len(ovr):,} outfield players, range {ovr.min()}–{ovr.max()}")
P.save(fig, "reg_01_ovr_histogram")

# %% [markdown]
# ## 2. Models and search spaces

# %%
SPECS = {
    "Mean baseline": dict(est=DummyRegressor(), grid=[{}]),
    "Linear": dict(est=LinearRegression(), grid=[{}]),
    "Ridge": dict(est=Ridge(), grid={"reg__alpha": [0.01, 0.1, 1, 10, 100, 1000]}),
    "Lasso": dict(est=Lasso(max_iter=50000), grid={"reg__alpha": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]}),
    "DecisionTree": dict(est=DecisionTreeRegressor(random_state=C.SEED),
                         grid={"reg__max_depth": [6, 10, 15, 20, None],
                               "reg__min_samples_leaf": [1, 5, 10, 20],
                               "reg__ccp_alpha": [0.0, 0.01, 0.05]}),
    "RandomForest": dict(est=RandomForestRegressor(n_jobs=1, random_state=C.SEED),
                         grid={"reg__n_estimators": [300, 500],
                               "reg__max_features": [0.33, 0.5, 0.8, 1.0],
                               "reg__max_depth": [None, 20, 30],
                               "reg__min_samples_leaf": [1, 2, 4]}, n_iter=15),
    "HistGB": dict(est=HistGradientBoostingRegressor(max_iter=1000, early_stopping=True,
                                                     n_iter_no_change=30, random_state=C.SEED),
                   grid={"reg__learning_rate": [0.03, 0.05, 0.1],
                         "reg__max_depth": [None, 4, 6, 8],
                         "reg__max_leaf_nodes": [15, 31, 63],
                         "reg__min_samples_leaf": [10, 20, 50],
                         "reg__l2_regularization": [0.0, 0.1, 1.0]}, n_iter=15),
    # one linear model per position (needs the position, so scenario B only); no scaling needed for OLS
    "Linear per position": dict(est=PerPositionLinear(features=C.FEATURES), grid=[{}], raw=True, only="B"),
}


def make_search(spec, features):
    if spec.get("raw"):
        return GridSearchCV(spec["est"], spec["grid"], scoring=SCORING, refit="rmse", cv=CV,
                            n_jobs=-1, return_train_score=True)
    num = [f for f in features if f != "Position"]
    pre = ColumnTransformer([("num", StandardScaler(), num)]
                            + ([("pos", OneHotEncoder(categories=[C.POSITIONS]), ["Position"])]
                               if "Position" in features else []))
    pipe = Pipeline([("pre", pre), ("reg", spec["est"])])
    common = dict(scoring=SCORING, refit="rmse", cv=CV, n_jobs=-1, return_train_score=True)
    if "n_iter" in spec:
        return RandomizedSearchCV(pipe, spec["grid"], n_iter=spec["n_iter"], random_state=C.SEED, **common)
    return GridSearchCV(pipe, spec["grid"], **common)


# %% [markdown]
# ## 3. Tune -> refit -> test, for both scenarios

# %%
rows, models = [], {}
for scen, feats in SCENARIOS.items():
    tag = scen[0]
    for name, spec in SPECS.items():
        if spec.get("only", tag) != tag:
            continue
        path = C.MODEL_DIR / f"reg_{tag}_{name.replace(' ', '_')}.joblib"
        if path.exists() and not RETRAIN:
            out = joblib.load(path)
        else:
            t0 = time.time()
            s = make_search(spec, feats).fit(d_tr[feats], y_tr)
            b = s.best_index_
            res = s.cv_results_
            out = {"model": s.best_estimator_, "best_params": s.best_params_, "time_s": time.time() - t0,
                   "cv_rmse": -res["mean_test_rmse"][b], "cv_rmse_std": res["std_test_rmse"][b],
                   "cv_mae": -res["mean_test_mae"][b], "cv_r2": res["mean_test_r2"][b],
                   "cv_train_rmse": -res["mean_train_rmse"][b]}
            joblib.dump(out, path)
        m = out["model"]
        p_te, p_tr = m.predict(d_te[feats]), m.predict(d_tr[feats])
        models[(tag, name)] = m
        rows.append({"scenario": scen, "model": name,
                     "cv_rmse": out["cv_rmse"], "cv_rmse_std": out["cv_rmse_std"], "cv_r2": out["cv_r2"],
                     "train_rmse": root_mean_squared_error(y_tr, p_tr),
                     "test_r2": r2_score(y_te, p_te), "test_mae": mean_absolute_error(y_te, p_te),
                     "test_rmse": root_mean_squared_error(y_te, p_te),
                     "best_params": json.dumps({k.replace("reg__", ""): v for k, v in out["best_params"].items()},
                                               default=str)})
        print(f"[{tag}] {name:14s} test R2={rows[-1]['test_r2']:.4f} RMSE={rows[-1]['test_rmse']:.3f}")

reg = pd.DataFrame(rows)
reg.to_csv(C.TAB_DIR / "regression_summary.csv", index=False)
print(reg.drop(columns="best_params").round(4).to_string())

# %% [markdown]
# ## 4. Results table (like the slides: Method | R² | MAE | RMSE)

# %%
tbl = reg.pivot(index="model", columns="scenario", values=["test_r2", "test_mae", "test_rmse"])
tbl = tbl.reindex(list(SPECS))
tbl.round(3).to_csv(C.TAB_DIR / "regression_results_table.csv")
print(tbl.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
order = list(SPECS)[::-1]
for ax, (metric, lab) in zip(axes, [("test_r2", "test R²"), ("test_rmse", "test RMSE (OVR points)")]):
    for i, (scen, col) in enumerate(zip(SCENARIOS, P.SERIES[:2])):
        v = reg[reg.scenario == scen].set_index("model").reindex(order)[metric]
        y = np.arange(len(order)) + (0.18 if i == 0 else -0.18)
        ax.barh(y, v.fillna(0), height=0.34, color=col, label=scen)
        for yi, vi in zip(y, v):
            if pd.isna(vi):
                ax.text(0.01 if metric == "test_r2" else 0.05, yi, "n/a (needs position)",
                        va="center", fontsize=7.5, color=P.INK_2)
                continue
            vi_txt = 0.0 if abs(vi) < 5e-4 else vi
            ax.text(max(vi, 0) + (0.01 if metric == "test_r2" else 0.05), yi,
                    f"{vi_txt:.3f}" if metric == "test_r2" else f"{vi_txt:.2f}",
                    va="center", fontsize=7.8, color=P.INK_2)
    ax.set_yticks(np.arange(len(order)), order, color=P.INK)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xlim(0, (1.12 if metric == "test_r2" else reg[metric].max() * 1.15))
    ax.set_title(lab, fontsize=11)
axes[1].legend(loc="lower right")
fig.suptitle("OVR regression · test set", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "reg_02_model_comparison")

# %% [markdown]
# ## 5. Predicted vs. actual and residuals (best model of each scenario)

# %%
# model selection by CV RMSE only (the test set is for reporting)
best = {s[0]: reg[reg.scenario == s].sort_values("cv_rmse").iloc[0]["model"] for s in SCENARIOS}
print("best model per scenario (by CV RMSE):", best)
# OVR is an integer: even a perfect continuous formula leaves a uniform rounding error on [-0.5, 0.5]
ROUNDING_FLOOR = np.sqrt(1 / 12)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (scen, feats), col in zip(axes[:2], SCENARIOS.items(), P.SERIES[:2]):
    tag = scen[0]
    p = models[(tag, best[tag])].predict(d_te[feats])
    ax.scatter(y_te, p, s=6, alpha=0.35, color=col, edgecolors="none")
    lim = (y_te.min() - 2, y_te.max() + 2)
    ax.plot(lim, lim, color=P.INK_2, lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("actual OVR"); ax.set_ylabel("predicted OVR")
    ax.grid(True); ax.set_axisbelow(True)
    floor = (f" (rounding floor {ROUNDING_FLOOR:.2f})" if root_mean_squared_error(y_te, p) < 2 * ROUNDING_FLOOR
             else "")
    ax.set_title(f"{scen} · {best[tag]}\nR² {r2_score(y_te, p):.3f} · RMSE {root_mean_squared_error(y_te, p):.2f}{floor}",
                 fontsize=10.5)
ax = axes[2]
for (scen, feats), col in zip(SCENARIOS.items(), P.SERIES[:2]):
    tag = scen[0]
    res = y_te - models[(tag, best[tag])].predict(d_te[feats])
    ax.hist(res, bins=np.arange(-5, 5.25, 0.25), color=col, alpha=0.75, label=f"{tag} · {best[tag]}")
ax.set_xlabel("residual (actual − predicted)"); ax.set_ylabel("test players")
ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.legend(loc="upper left", fontsize=8.5)
ax.set_title("Residual distribution", fontsize=10.5)
fig.tight_layout()
P.save(fig, "reg_03_predicted_vs_actual")

# %% [markdown]
# ## 5b. Lasso: which coefficients are driven to exactly zero?

# %%
lasso_rows = []
for scen, feats in SCENARIOS.items():
    tag = scen[0]
    pipe = models[(tag, "Lasso")]
    names = list(pipe.named_steps["pre"].get_feature_names_out())
    names = [n.split("__", 1)[1] for n in names]
    coef = pipe.named_steps["reg"].coef_
    zeroed = [n for n, c in zip(names, coef) if c == 0]
    lasso_rows.append({"scenario": scen, "alpha": pipe.named_steps["reg"].alpha, "n_coefficients": len(coef),
                       "n_zeroed": len(zeroed), "zeroed": ", ".join(zeroed)})
lasso_tab = pd.DataFrame(lasso_rows)
lasso_tab.to_csv(C.TAB_DIR / "regression_lasso_zeroed.csv", index=False)
print(lasso_tab.to_string())

# %% [markdown]
# ## 6. Example predictions sorted by absolute error (like the slides)

# %%
tagB = "B"; mB = models[(tagB, best[tagB])]
ex = d_te[["Name", "Position", "OVR"]].copy()
ex["predicted"] = mB.predict(d_te[SCENARIOS["B: attributes + position"]])
ex["abs_error"] = (ex["OVR"] - ex["predicted"]).abs()
ex["pct_error"] = 100 * ex["abs_error"] / ex["OVR"]
sample = ex.sample(8, random_state=C.SEED)
worst = ex.nlargest(5, "abs_error")
examples = pd.concat([sample.sort_values("abs_error").assign(group="random sample"),
                      worst.assign(group="largest errors")])
examples.round(2).to_csv(C.TAB_DIR / "regression_example_predictions.csv")
print(examples.round(2).to_string())

# Are the residuals biased for star players? (mean residual by OVR band)
res_B = ex["OVR"] - ex["predicted"]
band = pd.cut(ex["OVR"], [0, 60, 65, 70, 75, 80, 85, 100])
by_band = pd.DataFrame({"n": res_B.groupby(band, observed=True).size(),
                        "mean_residual": res_B.groupby(band, observed=True).mean(),
                        "share_underpredicted_by_0.5+": (res_B > 0.5).groupby(band, observed=True).mean()})
by_band.round(3).to_csv(C.TAB_DIR / "regression_residual_by_ovr.csv")
print(by_band.round(3).to_string())
top = ex["OVR"] > 85
print(f"OVR > 85: n = {top.sum()} test players, {int((res_B[top] > 0).sum())} under-predicted, "
      f"mean residual {res_B[top].mean():+.2f}; overall test RMSE {np.sqrt((res_B ** 2).mean()):.3f} vs. "
      f"integer-rounding floor {ROUNDING_FLOOR:.3f}")

# %% [markdown]
# ## 7. Recovering EA's hidden formula: one linear model per position on the 29 detailed skills

# %%
coef_rows, fit_rows = [], []
for pos in C.POSITIONS:
    tr, te = d_tr[d_tr.Position == pos], d_te[d_te.Position == pos]
    lr = LinearRegression().fit(tr[C.DETAILED], tr["OVR"])
    p = lr.predict(te[C.DETAILED])
    fit_rows.append({"position": pos, "n_train": len(tr), "n_test": len(te),
                     "test_r2": r2_score(te["OVR"], p), "test_mae": mean_absolute_error(te["OVR"], p),
                     "intercept": lr.intercept_, "sum_of_weights": lr.coef_.sum()})
    coef_rows.append(pd.Series(lr.coef_, index=C.DETAILED, name=pos))
coefs = pd.DataFrame(coef_rows)
fits = pd.DataFrame(fit_rows).set_index("position")
coefs.round(4).to_csv(C.TAB_DIR / "regression_per_position_weights.csv")
fits.round(4).to_csv(C.TAB_DIR / "regression_per_position_fit.csv")
print(fits.round(3).to_string())

share = 100 * coefs.clip(lower=0).div(coefs.clip(lower=0).sum(1), axis=0)   # % of the OVR formula
fig, ax = plt.subplots(figsize=(13, 4.8))
im = ax.imshow(share, cmap=P.SEQ, vmin=0, vmax=max(20, share.values.max()), aspect="auto")
for i in range(share.shape[0]):
    for j in range(share.shape[1]):
        v = share.iat[i, j]
        if v >= 3:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 12 else P.INK)
ax.set_xticks(range(len(C.DETAILED)), C.DETAILED, rotation=90, fontsize=8.5)
ax.set_yticks(range(11), [f"{p}  (R² {fits.loc[p, 'test_r2']:.3f})" for p in C.POSITIONS], color=P.INK)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01); cb.outline.set_visible(False)
cb.set_label("% of the position's OVR formula")
ax.set_title("Recovered OVR formula per position · share of each skill in a per-position linear fit (values ≥ 3% shown)")
P.save(fig, "reg_04_recovered_ovr_formula")
