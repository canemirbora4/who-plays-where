# %% [markdown]
# # 07 · Dimensionality reduction and high-dimensional visualisation
# 1. PCA: scree plot, macro-F1 vs. number of components, 11-panel map (one position highlighted per panel)
# 2. Five 2-D maps side by side: PCA, LDA, t-SNE, UMAP (raw features), UMAP (MLP embedding)
# 3. Silhouette score of the true positions in each representation (test players only)
# 4. MLP-embedding map, 11 panels
# 5. Radar charts (6 main ratings) and parallel coordinates (key skills) per position
# 6. Confusion "pitch map": which positions the final model mixes up, drawn on a pitch

# %%
import os
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C, data, metrics as M, plotting as P

P.setup()
RETRAIN = os.environ.get("RETRAIN") == "1"
X_tr, X_te, y_tr, y_te, d_tr, d_te = data.train_test()
CV = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)

df = data.load_clean().set_index("pid")
X_all = df[C.FEATURES].to_numpy(float)
y_all = df["Position"].map({p: i for i, p in enumerate(C.POSITIONS)}).to_numpy()
is_test = df.index.isin(d_te.index)
scaler = StandardScaler().fit(X_tr)
Z_all = scaler.transform(X_all)


def cached(name, fn):
    path = C.MODEL_DIR / f"viz_{name}.joblib"
    if path.exists() and not RETRAIN:
        return joblib.load(path)
    out = fn(); joblib.dump(out, path); return out


def small_multiples(emb, title, name, xlabel="", ylabel="", foot_panel=False):
    """11 panels: one position in its line colour, every other player as grey context.
    foot_panel=True uses the 12th panel for the same map coloured by footedness."""
    fig, axes = plt.subplots(3, 4, figsize=(15, 10.5), sharex=True, sharey=True)
    order = np.random.default_rng(C.SEED).permutation(len(emb))
    for c, ax in zip(range(11), axes.flat):
        pos = C.POSITIONS[c]
        ax.scatter(emb[order, 0], emb[order, 1], s=1.2, color=P.CONTEXT, alpha=0.35, lw=0, rasterized=True)
        m = y_all == c
        ax.scatter(emb[m, 0], emb[m, 1], s=3, color=P.POS_COLOR[pos], alpha=0.55, lw=0, rasterized=True)
        ax.set_title(f"{pos} · {C.POSITION_NAMES[pos]}  (n={m.sum():,})", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color(P.GRID)
    ax = axes.flat[-1]
    if foot_panel:
        lf = df["Left Footed"].to_numpy() == 1
        ax.scatter(emb[~lf, 0], emb[~lf, 1], s=1.2, color=P.CONTEXT, alpha=0.5, lw=0, rasterized=True)
        ax.scatter(emb[lf, 0], emb[lf, 1], s=1.5, color=P.INK, alpha=0.5, lw=0, rasterized=True)
        ax.set_title("all players · dark = left-footed", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color(P.GRID)
        P.line_legend(fig, loc="upper right", ncols=3, bbox_to_anchor=(0.99, 1.0), fontsize=9.5)
    else:
        ax.axis("off")
        P.line_legend(ax, loc="center", title="colour = line", fontsize=10, title_fontsize=10)
    for a in axes[-1]: a.set_xlabel(xlabel)
    for a in axes[:, 0]: a.set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    P.save(fig, name)


# %% [markdown]
# ## 1. PCA

# %%
pca_full = PCA().fit(Z_all)
evr = pca_full.explained_variance_ratio_
pd.DataFrame({"component": np.arange(1, 42), "explained_variance_ratio": evr, "cumulative": evr.cumsum()}
             ).round(4).to_csv(C.TAB_DIR / "pca_explained_variance.csv", index=False)
loadings = pd.DataFrame(pca_full.components_[:3].T, index=C.FEATURES, columns=["PC1", "PC2", "PC3"])
loadings.round(3).to_csv(C.TAB_DIR / "pca_loadings.csv")
n90, n95 = int(np.searchsorted(evr.cumsum(), 0.90) + 1), int(np.searchsorted(evr.cumsum(), 0.95) + 1)
print(f"PC1 {evr[0]:.1%}, PC2 {evr[1]:.1%}, PC1+2 {evr[:2].sum():.1%}; 90% at {n90}, 95% at {n95} components")
for pc in ["PC1", "PC2"]:
    s = loadings[pc].sort_values()
    print(pc, "most negative:", s.index[:4].tolist(), "| most positive:", s.index[-4:].tolist())

lr_best = joblib.load(C.MODEL_DIR / "LogReg.joblib")["model"].named_steps["clf"]
hgb_best = joblib.load(C.MODEL_DIR / "HistGB.joblib")["model"].named_steps["clf"]
KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 41]


def pca_curve():
    rows = []
    for mname, est in (("Logistic Regression", lr_best), ("HistGradientBoosting", hgb_best)):
        for k in KS:
            pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=k)), ("clf", clone(est))])
            s = cross_val_score(pipe, X_tr, y_tr, cv=CV, scoring="f1_macro", n_jobs=-1)
            rows.append({"model": mname, "k": k, "cv_f1_mean": s.mean(), "cv_f1_std": s.std()})
    return pd.DataFrame(rows)


pcs = cached("pca_curve", pca_curve)
pcs.round(4).to_csv(C.TAB_DIR / "pca_components_vs_f1.csv", index=False)
print(pcs.pivot(index="k", columns="model", values="cv_f1_mean").round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
ax = axes[0]
k = np.arange(1, 42)
ax.bar(k, 100 * evr, color=P.SERIES[0], width=0.7, label="per component")
ax.plot(k, 100 * evr.cumsum(), color=P.SERIES[1], marker="o", ms=3, label="cumulative")
for thr, n in ((90, n90), (95, n95)):
    ax.text(n + 0.6, thr - 6, f"{thr}% at {n}", fontsize=8.5, color=P.INK_2)
    ax.plot([n], [thr], "o", color=P.INK, ms=4)
ax.set_xlabel("principal component"); ax.set_ylabel("explained variance (%)")
ax.set_ylim(0, 105); ax.yaxis.grid(True); ax.set_axisbelow(True); ax.legend(loc="center right")
ax.set_title(f"Scree plot · PC1 {evr[0]:.0%}, PC2 {evr[1]:.0%}", fontsize=11)
ax = axes[1]
for (mname, g), col in zip(pcs.groupby("model", sort=False), P.SERIES[:2]):
    ax.plot(g["k"], g["cv_f1_mean"], color=col, marker="o", ms=4, label=mname)
    ax.fill_between(g["k"], g["cv_f1_mean"] - g["cv_f1_std"], g["cv_f1_mean"] + g["cv_f1_std"], color=col, alpha=0.12, lw=0)
ax.set_xlabel("number of principal components kept"); ax.set_ylabel("5-fold CV macro-F1")
ax.grid(True); ax.set_axisbelow(True); ax.legend(loc="lower right")
ax.set_title("Classification on the first k principal components", fontsize=11)
fig.suptitle("PCA · how many dimensions does the data really have?", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "viz_01_pca_scree_and_components")

pca2 = pca_full.transform(Z_all)[:, :2]
small_multiples(pca2, f"PCA map (PC1 {evr[0]:.0%} + PC2 {evr[1]:.0%} of the variance) · one position per panel",
                "viz_02_pca_small_multiples", "PC1", "PC2")

# %% [markdown]
# ## 2. Five 2-D maps (PCA, LDA, t-SNE, UMAP raw, UMAP of the MLP embedding)

# %%
lda = LinearDiscriminantAnalysis(n_components=2).fit(scaler.transform(X_tr), y_tr)
lda2 = lda.transform(Z_all)
tsne2 = cached("tsne", lambda: TSNE(n_components=2, perplexity=40, init="pca", learning_rate="auto",
                                    random_state=C.SEED).fit_transform(Z_all))


def run_umap(X):
    import umap
    return umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=C.SEED).fit_transform(X)


umap_raw = cached("umap_raw", lambda: run_umap(Z_all))
emb_npz = np.load(C.PRED_DIR / "mlp_embedding.npz")
assert (emb_npz["pid"] == df.index.to_numpy()).all()
EMB = emb_npz["embedding"]
umap_emb = cached("umap_mlp", lambda: run_umap(EMB))

MAPS = {"PCA": pca2, "LDA (supervised)": lda2, "t-SNE": tsne2, "UMAP · raw 41 features": umap_raw,
        "UMAP · MLP embedding": umap_emb}
fig, axes = plt.subplots(1, 5, figsize=(22, 4.9))
order = np.random.default_rng(C.SEED).permutation(len(y_all))
line_idx = np.array([C.LINES.index(C.LINE_OF[C.POSITIONS[c]]) for c in y_all])
for ax, (name, e) in zip(axes, MAPS.items()):
    ax.scatter(e[order, 0], e[order, 1], s=1.5, c=np.array(P.SERIES[:3])[line_idx[order]], alpha=0.5, lw=0,
               rasterized=True)
    ax.set_title(name, fontsize=11); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(P.GRID)
P.line_legend(axes[0], loc="lower left", fontsize=8.5, markerscale=2)
fig.suptitle("Five 2-D maps of the same 15,738 players · colour = line (defense / midfield / attack)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "viz_03_five_projections")

# %% [markdown]
# ## 3. Silhouette score of the true positions in each representation (test players only)
# Higher = players of the same position sit closer to each other than to other positions.
# Supervised representations (LDA, MLP) were fitted on the training players only.

# %%
def sil(X, labels):
    return silhouette_score(X, labels, sample_size=None, random_state=C.SEED)


REPS = {"raw 41 features (standardised)": Z_all, "PCA · 2 components": pca2,
        f"PCA · {n90} components (90% var.)": pca_full.transform(Z_all)[:, :n90],
        "LDA · 2 components": lda2, "LDA · 10 components": LinearDiscriminantAnalysis().fit(
            scaler.transform(X_tr), y_tr).transform(Z_all),
        "t-SNE · 2-D": tsne2, "UMAP · raw, 2-D": umap_raw,
        f"MLP embedding · {EMB.shape[1]}-D": EMB, "UMAP · MLP embedding, 2-D": umap_emb}
sil_tab = cached("silhouette", lambda: pd.DataFrame({
    "silhouette_11_positions": {k: sil(v[is_test], y_all[is_test]) for k, v in REPS.items()},
    "silhouette_3_lines": {k: sil(v[is_test], line_idx[is_test]) for k, v in REPS.items()}}))
sil_tab.round(4).to_csv(C.TAB_DIR / "silhouette_by_representation.csv")
print(sil_tab.round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 4.4))
s = sil_tab["silhouette_11_positions"].sort_values()
cols = [P.SERIES[1] if "MLP" in k else P.SERIES[0] for k in s.index]
ax.barh(np.arange(len(s)), s, height=0.6, color=cols)
for i, v in enumerate(s):
    ax.text(max(v, 0) + 0.004, i, f"{v:.3f}", va="center", ha="left", fontsize=8.5, color=P.INK_2)
ax.axvline(0, color=P.AXIS, lw=1)
ax.set_yticks(np.arange(len(s)), s.index, color=P.INK); ax.tick_params(axis="y", length=0)
ax.xaxis.grid(True); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
ax.set_xlabel("silhouette score of the 11 true positions (test players)")
ax.set_title("How well do positions separate in each representation?")
P.save(fig, "viz_04_silhouette")

# %% [markdown]
# ## 4. The MLP embedding, one position per panel

# %%
lf_share = pd.Series(df["Left Footed"].to_numpy()).groupby(pd.qcut(umap_emb[:, 1], 10).codes).mean()
print("left-footed share per decile of the embedding map's vertical axis:", lf_share.round(3).tolist())

# Is the footedness split a property of the 128-D embedding or of the 2-D UMAP layout?
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
foot = df["Left Footed"].to_numpy()


def emb_structure():
    rows = {}
    for nm, E in (("MLP embedding 128-D", EMB), ("UMAP of the embedding 2-D", umap_emb)):
        rows[nm] = {
            "silhouette_by_line (test)": sil(E[is_test], line_idx[is_test]),
            "silhouette_by_foot (test)": sil(E[is_test], foot[is_test]),
            "kmeans2_ARI_with_foot": adjusted_rand_score(foot, KMeans(2, n_init=10, random_state=C.SEED).fit_predict(E)),
            "kmeans3_ARI_with_line": adjusted_rand_score(line_idx, KMeans(3, n_init=10, random_state=C.SEED).fit_predict(E)),
            "logreg_predicts_foot_from_coords_acc": LogisticRegression(max_iter=2000).fit(E[~is_test], foot[~is_test])
                                                      .score(E[is_test], foot[is_test]),
        }
    return pd.DataFrame(rows).T


emb_tab = cached("embedding_structure", emb_structure)
emb_tab.round(3).to_csv(C.TAB_DIR / "embedding_structure.csv")
print(emb_tab.round(3).to_string())

# Which share of each position lands in the left-footed region of the 2-D map?
# region = side of a logistic-regression boundary fitted on the UMAP coordinates
region = LogisticRegression(max_iter=2000).fit(umap_emb, foot).predict(umap_emb)
by_pos = pd.DataFrame({"share_in_left_footed_region_pct": 100 * pd.Series(region).groupby(y_all).mean().values,
                       "left_footed_share_pct": 100 * pd.Series(foot).groupby(y_all).mean().values},
                      index=C.POSITIONS)
by_pos.round(1).to_csv(C.TAB_DIR / "embedding_left_region_by_position.csv")
pd.DataFrame({"decile_of_vertical_axis": range(1, 11), "left_footed_share": lf_share.values}).round(3).to_csv(
    C.TAB_DIR / "embedding_foot_by_decile.csv", index=False)
print(by_pos.round(1).to_string())
small_multiples(umap_emb, "What the network learned · UMAP of the MLP's last hidden layer · in this 2-D map "
                "left-footed players form their own island (last panel)",
                "viz_05_mlp_embedding_small_multiples", foot_panel=True)

# %% [markdown]
# ## 5. Position profiles: radar charts (6 main ratings) and parallel coordinates (key skills)

# %%
means = df.groupby("Position")[C.MAIN].mean().reindex(C.POSITIONS)
overall = df[C.MAIN].mean().to_numpy()
ang = np.linspace(0, 2 * np.pi, len(C.MAIN), endpoint=False)
ang_c = np.r_[ang, ang[0]]
fig, axes = plt.subplots(3, 4, figsize=(14, 10.5), subplot_kw={"polar": True})
for pos, ax in zip(C.POSITIONS, axes.flat):
    v = means.loc[pos].to_numpy()
    ax.plot(ang_c, np.r_[overall, overall[0]], color=P.AXIS, lw=1.2)
    ax.plot(ang_c, np.r_[v, v[0]], color=P.POS_COLOR[pos], lw=2)
    ax.fill(ang_c, np.r_[v, v[0]], color=P.POS_COLOR[pos], alpha=0.12)
    ax.set_xticks(ang, C.MAIN, fontsize=8.5, color=P.INK)
    ax.set_ylim(20, 85); ax.set_yticks([40, 60, 80], ["40", "60", "80"], fontsize=7, color=P.INK_2)
    ax.set_rlabel_position(90)
    ax.grid(color=P.GRID); ax.spines["polar"].set_color(P.GRID)
    ax.set_title(f"{pos} · {C.POSITION_NAMES[pos]}", fontsize=10.5, pad=14)
ax = axes.flat[-1]; ax.axis("off")
ax.text(0.5, 0.5, "coloured = position average\ngrey = average of all\noutfield players\n\naxes: the 6 main ratings\n(0–100)",
        transform=ax.transAxes, ha="center", va="center", fontsize=10, color=P.INK_2)
fig.suptitle("Position profiles · average of the 6 main ratings", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "viz_06_radar_profiles")

# %%
PC_FEATS = ["Sprint Speed", "Finishing", "Positioning", "Crossing", "Vision", "Short Passing", "Dribbling",
            "Def Awareness", "Standing Tackle", "Heading Accuracy", "Strength", "Height", "Left Footed"]
zf = (df[PC_FEATS] - df[PC_FEATS].mean()) / df[PC_FEATS].std()
zmean = zf.groupby(df["Position"]).mean().reindex(C.POSITIONS)
xs = np.arange(len(PC_FEATS))
fig, axes = plt.subplots(3, 4, figsize=(17, 10), sharex=True, sharey=True)
rng = np.random.default_rng(C.SEED)
for pos, ax in zip(C.POSITIONS, axes.flat):
    for other in C.POSITIONS:
        if other != pos:
            ax.plot(xs, zmean.loc[other], color=P.CONTEXT, lw=1)
    members = zf[df["Position"] == pos]
    sample = members.iloc[rng.choice(len(members), size=min(120, len(members)), replace=False)]
    for _, row in sample.iterrows():
        ax.plot(xs, row.to_numpy(), color=P.POS_COLOR[pos], lw=0.6, alpha=0.07)
    ax.plot(xs, zmean.loc[pos], color=P.POS_COLOR[pos], lw=2.4)
    ax.axhline(0, color=P.AXIS, lw=0.8)
    ax.set_ylim(-3, 3); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title(f"{pos} · {C.POSITION_NAMES[pos]}", fontsize=10.5)
    ax.set_xticks(xs, PC_FEATS, rotation=90, fontsize=8)
ax = axes.flat[-1]; ax.axis("off")
ax.text(0.5, 0.5, "bold line = position average\nthin lines = 120 random players\nof that position\n"
        "grey = averages of the other\n10 positions\n\ny = z-score (0 = average player)",
        transform=ax.transAxes, ha="center", va="center", fontsize=10, color=P.INK_2)
for a in axes[:, 0]: a.set_ylabel("z-score")
axes[1, 3].tick_params(labelbottom=True)   # the panel below it is the legend, so label this one too
fig.suptitle("Parallel coordinates · 13 key attributes per position", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
P.save(fig, "viz_07_parallel_coordinates")

# %% [markdown]
# ## 6. Confusion pitch map of the final model

# %%
fp = M.load_predictions("MLP")
cm = confusion_matrix(fp["y_true"], fp["y_pred"], labels=M.LABELS)
cm_pct = 100 * cm / cm.sum(1, keepdims=True)
# pitch in metres (105 x 68), attacking to the right, so the team's left flank is at the top
XY = {"CB": (14, 34), "LB": (22, 58), "RB": (22, 10), "CDM": (33, 34), "CM": (52.5, 34), "CAM": (72, 34),
      "LM": (52.5, 58), "RM": (52.5, 10), "LW": (80, 58), "RW": (80, 10), "ST": (92, 34)}
RAD = {("LB", "RB"): -0.12, ("RB", "LB"): -0.12}          # keep the long full-back arrow clear of CB / CDM
R = 4.3

fig, ax = plt.subplots(figsize=(13, 9))
ax.set_xlim(-2, 107); ax.set_ylim(-5, 72); ax.set_aspect("equal"); ax.axis("off")
pitch = dict(fill=False, edgecolor=P.AXIS, lw=1.2)
ax.add_patch(Rectangle((0, 0), 105, 68, **pitch))
ax.plot([52.5, 52.5], [0, 68], color=P.AXIS, lw=1.2)
ax.add_patch(Circle((52.5, 34), 9.15, **pitch))
for x0 in (0, 105 - 16.5):
    ax.add_patch(Rectangle((x0, 13.85), 16.5, 40.3, **pitch))
ax.annotate("", xy=(104, -3), xytext=(88, -3), arrowprops=dict(arrowstyle="->", color=P.INK_2))
ax.text(87, -3, "attacking direction", ha="right", va="center", fontsize=9, color=P.INK_2)

circles = {}
for i, pos in enumerate(C.POSITIONS):
    x, y = XY[pos]
    circles[pos] = Circle((x, y), R, facecolor=P.SURFACE, edgecolor=P.POS_COLOR[pos], lw=3, zorder=5)
    ax.add_patch(circles[pos])
    ax.text(x, y + 1.3, pos, ha="center", va="center", fontsize=12, fontweight="bold", color=P.INK, zorder=6)
    ax.text(x, y - 2.0, f"{cm_pct[i, i]:.0f}%", ha="center", va="center", fontsize=9, color=P.INK_2, zorder=6)

top_rows = []
for i, a in enumerate(C.POSITIONS):
    row = cm_pct[i].copy(); row[i] = -1
    j = int(np.argmax(row)); b = C.POSITIONS[j]; v = row[j]
    top_rows.append({"position": a, "recall_pct": cm_pct[i, i], "most_common_mistake": b, "pct": v})
    rad = RAD.get((a, b), 0.3 if abs(XY[a][1] - XY[b][1]) < 1 else 0.25)
    ax.add_patch(FancyArrowPatch(XY[a], XY[b], patchA=circles[a], patchB=circles[b], shrinkA=3, shrinkB=3,
                                 connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=10 + v / 1.5,
                                 lw=1 + v / 3, color=P.INK_2, alpha=0.6, zorder=3))
    (x1, y1), (x2, y2) = XY[a], XY[b]
    lx = (x1 + x2) / 2 + 0.5 * rad * (y2 - y1)                # midpoint of the quadratic Bezier
    ly = (y1 + y2) / 2 - 0.5 * rad * (x2 - x1)
    ax.text(lx, ly, f"{v:.0f}%", fontsize=9.5, color=P.INK, ha="center", va="center", zorder=4,
            bbox=dict(facecolor=P.SURFACE, edgecolor="none", pad=0.8))
pd.DataFrame(top_rows).round(1).to_csv(C.TAB_DIR / "most_common_mistake_per_position.csv", index=False)
P.line_legend(ax, loc="upper left", ncols=3, bbox_to_anchor=(0.0, 1.04), fontsize=9)
ax.set_title("Each position's most common mistake · MLP (5-seed ensemble), test set\n"
             "number in circle = % classified correctly · arrow = the position it is most often mistaken for "
             "(% of that position)", fontsize=12, pad=28)
P.save(fig, "viz_08_confusion_pitch_map")
