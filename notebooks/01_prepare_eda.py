# %% [markdown]
# # 01 · Data preparation & EDA
# Clean the raw Kaggle files, create the fixed train/test split, and explore the data.
#
# Outputs: `data/processed/players_clean.csv`, `data/processed/split.json`,
# `results/tables/dataset_stats.csv`, `results/tables/class_distribution.csv`, `results/figures/eda_*.png`

# %%
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config as C, data, plotting as P

P.setup()
C.TAB_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Clean + split

# %%
raw = data.load_raw()
df = data.build_clean()
split = data.make_split(df)
df["Set"] = np.where(df["pid"].isin(split["test"]), "test", "train")

n_gk = int((raw["Position"] == "GK").sum())
stats = pd.Series({
    "players (raw)": len(raw),
    "goalkeepers removed": n_gk,
    "outfield players": len(df),
    "male": int((df.Gender == "Male").sum()),
    "female": int((df.Gender == "Female").sum()),
    "classes": df["Position"].nunique(),
    "features": len(C.FEATURES),
    "train (80%)": len(split["train"]),
    "test (20%)": len(split["test"]),
    "missing values in features": int(df[C.FEATURES].isna().sum().sum()),
}, name="value")
stats.to_csv(C.TAB_DIR / "dataset_stats.csv")
print(stats.to_string())

# %%
cls = (df.groupby("Position")
         .agg(count=("pid", "size"),
              train=("Set", lambda s: (s == "train").sum()),
              test=("Set", lambda s: (s == "test").sum()),
              male=("Gender", lambda s: (s == "Male").sum()),
              female=("Gender", lambda s: (s == "Female").sum()),
              left_footed_pct=("Left Footed", lambda s: 100 * s.mean()),
              mean_ovr=("OVR", "mean"),
              has_alt_pos_pct=("Alternative positions", lambda s: 100 * (s != "").mean()))
         .reindex(C.POSITIONS))
cls.insert(0, "name", [C.POSITION_NAMES[p] for p in cls.index])
cls.insert(1, "line", [C.LINE_OF[p] for p in cls.index])
cls.insert(3, "pct", 100 * cls["count"] / cls["count"].sum())
cls.round(1).to_csv(C.TAB_DIR / "class_distribution.csv")
print(cls.round(1).to_string())
print(f"\nimbalance ratio (largest / smallest class): {cls['count'].max() / cls['count'].min():.1f}")

# %% [markdown]
# ## 2. Class distribution

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.6))
y = np.arange(len(C.POSITIONS))[::-1]
ax.barh(y, cls["count"], height=0.62, color=[P.POS_COLOR[p] for p in C.POSITIONS])
ax.set_yticks(y, [f"{p}  {C.POSITION_NAMES[p]}" for p in C.POSITIONS], color=P.INK)
ax.tick_params(axis="y", length=0)
for yi, (n, pct) in zip(y, zip(cls["count"], cls["pct"])):
    ax.text(n + 40, yi, f"{n:,}  ({pct:.1f}%)", va="center", fontsize=9, color=P.INK_2)
ax.set_xlim(0, cls["count"].max() * 1.22)
ax.xaxis.grid(True); ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.set_xlabel("players")
ax.set_title(f"Players per position · {len(df):,} outfield players, 11 classes")
P.line_legend(ax, loc="lower right")
P.save(fig, "eda_01_class_distribution")

# %% [markdown]
# ## 3. Feature correlations

# %%
corr = df[C.FEATURES].corr()
fig, ax = plt.subplots(figsize=(11, 9.5))
im = ax.imshow(corr, cmap=P.DIV, vmin=-1, vmax=1)
ax.set_xticks(range(41), C.FEATURES, rotation=90, fontsize=7.5)
ax.set_yticks(range(41), C.FEATURES, fontsize=7.5)
for b in (len(C.DETAILED) - 0.5, len(C.DETAILED) + len(C.MAIN) - 0.5):   # group separators
    ax.axhline(b, color="white", lw=2); ax.axvline(b, color="white", lw=2)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
cb.set_label("Pearson correlation")
ax.set_title("Feature correlations · 29 detailed skills | 6 main ratings | 6 physical / technical")
P.save(fig, "eda_02_correlation")

pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
             .sort_values(key=abs, ascending=False))
print("most correlated feature pairs:\n", pairs.head(12).round(3).to_string())

# %% [markdown]
# ## 4. Position fingerprints: mean z-score of every feature per position

# %%
z = (df[C.FEATURES] - df[C.FEATURES].mean()) / df[C.FEATURES].std()
prof = z.groupby(df["Position"]).mean().reindex(C.POSITIONS)
prof.round(3).to_csv(C.TAB_DIR / "position_profiles_z.csv")

fig, ax = plt.subplots(figsize=(13, 4.6))
im = ax.imshow(prof, cmap=P.DIV, vmin=-1.5, vmax=1.5, aspect="auto")
ax.set_xticks(range(41), C.FEATURES, rotation=90, fontsize=8)
ax.set_yticks(range(11), C.POSITIONS, color=P.INK)
for b in (len(C.DETAILED) - 0.5, len(C.DETAILED) + len(C.MAIN) - 0.5):
    ax.axvline(b, color="white", lw=3)
for b in (2.5, 7.5):
    ax.axhline(b, color="white", lw=3)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01); cb.outline.set_visible(False)
cb.set_label("mean z-score")
ax.set_title("Position fingerprints · how far each position's average is from the overall average (in std units)")
P.save(fig, "eda_03_position_fingerprints")

# %% [markdown]
# ## 5. Key attributes by position

# %%
key = ["Def Awareness", "Standing Tackle", "Finishing", "Positioning",
       "Crossing", "Vision", "Sprint Speed", "Height"]
fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True)
for ax, f in zip(axes.flat, key):
    groups = [df.loc[df.Position == p, f] for p in C.POSITIONS]
    bp = ax.boxplot(groups, patch_artist=True, showfliers=False, widths=0.6,
                    medianprops=dict(color=P.INK, lw=1.5),
                    whiskerprops=dict(color=P.AXIS), capprops=dict(color=P.AXIS),
                    boxprops=dict(lw=0))
    for patch, p in zip(bp["boxes"], C.POSITIONS):
        patch.set_facecolor(P.POS_COLOR[p])
    ax.set_title(f, fontsize=11)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xticks(range(1, 12), C.POSITIONS, rotation=90, fontsize=8.5)
    ax.tick_params(axis="x", length=0)
fig.suptitle("Key attributes by position (box = middle 50%, line = median)", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.97))
P.line_legend(fig, loc="upper right", ncols=3, bbox_to_anchor=(0.99, 1.0))
P.save(fig, "eda_04_key_attributes_boxplots")

# %% [markdown]
# ## 6. Left / right: the only side signal is the preferred foot

# %%
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(11)
ax.bar(x, cls["left_footed_pct"], width=0.62, color=[P.POS_COLOR[p] for p in C.POSITIONS])
for xi, v in zip(x, cls["left_footed_pct"]):
    ax.text(xi, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9, color=P.INK_2, zorder=4,
            bbox=dict(facecolor=P.SURFACE, edgecolor="none", pad=0.6))
ax.set_xticks(x, C.POSITIONS, color=P.INK)
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 100); ax.set_ylabel("left-footed players (%)")
ax.set_xlim(-0.6, 12.3)
ax.yaxis.grid(True); ax.set_axisbelow(True)
overall = 100 * df["Left Footed"].mean()
ax.plot([-0.5, 10.5], [overall, overall], color=P.INK_2, lw=1)
ax.text(10.6, overall, f"all players\n{overall:.0f}%", va="center", fontsize=8.5, color=P.INK_2)
ax.set_title("Share of left-footed players per position")
P.line_legend(ax, loc="upper right")
P.save(fig, "eda_05_left_footed_by_position")

# %% [markdown]
# ## 7. Positions overlap: which alternative positions do players list?

# %%
alt = pd.DataFrame(0.0, index=C.POSITIONS, columns=C.POSITIONS)
for main, alts in zip(df["Position"], df["Alternative positions"]):
    for a in filter(None, (s.strip() for s in alts.split(","))):
        if a in alt.columns:
            alt.loc[main, a] += 1
alt_pct = 100 * alt.div(cls["count"], axis=0)
alt_pct.round(1).to_csv(C.TAB_DIR / "alternative_positions_pct.csv")

fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(alt_pct, cmap=P.SEQ, vmin=0, vmax=100)
for i in range(11):
    for j in range(11):
        v = alt_pct.iat[i, j]
        if v >= 1:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 55 else P.INK)
ax.set_xticks(range(11), C.POSITIONS); ax.set_yticks(range(11), C.POSITIONS)
ax.set_xlabel("listed alternative position"); ax.set_ylabel("main position")
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False)
cb.set_label("% of players with that main position")
ax.set_title("Alternative positions (% of players, values ≥ 1 shown)")
P.save(fig, "eda_06_alternative_positions")

top_alt = alt_pct.stack().sort_values(ascending=False)
print("most common main -> alternative pairs (%):\n", top_alt.head(12).round(1).to_string())
