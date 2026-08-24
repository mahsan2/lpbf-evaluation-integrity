"""All manuscript figures."""
import sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
sys.path.insert(0, "/home/claude/shape")
from prep import build, load, GEOMS, BASE_NUM

warnings.filterwarnings("ignore")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.7, "figure.dpi": 320,
    "savefig.dpi": 320, "savefig.bbox": "tight", "axes.grid": False,
})
FIG = "/home/claude/shape/fig"
GREY = ["#1a1a1a", "#666666", "#aaaaaa"]
X, y, study, geom, mat, df = build("base")
raw = load()

# ---------------------------------------------------------------- Figure 1
fig = plt.figure(figsize=(7.2, 5.0))
gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.28)

ax = fig.add_subplot(gs[0, 0])
for i, g in enumerate(GEOMS):
    ax.hist(y[geom == g], bins=np.arange(60, 100.5, 2.0), histtype="step",
            lw=1.3, color=GREY[i], label=f"{g} (n={int((geom==g).sum())})",
            density=True)
ax.set_xlabel("Relative density (%)"); ax.set_ylabel("Density")
ax.set_title("(a) Target distribution by printed geometry", loc="left")
ax.legend(frameon=False, loc="upper left")

ax = fig.add_subplot(gs[0, 1])
sizes = raw.groupby("Study").size().values
ax.hist(sizes, bins=np.arange(0, 95, 5), color="#bbbbbb", edgecolor="#1a1a1a", lw=0.6)
ax.set_xlabel("Observations contributed per source study")
ax.set_ylabel("Number of studies")
ax.set_title(f"(b) Study sizes (86 studies, median {int(np.median(sizes))})", loc="left")

ax = fig.add_subplot(gs[1, 0])
ct = pd.crosstab(raw["Geometry"], raw["Material"]).reindex(GEOMS)
im = ax.imshow(ct.values, cmap="Greys", aspect="auto")
ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns, rotation=45, ha="right")
ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels(ct.index)
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        v = ct.values[i, j]
        ax.text(j, i, str(v), ha="center", va="center", fontsize=6.5,
                color="white" if v > ct.values.max() * 0.55 else "#1a1a1a")
ax.set_title("(c) Geometry by alloy: observation counts", loc="left")

ax = fig.add_subplot(gs[1, 1])
for i, g in enumerate(GEOMS):
    m = geom == g
    ax.scatter(raw.loc[raw["Geometry"] == g, "Scan Speed (mm/s)"],
               raw.loc[raw["Geometry"] == g, "Laser Power (W)"],
               s=7, alpha=0.55, color=GREY[i], edgecolors="none", label=g)
ax.set_xscale("log")
ax.set_xlabel("Scan speed (mm/s, log scale)"); ax.set_ylabel("Laser power (W)")
ax.set_title("(d) Process window occupied by each geometry", loc="left")
ax.legend(frameon=False, loc="upper left", markerscale=1.6)
fig.savefig(f"{FIG}1_dataset.png"); fig.savefig(f"{FIG}1_dataset.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
e1 = pd.read_csv("/home/claude/shape/results_exp1.csv")
piv = (e1[e1.block.isin(["all", "POOLED"])]
       .groupby(["model", "protocol"])["ER"].mean().unstack())
order = ["P1 Random 5-fold", "P2 Study-grouped 5-fold",
         "P3 Leave-one-material-out", "P4 Leave-one-geometry-out"]
piv = piv[order]
models = ["Ridge", "k-NN (k=5)", "SVR (RBF)", "MLP", "Decision Tree",
          "Random Forest", "Extra Trees", "Gradient Boosting", "HistGB"]
piv = piv.loc[models]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
w = 0.2
xpos = np.arange(len(models))
hatches = ["", "///", "...", "xxx"]
cols = ["#e8e8e8", "#b0b0b0", "#787878", "#303030"]
CAP = 2.6
for i, p in enumerate(order):
    vals = piv[p].values
    ax.bar(xpos + (i - 1.5) * w, np.minimum(vals, CAP), w, color=cols[i],
           edgecolor="#1a1a1a", lw=0.5, hatch=hatches[i],
           label=p.split(" ", 1)[1])
    for j, v in enumerate(vals):
        if v > CAP:
            ax.text(xpos[j] + (i - 1.5) * w, CAP + 0.04, f"{v:.1f}",
                    ha="center", fontsize=6, rotation=90)
ax.axhline(1.0, color="#1a1a1a", lw=0.9, ls="--")
ax.text(-0.48, 1.02, "train-mean baseline", fontsize=6.2, ha="left", va="bottom",
        bbox=dict(fc="white", ec="none", pad=0.8))
ax.set_xticks(xpos); ax.set_xticklabels(models, rotation=20, ha="right")
ax.set_ylabel("Error ratio")
ax.set_ylim(0, CAP + 0.55)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16),
          handlelength=1.6, columnspacing=1.0)
fig.savefig(f"{FIG}2_protocol_gradient.png"); fig.savefig(f"{FIG}2_protocol_gradient.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 3
p4 = e1[(e1.protocol.str.startswith("P4")) & (e1.block != "POOLED")]
H = p4.pivot(index="model", columns="block", values="ER").loc[models, GEOMS]
fig, ax = plt.subplots(figsize=(3.5, 3.2))
im = ax.imshow(np.clip(H.values, 0, 3.0), cmap="Greys", vmin=0.5, vmax=3.0, aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(GEOMS, rotation=25, ha="right")
ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v = H.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if v > 2.0 else "#1a1a1a")
cb = fig.colorbar(im, ax=ax, fraction=0.045)
cb.set_label("Error ratio", fontsize=7)
fig.savefig(f"{FIG}3_logo_heatmap.png"); fig.savefig(f"{FIG}3_logo_heatmap.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 4
e2 = pd.read_csv("/home/claude/shape/results_exp2.csv")
e2["kind"] = e2["kind"].fillna("matched")
mods = ["Extra Trees", "HistGB", "Ridge"]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=False)
for j, g in enumerate(GEOMS):
    ax = axes[j]
    data = [e2[(e2.kind == "matched") & (e2.block == g) & (e2.model == m)]["ER"].values
            for m in mods]
    bp = ax.boxplot(data, positions=range(len(mods)), widths=0.55, patch_artist=True,
                    medianprops=dict(color="#1a1a1a", lw=1.0),
                    boxprops=dict(facecolor="#dddddd", lw=0.6),
                    whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                    flierprops=dict(ms=2, mfc="#999999", mec="none"))
    for i, m in enumerate(mods):
        obs = e2[(e2.kind == "real") & (e2.block == g) & (e2.model == m)]["ER"].values[0]
        ax.plot(i, obs, marker="D", ms=5, color="#1a1a1a", zorder=5)
    ax.axhline(1.0, color="#888888", lw=0.8, ls="--")
    ax.set_xticks(range(len(mods))); ax.set_xticklabels(mods, rotation=20, ha="right")
    ax.set_title(g, loc="left")
    if j == 0:
        ax.set_ylabel("Error ratio")
axes[0].plot([], [], marker="D", ls="none", color="#1a1a1a", label="real geometry block")
axes[0].plot([], [], marker="s", ls="none", color="#dddddd", mec="#1a1a1a",
             label="study-matched null")
axes[0].legend(frameon=False, loc="upper left", fontsize=6.2)
fig.tight_layout()
fig.savefig(f"{FIG}4_null_control.png"); fig.savefig(f"{FIG}4_null_control.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 5
smd = pd.read_csv("/home/claude/shape/results_exp3_smd.csv")
auc = pd.read_csv("/home/claude/shape/results_exp3_auc.csv")
proj = np.load("/home/claude/shape/pca_proj.npy")
evr = np.load("/home/claude/shape/pca_evr.npy")
fig = plt.figure(figsize=(7.2, 2.6))
gs = gridspec.GridSpec(1, 3, width_ratios=[1.2, 0.62, 1.15], wspace=0.5)

ax = fig.add_subplot(gs[0])
M = smd.pivot(index="feature", columns="geometry", values="smd")[GEOMS]
im = ax.imshow(np.abs(M.values), cmap="Greys", vmin=0, vmax=1.2, aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(GEOMS, rotation=25, ha="right")
ax.set_yticks(range(M.shape[0]))
ax.set_yticklabels([c.replace(" (mm)", "").replace(" (W)", "").replace(" (mm/s)", "")
                    for c in M.index])
for i in range(M.shape[0]):
    for j in range(3):
        v = M.values[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6,
                color="white" if abs(v) > 0.75 else "#1a1a1a")
ax.set_title("(a) Standardised mean difference", loc="left", fontsize=7.5)

ax = fig.add_subplot(gs[1])
a = auc.set_index("geometry").loc[GEOMS, "domain_AUC"]
ax.barh(range(3), a.values, color="#7a7a7a", edgecolor="#1a1a1a", lw=0.6)
ax.set_yticks(range(3)); ax.set_yticklabels([])
ax.set_xlim(0.5, 1.02); ax.axvline(0.5, color="#1a1a1a", lw=0.7)
ax.set_xlabel("Domain-classifier AUC")
for i, v in enumerate(a.values):
    ax.text(0.515, i + 0.30, GEOMS[i], va="center", ha="left", fontsize=6.0, color="white")
    ax.text(v - 0.015, i, f"{v:.3f}", va="center", ha="right", fontsize=6.5, color="white")
ax.set_title("(b) Separability", loc="left", fontsize=7.5)

ax = fig.add_subplot(gs[2])
for i, g in enumerate(GEOMS):
    m = geom == g
    ax.scatter(proj[m, 0], proj[m, 1], s=6, alpha=0.5, color=GREY[i],
               edgecolors="none", label=g)
ax.set_xlabel(f"PC1 ({evr[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({evr[1]*100:.0f}%)")
ax.set_title("(c) Process-parameter space", loc="left", fontsize=7.5)
ax.legend(frameon=False, fontsize=6.2, markerscale=1.6)
fig.savefig(f"{FIG}5_shift.png"); fig.savefig(f"{FIG}5_shift.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 6
e4 = pd.read_csv("/home/claude/shape/results_exp4_feat.csv")
sub = e4[e4.protocol == "LOGO"]
P = sub.pivot_table(index="model", columns="features", values="ER")
P = P[["base", "phys_geom", "phys_all"]]
fig, ax = plt.subplots(figsize=(4.6, 2.7))
xp = np.arange(len(P))
w = 0.26
labs = ["Raw settings", "+ dimensionless", "+ energy-normalised"]
for i, c in enumerate(P.columns):
    ax.bar(xp + (i - 1) * w, P[c].values, w, color=cols[i * 1 + 1],
           edgecolor="#1a1a1a", lw=0.5, label=labs[i])
ax.axhline(1.0, color="#1a1a1a", ls="--", lw=0.9)
ax.set_xticks(xp); ax.set_xticklabels(P.index, rotation=20, ha="right")
ax.set_ylabel("Error ratio, LOGO mean")
ax.legend(frameon=False, fontsize=6.5)
fig.savefig(f"{FIG}6_features.png"); fig.savefig(f"{FIG}6_features.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 7
sh = pd.read_csv("/home/claude/shape/results_exp4_shot.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=False)
for j, g in enumerate(GEOMS):
    ax = axes[j]
    for i, m in enumerate(["Extra Trees", "HistGB", "Ridge"]):
        for st, ls in [("augment", "-"), ("recalibrate", "--")]:
            d = (sh[(sh.block == g) & (sh.model == m) & (sh.strategy == st)]
                 .groupby("k")["ER"].mean())
            ax.plot(d.index, d.values, ls, color=GREY[i], lw=1.1,
                    marker="o" if st == "augment" else "^", ms=3)
    ax.axhline(1.0, color="#888888", lw=0.8, ls=":")
    ax.set_xlabel("Labelled target-geometry coupons, k")
    ax.set_title(g, loc="left")
    if j == 0:
        ax.set_ylabel("Error ratio")
h = [plt.Line2D([], [], color=GREY[i], lw=1.1) for i in range(3)]
h += [plt.Line2D([], [], color="#1a1a1a", ls="-", marker="o", ms=3),
      plt.Line2D([], [], color="#1a1a1a", ls="--", marker="^", ms=3)]
axes[2].legend(h, ["Extra Trees", "HistGB", "Ridge", "augment", "recalibrate"],
               frameon=False, fontsize=6.0, ncol=2)
fig.tight_layout()
fig.savefig(f"{FIG}7_fewshot.png"); fig.savefig(f"{FIG}7_fewshot.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 8
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
for j, g in enumerate(GEOMS):
    ax = axes[j]
    arr = np.load(f"/home/claude/shape/pred_Extra_Trees_{g.replace(' ','_')}.npy")
    yt, yp = arr[0], arr[1]
    ax.scatter(yt, yp, s=7, alpha=0.45, color="#4a4a4a", edgecolors="none")
    lo, hi = 60, 101
    ax.plot([lo, hi], [lo, hi], color="#1a1a1a", lw=0.9)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Measured RD (%)")
    if j == 0:
        ax.set_ylabel("Predicted RD (%)")
    rmse = np.sqrt(np.mean((yt - yp) ** 2))
    ax.set_title(f"{g}: RMSE {rmse:.2f}", loc="left")
fig.tight_layout()
fig.savefig(f"{FIG}8_parity.png"); fig.savefig(f"{FIG}8_parity.pdf"); plt.close(fig)
print("figures written")
