"""
Regenerates the offset-fraction transfer-lever rule (Table 1, Fig. 2, and
the statistics in Section 3.1-3.2) of:

  "Offset-dominated versus structure-dominated domain shift determines
  whether recalibration or retraining wins: a pre-transfer diagnostic
  validated across geometry, alloy, and machine in laser powder bed fusion"

Reads results/unify.csv (20 transfer cases across geometry, alloy, and
machine axes, each with offset fraction phi and the recalibration/
augmentation gain at k=5 coupons) and reproduces every number quoted in
the paper. Seed 20260821 throughout the underlying case-generation scripts
in code/.
"""
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import numpy as np

u = pd.read_csv("results/unify.csv")

rho, p_naive = spearmanr(u.offset_frac, u.rec_minus_aug)
r, p_pearson = pearsonr(u.offset_frac, u.rec_minus_aug)
print(f"n cases: {len(u)}")
print(f"Spearman rho = {rho:.3f}, naive p = {p_naive:.3f}")
print(f"Pearson r = {r:.3f}, p = {p_pearson:.3f}")

hi = u[u.offset_frac > 0.3]
lo = u[u.offset_frac <= 0.3]
correct = int((hi.rec_minus_aug > 0).sum()) + int((lo.rec_minus_aug < 0).sum())
print(f"Rule accuracy at phi=0.3: {correct}/{len(u)}")

# cluster-aware (within-axis) permutation test, 20000 draws, seed 20260821
rng = np.random.default_rng(20260821)
B = 20000
obs = rho
count = 0
for _ in range(B):
    perm = u.copy()
    for ax, idx in u.groupby("axis").groups.items():
        vals = u.loc[idx, "offset_frac"].values.copy()
        rng.shuffle(vals)
        perm.loc[idx, "offset_frac"] = vals
    if spearmanr(perm.offset_frac, perm.rec_minus_aug).correlation >= obs:
        count += 1
print(f"Within-axis permutation p = {(count+1)/(B+1):.4f}")

# rule-accuracy permutation test
count = 0
for _ in range(B):
    y = u.rec_minus_aug.values.copy()
    rng.shuffle(y)
    t = u.copy()
    t["rec_minus_aug"] = y
    hi2 = t[t.offset_frac > 0.3]
    lo2 = t[t.offset_frac <= 0.3]
    acc = int((hi2.rec_minus_aug > 0).sum()) + int((lo2.rec_minus_aug < 0).sum())
    if acc >= correct:
        count += 1
print(f"Rule-accuracy permutation p (>= {correct}/20) = {(count+1)/(B+1):.4f}")
