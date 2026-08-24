"""Paper P3: Distribution-aware conformal prediction intervals for LPBF
relative-density surrogates, and their use as a three-way qualification gate.
Real analyses on the Barrionuevo corpus. Seed 20260821.

Protocols (all evaluated on STUDY-GROUPED held-out folds = deployment regime):
  C1 random-split conformal: calibration set drawn randomly from training pool
     (the standard textbook recipe; leaks campaign structure).
  C2 group-split conformal: calibration set = whole held-out STUDIES from the
     training pool (exchangeable with a new campaign).
  Both: absolute-residual split conformal, target coverage 90%.

Outputs:
  p3_coverage.csv  per-fold coverage + mean width, both recipes, ET + HistGB + Ridge
  p3_peralloy.csv  per-alloy conditional coverage under C2
  p3_gate.csv      three-way accept/inspect/reject gate at RD >= 99% threshold
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, "/home/claude/shape")
import prep, models
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

SEED = 20260821
df = prep.load(); phys = prep.add_physics(df)
X = pd.get_dummies(
    pd.concat([df[prep.BASE_NUM], df[["Atmosphere", "Density Measurement Method"]]], axis=1),
    columns=["Atmosphere", "Density Measurement Method"], dtype=float)
X = pd.concat([X, phys], axis=1).replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median(numeric_only=True)).values
y = df["RD"].values; study = df["Study"].values; alloy = df["Material"].values
ZOO = models.zoo(); ALPHA = 0.10; THR = 99.0
MODELS = ["Extra Trees", "HistGB", "Ridge"]

def qhat(scores, alpha):
    n = len(scores)
    q = np.ceil((n + 1) * (1 - alpha)) / n
    return float(np.quantile(scores, min(q, 1.0), method="higher"))

gkf = GroupKFold(n_splits=5)
rows, rows_alloy, rows_gate = [], [], []
rng = np.random.default_rng(SEED)
for fold, (tr, te) in enumerate(gkf.split(X, y, groups=study)):
    tr_st = study[tr]
    uniq = np.unique(tr_st)
    for mn in MODELS:
        # ----- C1 random calibration split (20% of rows) -----
        r = np.random.default_rng(SEED + fold)
        perm = r.permutation(len(tr)); ncal = int(0.2 * len(tr))
        cal, fit = tr[perm[:ncal]], tr[perm[ncal:]]
        est = clone(ZOO[mn]); est.fit(X[fit], y[fit])
        q1 = qhat(np.abs(y[cal] - est.predict(X[cal])), ALPHA)
        p1 = est.predict(X[te])
        cov1 = float(np.mean(np.abs(y[te] - p1) <= q1))
        # ----- C2 group calibration split (20% of studies) -----
        r2 = np.random.default_rng(SEED + 100 + fold)
        cal_st = set(r2.choice(uniq, size=max(2, int(0.2 * len(uniq))), replace=False))
        calg = tr[np.isin(tr_st, list(cal_st))]
        fitg = tr[~np.isin(tr_st, list(cal_st))]
        estg = clone(ZOO[mn]); estg.fit(X[fitg], y[fitg])
        q2 = qhat(np.abs(y[calg] - estg.predict(X[calg])), ALPHA)
        p2 = estg.predict(X[te])
        cov2 = float(np.mean(np.abs(y[te] - p2) <= q2))
        rows.append(dict(fold=fold, model=mn, recipe="random-cal", qhat=q1,
                         coverage=cov1, width=2 * q1, n_te=len(te)))
        rows.append(dict(fold=fold, model=mn, recipe="group-cal", qhat=q2,
                         coverage=cov2, width=2 * q2, n_te=len(te)))
        # per-alloy conditional coverage under C2
        for a in np.unique(alloy[te]):
            m = alloy[te] == a
            if m.sum() >= 10:
                rows_alloy.append(dict(fold=fold, model=mn, alloy=a, n=int(m.sum()),
                    coverage=float(np.mean(np.abs(y[te][m] - p2[m]) <= q2))))
        # ----- three-way gate at RD >= THR, using C2 intervals -----
        lo, hi = p2 - q2, p2 + q2
        accept = lo >= THR
        reject = hi < THR
        inspect = ~(accept | reject)
        truth = y[te] >= THR
        rows_gate.append(dict(fold=fold, model=mn,
            frac_accept=float(accept.mean()), frac_reject=float(reject.mean()),
            frac_inspect=float(inspect.mean()),
            false_accept=float(np.mean(~truth[accept])) if accept.any() else np.nan,
            false_reject=float(np.mean(truth[reject])) if reject.any() else np.nan,
            # comparison: naive point-estimate gate
            pt_accept=float((p2 >= THR).mean()),
            pt_false_accept=float(np.mean(~truth[p2 >= THR])) if (p2 >= THR).any() else np.nan))
pd.DataFrame(rows).to_csv("p3_coverage.csv", index=False)
pd.DataFrame(rows_alloy).to_csv("p3_peralloy.csv", index=False)
pd.DataFrame(rows_gate).to_csv("p3_gate.csv", index=False)
c = pd.DataFrame(rows).groupby(["model", "recipe"])[["coverage", "width"]].mean().round(3)
print(c)
print(pd.DataFrame(rows_gate).groupby("model")[["frac_accept","frac_inspect","false_accept","pt_false_accept"]].mean().round(3))
print("DONE P3")
