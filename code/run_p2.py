"""Paper P2: Qualification-evidence reuse across alloy families.
Real analyses on the Barrionuevo corpus. Seed 20260821.
A) Leave-one-alloy-out (train on 5 alloys, test on 6th), 5 models.
B) Pairwise alloy->alloy transfer matrix (Extra Trees).
C) Few-shot recovery per alloy: augment vs affine recalibration, k in {0,5,10,20,40}.
Positive-valued metrics only (RMSE, ER vs train-mean)."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, "/home/claude/shape")
import prep, models
from sklearn.preprocessing import StandardScaler

SEED = 20260821
rng = np.random.default_rng(SEED)

df = prep.load()
phys = prep.add_physics(df)
X_base = pd.get_dummies(
    pd.concat([df[prep.BASE_NUM], df[["Atmosphere", "Density Measurement Method"]]], axis=1),
    columns=["Atmosphere", "Density Measurement Method"], dtype=float)
X_full = pd.concat([X_base, phys], axis=1).replace([np.inf, -np.inf], np.nan)
X_full = X_full.fillna(X_full.median(numeric_only=True))
y = df["RD"].values
alloy = df["Material"].values
study = df["Study"].values
alloys = [a for a, n in pd.Series(alloy).value_counts().items()]
print("alloys:", {a: int((alloy == a).sum()) for a in alloys})

ZOO = models.zoo()
KEEP = ["Ridge", "SVR (RBF)", "Random Forest", "Extra Trees", "HistGB"]

def er_eval(model_name, tr, te):
    m = ZOO[model_name]
    from sklearn.base import clone
    est = clone(m)
    est.fit(X_full.values[tr], y[tr])
    pred = est.predict(X_full.values[te])
    rmse = float(np.sqrt(np.mean((y[te] - pred) ** 2)))
    base = float(np.sqrt(np.mean((y[te] - y[tr].mean()) ** 2)))
    return rmse, rmse / base, float(np.mean(pred - y[te])), pred

# ---------- A: leave-one-alloy-out ----------
rowsA = []
for a in alloys:
    te = np.where(alloy == a)[0]
    tr = np.where(alloy != a)[0]
    n_st = len(set(study[te]))
    for mn in KEEP:
        rmse, er, bias, _ = er_eval(mn, tr, te)
        rowsA.append(dict(alloy=a, n=len(te), studies=n_st, model=mn,
                          RMSE=rmse, ER=er, Bias=bias))
pd.DataFrame(rowsA).to_csv("p2_lomo.csv", index=False)
print(pd.DataFrame(rowsA).pivot(index="model", columns="alloy", values="ER").round(2))

# ---------- B: pairwise transfer matrix, Extra Trees ----------
rowsB = []
for src in alloys:
    for dst in alloys:
        if src == dst:
            continue
        tr = np.where(alloy == src)[0]
        te = np.where(alloy == dst)[0]
        rmse, er, bias, _ = er_eval("Extra Trees", tr, te)
        rowsB.append(dict(source=src, target=dst, n_src=len(tr), n_dst=len(te),
                          RMSE=rmse, ER=er, Bias=bias))
pd.DataFrame(rowsB).to_csv("p2_pairwise.csv", index=False)
print(pd.DataFrame(rowsB).pivot(index="source", columns="target", values="ER").round(2))

# ---------- C: few-shot per alloy, ET + Ridge ----------
rowsC = []
DRAWS = 8
for a in alloys:
    te_all = np.where(alloy == a)[0]
    tr = np.where(alloy != a)[0]
    if len(te_all) < 60:
        continue
    for mn in ["Extra Trees", "Ridge"]:
        from sklearn.base import clone
        src_est = clone(ZOO[mn]); src_est.fit(X_full.values[tr], y[tr])
        src_pred_all = src_est.predict(X_full.values[te_all])
        for k in [0, 5, 10, 20, 40]:
            for d in range(DRAWS if k > 0 else 1):
                r = np.random.default_rng(SEED + 1000 * d + k)
                if k == 0:
                    hold = te_all; sup = np.array([], dtype=int)
                else:
                    sup_idx = r.choice(len(te_all), size=k, replace=False)
                    sup = te_all[sup_idx]
                    hold = np.delete(te_all, sup_idx)
                base = float(np.sqrt(np.mean((y[hold] - y[tr].mean()) ** 2)))
                # augment
                if k == 0:
                    pa = src_est.predict(X_full.values[hold])
                else:
                    aug = clone(ZOO[mn]); aug.fit(X_full.values[np.r_[tr, sup]], y[np.r_[tr, sup]])
                    pa = aug.predict(X_full.values[hold])
                ra = float(np.sqrt(np.mean((y[hold] - pa) ** 2)))
                rowsC.append(dict(alloy=a, model=mn, strategy="augment", k=k, draw=d, ER=ra / base))
                # recalibrate
                if k == 0:
                    pr = src_est.predict(X_full.values[hold])
                elif k >= 2:
                    ps = src_est.predict(X_full.values[sup])
                    A_ = np.vstack([ps, np.ones_like(ps)]).T
                    coef, *_ = np.linalg.lstsq(A_, y[sup], rcond=None)
                    pr = coef[0] * src_est.predict(X_full.values[hold]) + coef[1]
                rr = float(np.sqrt(np.mean((y[hold] - pr) ** 2)))
                rowsC.append(dict(alloy=a, model=mn, strategy="recalibrate", k=k, draw=d, ER=rr / base))
pd.DataFrame(rowsC).to_csv("p2_fewshot.csv", index=False)
g = pd.DataFrame(rowsC).groupby(["alloy", "model", "strategy", "k"])["ER"].mean().round(3)
print(g.unstack("k"))
print("DONE P2")
