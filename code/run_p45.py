"""P4: density measurement method as a metrology confound in learned surrogates.
P5: marginal value of another campaign (rows-vs-studies scaling).
Seed 20260821. Real data only."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, "/home/claude/shape")
import prep, models
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

SEED = 20260821
df = prep.load(); phys = prep.add_physics(df)
y = df["RD"].values; study = df["Study"].values
meth = df["Density Measurement Method"].astype(str).str.strip().values
alloy = df["Material"].values
ZOO = models.zoo()

def make_X(with_method=True):
    cats = ["Atmosphere", "Density Measurement Method"] if with_method else ["Atmosphere"]
    X = pd.get_dummies(pd.concat([df[prep.BASE_NUM], df[cats]], axis=1),
                       columns=cats, dtype=float)
    X = pd.concat([X, phys], axis=1).replace([np.inf, -np.inf], np.nan)
    return X.fillna(X.median(numeric_only=True)).values

# ---------------- P4 ----------------
print("== P4: method inventory ==")
inv = (pd.DataFrame(dict(m=meth, RD=y, st=study, al=alloy))
       .groupby("m").agg(n=("RD","size"), studies=("st","nunique"),
                         mean=("RD","mean"), sd=("RD","std"), med=("RD","median")).round(2)
       .sort_values("n", ascending=False))
print(inv)
inv.to_csv("p4_inventory.csv")

# alloy-stratified method offsets (only cells with >=15 obs in both methods)
top2 = inv.index[:2].tolist()
rows=[]
for a in np.unique(alloy):
    for m1 in top2:
        s1 = y[(alloy==a)&(meth==m1)]
        if len(s1)>=15:
            rows.append(dict(alloy=a, method=m1, n=len(s1),
                             mean=round(float(s1.mean()),2), sd=round(float(s1.std()),2)))
pd.DataFrame(rows).to_csv("p4_alloy_method.csv", index=False)
print(pd.DataFrame(rows))

# E1: study-grouped CV with vs without the method feature, ET + HistGB + Ridge
gkf = GroupKFold(n_splits=5)
r1=[]
for wm in [True, False]:
    X = make_X(wm)
    for mn in ["Extra Trees","HistGB","Ridge"]:
        ers=[]; rmses=[]
        for tr,te in gkf.split(X,y,groups=study):
            est=clone(ZOO[mn]); est.fit(X[tr],y[tr]); p=est.predict(X[te])
            rmse=float(np.sqrt(np.mean((y[te]-p)**2)))
            base=float(np.sqrt(np.mean((y[te]-y[tr].mean())**2)))
            rmses.append(rmse); ers.append(rmse/base)
        r1.append(dict(method_feature=wm, model=mn,
                       RMSE=round(np.mean(rmses),2), ER=round(np.mean(ers),3)))
pd.DataFrame(r1).to_csv("p4_feature_ablation.csv", index=False)
print(pd.DataFrame(r1))

# E2: leave-one-method-out (train on other methods, test on held-out method), top methods
r2=[]
X = make_X(False)   # method feature must be excluded here
for m1 in inv.index[inv.n>=80]:
    te=np.where(meth==m1)[0]; tr=np.where(meth!=m1)[0]
    n_st=len(set(study[te]))
    for mn in ["Extra Trees","HistGB","Ridge"]:
        est=clone(ZOO[mn]); est.fit(X[tr],y[tr]); p=est.predict(X[te])
        rmse=float(np.sqrt(np.mean((y[te]-p)**2)))
        base=float(np.sqrt(np.mean((y[te]-y[tr].mean())**2)))
        r2.append(dict(held_out=m1, n=len(te), studies=n_st, model=mn,
                       RMSE=round(rmse,2), ER=round(rmse/base,3),
                       Bias=round(float(np.mean(p-y[te])),2)))
pd.DataFrame(r2).to_csv("p4_lomo_method.csv", index=False)
print(pd.DataFrame(r2))

# ---------------- P5 ----------------
print("== P5: scaling ==")
X = make_X(True)
rng = np.random.default_rng(SEED)
studies_all = np.unique(study)
te_st = set(rng.choice(studies_all, size=17, replace=False))   # fixed 20% test campaigns
te = np.where(np.isin(study, list(te_st)))[0]
pool = np.where(~np.isin(study, list(te_st)))[0]
pool_st = np.unique(study[pool])
base_te = None
r5=[]
SIZES=[100,200,400,600,900,1200]
for mode in ["rows","studies"]:
    for seed_i in range(5):
        r = np.random.default_rng(SEED+seed_i)
        if mode=="rows":
            perm=r.permutation(pool)
        else:
            st_perm=r.permutation(pool_st)
        for target_n in SIZES:
            if mode=="rows":
                tr=perm[:target_n]
            else:
                acc=[]; k=0
                while len(acc)<target_n and k<len(st_perm):
                    acc.extend(pool[study[pool]==st_perm[k]].tolist()); k+=1
                tr=np.array(acc[:max(target_n,len(acc))])  # whole studies, allow slight overshoot
                tr=np.array(acc)
                if len(tr)<target_n*0.8: continue
            n_st=len(set(study[tr]))
            for mn in ["Extra Trees","HistGB"]:
                est=clone(ZOO[mn]); est.fit(X[tr],y[tr]); p=est.predict(X[te])
                rmse=float(np.sqrt(np.mean((y[te]-p)**2)))
                base=float(np.sqrt(np.mean((y[te]-y[tr].mean())**2)))
                r5.append(dict(mode=mode, seed=seed_i, target_n=target_n,
                               n=len(tr), n_studies=n_st, model=mn,
                               RMSE=rmse, ER=rmse/base))
d5=pd.DataFrame(r5); d5.to_csv("p5_scaling.csv", index=False)
g=d5.groupby(["model","mode","target_n"])[["n","n_studies","RMSE","ER"]].mean().round(3)
print(g)
print("DONE")
