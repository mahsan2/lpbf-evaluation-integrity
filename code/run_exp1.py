"""Stage runner for Experiment 1. Usage: python3 run_exp1.py <stage>"""
import sys, os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.base import clone
sys.path.insert(0, "/home/claude/shape")
from prep import build, GEOMS
from models import zoo, metrics, SEED

warnings.filterwarnings("ignore")
OUT = "/home/claude/shape/results_exp1.csv"
stage = sys.argv[1]

X, y, study, geom, mat, df = build("base")
Xv = X.values
rows = []


def pooled(accum, protocol, name):
    w = np.array([a["n"] for a in accum], float)
    return dict(protocol=protocol, model=name, rep=0, block="POOLED",
                RMSE=float(np.sqrt(np.sum(w * np.array([a["RMSE"] ** 2 for a in accum])) / w.sum())),
                MAE=float(np.sum(w * np.array([a["MAE"] for a in accum])) / w.sum()),
                MedAE=float(np.nan),
                ER=float(np.sum(w * np.array([a["ER"] for a in accum])) / w.sum()),
                Base_RMSE=float(np.nan),
                Within1=float(np.sum(w * np.array([a["Within1"] for a in accum])) / w.sum()),
                Bias=float(np.sum(w * np.array([a["Bias"] for a in accum])) / w.sum()),
                n=int(w.sum()))


if stage.startswith("p1"):
    rep = int(stage[2:])
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED + rep)
    for name, mdl in zoo().items():
        pr = np.zeros(len(y))
        for tr, te in kf.split(Xv):
            m = clone(mdl); m.fit(Xv[tr], y[tr]); pr[te] = m.predict(Xv[te])
        rows.append(dict(protocol="P1 Random 5-fold", model=name, rep=rep, block="all",
                         **metrics(y, pr, y)))

elif stage.startswith("p2"):
    rep = int(stage[2:])
    studies = pd.unique(study)
    rng = np.random.RandomState(SEED + rep)
    perm = rng.permutation(len(studies))
    fmap = {s: perm[i] % 5 for i, s in enumerate(studies)}
    fold = np.array([fmap[s] for s in study])
    for name, mdl in zoo().items():
        pr = np.zeros(len(y))
        for f in range(5):
            tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
            m = clone(mdl); m.fit(Xv[tr], y[tr]); pr[te] = m.predict(Xv[te])
        rows.append(dict(protocol="P2 Study-grouped 5-fold", model=name, rep=rep, block="all",
                         **metrics(y, pr, y)))

elif stage == "p3":
    for name, mdl in zoo().items():
        accum = []
        for mt in pd.unique(mat):
            tr = np.where(mat != mt)[0]; te = np.where(mat == mt)[0]
            m = clone(mdl); m.fit(Xv[tr], y[tr])
            r = metrics(y[te], m.predict(Xv[te]), y[tr]); r["block"] = mt
            accum.append(r)
            rows.append(dict(protocol="P3 Leave-one-material-out", model=name, rep=0, **r))
        rows.append(pooled(accum, "P3 Leave-one-material-out", name))

elif stage == "p4":
    for name, mdl in zoo().items():
        accum = []
        for g in GEOMS:
            tr = np.where(geom != g)[0]; te = np.where(geom == g)[0]
            m = clone(mdl); m.fit(Xv[tr], y[tr])
            pred = m.predict(Xv[te])
            r = metrics(y[te], pred, y[tr]); r["block"] = g
            accum.append(r)
            rows.append(dict(protocol="P4 Leave-one-geometry-out", model=name, rep=0, **r))
            np.save(f"/home/claude/shape/pred_{name.replace(' ','_').replace('(','').replace(')','')}_{g.replace(' ','_')}.npy",
                    np.vstack([y[te], pred]))
        rows.append(pooled(accum, "P4 Leave-one-geometry-out", name))

COLS = ["protocol","model","rep","block","RMSE","MAE","MedAE","ER","Base_RMSE","Within1","Bias","n"]
d = pd.DataFrame(rows).reindex(columns=COLS)
hdr = not os.path.exists(OUT)
d.to_csv(OUT, mode="a", header=hdr, index=False)
print(stage, "done,", len(d), "rows")
