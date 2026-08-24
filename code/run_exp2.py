"""Experiment 2, staged by geometry. Usage: python3 run_exp2.py <geometry index>

Geometry is nested within study, so holding out a geometry also removes the
studies that reported it. This control builds pseudo-geometries from random
whole-study sets matched on sample count and measures the same held-out error,
giving a null distribution against which the real geometry block is compared.
"""
import sys, os, warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
sys.path.insert(0, "/home/claude/shape")
from prep import build, GEOMS
from models import zoo, metrics, SEED

warnings.filterwarnings("ignore")
OUT = "/home/claude/shape/results_exp2.csv"
gi = int(sys.argv[1])
N_DRAW = 60
MODELS = ["Extra Trees", "HistGB", "Ridge"]

X, y, study, geom, mat, df = build("base")
Xv = X.values
Z = {k: v for k, v in zoo().items() if k in MODELS}
studies = pd.unique(study)
size_of = {s: int((study == s).sum()) for s in studies}

g = GEOMS[gi]
rows = []
# real block
for name, mdl in Z.items():
    tr = np.where(geom != g)[0]; te = np.where(geom == g)[0]
    m = clone(mdl); m.fit(Xv[tr], y[tr])
    rows.append(dict(kind="real", model=name, block=g, draw=-1,
                     **metrics(y[te], m.predict(Xv[te]), y[tr])))

tgt = int((geom == g).sum())
rng = np.random.RandomState(SEED + gi)
masks = []
for d in range(N_DRAW):
    order = rng.permutation(studies)
    pick, tot = [], 0
    for s in order:
        if tot >= tgt:
            break
        pick.append(s); tot += size_of[s]
    mask = np.isin(study, pick)
    if mask.sum() >= 20 and (~mask).sum() >= 200:
        masks.append(mask)

for name, mdl in Z.items():
    for d, mask in enumerate(masks):
        tr = np.where(~mask)[0]; te = np.where(mask)[0]
        m = clone(mdl); m.fit(Xv[tr], y[tr])
        rows.append(dict(kind="null", model=name, block=g, draw=d,
                         **metrics(y[te], m.predict(Xv[te]), y[tr])))

COLS = ["kind", "model", "block", "draw", "RMSE", "MAE", "MedAE", "ER",
        "Base_RMSE", "Within1", "Bias", "n"]
d = pd.DataFrame(rows).reindex(columns=COLS)
d.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
print(g, "done,", len(d), "rows,", len(masks), "null draws")
