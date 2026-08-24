"""Experiment 4. Recovery under leave-one-geometry-out.

Two levers are tested. (a) Feature representation: raw process settings versus
added dimensionless descriptors versus descriptors plus material-normalised
energy terms. (b) Target-block supervision: k labelled samples drawn from the
held-out geometry, used either to augment the training set or to fit an affine
recalibration of the source model's predictions.

Usage: python3 run_exp4.py feat | shot <geometry index>
"""
import sys, os, warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
sys.path.insert(0, "/home/claude/shape")
from prep import build, GEOMS
from models import zoo, metrics, SEED

warnings.filterwarnings("ignore")
mode = sys.argv[1]
MODELS = ["Extra Trees", "HistGB", "Ridge", "Random Forest", "SVR (RBF)"]

if mode == "feat":
    OUT = "/home/claude/shape/results_exp4_feat.csv"
    rows = []
    for fs in ["base", "phys_geom", "phys_all"]:
        X, y, study, geom, mat, df = build(fs)
        Xv = X.values
        Z = {k: v for k, v in zoo().items() if k in MODELS}
        for name, mdl in Z.items():
            for g in GEOMS:
                tr = np.where(geom != g)[0]; te = np.where(geom == g)[0]
                m = clone(mdl); m.fit(Xv[tr], y[tr])
                rows.append(dict(features=fs, model=name, block=g, protocol="LOGO",
                                 **metrics(y[te], m.predict(Xv[te]), y[tr])))
            # study-grouped reference
            studies = pd.unique(study)
            rng = np.random.RandomState(SEED)
            perm = rng.permutation(len(studies))
            fmap = {s: perm[i] % 5 for i, s in enumerate(studies)}
            fold = np.array([fmap[s] for s in study])
            pr = np.zeros(len(y))
            for f in range(5):
                tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
                m = clone(mdl); m.fit(Xv[tr], y[tr]); pr[te] = m.predict(Xv[te])
            rows.append(dict(features=fs, model=name, block="all", protocol="Study-grouped",
                             **metrics(y, pr, y)))
    COLS = ["features", "model", "block", "protocol", "RMSE", "MAE", "MedAE", "ER",
            "Base_RMSE", "Within1", "Bias", "n"]
    pd.DataFrame(rows).reindex(columns=COLS).to_csv(OUT, index=False)
    print("feat done")

elif mode == "shot":
    gi = int(sys.argv[2])
    OUT = "/home/claude/shape/results_exp4_shot.csv"
    X, y, study, geom, mat, df = build("phys_geom")
    Xv = X.values
    g = GEOMS[gi]
    src = np.where(geom != g)[0]
    tgt = np.where(geom == g)[0]
    Z = {k: v for k, v in zoo().items() if k in ["Extra Trees", "HistGB", "Ridge"]}
    KS = [0, 5, 10, 20, 40, 80]
    REP = 8
    rows = []
    for name, mdl in Z.items():
        base_model = clone(mdl); base_model.fit(Xv[src], y[src])
        for k in KS:
            for r in range(REP):
                rng = np.random.RandomState(SEED + 1000 * k + r)
                if k == 0:
                    hold = tgt
                    p_aug = base_model.predict(Xv[hold])
                    p_cal = p_aug
                else:
                    shot = rng.choice(tgt, size=k, replace=False)
                    hold = np.setdiff1d(tgt, shot)
                    tr = np.concatenate([src, shot])
                    m = clone(mdl); m.fit(Xv[tr], y[tr])
                    p_aug = m.predict(Xv[hold])
                    # affine recalibration of the source-only model on the k shots
                    ps = base_model.predict(Xv[shot])
                    A = np.vstack([ps, np.ones_like(ps)]).T
                    coef, *_ = np.linalg.lstsq(A, y[shot], rcond=None)
                    p0 = base_model.predict(Xv[hold])
                    p_cal = coef[0] * p0 + coef[1]
                rows.append(dict(model=name, block=g, k=k, rep=r, strategy="augment",
                                 **metrics(y[hold], p_aug, y[src])))
                rows.append(dict(model=name, block=g, k=k, rep=r, strategy="recalibrate",
                                 **metrics(y[hold], p_cal, y[src])))
    COLS = ["model", "block", "k", "rep", "strategy", "RMSE", "MAE", "MedAE", "ER",
            "Base_RMSE", "Within1", "Bias", "n"]
    d = pd.DataFrame(rows).reindex(columns=COLS)
    d.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(g, "shot done,", len(d))
