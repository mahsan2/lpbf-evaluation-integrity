"""Experiment 3. Quantify how far each geometry block sits from the rest of the corpus."""
import sys, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from scipy import stats
sys.path.insert(0, "/home/claude/shape")
from prep import build, GEOMS, BASE_NUM
from models import SEED

warnings.filterwarnings("ignore")
X, y, study, geom, mat, df = build("base")

# --- label shift -----------------------------------------------------------
lab = []
for g in GEOMS:
    v = y[geom == g]
    o = y[geom != g]
    ks = stats.ks_2samp(v, o)
    lab.append(dict(geometry=g, n=len(v), mean=v.mean(), sd=v.std(ddof=1),
                    p05=np.percentile(v, 5), median=np.median(v),
                    p95=np.percentile(v, 95), min=v.min(), max=v.max(),
                    KS_D=ks.statistic, KS_p=ks.pvalue,
                    n_studies=len(pd.unique(study[geom == g]))))
L = pd.DataFrame(lab)
L.to_csv("/home/claude/shape/results_exp3_label.csv", index=False)
print("LABEL SHIFT\n", L.round(3).to_string(index=False))

# --- covariate shift: standardised mean difference per feature -------------
smd = []
for g in GEOMS:
    a = X[geom == g]; b = X[geom != g]
    for c in BASE_NUM:
        s = np.sqrt((a[c].var(ddof=1) + b[c].var(ddof=1)) / 2)
        d = (a[c].mean() - b[c].mean()) / s if s > 0 else 0.0
        smd.append(dict(geometry=g, feature=c, smd=d,
                        mean_in=a[c].mean(), mean_out=b[c].mean()))
S = pd.DataFrame(smd)
S.to_csv("/home/claude/shape/results_exp3_smd.csv", index=False)
print("\nSMD\n", S.pivot(index="feature", columns="geometry", values="smd").round(2).to_string())

# --- domain classifier AUC (separability of the block) ---------------------
auc = []
for g in GEOMS:
    z = (geom == g).astype(int)
    clf = Pipeline([("sc", StandardScaler()),
                    ("m", LogisticRegression(max_iter=3000, C=1.0))])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    p = cross_val_predict(clf, X.values, z, cv=cv, method="predict_proba")[:, 1]
    auc.append(dict(geometry=g, domain_AUC=roc_auc_score(z, p)))
A = pd.DataFrame(auc)
A.to_csv("/home/claude/shape/results_exp3_auc.csv", index=False)
print("\nDOMAIN AUC\n", A.round(3).to_string(index=False))

# --- support overlap: fraction of target points inside training hull proxy --
from sklearn.neighbors import NearestNeighbors
ov = []
sc = StandardScaler().fit(X.values)
Z = sc.transform(X.values)
for g in GEOMS:
    ti = np.where(geom == g)[0]; si = np.where(geom != g)[0]
    nn = NearestNeighbors(n_neighbors=1).fit(Z[si])
    d_t, _ = nn.kneighbors(Z[ti])
    nn2 = NearestNeighbors(n_neighbors=2).fit(Z[si])
    d_s, _ = nn2.kneighbors(Z[si])
    thr = np.percentile(d_s[:, 1], 95)
    ov.append(dict(geometry=g, median_nn_dist=float(np.median(d_t)),
                   p95_source_nn=float(thr),
                   frac_outside=float(np.mean(d_t[:, 0] > thr))))
O = pd.DataFrame(ov)
O.to_csv("/home/claude/shape/results_exp3_overlap.csv", index=False)
print("\nSUPPORT OVERLAP\n", O.round(3).to_string(index=False))

# --- PCA projection for the figure ----------------------------------------
p = PCA(n_components=2, random_state=SEED)
proj = p.fit_transform(StandardScaler().fit_transform(X[BASE_NUM].values))
np.save("/home/claude/shape/pca_proj.npy", proj)
np.save("/home/claude/shape/pca_evr.npy", p.explained_variance_ratio_)
print("\nPCA EVR", p.explained_variance_ratio_.round(3))
