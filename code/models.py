"""Model zoo and protocol-level evaluation."""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor)
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

SEED = 20260820


def zoo():
    def sc(est):
        return Pipeline([("sc", StandardScaler()), ("m", est)])
    return {
        "Ridge": sc(Ridge(alpha=1.0, random_state=None)),
        "k-NN (k=5)": sc(KNeighborsRegressor(n_neighbors=5)),
        "SVR (RBF)": sc(SVR(C=100.0, gamma="scale", epsilon=0.1)),
        "MLP": sc(MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=600,
                               random_state=SEED, early_stopping=True, n_iter_no_change=15)),
        "Decision Tree": DecisionTreeRegressor(random_state=SEED, min_samples_leaf=3),
        "Random Forest": RandomForestRegressor(n_estimators=250, random_state=SEED,
                                               n_jobs=-1, min_samples_leaf=1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=250, random_state=SEED,
                                           n_jobs=-1, min_samples_leaf=1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED, n_estimators=300,
                                                       max_depth=3, learning_rate=0.05),
        "HistGB": HistGradientBoostingRegressor(random_state=SEED, max_iter=400,
                                                learning_rate=0.05),
    }


def metrics(y_true, y_pred, y_train):
    """Positive-valued error metrics only.

    ER is RMSE relative to the train-mean predictor evaluated on the same
    held-out block: ER < 1 means the model beats the constant baseline,
    ER >= 1 means it does not.
    """
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    med = float(np.median(np.abs(y_true - y_pred)))
    base = float(np.sqrt(np.mean((y_true - np.mean(y_train)) ** 2)))
    er = rmse / base if base > 0 else np.nan
    # fraction of predictions within 1 RD percentage point
    within1 = float(np.mean(np.abs(y_true - y_pred) <= 1.0))
    bias = float(np.mean(y_pred - y_true))
    return dict(RMSE=rmse, MAE=mae, MedAE=med, ER=er, Base_RMSE=base,
                Within1=within1, Bias=bias, n=int(len(y_true)))


def fit_eval(model, Xtr, ytr, Xte, yte):
    m = model
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    return metrics(yte, p, ytr), p
