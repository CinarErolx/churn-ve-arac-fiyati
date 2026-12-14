"""Modül 4: modeller (log fiyat üzerinde), CV karşılaştırması ve test değerlendirmesi."""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from src.common import RANDOM_STATE

# Hiperparametreler ayrıca optimize edilmedi (raporda sınırlılık olarak belirtildi).
MODELS = {
    "Ridge": lambda: Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "Lasso": lambda: Lasso(alpha=0.001, max_iter=10000, random_state=RANDOM_STATE),
    "RandomForest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                  n_jobs=-1, random_state=RANDOM_STATE),
    "MLP": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000,
                                early_stopping=True, random_state=RANDOM_STATE),
}


def make_model(preprocessor, reg):
    """Eğitimde log1p, tahminde expm1: metrikler dolar cinsinden hesaplanır."""
    pipe = Pipeline([("prep", preprocessor), ("reg", reg)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def adj_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def evaluate(model, X_te, y_te, p: int) -> dict:
    pred = model.predict(X_te)
    r2 = r2_score(y_te, pred)
    return {
        "RMSE": np.sqrt(mean_squared_error(y_te, pred)),
        "MAE": mean_absolute_error(y_te, pred),
        "MAPE (%)": np.mean(np.abs((y_te - pred) / y_te)) * 100,
        "Adj R2": adj_r2(r2, len(y_te), p),
        "R2 (log)": r2_score(np.log1p(y_te), np.log1p(pred)),
    }


def cv_compare(preprocessor, X_train, y_train) -> pd.DataFrame:
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
    rows = []
    for name, mk in MODELS.items():
        res = cross_validate(make_model(preprocessor, mk()), X_train, y_train,
                             cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({"Model": name, "RMSE": -res["test_rmse"].mean(),
                     "MAE": -res["test_mae"].mean(), "R2": res["test_r2"].mean()})
    return pd.DataFrame(rows).round(3)


def fit_and_test(preprocessor, X_train, y_train, X_test, y_test, n_features: int):
    rows, fitted = [], {}
    for name, mk in MODELS.items():
        m = make_model(preprocessor, mk())
        m.fit(X_train, y_train)
        fitted[name] = m
        r = evaluate(m, X_test, y_test, p=n_features)
        r["Model"] = name
        rows.append(r)
    return pd.DataFrame(rows).set_index("Model").round(3), fitted


def trimmed_results(fitted, X_test, y_test, cutoff: float = 1_000_000) -> pd.DataFrame:
    """EK ANALİZ: eşik test hatalarına bakıldıktan sonra seçildiği için ana sonuç değildir."""
    mask = (y_test < cutoff).values
    rows = []
    for name, m in fitted.items():
        yt, p = y_test[mask], m.predict(X_test[mask])
        rows.append({"Model": name,
                     "RMSE": np.sqrt(mean_squared_error(yt, p)),
                     "MAE": mean_absolute_error(yt, p),
                     "MAPE (%)": np.mean(np.abs((yt - p) / yt)) * 100,
                     "R2": r2_score(yt, p)})
    return pd.DataFrame(rows).set_index("Model").round(3)
