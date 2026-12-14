"""Modül 4: hata analizi, Permutation Importance (RMSLE) ve SHAP."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, mean_squared_error

from src.common import RANDOM_STATE, save_fig, save_table


def error_analysis(model, X_test, y_test):
    """En büyük hatalar, uç değer etkisi ve fiyat bandına göre hata."""
    pred = model.predict(X_test)
    err = pd.DataFrame({"gercek": y_test.values, "tahmin": pred})
    err["mutlak_hata"] = (err["gercek"] - err["tahmin"]).abs()

    top5 = err.sort_values("mutlak_hata", ascending=False).head(5).round(0)
    mask = err["mutlak_hata"] < err["mutlak_hata"].max()
    rmse_all = np.sqrt(mean_squared_error(err["gercek"], err["tahmin"]))
    rmse_wo = np.sqrt(mean_squared_error(err.loc[mask, "gercek"], err.loc[mask, "tahmin"]))

    err["bant"] = pd.cut(err["gercek"], [0, 15000, 30000, 60000, 100000, np.inf],
                         labels=["<15K", "15-30K", "30-60K", "60-100K", ">100K"])
    band = err.groupby("bant", observed=True).agg(
        adet=("gercek", "size"),
        MAE=("mutlak_hata", "mean"),
        MAPE=("gercek", lambda s: (err.loc[s.index, "mutlak_hata"] / s).mean() * 100),
    ).round(1)
    save_table(band, "error_by_band.csv")
    return {"top5": top5, "rmse_all": rmse_all, "rmse_without_max": rmse_wo,
            "median_abs_err": err["mutlak_hata"].median(), "band": band}


def _neg_rmsle(y_true, y_pred):
    return -np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))


def permutation_plot(model, X_test, y_test) -> pd.DataFrame:
    """Dolar RMSE'si uç değerlerden bozulacağı için log uzayındaki hata (RMSLE) kullanılır."""
    perm = permutation_importance(model, X_test, y_test, scoring=make_scorer(_neg_rmsle),
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    df = pd.DataFrame({"Özellik": X_test.columns, "Önem": perm.importances_mean,
                       "Std": perm.importances_std}).sort_values("Önem", ascending=False)
    top = df.head(10).iloc[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(top["Özellik"], top["Önem"], xerr=top["Std"])
    plt.xlabel("RMSLE artışı (permütasyon sonrası)")
    plt.title("Permutation Importance (Random Forest, test seti)")
    plt.tight_layout()
    save_fig("reg_perm_importance.png")
    save_table(df, "reg_perm_importance.csv", index=False)
    return df


def shap_plot(model, X_test):
    """SHAP değerleri log fiyat ölçeğindedir."""
    prep = model.regressor_.named_steps["prep"]
    rf = model.regressor_.named_steps["reg"]
    X_p = prep.transform(X_test)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    sv = shap.TreeExplainer(rf).shap_values(X_p)
    shap.summary_plot(sv, X_p, feature_names=names, show=False)
    plt.tight_layout()
    save_fig("reg_shap_summary.png")


def price_distribution_plot(y):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    y.hist(bins=60, ax=ax[0]); ax[0].set_title("Fiyat (ham)")
    np.log1p(y).hist(bins=60, ax=ax[1]); ax[1].set_title("Fiyat (log1p)")
    plt.tight_layout()
    save_fig("price_distribution.png")
