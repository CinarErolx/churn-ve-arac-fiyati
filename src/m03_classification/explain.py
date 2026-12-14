"""Modül 3: açıklanabilirlik (Permutation Importance, SHAP, LogReg katsayıları, karışıklık matrisi)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.common import RANDOM_STATE, save_fig, save_table


def confusion_plot(model, X_test, y_test, threshold: float):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred)
    ConfusionMatrixDisplay(cm, display_labels=["Kalır", "Ayrılır"]).plot(cmap="Blues")
    plt.title(f"XGBoost karışıklık matrisi (eşik {threshold:.2f})")
    save_fig("confusion_matrix.png")
    return cm


def permutation_plot(model, X_test, y_test) -> pd.DataFrame:
    """Orijinal sütunlar üzerinde (One-Hot parçaları tek özellik) PR-AUC bazlı önem."""
    perm = permutation_importance(model, X_test, y_test, scoring="average_precision",
                                  n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    df = pd.DataFrame({"Özellik": X_test.columns, "Önem": perm.importances_mean,
                       "Std": perm.importances_std}).sort_values("Önem", ascending=False)
    top = df.head(10).iloc[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(top["Özellik"], top["Önem"], xerr=top["Std"])
    plt.xlabel("PR-AUC düşüşü (permütasyon sonrası)")
    plt.title("Permutation Importance (XGBoost, test seti)")
    plt.tight_layout()
    save_fig("perm_importance.png")
    save_table(df, "perm_importance.csv", index=False)
    return df


def shap_plot(model, X_test):
    """XGBoost için SHAP summary plot (log-odds ölçeği)."""
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    X_p = prep.transform(X_test)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    shap_values = shap.TreeExplainer(clf).shap_values(X_p)
    shap.summary_plot(shap_values, X_p, feature_names=names, show=False)
    plt.tight_layout()
    save_fig("shap_summary.png")


def logreg_coefs(model, top: int = 12) -> pd.DataFrame:
    coefs = model.named_steps["clf"].coef_[0]
    names = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
    df = pd.DataFrame({"Özellik": names, "Katsayı": coefs})
    df["Mutlak"] = df["Katsayı"].abs()
    df = df.sort_values("Mutlak", ascending=False).head(top)[["Özellik", "Katsayı"]].round(3)
    save_table(df, "logreg_coefs.csv", index=False)
    return df


def collinearity_table(X_train) -> pd.DataFrame:
    """TotalCharges - tenure - MonthlyCharges korelasyonu (çoklu bağlantı kanıtı)."""
    corr = X_train[["tenure", "MonthlyCharges", "TotalCharges"]].corr().round(2)
    save_table(corr, "collinearity.csv")
    return corr
