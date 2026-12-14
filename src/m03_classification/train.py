"""Modül 3: modeller, CV karşılaştırması, test değerlendirmesi ve eşik seçimi."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, log_loss,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.common import RANDOM_STATE

MODELS = {
    "LogReg": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                     eval_metric="logloss", random_state=RANDOM_STATE),
    "MLP": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                                 early_stopping=True, random_state=RANDOM_STATE),
}


def make_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def make_pipe(preprocessor, clf, use_smote: bool):
    """SMOTE imblearn Pipeline içinde: CV'de yalnızca eğitim katlarına uygulanır."""
    steps = [("prep", preprocessor)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("clf", clf))
    return ImbPipeline(steps)


def evaluate(model, X_te, y_te, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred),
        "F1": f1_score(y_te, pred),
        "ROC-AUC": roc_auc_score(y_te, proba),
        "PR-AUC": average_precision_score(y_te, proba),
        "Log-Loss": log_loss(y_te, proba),
    }


def cv_compare(preprocessor, X_train, y_train) -> pd.DataFrame:
    """5 katlı stratified CV (yalnızca train)."""
    cv = make_cv()
    scoring = {"f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
    rows = []
    for name, make_clf in MODELS.items():
        for use_smote in (False, True):
            pipe = make_pipe(preprocessor, make_clf(), use_smote)
            res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            rows.append({"Model": name, "SMOTE": use_smote,
                         "F1": res["test_f1"].mean(),
                         "ROC-AUC": res["test_roc_auc"].mean(),
                         "PR-AUC": res["test_pr_auc"].mean()})
    return pd.DataFrame(rows).round(3)


def fit_and_test(preprocessor, X_train, y_train, X_test, y_test):
    """Tüm model/SMOTE kombinasyonlarını eğitir, test metriklerini döndürür."""
    rows, fitted = [], {}
    for name, make_clf in MODELS.items():
        for use_smote in (False, True):
            pipe = make_pipe(preprocessor, make_clf(), use_smote)
            pipe.fit(X_train, y_train)
            fitted[(name, use_smote)] = pipe
            m = evaluate(pipe, X_test, y_test)
            m.update({"Model": name, "SMOTE": use_smote})
            rows.append(m)
    results = pd.DataFrame(rows).set_index(["Model", "SMOTE"]).round(3)
    return results, fitted


def weighted_xgb(preprocessor, X_train, y_train, X_test, y_test) -> dict:
    """Sınıf ağırlıklı XGBoost deneyi (scale_pos_weight)."""
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    pipe = ImbPipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                              scale_pos_weight=scale_pos, eval_metric="logloss",
                              random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_train, y_train)
    out = {k: round(float(v), 3) for k, v in evaluate(pipe, X_test, y_test).items()}
    out["scale_pos_weight"] = round(float(scale_pos), 2)
    return out


def select_threshold(preprocessor, X_train, y_train):
    """Eşiği test setinde DEĞİL, train içinde out-of-fold tahminlerle seçer (F1 maksimum)."""
    pipe = make_pipe(preprocessor, MODELS["XGBoost"](), use_smote=False)
    oof = cross_val_predict(pipe, X_train, y_train, cv=make_cv(), method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best = int(np.argmax(f1s))
    return float(thr[best]), float(f1s[best])
