"""Modül 3'ü uçtan uca çalıştırır.

Kullanım (proje kökünden):
    python -m src.m03_classification.run --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
import argparse

import matplotlib
matplotlib.use("Agg")  # ekransız ortamda da çalışsın
from sklearn.metrics import f1_score, precision_score, recall_score

from src.common import ensure_dirs, save_table, set_seed
from src.m03_classification import explain, preprocess, train


def main(data_path: str) -> None:
    set_seed()
    ensure_dirs()

    df = preprocess.load_and_clean(data_path)
    X_train, X_test, y_train, y_test = preprocess.split_data(df)
    print("Train:", X_train.shape, "Test:", X_test.shape,
          "| churn oranı:", round(y_train.mean(), 3), round(y_test.mean(), 3))

    num_cols, cat_cols = preprocess.get_column_types(X_train)
    prep = preprocess.build_preprocessor(num_cols, cat_cols)

    # 1) CV karşılaştırması (yalnızca train)
    cv_results = train.cv_compare(prep, X_train, y_train)
    save_table(cv_results, "cv_results.csv", index=False)
    print("\n5 katlı CV:\n", cv_results)

    # 2) Test sonuçları
    test_results, fitted = train.fit_and_test(prep, X_train, y_train, X_test, y_test)
    save_table(test_results, "test_results.csv")
    print("\nTest:\n", test_results)

    # 3) Sınıf ağırlıklı XGBoost deneyi
    print("\nAğırlıklı XGBoost:", train.weighted_xgb(prep, X_train, y_train, X_test, y_test))

    # 4) Eşik seçimi (train içinde OOF) ve hata analizi
    thr, oof_f1 = train.select_threshold(prep, X_train, y_train)
    print(f"\nSeçilen eşik: {thr:.3f} | OOF F1: {oof_f1:.3f}")
    xgb = fitted[("XGBoost", False)]
    proba = xgb.predict_proba(X_test)[:, 1]
    for t in (0.5, thr):
        pred = (proba >= t).astype(int)
        print(f"Eşik {t:.3f} -> Precision {precision_score(y_test, pred):.3f}, "
              f"Recall {recall_score(y_test, pred):.3f}, F1 {f1_score(y_test, pred):.3f}")
    print("Karışıklık matrisi:\n", explain.confusion_plot(xgb, X_test, y_test, thr))

    # 5) Açıklanabilirlik
    print("\nPermutation Importance (ilk 10):\n", explain.permutation_plot(xgb, X_test, y_test).head(10).round(4))
    explain.shap_plot(xgb, X_test)
    print("\nLogReg katsayıları:\n", explain.logreg_coefs(fitted[("LogReg", False)]))
    print("\nKorelasyon:\n", explain.collinearity_table(X_train))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Telco CSV dosyasının yolu")
    main(ap.parse_args().data)
