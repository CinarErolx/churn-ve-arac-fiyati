"""Modül 4'ü uçtan uca çalıştırır.

Kullanım (proje kökünden):
    python -m src.m04_regression.run --data data/used_cars.csv
"""
import argparse

import numpy as np

import matplotlib
matplotlib.use("Agg")

from src.common import ensure_dirs, save_table, set_seed
from src.m04_regression import explain, preprocess, train


def main(data_path: str) -> None:
    set_seed()
    ensure_dirs()

    df = preprocess.load_and_clean(data_path)
    print("Çarpıklık (ham):", round(df["price"].skew(), 2),
          "| (log1p):", round(np.log1p(df["price"]).skew(), 2))
    explain.price_distribution_plot(df["price"])

    X, y, num_cols = preprocess.get_features(df)
    X_train, X_test, y_train, y_test = preprocess.split_data(X, y)
    print("Train:", X_train.shape, "Test:", X_test.shape)

    # VIF (yalnızca train)
    vif, corr = preprocess.compute_vif(X_train, num_cols)
    save_table(vif, "reg_vif.csv", index=False)
    print("\nVIF:\n", vif, "\n", corr)

    prep = preprocess.build_preprocessor(num_cols)
    n_features = prep.fit(X_train, np.log1p(y_train)).transform(X_train).shape[1]

    cv_results = train.cv_compare(prep, X_train, y_train)
    save_table(cv_results, "reg_cv_results.csv", index=False)
    print("\n5 katlı CV:\n", cv_results)

    test_results, fitted = train.fit_and_test(prep, X_train, y_train, X_test, y_test, n_features)
    save_table(test_results, "reg_test_results.csv")
    print("\nTest (tüm test seti):\n", test_results)

    rf = fitted["RandomForest"]
    info = explain.error_analysis(rf, X_test, y_test)
    print("\nEn büyük 5 hata:\n", info["top5"])
    print(f"RMSE (tümü): {info['rmse_all']:,.0f} | en büyük hata hariç: {info['rmse_without_max']:,.0f}"
          f" | medyan mutlak hata: {info['median_abs_err']:,.0f}")
    print(info["band"])

    trimmed = train.trimmed_results(fitted, X_test, y_test)
    save_table(trimmed, "reg_test_results_trim.csv")
    print("\nEk analiz (1M$ üstü hariç):\n", trimmed)

    print("\nPermutation Importance:\n", explain.permutation_plot(rf, X_test, y_test).round(4))
    explain.shap_plot(rf, X_test)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Used car CSV dosyasının yolu")
    main(ap.parse_args().data)
