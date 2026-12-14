"""Modül 3 (Telco churn): temizlik, train/test ayırma ve ön işleme Pipeline'ı.

Veri sızıntısını önlemek için imputer/scaler/encoder yalnızca eğitim verisinde
fit edilir; hepsi bir sklearn Pipeline içinde tutulur.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common import RANDOM_STATE

TARGET = "Churn"
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_and_clean(path: str) -> pd.DataFrame:
    """Veriyi okur ve satır bazlı (istatistik öğrenmeyen) temizlik yapar."""
    df = pd.read_csv(path)

    # customerID tahmine bilgi katmaz
    df = df.drop(columns=["customerID"])

    # TotalCharges metin olarak gelir (11 satırda boşluk): sayıya çevir
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")

    # tenure=0 müşterilerin henüz faturası yok -> TotalCharges = 0 (alan bilgisi kuralı)
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0

    # Hedef 0/1
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    # SeniorCitizen 0/1 ama kategorik
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Stratified train/test ayırma (churn oranı iki sette de korunur)."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def get_column_types(X: pd.DataFrame):
    num_cols = list(NUM_COLS)
    cat_cols = [c for c in X.columns if c not in num_cols]
    return num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
