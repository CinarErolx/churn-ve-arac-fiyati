"""Modül 4 (ikinci el araç fiyatı): metin temizliği, VIF, train/test ve Pipeline.

Satırın kendi içindeki metni ayrıştıran dönüşümler (fiyat, km, motor) split'ten önce
yapılır; veriden istatistik öğrenen adımlar (imputer, scaler, TargetEncoder) Pipeline
içinde yalnızca train'e fit edilir.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.common import RANDOM_STATE

TARGET = "price"
LOW_CAT = ["fuel_type", "accident", "clean_title", "transmission"]
HIGH_CAT = ["brand", "model", "ext_col", "int_col"]


def _trans_group(s) -> str:
    s = str(s).lower()
    if "cvt" in s or "variable" in s:
        return "CVT"
    if "m/t" in s or "manual" in s:
        return "Manual"
    if "a/t" in s or "automatic" in s:
        return "Automatic"
    return "Other"


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Fiyat ve kilometre: metinden sayıya
    df["price"] = df["price"].str.replace(r"[$,]", "", regex=True).astype(float)
    df["milage"] = df["milage"].str.replace(r"[^\d]", "", regex=True).astype(float)

    # Motor metninden sayısal özellikler
    df["hp"] = df["engine"].str.extract(r"(\d+\.?\d*)\s*HP")[0].astype(float)
    df["liter"] = df["engine"].str.extract(r"(\d+\.\d+)\s*(?:L\b|Liter)")[0].astype(float)
    cyl1 = df["engine"].str.extract(r"\b[VIHW](\d{1,2})\b")[0]
    cyl2 = df["engine"].str.extract(r"(\d{1,2})\s*Cylinder", expand=True)[0]
    df["cylinders"] = cyl1.fillna(cyl2).astype(float)

    # clean_title: dolu değerlerin hepsi "Yes"; boş = temiz tapu yok
    df["clean_title"] = df["clean_title"].fillna("No")

    # fuel_type'taki gizli eksikler
    df["fuel_type"] = df["fuel_type"].replace({"–": np.nan, "not supported": np.nan})

    # Şanzıman: 62 değer -> 4 grup
    df["transmission"] = df["transmission"].apply(_trans_group)

    return df.drop(columns=["engine"])


def get_features(df: pd.DataFrame):
    """X, y ve sütun listelerini döndürür. Silindir sütunu %50'den fazla eksikse atılır."""
    num_cols = ["model_year", "milage", "hp", "liter"]
    if df["cylinders"].isnull().mean() < 0.5:
        num_cols.append("cylinders")
    X = df[num_cols + LOW_CAT + HIGH_CAT]
    y = df[TARGET]  # ham fiyat; log dönüşümü modelde (TransformedTargetRegressor)
    return X, y, num_cols


def split_data(X, y, test_size: float = 0.2):
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)


def compute_vif(X_train, num_cols):
    """VIF yalnızca train üzerinde (medyan doldurulmuş sayısal sütunlar)."""
    Xv = X_train[num_cols].fillna(X_train[num_cols].median())
    vif = pd.DataFrame({
        "Özellik": num_cols,
        "VIF": [variance_inflation_factor(Xv.values, i) for i in range(len(num_cols))],
    }).round(2)
    return vif, Xv.corr().round(2)


def build_preprocessor(num_cols) -> ColumnTransformer:
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", RobustScaler())])
    low_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    # TargetEncoder: fit_transform sırasında iç içe cross-fitting yapar (hedef sızıntısı yok)
    high_pipe = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("target", TargetEncoder(target_type="continuous", random_state=RANDOM_STATE))])
    return ColumnTransformer([("num", num_pipe, num_cols),
                              ("low", low_pipe, LOW_CAT),
                              ("high", high_pipe, HIGH_CAT)])
