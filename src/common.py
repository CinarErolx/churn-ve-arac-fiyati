"""Ortak yardımcılar: sabit tohum, çıktı klasörleri ve grafik kaydetme."""
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Python, NumPy ve hash tohumunu sabitler (tekrarlanabilirlik)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(name: str, show: bool = False) -> Path:
    """Aktif grafiği outputs/figures altına kaydeder."""
    ensure_dirs()
    path = FIG_DIR / name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
    return path


def save_table(df, name: str, index: bool = True) -> Path:
    """Tabloyu outputs/tables altına CSV olarak kaydeder."""
    ensure_dirs()
    path = TABLE_DIR / name
    df.to_csv(path, index=index)
    return path
