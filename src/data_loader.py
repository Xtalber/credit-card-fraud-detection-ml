"""Data loader for Credit Card Fraud Detection (OpenML creditcard)."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    ds = fetch_openml(name="creditcard", version=1, as_frame=True, parser="auto")
    df = ds.frame.copy()
    target_col = "Class" if "Class" in df.columns else df.columns[-1]
    df[target_col] = pd.to_numeric(df[target_col].astype(str).str.strip("'"), errors="coerce").astype(int)
    return df, target_col
