"""
Evaluation metrics and helper functions.
"""

from typing import Union
import numpy as np
import polars as pl


def weighted_r2_score(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    """
    Jane Street yarışmasının resmi Ağırlıklı Sıfır-Ortalamalı R^2 (Weighted R2) metriği.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)

    numerator = np.sum(w * ((y_t - y_p) ** 2))
    denominator = np.sum(w * (y_t ** 2))
    if denominator <= 1e-12:
        return 0.0
    return float(1.0 - (numerator / denominator))


def daily_weighted_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
    date_ids: np.ndarray,
) -> pl.DataFrame:
    """
    Computes weighted R^2 per date_id to evaluate temporal stability across market regimes.
    """
    df = pl.DataFrame({
        "date_id": date_ids,
        "y_true": np.asarray(y_true, dtype=np.float64),
        "y_pred": np.asarray(y_pred, dtype=np.float64),
        "weight": np.asarray(weights, dtype=np.float64),
    })
    return (
        df.group_by("date_id")
        .agg([
            (pl.col("weight") * (pl.col("y_true") - pl.col("y_pred")) ** 2).sum().alias("num"),
            (pl.col("weight") * (pl.col("y_true") ** 2)).sum().alias("den"),
        ])
        .with_columns(
            pl.when(pl.col("den") > 1e-12)
            .then(1.0 - pl.col("num") / pl.col("den"))
            .otherwise(0.0)
            .alias("weighted_r2")
        )
        .select(["date_id", "weighted_r2"])
        .sort("date_id")
    )


def load_fold_arrays(
    parquet_path: str,
    feature_cols: list,
    target_col: Union[str, list] = "responder_6",
    max_rows: int = 3_000_000,
    return_dates: bool = False,
):
    """
    Colab RAM sınırını aşmamak için işlenmiş Parquet dosyasından veriyi
    Float32 NumPy dizileri olarak belleğe çeker.
    """
    lazy_df = pl.scan_parquet(parquet_path)
    if max_rows is not None:
        lazy_df = lazy_df.tail(max_rows)

    df = lazy_df.collect(streaming=True)
    X = df.select(feature_cols).to_numpy().astype(np.float32)

    if isinstance(target_col, list):
        y = df.select(target_col).to_numpy().astype(np.float32)
    else:
        y = df[target_col].to_numpy().astype(np.float32)

    w = df["weight"].to_numpy().astype(np.float32)

    if return_dates:
        dates = df["date_id"].to_numpy()
        return X, y, w, dates
    return X, y, w
