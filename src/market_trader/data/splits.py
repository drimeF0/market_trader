# -*- coding: utf-8 -*-
"""Разбиение временного ряда на train / validation / test."""
from __future__ import annotations

import pandas as pd


def split_time_series(
    dataframe: pd.DataFrame,
    train_size: float,
    test_size: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разбить временной ряд на две последовательные части.

    Parameters
    ----------
    dataframe : pd.DataFrame
        Исходный DataFrame с DatetimeIndex.
    train_size : float
        Доля данных для первой части (0..1).
    test_size : float
        Доля данных для второй части (0..1).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (train, test) — два DataFrame.
    """
    n = len(dataframe)
    train_end = int(n * train_size)
    test_end = int(n * (train_size + test_size))
    return dataframe.iloc[:train_end], dataframe.iloc[train_end:test_end]
