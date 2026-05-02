# -*- coding: utf-8 -*-
"""Загрузчик данных из различных форматов.

Поддерживает: feather, pickle, parquet, csv.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd


def load_data(filepath: Union[str, Path]) -> pd.DataFrame:
    """Загрузить DataFrame из файла по расширению.

    Parameters
    ----------
    filepath : str | Path
        Путь к файлу. Поддерживаемые расширения: .feather, .pkl, .parquet, .csv.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError
        Если формат не поддерживается или файл не удалось прочитать.
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()

    loaders: dict[str, callable] = {
        ".feather": pd.read_feather,
        ".pkl": pd.read_pickle,
        ".parquet": pd.read_parquet,
        ".csv": pd.read_csv,
    }

    loader = loaders.get(suffix)
    if loader is None:
        raise ValueError(
            f"Неподдерживаемый формат файла: {suffix}. "
            f"Ожидается один из: {', '.join(loaders.keys())}"
        )

    try:
        df = loader(filepath)
    except Exception as exc:
        raise ValueError(f"Не удалось загрузить файл {filepath}: {exc}") from exc

    return df


def add_datetime(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Перенести колонку ``date`` в индекс DataFrame как DatetimeIndex.

    Parameters
    ----------
    dataframe : pd.DataFrame
        DataFrame с колонкой ``date``.

    Returns
    -------
    pd.DataFrame
        DataFrame с DatetimeIndex; колонка ``date`` удалена.
    """
    df = dataframe.copy()
    df.index = pd.to_datetime(df["date"])
    return df.drop(columns=["date"])
