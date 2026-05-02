# -*- coding: utf-8 -*-
"""Фрактальная дифференциация и вспомогательные функции."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import as_strided


def get_weight_ffd(d: float, thres: float, lim: int) -> np.ndarray:
    """Рассчитать веса для фрактальной дифференциации с фиксированным окном.

    Parameters
    ----------
    d : float
        Степень дифференцирования (0 < d < 1).
    thres : float
        Порог, при котором прекращается генерация весов.
    lim : int
        Максимальное количество весов.

    Returns
    -------
    np.ndarray
        Массив весов в порядке свёртки (старые веса в начале).
    """
    w = [1.0]
    k = 1
    while k < lim:
        w_k = -w[-1] / k * (d - k + 1)
        if abs(w_k) < thres:
            break
        w.append(w_k)
        k += 1
    return np.array(w[::-1])


def frac_diff_ffd(price_series: pd.Series, weights: np.ndarray) -> pd.Series:
    """Применить фрактальную дифференциацию к временному ряду цен.

    Parameters
    ----------
    price_series : pd.Series
        Временной ряд цен.
    weights : np.ndarray
        Массив весов от :func:`get_weight_ffd`.

    Returns
    -------
    pd.Series
        Фрактально дифференцированный ряд.
    """
    window_size = len(weights)
    frac_diff_values = np.convolve(price_series.values, weights, mode="valid")
    return pd.Series(frac_diff_values, index=price_series.index[window_size - 1:])


def calc_zscore_rolling(series: pd.Series, window: int) -> pd.Series:
    """Z-score в скользящем окне.

    Parameters
    ----------
    series : pd.Series
        Входной временной ряд.
    window : int
        Размер окна.

    Returns
    -------
    pd.Series
        Ряд со значениями Z-score.
    """
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()
    return (series - rolling_mean) / rolling_std.replace(0, np.nan)


def sample_entropy(data: np.ndarray, m: int, r: float) -> float:
    """Выборочная энтропия (Sample Entropy).

    Parameters
    ----------
    data : np.ndarray
        1D массив данных.
    m : int
        Длина сравниваемых шаблонов.
    r : float
        Фактор допуска (умножается на стандартное отклонение).

    Returns
    -------
    float
        Значение выборочной энтропии.
    """
    n = len(data)
    if n == 0:
        return 0.0

    sd = np.std(data)
    if sd == 0:
        return 0.0

    err = r * sd

    # Шаблоны длины m
    x = as_strided(data, shape=(n - m + 1, m), strides=(data.strides[0], data.strides[0]))
    b_sum = 0
    for i in range(len(x) - 1):
        distances = np.max(np.abs(x[i + 1 :] - x[i]), axis=1)
        b_sum += np.sum(distances <= err)

    # Шаблоны длины m+1
    x1 = as_strided(data, shape=(n - m, m + 1), strides=(data.strides[0], data.strides[0]))
    a_sum = 0
    for i in range(len(x1) - 1):
        distances = np.max(np.abs(x1[i + 1 :] - x1[i]), axis=1)
        a_sum += np.sum(distances <= err)

    if a_sum > 0 and b_sum > 0:
        return -np.log(a_sum / b_sum)
    return 0.0


def calculate_fractional_indicator(
    price_series: pd.Series,
    diff_degree: float = 0.3,
    threshold: float = 1e-5,
    hist_display: int = 5000,
    entropy_eval: bool = True,
    entropy_window: int = 50,
) -> pd.Series:
    """Основная функция расчёта фрактального индикатора.

    Parameters
    ----------
    price_series : pd.Series
        Входной ряд цен.
    diff_degree : float
        Степень дифференцирования.
    threshold : float
        Порог для весов.
    hist_display : int
        Окно для Z-score.
    entropy_eval : bool
        Если True — расчёт энтропии, иначе Z-score.
    entropy_window : int
        Окно для энтропии.

    Returns
    -------
    pd.Series
        Итоговый ряд значений индикатора.
    """
    weights = get_weight_ffd(d=diff_degree, thres=threshold, lim=100)
    frac_series = frac_diff_ffd(price_series, weights)

    if not entropy_eval:
        return calc_zscore_rolling(frac_series, window=hist_display).rename("Fracdiff_Indicator")

    binary_changes = -frac_series.diff()
    binary_series = pd.Series(np.sign(binary_changes), index=binary_changes.index).fillna(0)
    indicator_values = binary_series.rolling(window=entropy_window).apply(
        lambda x: sample_entropy(x, m=1, r=0.01),
        raw=True,
    )
    return indicator_values.rename("Fracdiff_Indicator")
