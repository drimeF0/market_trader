# -*- coding: utf-8 -*-
"""Построение признаков на основе технических индикаторов."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochRSIIndicator
from ta.trend import ADXIndicator

from market_trader.features.fracdiff import (
    calc_zscore_rolling,
    frac_diff_ffd,
    get_weight_ffd,
)

# Размеры скользящих окон для return / MA / z-score признаков
MOVINGS = [7, 10, 20, 30, 40, 50, 60, 100, 200, 240]


def add_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Добавить технические и статистические признаки к OHLCV-данным.

    Добавляемые группы признаков:
    * Календарные (день недели, месяц, час, минута).
    * RSI, StochRSI, ADX (14 / 60 / 90).
    * Фрактальная дифференциация log(close) (d=0.4, d=0.5).
    * Отношение цены к быстрым/медленным MA (100, 200).
    * Для каждого окна из ``MOVINGS``: return, MA-ratio (open/high/low/close),
      rolling std, z-score close, z-score volume.

    Parameters
    ----------
    dataframe : pd.DataFrame
        OHLCV DataFrame с DatetimeIndex и колонками
        ``open, high, low, close, volume``.

    Returns
    -------
    pd.DataFrame
        DataFrame с добавленными признаками (NaN удалены).
    """
    df = dataframe.copy()
    dt = df.index

    # ── Календарные признаки ──────────────────────────────────────────
    df["day_of_week"] = dt.day_of_week
    df["day_of_month"] = dt.day
    df["month"] = dt.month
    df["24h"] = dt.hour
    df["minute"] = dt.minute

    # ── Технические индикаторы ────────────────────────────────────────
    df["rsi_14"] = RSIIndicator(df["close"], window=14).rsi()
    df["rsi_stoch_14"] = StochRSIIndicator(df["close"], window=14).stochrsi() * 100
    df["adx_14"] = ADXIndicator(df["high"], df["low"], df["close"], window=14).adx()
    df["adx_60"] = ADXIndicator(df["high"], df["low"], df["close"], window=60).adx()
    df["adx_90"] = ADXIndicator(df["high"], df["low"], df["close"], window=90).adx()

    # ── Фрактальная дифференциация ────────────────────────────────────
    log_close = df["close"].apply(np.log)
    df = df.dropna()

    ffd_weights_04 = get_weight_ffd(0.4, 1e-4, 100)
    ffd_weights_05 = get_weight_ffd(0.5, 1e-4, 100)
    df["ffd_close_4"] = frac_diff_ffd(log_close, ffd_weights_04)
    df["ffd_close_5"] = frac_diff_ffd(log_close, ffd_weights_05)
    df = df.dropna()

    # ── MA crossover флаги ───────────────────────────────────────────
    close_ma_fast = df["close"].rolling(100).mean()
    close_ma_slow = df["close"].rolling(200).mean()
    df["price_above_moving_slow"] = df["close"] > close_ma_slow
    df["price_above_moving_fast"] = df["close"] > close_ma_fast
    df = df.dropna()

    # ── Признаки по каждому окну из MOVINGS ──────────────────────────
    for moving in MOVINGS:
        df[f"{moving}_return"] = df["close"].pct_change(moving)
        df[f"{moving}_ma_open"] = df["close"].rolling(moving).mean() / df["open"]
        df[f"{moving}_ma_high"] = df["close"].rolling(moving).mean() / df["high"]
        df[f"{moving}_ma_low"] = df["close"].rolling(moving).mean() / df["low"]
        df[f"{moving}_ma_close"] = df["close"].rolling(moving).mean() / df["close"]
        df[f"{moving}_std_close"] = df["close"].rolling(moving).std() / df["close"]
        df[f"close_zscore_{moving}"] = calc_zscore_rolling(df["close"], moving)
        df[f"volume_zscore_{moving}"] = calc_zscore_rolling(df["volume"], moving)
        df = df.dropna()

    return df
