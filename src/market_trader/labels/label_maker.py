# -*- coding: utf-8 -*-
"""Генерация торговых меток (labels) с Take-Profit / Stop-Loss."""

from __future__ import annotations

from typing import Callable, Optional

import pandas as pd


class LabelMaker:
    """Создаёт метки классов на основе TP/SL условий.

    Метки:
    * ``-1`` — нет сигнала (не попали под условия входа).
    * ``0``  — сработал Stop-Loss.
    * ``1``  — сработал Take-Profit (трендовая сделка).
    * ``2``  — сработал Take-Profit (mean-reversion сделка).

    Parameters
    ----------
    stop_loss : float
        Размер стоп-лосса в долях (например, 0.02 = 2%).
    take_profit : float
        Размер тейк-профита в долях.
    take_profit_mean_reversion : float | None
        TP для mean-reversion. По умолчанию = ``take_profit``.
    stop_loss_mean_reversion : float | None
        SL для mean-reversion. По умолчанию = ``stop_loss``.
    """

    def __init__(
        self,
        stop_loss: float = 0.02,
        take_profit: float = 0.03,
        take_profit_mean_reversion: Optional[float] = None,
        stop_loss_mean_reversion: Optional[float] = None,
    ) -> None:
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.take_profit_mean_reversion = take_profit_mean_reversion or take_profit
        self.stop_loss_mean_reversion = stop_loss_mean_reversion or stop_loss

    def make_labels(
        self,
        dataset: pd.DataFrame,
        entry_func_long: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
        entry_func_short: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
        entry_func_long_mean_reversion: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
        entry_func_short_mean_reversion: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
        min_random: int = 1,
        max_random: int = 120,
    ) -> pd.DataFrame:
        """Построить колонку ``labels`` для набора данных.

        Parameters
        ----------
        dataset : pd.DataFrame
            OHLCV DataFrame с колонками ``open, high, low, close``.
        entry_func_long : callable | None
            Функция, возвращающая ``pd.Series`` логических значений — условие входа в long.
        entry_func_short : callable | None
            Условие входа в short.
        entry_func_long_mean_reversion : callable | None
            Условие входа в long (mean-reversion).
        entry_func_short_mean_reversion : callable | None
            Условие входа в short (mean-reversion).
        min_random : int
            Минимальный горизонт поиска выхода (баров).
        max_random : int
            Максимальный горизонт поиска выхода (баров).

        Returns
        -------
        pd.DataFrame
            DataFrame с колонкой ``labels``, строки без сигнала удалены.
        """
        n = dataset.shape[0]

        confirm_long = entry_func_long(dataset) if entry_func_long else pd.Series(False, index=dataset.index)
        confirm_short = entry_func_short(dataset) if entry_func_short else pd.Series(False, index=dataset.index)
        confirm_long_mr = (
            entry_func_long_mean_reversion(dataset)
            if entry_func_long_mean_reversion
            else pd.Series(False, index=dataset.index)
        )
        confirm_short_mr = (
            entry_func_short_mean_reversion(dataset)
            if entry_func_short_mean_reversion
            else pd.Series(False, index=dataset.index)
        )

        trade_outcomes: list[int] = []
        for i in range(n):
            current_price = dataset["close"].iloc[i]

            is_long = confirm_long.iloc[i]
            is_short = confirm_short.iloc[i]
            is_long_mr = confirm_long_mr.iloc[i]
            is_short_mr = confirm_short_mr.iloc[i]

            if not (is_long or is_short or is_long_mr or is_short_mr):
                trade_outcomes.append(-1)
                continue

            # Определяем направление и уровни
            direction: str
            tp: float
            sl: float

            if is_long:
                direction, tp, sl = "long", current_price * (1 + self.take_profit), current_price * (1 - self.stop_loss)
            elif is_short:
                direction, tp, sl = "short", current_price * (1 - self.take_profit), current_price * (1 + self.stop_loss)
            elif is_long_mr:
                direction = "long_mr"
                tp = current_price * (1 + self.take_profit_mean_reversion)
                sl = current_price * (1 - self.stop_loss_mean_reversion)
            else:
                direction = "short_mr"
                tp = current_price * (1 - self.take_profit_mean_reversion)
                sl = current_price * (1 + self.stop_loss_mean_reversion)

            # Поиск выхода
            outcome = -1
            for j in range(min_random, max_random):
                if i + j >= n:
                    break
                fut_high = dataset["high"].iloc[i + j]
                fut_low = dataset["low"].iloc[i + j]

                if direction in ("long", "long_mr"):
                    if fut_low <= sl:
                        outcome = 0
                        break
                    if fut_high >= tp:
                        outcome = 1 if direction == "long" else 2
                        break
                else:  # short / short_mr
                    if fut_high >= sl:
                        outcome = 0
                        break
                    if fut_low <= tp:
                        outcome = 1 if direction == "short" else 2
                        break

            trade_outcomes.append(outcome)

        result = dataset.copy()
        result["labels"] = trade_outcomes
        return result[result["labels"] != -1]
