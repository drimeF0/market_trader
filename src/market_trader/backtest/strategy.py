# -*- coding: utf-8 -*-
"""Торговая стратегия для бэктестинга (библиотека ``backtesting``)."""

from __future__ import annotations

import backtesting as bt


def identity(x, *args, **kwargs):
    """Функция-пропускник для Indicator."""
    return x


class TradingStrategy(bt.Strategy):
    """Стратегия на основе ML-сигналов с TP/SL.

    Использует колонки:
    * ``labels`` — сигнал (True/False) от калиброванного ансамбля.
    * ``is_long`` — фильтр направления (долгая позиция).
    * ``is_short`` — фильтр направления (короткая позиция).

    Parameters (передаются через атрибуты класса):
    * ``sl_pct`` — Stop-Loss в долях.
    * ``tp_pct`` — Take-Profit в долях.
    """

    sl_pct: float = 0.0015
    tp_pct: float = 0.0030

    def init(self) -> None:
        self.signal = self.I(identity, self.data.labels)
        self.current_price = self.I(identity, self.data.Close)
        self.is_long = self.I(identity, self.data.is_long)
        self.is_short = self.I(identity, self.data.is_short)
        super().init()

    def next(self) -> None:
        if self.position:
            return

        if not self.signal[-1]:
            return

        price = self.current_price[-1]

        if self.is_long[-1]:
            self.buy(sl=price * (1 - self.sl_pct), tp=price * (1 + self.tp_pct))

        if self.is_short[-1]:
            self.sell(sl=price * (1 + self.sl_pct), tp=price * (1 - self.tp_pct))
