#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Точка входа для обучения и бэктестинга торгового пайплайна.

Использование:
    python run.py --data path/to/data.feather

Пример:
    python run.py --data DOGE_USDT-5m.feather --n-models 15 --sl 0.2 --tp 0.25
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from market_trader.backtest.strategy import TradingStrategy
from market_trader.data.loader import add_datetime, load_data
from market_trader.features.indicators import add_features
from market_trader.pipeline import PipelineConfig, TradingPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Обучение торгового ансамбля")
    p.add_argument("--data", type=str, required=True, help="Путь к данным (.feather/.pkl/.parquet/.csv)")
    p.add_argument("--n-models", type=int, default=15, help="Количество моделей в ансамбле")
    p.add_argument("--tree-depth", type=int, default=8, help="Глубина деревьев")
    p.add_argument("--tree-iter", type=int, default=150, help="Количество итераций")
    p.add_argument("--bagging-frac", type=float, default=0.75, help="Доля бутстрапа")
    p.add_argument("--sl", type=float, default=0.2, help="Stop-Loss в %% (0.2 = 0.2%%)")
    p.add_argument("--tp", type=float, default=0.25, help="Take-Profit в %% (0.25 = 0.25%%)")
    p.add_argument("--hmm-regimes", type=int, default=3, help="Количество HMM режимов")
    p.add_argument("--train-ratio", type=float, default=0.4, help="Доля train")
    p.add_argument("--val-ratio", type=float, default=0.4, help="Доля val")
    p.add_argument("--cash", type=float, default=5000, help="Начальный капитал для бэктеста")
    p.add_argument("--commission", type=float, default=0.00033, help="Комиссия")
    p.add_argument("--no-backtest", action="store_true", help="Пропустить бэктест")
    return p.parse_args()


def long_entry(df: pd.DataFrame) -> pd.Series:
    return df["close"] > df["open"]


def short_entry(df: pd.DataFrame) -> pd.Series:
    return df["close"] < df["open"]


def main() -> None:
    args = parse_args()

    # ── Загрузка данных ──────────────────────────────────────────────
    logger.info("Загрузка данных из %s", args.data)
    dataset = load_data(args.data)
    dataset = add_datetime(dataset)
    dataset.index = dataset.index.tz_convert(None)

    # ── Признаки ─────────────────────────────────────────────────────
    logger.info("Добавление признаков...")
    dataset = add_features(dataset)
    dataset.replace([float("inf"), -float("inf")], 1, inplace=True)
    dataset.dropna(inplace=True)

    # ── Конфигурация ─────────────────────────────────────────────────
    cfg = PipelineConfig(
        n_ensemble_models=args.n_models,
        tree_depth=args.tree_depth,
        tree_iterations=args.tree_iter,
        bagging_frac=args.bagging_frac,
        stop_loss=args.sl / 100,
        take_profit=args.tp / 100,
        hmm_n_regimes=args.hmm_regimes,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    TradingStrategy.sl_pct = cfg.stop_loss
    TradingStrategy.tp_pct = cfg.take_profit

    # ── Пайплайн ─────────────────────────────────────────────────────
    pipeline = TradingPipeline(config=cfg)
    train_labeled, test_df = pipeline.run(dataset, long_entry, short_entry)

    feature_cols = [c for c in train_labeled.columns if c != "labels"]
    logger.info("Признаков: %d", len(feature_cols))

    if args.no_backtest:
        logger.info("Бэктест пропущен (--no-backtest).")
        return

    # ── Предсказание на тесте ────────────────────────────────────────
    logger.info("Предсказание на тестовой выборке...")
    predictions = pipeline.predict(test_df, feature_cols)

    # ── Бэктест ──────────────────────────────────────────────────────
    import backtesting

    bt_df = test_df.copy()
    # Используем вероятности: берём максимальную proba и проверяем порог
    probas = pipeline.predict_proba(test_df, feature_cols)
    bt_df["labels"] = probas.max(axis=1) > 0.5
    bt_df["is_long"] = long_entry(bt_df)
    bt_df["is_short"] = short_entry(bt_df)
    bt_df = bt_df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})

    engine = backtesting.Backtest(
        bt_df,
        TradingStrategy,
        cash=args.cash,
        trade_on_close=False,
        margin=1,
        commission=args.commission,
    )
    stats = engine.run()
    print("\n" + "=" * 60)
    print(stats)
    print("=" * 60)

    engine.plot(superimpose=False)


if __name__ == "__main__":
    main()
