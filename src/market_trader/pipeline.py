# -*- coding: utf-8 -*-
"""Двухэтапный пайплайн обучения и инференса.

Этап 1 — Train:
    • Разметка данных (LabelMaker)
    • Обучение гетерогенного ансамбля (CatBoost + LightGBM + XGBoost)

Этап 2 — Validation + Calibration:
    • Обучение HMM-детектора режимов рынка на val
    • Генерация мета-признаков ансамбля на val
    • Обучение калибратора поверх мета-признаков + regime
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from market_trader.features.indicators import MOVINGS, add_features
from market_trader.labels.label_maker import LabelMaker
from market_trader.models.ensemble import Calibrator, Ensemble
from market_trader.models.regime import MarketRegimeDetector

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Конфигурация пайплайна."""

    # ── Ансамбль ─────────────────────────────────────────────────────
    n_ensemble_models: int = 15
    bagging_frac: float = 0.75
    tree_depth: int = 8
    tree_iterations: int = 150
    base_types: list[str] = field(default_factory=lambda: ["catboost", "lightgbm", "xgboost"])

    # ── HMM ──────────────────────────────────────────────────────────
    hmm_n_regimes: int = 3
    hmm_lookback: int = 50

    # ── Калибратор ──────────────────────────────────────────────────
    calibrator_model: Optional[object] = None  # None → LogisticRegression

    # ── Labels ──────────────────────────────────────────────────────
    stop_loss: float = 0.002
    take_profit: float = 0.003

    # ── Сплиты ──────────────────────────────────────────────────────
    train_ratio: float = 0.4
    val_ratio: float = 0.4

    # ── Дроп-колонки ────────────────────────────────────────────────
    drop_columns: list[str] = field(default_factory=lambda: [
        "open", "high", "low", "close", "volume",
        "poc", "poc_delta", "buy_volume", "sell_volume",
        "number_of_trades", "timestamp", "close_timestamp", "date",
    ])


class TradingPipeline:
    """Полный пайплайн: данные → признаки → labels → ансамбль → HMM → калибратор."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.cfg = config or PipelineConfig()
        self.ensemble: Optional[Ensemble] = None
        self.calibrator: Optional[Calibrator] = None
        self.regime_detector: Optional[MarketRegimeDetector] = None

    # ── Public API ───────────────────────────────────────────────────

    def run(
        self,
        dataset: pd.DataFrame,
        entry_func_long: Callable[[pd.DataFrame], pd.Series],
        entry_func_short: Callable[[pd.DataFrame], pd.Series],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Запустить полный пайплайн обучения.

        Parameters
        ----------
        dataset : pd.DataFrame
            Исходный OHLCV DataFrame с DatetimeIndex.
        entry_func_long : callable
            Условие входа в long.
        entry_func_short : callable
            Условие входа в short.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            (train_labeled, test_df) — размеченный train и тестовый DataFrame.
        """
        logger.info("=" * 60)
        logger.info("НАЧАЛО ПАЙПЛАЙНА ОБУЧЕНИЯ")
        logger.info("=" * 60)

        # ── 1. Разбиение ─────────────────────────────────────────────
        train_df, remaining = self._split(dataset, self.cfg.train_ratio, self.cfg.val_ratio + (1 - self.cfg.train_ratio - self.cfg.val_ratio))
        val_df, test_df = self._split(remaining, self.cfg.val_ratio / (self.cfg.val_ratio + (1 - self.cfg.train_ratio - self.cfg.val_ratio)), 1.0)

        self._log_split(train_df, val_df, test_df)

        # ── 2. Разметка train ────────────────────────────────────────
        logger.info("ЭТАП 1: Разметка train данных...")
        train_labeled = self._label_data(train_df, entry_func_long, entry_func_short)
        feature_cols = self._get_feature_cols(train_labeled)

        # ── 3. Обучение ансамбля на train ────────────────────────────
        logger.info("ЭТАП 1: Обучение ансамбля (%d моделей)...", self.cfg.n_ensemble_models)
        self.ensemble = Ensemble(
            n_models=self.cfg.n_ensemble_models,
            bagging_frac=self.cfg.bagging_frac,
            depth=self.cfg.tree_depth,
            iterations=self.cfg.tree_iterations,
            base_types=self.cfg.base_types,
        )
        X_train = train_labeled[feature_cols]
        y_train = train_labeled["labels"]
        self.ensemble.fit(X_train, y_train)
        logger.info("ЭТАП 1: Ансамбль обучен.")

        # ── 4. Обучение HMM на val ───────────────────────────────────
        logger.info("ЭТАП 2: Обучение HMM-детектора режимов рынка на val...")
        self.regime_detector = MarketRegimeDetector(
            n_regimes=self.cfg.hmm_n_regimes,
            lookback=self.cfg.hmm_lookback,
        )
        self.regime_detector.fit(val_df)
        val_regimes = self.regime_detector.predict(val_df)
        logger.info("ЭТАП 2: HMM обучен.")

        # ── 5. Разметка val для калибратора ──────────────────────────
        logger.info("ЭТАП 2: Разметка val данных для калибровки...")
        val_labeled = self._label_data(val_df, entry_func_long, entry_func_short)
        X_val = val_labeled[feature_cols]
        y_val = val_labeled["labels"]

        # Выравниваем индексы: regime может быть короче
        common_idx = X_val.index.intersection(val_labeled.index)
        X_val = X_val.loc[common_idx]
        y_val = y_val.loc[common_idx]
        # Режимы нужно выровнять по индексу val_labeled
        regime_map = pd.Series(val_regimes, index=val_df.index)
        val_regimes_aligned = regime_map.reindex(common_idx).fillna(0).values.astype(int)

        # ── 6. Мета-признаки + калибратор ────────────────────────────
        logger.info("ЭТАП 2: Генерация мета-признаков и обучение калибратора...")
        meta_val = self.ensemble.meta_features(X_val)
        self.calibrator = Calibrator(model=self.cfg.calibrator_model)
        self.calibrator.fit(meta_val, y_val, regime=val_regimes_aligned)
        logger.info("ЭТАП 2: Калибратор обучен.")

        logger.info("=" * 60)
        logger.info("ПАЙПЛАЙН ЗАВЕРШЁН")
        logger.info("=" * 60)

        return train_labeled, test_df

    def predict(self, test_df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        """Предсказать на тестовых данных.

        Parameters
        ----------
        test_df : pd.DataFrame
            Тестовый DataFrame с признаками.
        feature_cols : list[str]
            Список колонок признаков.

        Returns
        -------
        np.ndarray
            Предсказанные метки классов.
        """
        if self.ensemble is None or self.calibrator is None:
            raise RuntimeError("Пайплайн не обучён. Сначала вызовите run().")

        X_test = test_df[feature_cols]

        # Мета-признаки от ансамбля
        meta_test = self.ensemble.meta_features(X_test)

        # Режим рынка
        regime_test = None
        if self.regime_detector is not None:
            regime_test = self.regime_detector.predict(test_df)

        # Калиброванное предсказание
        predictions = self.calibrator.predict(meta_test, regime=regime_test)
        return predictions

    def predict_proba(self, test_df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        """Калиброванные вероятности на тестовых данных."""
        if self.ensemble is None or self.calibrator is None:
            raise RuntimeError("Пайплайн не обучён. Сначала вызовите run().")

        X_test = test_df[feature_cols]
        meta_test = self.ensemble.meta_features(X_test)

        regime_test = None
        if self.regime_detector is not None:
            regime_test = self.regime_detector.predict(test_df)

        return self.calibrator.predict_proba(meta_test, regime=regime_test)

    # ── Private helpers ──────────────────────────────────────────────

    @staticmethod
    def _split(df: pd.DataFrame, ratio_first: float, ratio_total: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        n = len(df)
        end_first = int(n * ratio_first)
        return df.iloc[:end_first], df.iloc[end_first:]

    def _label_data(
        self,
        df: pd.DataFrame,
        entry_long: Callable,
        entry_short: Callable,
    ) -> pd.DataFrame:
        label_maker = LabelMaker(
            stop_loss=self.cfg.stop_loss,
            take_profit=self.cfg.take_profit,
        )
        labeled = label_maker.make_labels(
            df,
            entry_func_long=entry_long,
            entry_func_short=entry_short,
        )
        drop = [c for c in self.cfg.drop_columns if c in labeled.columns]
        drop += [c for c in labeled.columns if "cluster" in c]
        if "labels" in drop:
            drop.remove("labels")
        labeled.drop(columns=drop, inplace=True, errors="ignore")
        return labeled

    def _get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        exclude = {"labels", "meta_labels"}
        return [c for c in df.columns if c not in exclude]

    @staticmethod
    def _log_split(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
        def days(df: pd.DataFrame) -> int:
            return (df.index.max() - df.index.min()).days

        logger.info(
            "Train: %s → %s (%d дней, %d строк)",
            train.index.min(),
            train.index.max(),
            days(train),
            len(train),
        )
        logger.info(
            "Val:   %s → %s (%d дней, %d строк)",
            val.index.min(),
            val.index.max(),
            days(val),
            len(val),
        )
        logger.info(
            "Test:  %s → %s (%d дней, %d строк)",
            test.index.min(),
            test.index.max(),
            days(test),
            len(test),
        )
