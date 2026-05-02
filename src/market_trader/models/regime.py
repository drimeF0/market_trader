# -*- coding: utf-8 -*-
"""Детектор режимов рынка на основе Hidden Markov Model (HMM).

Используется Gaussian HMM из библиотеки ``hmmlearn`` для определения
текущего режима рынка (тренд / флэт / высокая волатильность и т.д.).

Режим обучается **вместе с калибратором** на валидационной выборке
и используется как дополнительный признак для калибровочной модели.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from hmmlearn.hmm import GaussianHMM

logger = logging.getLogger(__name__)


class MarketRegimeDetector:
    """HMM-детектор режимов рынка.

    В качестве наблюдений используются returns (процентные изменения цены)
    и/или волатильность. HMM автоматически определяет скрытые состояния,
    которые интерпретируются как «режимы рынка».

    Parameters
    ----------
    n_regimes : int
        Количество скрытых состояний (режимов). По умолчанию 3
        (например: «бычий тренд», «медвежий тренд», «флэт»).
    lookback : int
        Размер окна для расчёта features HMM (returns, volatility).
    feature_cols : list[str] | None
        Какие колонки использовать как наблюдения для HMM.
        По умолчанию ``["returns", "volatility"]``.
    """

    def __init__(
        self,
        n_regimes: int = 3,
        lookback: int = 50,
        feature_cols: Optional[list[str]] = None,
    ) -> None:
        self.n_regimes = n_regimes
        self.lookback = lookback
        self.feature_cols = feature_cols or ["returns", "volatility"]
        self._model = None
        self._fitted = False

    def _extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """Извлечь признаки для HMM из OHLCV-данных.

        Parameters
        ----------
        df : pd.DataFrame
            Данные с колонками ``close`` (обязательно) и ``volume`` (опционально).

        Returns
        -------
        np.ndarray
            Матрица наблюдений ``(n_samples, n_features)``.
        """
        features: dict[str, pd.Series] = {}
        features["returns"] = df["close"].pct_change()
        features["volatility"] = features["returns"].rolling(self.lookback).std()

        # Если данных для обучения много, можно добавить дополнительные признаки
        if "volume" in df.columns:
            features["volume_change"] = df["volume"].pct_change()
        if "high" in df.columns and "low" in df.columns:
            features["range_pct"] = (df["high"] - df["low"]) / df["close"]

        # Берём только те колонки, которые указаны в feature_cols
        available = {k: v for k, v in features.items() if k in self.feature_cols}

        result = pd.DataFrame(available)
        result = result.dropna()
        return result.values

    def fit(self, df: pd.DataFrame) -> MarketRegimeDetector:
        """Обучить HMM на данных.

        Parameters
        ----------
        df : pd.DataFrame
            OHLCV DataFrame (используется для расчёта признаков HMM).

        Returns
        -------
        MarketRegimeDetector
            self.
        """
        

        obs = self._extract_features(df)

        if len(obs) < self.n_regimes * 2:
            logger.warning(
                "Слишком мало данных для HMM (%d строк < %d). "
                "Используем все доступные данные.",
                len(obs),
                self.n_regimes * 2,
            )

        self._model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type="full",
            n_iter=200,
            random_state=42,
            verbose=False,
        )
        self._model.fit(obs)
        self._fitted = True

        # Логируем параметры режимов
        means = self._model.means_
        for i in range(self.n_regimes):
            logger.info(
                "Режим %d: mean returns = %.6f, features = %s",
                i,
                means[i, 0] if means.shape[1] > 0 else float("nan"),
                {self.feature_cols[j]: f"{means[i, j]:.6f}" for j in range(min(len(self.feature_cols), means.shape[1]))},
            )

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Предсказать режим рынка для каждого временного шага.

        Parameters
        ----------
        df : pd.DataFrame
            OHLCV DataFrame.

        Returns
        -------
        np.ndarray
            Массив режимов ``(n_samples,)``. Значения от 0 до n_regimes-1.

        Raises
        ------
        RuntimeError
            Если модель ещё не обучена.
        """
        if not self._fitted or self._model is None:
            raise RuntimeError("HMM не обучена. Сначала вызовите fit().")

        obs = self._extract_features(df)

        # Выравниваем длину: predict возвращает режимы для каждой строки obs,
        # но исходный df может быть длиннее из-за NaN в начале
        regimes = self._model.predict(obs)

        # Создаём полный массив с NaN для строк, где не хватило данных
        full_regimes = np.full(len(df), -1, dtype=int)
        # Считаем смещение: сколько строк было потеряно из-за lookback и pct_change
        offset = len(df) - len(regimes)
        full_regimes[offset:] = regimes

        return full_regimes

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Вероятности принадлежности к каждому режиму.

        Parameters
        ----------
        df : pd.DataFrame
            OHLCV DataFrame.

        Returns
        -------
        np.ndarray
            Массив формы ``(n_samples, n_regimes)``.
        """
        if not self._fitted or self._model is None:
            raise RuntimeError("HMM не обучена. Сначала вызовите fit().")

        obs = self._extract_features(df)
        proba = self._model.predict_proba(obs)

        full_proba = np.full((len(df), self.n_regimes), 1.0 / self.n_regimes)
        offset = len(df) - len(proba)
        full_proba[offset:] = proba

        return full_proba

    @property
    def is_fitted(self) -> bool:
        """Обучена ли модель."""
        return self._fitted
