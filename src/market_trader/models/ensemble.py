# -*- coding: utf-8 -*-
"""Гетерогенный ансамбль CatBoost + LightGBM + XGBoost с калибровкой."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

logger = logging.getLogger(__name__)


# ── Протокол модели (鸭子 тип) ──────────────────────────────────────────

class _ClfProto(Protocol):
    """Минимальный интерфейс классификатора."""

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> Any: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


# ── Конфигурация одной базовой модели ────────────────────────────────────

@dataclass
class BaseModelConfig:
    """Гиперпараметры одной базовой модели в ансамбле."""

    name: str  # "catboost", "lightgbm", "xgboost"
    iterations: int = 150
    depth: int = 8
    learning_rate: float = 0.1
    random_seed: int = 0


# ── Фабрики моделей ──────────────────────────────────────────────────────

def _make_catboost(cfg: BaseModelConfig) -> _ClfProto:
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=cfg.iterations,
        depth=cfg.depth,
        learning_rate=cfg.learning_rate,
        random_seed=cfg.random_seed,
        verbose=False,
        task_type="CPU",
    )


def _make_lightgbm(cfg: BaseModelConfig) -> _ClfProto:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=cfg.iterations,
        max_depth=cfg.depth,
        learning_rate=cfg.learning_rate,
        random_state=cfg.random_seed,
        verbose=-1,
        n_jobs=-1,
    )


def _make_xgboost(cfg: BaseModelConfig) -> _ClfProto:
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=cfg.iterations,
        max_depth=cfg.depth,
        learning_rate=cfg.learning_rate,
        random_state=cfg.random_seed,
        verbosity=0,
        n_jobs=-1,
        use_label_encoder=False,
        eval_metric="mlogloss",
    )


_FACTORY = {
    "catboost": _make_catboost,
    "lightgbm": _make_lightgbm,
    "xgboost": _make_xgboost,
}


# ── Ансамбль ─────────────────────────────────────────────────────────────

class Ensemble:
    """Гетерогенный ансамбль boosting-моделей.

    Позволяет создавать произвольное количество базовых моделей трёх типов
    (CatBoost, LightGBM, XGBoost), обучать их на бутстрап-подвыборках
    и агрегировать предсказания.

    Parameters
    ----------
    n_models : int
        Общее количество базовых моделей в ансамбле.
    bagging_frac : float
        Доля выборки для бутстрапа (0..1).
    depth : int
        Глубина деревьев (одинакова для всех моделей).
    iterations : int
        Количество итераций.
    base_types : list[str] | None
        Какие типы моделей включить. По умолчанию ``["catboost", "lightgbm", "xgboost"]``.
    """

    def __init__(
        self,
        n_models: int = 15,
        bagging_frac: float = 0.75,
        depth: int = 8,
        iterations: int = 150,
        base_types: Optional[list[str]] = None,
    ) -> None:
        self.n_models = n_models
        self.bagging_frac = bagging_frac
        self.base_types = base_types or ["catboost", "lightgbm", "xgboost"]
        self.depth = depth
        self.iterations = iterations

        self._models: list[_ClfProto] = []
        self._configs: list[BaseModelConfig] = []

    # ── Обучение ────────────────────────────────────────────────────

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Ensemble:
        """Обучить все базовые модели ансамбля.

        Каждая модель обучается на бутстрап-подвыборке. Модели
        распределяются равномерно по типам из ``self.base_types``.

        Parameters
        ----------
        X : pd.DataFrame
            Признаки (без колонки ``labels``).
        y : pd.Series
            Целевая переменная.

        Returns
        -------
        Ensemble
            self (для цепочечного вызова).
        """
        self._models.clear()
        self._configs.clear()

        n_types = len(self.base_types)
        for i in range(self.n_models):
            backend = self.base_types[i % n_types]
            cfg = BaseModelConfig(
                name=backend,
                iterations=self.iterations,
                depth=self.depth,
                random_seed=i,
            )
            self._configs.append(cfg)

            sample_idx = X.sample(frac=self.bagging_frac, replace=True, random_state=i).index
            X_bag = X.loc[sample_idx]
            y_bag = y.loc[sample_idx]

            model = _FACTORY[backend](cfg)
            model.fit(X_bag, y_bag)
            self._models.append(model)

            logger.info(
                "Модель %d/%d (%s, seed=%d) обучена",
                i + 1,
                self.n_models,
                backend,
                i,
            )

        return self

    # ── Предсказание ────────────────────────────────────────────────

    def predict_proba_matrix(self, X: pd.DataFrame) -> np.ndarray:
        """Получить матрицу вероятностей от всех моделей (n_models × n_samples × n_classes).

        Parameters
        ----------
        X : pd.DataFrame
            Признаки.

        Returns
        -------
        np.ndarray
            Массив формы ``(n_models, n_samples, n_classes)``.
        """
        all_proba = []
        for model in self._models:
            proba = model.predict_proba(X)
            all_proba.append(proba)
        return np.array(all_proba)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Средняя вероятность по всем моделям ансамбля.

        Parameters
        ----------
        X : pd.DataFrame
            Признаки.

        Returns
        -------
        np.ndarray
            Массив формы ``(n_samples, n_classes)``.
        """
        return self.predict_proba_matrix(X).mean(axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Предсказанный класс (argmax от средней вероятности).

        Parameters
        ----------
        X : pd.DataFrame
            Признаки.

        Returns
        -------
        np.ndarray
            Массив меток классов.
        """
        return np.argmax(self.predict_proba(X), axis=1)

    # ── Мета-признаки для калибратора ───────────────────────────────

    def meta_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Создать мета-признаки: средние proba для каждого класса + per-model proba.

        Parameters
        ----------
        X : pd.DataFrame
            Признаки.

        Returns
        -------
        pd.DataFrame
            Мета-признаки (n_samples × (n_classes + n_models × n_classes)).
        """
        proba_matrix = self.predict_proba_matrix(X)  # (n_models, n_samples, n_classes)
        n_models, n_samples, n_classes = proba_matrix.shape

        rows: dict[str, np.ndarray] = {}

        # Средние вероятности
        avg = proba_matrix.mean(axis=0)
        for cls in range(n_classes):
            rows[f"avg_proba_{cls}"] = avg[:, cls]

        # Std вероятностей (дисагримент ансамбля)
        std = proba_matrix.std(axis=0)
        for cls in range(n_classes):
            rows[f"std_proba_{cls}"] = std[:, cls]

        # Вероятности каждой модели
        for m in range(n_models):
            for cls in range(n_classes):
                rows[f"model_{m}_proba_{cls}"] = proba_matrix[m, :, cls]

        return pd.DataFrame(rows, index=X.index)


# ── Калибратор ───────────────────────────────────────────────────────────

class Calibrator:
    """Калибровочная модель поверх ансамбля.

    Обучается на мета-признаках ансамбля (вероятности, дисперсия)
    и может также использовать признак **режима рынка** от HMM-детектора.

    Parameters
    ----------
    model : Any | None
        Любой sklearn-совместимый классификатор. По умолчанию — LogisticRegression.
    """

    def __init__(self, model: Any = None) -> None:
        self._model = model or LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            multi_class="multinomial",
        )
        self._fitted = False

    def fit(
        self,
        meta_features: pd.DataFrame,
        y: pd.Series,
        regime: Optional[np.ndarray] = None,
    ) -> Calibrator:
        """Обучить калибратор.

        Parameters
        ----------
        meta_features : pd.DataFrame
            Мета-признаки от :meth:`Ensemble.meta_features`.
        y : pd.Series
            Истинные метки на валидационном множестве.
        regime : np.ndarray | None
            Предсказанные HMM-режимы (добавляются как дополнительный признак).

        Returns
        -------
        Calibrator
            self.
        """
        X = meta_features.copy()
        if regime is not None:
            X["regime"] = regime

        self._model.fit(X, y)
        self._fitted = True

        train_acc = accuracy_score(y, self._model.predict(X))
        logger.info("Калибратор обучен. Accuracy на val: %.4f", train_acc)
        return self

    def predict(self, meta_features: pd.DataFrame, regime: Optional[np.ndarray] = None) -> np.ndarray:
        """Предсказать калиброванный класс.

        Parameters
        ----------
        meta_features : pd.DataFrame
            Мета-признаки ансамбля.
        regime : np.ndarray | None
            Текущий режим рынка.

        Returns
        -------
        np.ndarray
        """
        if not self._fitted:
            raise RuntimeError("Калибратор не обучён. Сначала вызовите fit().")
        X = meta_features.copy()
        if regime is not None:
            X["regime"] = regime
        return self._model.predict(X)

    def predict_proba(
        self,
        meta_features: pd.DataFrame,
        regime: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Калиброванные вероятности."""
        if not self._fitted:
            raise RuntimeError("Калибратор не обучён. Сначала вызовите fit().")
        X = meta_features.copy()
        if regime is not None:
            X["regime"] = regime
        return self._model.predict_proba(X)
