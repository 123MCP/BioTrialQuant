"""Predictive models and post-hoc probability calibrators (Platt and Isotonic)."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from biotrialquant.schemas import CalibrationMethod

_LR_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _make_logistic_regression(
    c_value: float,
    max_iter: int = 1000,
    random_state: int = 42,
) -> LogisticRegression:
    """Instantiate LogisticRegression cleanly without deprecation warnings."""
    if _LR_USES_ALPHA:
        return LogisticRegression(
            alpha=1.0 / c_value,
            max_iter=max_iter,
            random_state=random_state,
        )
    return LogisticRegression(
        C=c_value,
        max_iter=max_iter,
        random_state=random_state,
    )


class _ConstantBinaryEstimator:
    """Fallback constant-probability binary estimator for degenerate single-class splits."""

    def __init__(self, positive_prob: float, n_features: int) -> None:
        self.positive_prob = float(np.clip(positive_prob, 0.0, 1.0))
        self.coef_ = np.zeros((1, n_features), dtype=np.float64)
        self.feature_importances_ = np.zeros(n_features, dtype=np.float64)

    def predict_proba(self, x: np.ndarray) -> NDArray[np.float64]:
        n = x.shape[0]
        pos = np.full(n, self.positive_prob, dtype=np.float64)
        return np.column_stack([1.0 - pos, pos])


class PlattCalibrator:
    """Post-hoc Platt scaling using logit-transformed predicted probabilities."""

    def __init__(
        self,
        c: float = 1e6,
        max_iter: int = 1000,
        random_state: int = 42,
    ) -> None:
        self.c = c
        self.max_iter = max_iter
        self.random_state = random_state
        self._lr: LogisticRegression | None = None
        self._constant_prob: float | None = None
        self._fitted = False

    def fit(self, probs: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        """Fit logistic calibration strictly on validation predicted probabilities and labels."""
        p_arr = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        if p_arr.size == 0 or p_arr.size != y_arr.size:
            raise ValueError("PlattCalibrator.fit requires non-empty aligned probs and y arrays.")

        if np.unique(y_arr).size < 2:
            self._constant_prob = float(np.clip(np.mean(y_arr), 0.0, 1.0))
            self._lr = None
            self._fitted = True
            return self

        logits = logit(p_arr).reshape(-1, 1)
        lr = _make_logistic_regression(
            c_value=self.c,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        lr.fit(logits, y_arr)
        self._lr = lr
        self._constant_prob = None
        self._fitted = True
        return self

    def predict(self, probs: np.ndarray) -> NDArray[np.float64]:
        """Return 1D calibrated positive-class probabilities in ``[0.0, 1.0]``."""
        if not self._fitted:
            raise RuntimeError("PlattCalibrator must be fit before calling predict().")

        p_arr = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        if p_arr.size == 0:
            return np.zeros(0, dtype=np.float64)
        if self._constant_prob is not None:
            return np.full(p_arr.size, self._constant_prob, dtype=np.float64)

        assert self._lr is not None
        logits = logit(p_arr).reshape(-1, 1)
        calibrated = np.asarray(self._lr.predict_proba(logits)[:, 1], dtype=np.float64)
        return np.clip(calibrated, 0.0, 1.0)

    def predict_proba(self, probs: np.ndarray) -> NDArray[np.float64]:
        """Return 2D ``(n, 2)`` calibrated class probabilities ``[1 - p, p]``."""
        pos = self.predict(probs)
        return np.column_stack([1.0 - pos, pos])


class IsotonicCalibrator:
    """Post-hoc monotonic isotonic regression probability calibrator."""

    def __init__(self) -> None:
        self._iso: IsotonicRegression = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            out_of_bounds="clip",
        )
        self._constant_prob: float | None = None
        self._fitted = False

    def fit(self, probs: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        """Fit isotonic calibration strictly on validation predicted probabilities and labels."""
        p_arr = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if p_arr.size == 0 or p_arr.size != y_arr.size:
            raise ValueError(
                "IsotonicCalibrator.fit requires non-empty aligned probs and y arrays."
            )

        if p_arr.size < 2 or np.unique(y_arr).size < 2:
            self._constant_prob = float(np.clip(np.mean(y_arr), 0.0, 1.0))
            self._fitted = True
            return self

        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._iso.fit(p_arr, y_arr)
        self._constant_prob = None
        self._fitted = True
        return self

    def predict(self, probs: np.ndarray) -> NDArray[np.float64]:
        """Return 1D calibrated positive-class probabilities in ``[0.0, 1.0]``."""
        if not self._fitted:
            raise RuntimeError("IsotonicCalibrator must be fit before calling predict().")

        p_arr = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
        if p_arr.size == 0:
            return np.zeros(0, dtype=np.float64)
        if self._constant_prob is not None:
            return np.full(p_arr.size, self._constant_prob, dtype=np.float64)

        calibrated = np.asarray(self._iso.predict(p_arr), dtype=np.float64)
        return np.clip(calibrated, 0.0, 1.0)

    def predict_proba(self, probs: np.ndarray) -> NDArray[np.float64]:
        """Return 2D ``(n, 2)`` calibrated class probabilities ``[1 - p, p]``."""
        pos = self.predict(probs)
        return np.column_stack([1.0 - pos, pos])


@dataclass
class TrainedModelArtifact:
    """Container holding a fitted base model, optional post-hoc calibrator, and val score."""

    model_key: str
    base_model: str
    calibration_method: CalibrationMethod
    uses_nlp: bool
    estimator: Any
    calibrator: PlattCalibrator | IsotonicCalibrator | None
    val_brier_score: float
    feature_importances: dict[str, float] = field(default_factory=dict)


def _extract_normalized_importances(
    estimator: Any,
    feature_names: list[str],
) -> dict[str, float]:
    """Extract normalized non-negative feature importances mapped by feature name."""
    if hasattr(estimator, "coef_"):
        raw = np.abs(np.asarray(estimator.coef_, dtype=np.float64).ravel())
    elif hasattr(estimator, "feature_importances_"):
        raw = np.abs(np.asarray(estimator.feature_importances_, dtype=np.float64).ravel())
    else:
        raw = np.zeros(len(feature_names), dtype=np.float64)

    if raw.size != len(feature_names):
        return {}

    total = float(np.sum(raw))
    normalized = (raw / total) if total > 0.0 else np.zeros_like(raw)
    paired = sorted(
        ((name, float(val)) for name, val in zip(feature_names, normalized, strict=True)),
        key=lambda item: item[1],
        reverse=True,
    )
    return dict(paired)


def predict_calibrated_probabilities(
    artifact: TrainedModelArtifact,
    X_struct: np.ndarray,
    X_full: np.ndarray,
) -> NDArray[np.float64]:
    """Predict calibrated positive-class probabilities for ``artifact`` on aligned matrices."""
    X = X_full if artifact.uses_nlp else X_struct
    if X.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    raw_probs = np.asarray(artifact.estimator.predict_proba(X)[:, 1], dtype=np.float64)
    if artifact.calibrator is None:
        return np.clip(raw_probs, 0.0, 1.0)
    return artifact.calibrator.predict(raw_probs)


def train_and_calibrate_models(
    X_struct_train: np.ndarray,
    X_full_train: np.ndarray,
    y_train: np.ndarray,
    X_struct_val: np.ndarray,
    X_full_val: np.ndarray,
    y_val: np.ndarray,
    struct_names: list[str],
    full_names: list[str],
    seed: int = 42,
) -> dict[str, TrainedModelArtifact]:
    """Train 3 base models on train and fit 3 post-hoc calibration schemes strictly on val."""
    y_tr = np.asarray(y_train, dtype=np.int64).ravel()
    y_va = np.asarray(y_val, dtype=np.int64).ravel()

    single_class = np.unique(y_tr).size < 2
    base_specs: list[tuple[str, bool, np.ndarray, np.ndarray, list[str], Any]] = [
        (
            "logreg_structured",
            False,
            X_struct_train,
            X_struct_val,
            struct_names,
            _ConstantBinaryEstimator(float(np.mean(y_tr)), X_struct_train.shape[1])
            if single_class
            else _make_logistic_regression(c_value=1.0, max_iter=1000, random_state=seed),
        ),
        (
            "logreg_nlp",
            True,
            X_full_train,
            X_full_val,
            full_names,
            _ConstantBinaryEstimator(float(np.mean(y_tr)), X_full_train.shape[1])
            if single_class
            else _make_logistic_regression(c_value=1.0, max_iter=1000, random_state=seed),
        ),
        (
            "lightgbm_nlp",
            True,
            X_full_train,
            X_full_val,
            full_names,
            _ConstantBinaryEstimator(float(np.mean(y_tr)), X_full_train.shape[1])
            if single_class
            else LGBMClassifier(
                max_depth=4,
                num_leaves=15,
                min_child_samples=max(2, min(15, len(y_tr) // 4)),
                n_estimators=150,
                learning_rate=0.05,
                n_jobs=2,
                random_state=seed,
                verbose=-1,
            ),
        ),
    ]

    artifacts: dict[str, TrainedModelArtifact] = {}
    calibration_methods: tuple[CalibrationMethod, ...] = ("none", "platt", "isotonic")

    for base_name, uses_nlp, X_tr, X_va, feat_names, estimator in base_specs:
        if not single_class:
            estimator.fit(X_tr, y_tr)

        val_raw_probs = np.asarray(estimator.predict_proba(X_va)[:, 1], dtype=np.float64)
        importances = _extract_normalized_importances(estimator, feat_names)

        for cal_method in calibration_methods:
            calibrator: PlattCalibrator | IsotonicCalibrator | None
            if cal_method == "none":
                calibrator = None
                val_cal_probs = np.clip(val_raw_probs, 0.0, 1.0)
            elif cal_method == "platt":
                calibrator = PlattCalibrator(c=1e6, max_iter=1000, random_state=seed).fit(
                    val_raw_probs,
                    y_va,
                )
                val_cal_probs = calibrator.predict(val_raw_probs)
            else:
                calibrator = IsotonicCalibrator().fit(val_raw_probs, y_va)
                val_cal_probs = calibrator.predict(val_raw_probs)

            val_brier = float(brier_score_loss(y_va, val_cal_probs))
            model_key = f"{base_name}__{cal_method}"
            artifacts[model_key] = TrainedModelArtifact(
                model_key=model_key,
                base_model=base_name,
                calibration_method=cal_method,
                uses_nlp=uses_nlp,
                estimator=estimator,
                calibrator=calibrator,
                val_brier_score=val_brier,
                feature_importances=importances,
            )

    return artifacts


__all__ = [
    "IsotonicCalibrator",
    "PlattCalibrator",
    "TrainedModelArtifact",
    "predict_calibrated_probabilities",
    "train_and_calibrate_models",
]
