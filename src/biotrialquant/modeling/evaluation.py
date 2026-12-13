"""Test-set calibration evaluation, stratified bootstrap CIs, and subgroup calibration audit."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import rankdata

from biotrialquant.modeling.models import TrainedModelArtifact, predict_calibrated_probabilities
from biotrialquant.schemas import (
    BootstrapMetricCI,
    ModelEvaluationResult,
    SubgroupCalibrationRow,
)


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[float], list[float], list[int]]:
    """Compute Expected Calibration Error across ``n_bins`` uniform bins on ``[0.0, 1.0]``."""
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}.")

    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if y_t.size != y_p.size:
        raise ValueError("y_true and y_prob must have equal length.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = y_t.size
    if n == 0:
        midpoints = [float(0.5 * (edges[i] + edges[i + 1])) for i in range(n_bins)]
        return 0.0, midpoints, [0.0] * n_bins, [0] * n_bins

    bin_idx = np.searchsorted(edges[1:-1], y_p, side="right")
    counts = np.bincount(bin_idx, minlength=n_bins)
    sum_pred = np.bincount(bin_idx, weights=y_p, minlength=n_bins)
    sum_true = np.bincount(bin_idx, weights=y_t, minlength=n_bins)

    ece = 0.0
    bin_mean_pred: list[float] = []
    bin_mean_true: list[float] = []
    bin_counts: list[int] = []

    for b in range(n_bins):
        cnt = int(counts[b])
        bin_counts.append(cnt)
        if cnt > 0:
            mp = float(sum_pred[b] / cnt)
            mt = float(sum_true[b] / cnt)
            ece += (cnt / n) * abs(mt - mp)
            bin_mean_pred.append(mp)
            bin_mean_true.append(mt)
        else:
            bin_mean_pred.append(float(0.5 * (edges[b] + edges[b + 1])))
            bin_mean_true.append(0.0)

    return float(min(1.0, max(0.0, ece))), bin_mean_pred, bin_mean_true, bin_counts


def _metric_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute ROC AUC safely (returning 0.5 for single-class edge cases)."""
    if y_true.size == 0:
        return 0.5
    pos_mask = y_true == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.asarray(rankdata(y_prob, method="average"), dtype=np.float64)
    auc = (float(np.sum(ranks[pos_mask])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def _metric_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Average Precision (PR AUC) matching sklearn handling of tied scores."""
    if y_true.size == 0:
        return 0.0
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    if n_pos == y_true.size:
        return 1.0
    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = y_prob[order]
    distinct_idx = np.r_[np.nonzero(np.diff(p_sorted))[0], p_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct_idx]
    precision = tps / (distinct_idx + 1)
    recall = tps / float(n_pos)
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.clip(np.sum((recall - recall_prev) * precision), 0.0, 1.0))


def _metric_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score (mean squared probability error)."""
    if y_true.size == 0:
        return 0.0
    return float(np.clip(np.mean((y_prob - y_true) ** 2), 0.0, 1.0))


def _metric_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute binary cross-entropy log loss matching sklearn clipping."""
    if y_true.size == 0:
        return 0.0
    eps = float(np.finfo(np.float64).eps)
    p_clip = np.clip(y_prob, eps, 1.0 - eps)
    loss = -float(np.mean(y_true * np.log(p_clip) + (1.0 - y_true) * np.log(1.0 - p_clip)))
    return float(max(0.0, loss))


def _metric_ece(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute scalar 10-bin ECE."""
    ece, _, _, _ = compute_ece(y_true, y_prob, n_bins=10)
    return ece


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 42,
) -> BootstrapMetricCI:
    """Compute point estimate and stratified bootstrap 95% confidence interval."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_p = np.asarray(y_prob, dtype=np.float64).ravel()
    if y_t.size != y_p.size:
        raise ValueError("y_true and y_prob must have equal length.")

    estimate = float(metric_fn(y_t, y_p))
    if y_t.size == 0 or n_boot <= 0:
        return BootstrapMetricCI(estimate=estimate, ci_low=estimate, ci_high=estimate)

    pos_idx = np.flatnonzero(y_t == 1)
    neg_idx = np.flatnonzero(y_t == 0)
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot, dtype=np.float64)

    if pos_idx.size > 0 and neg_idx.size > 0 and (pos_idx.size + neg_idx.size) == y_t.size:
        n_pos = pos_idx.size
        n_neg = neg_idx.size
        y_boot = np.empty(n_pos + n_neg, dtype=np.int64)
        y_boot[:n_pos] = 1
        y_boot[n_pos:] = 0
        for b in range(n_boot):
            pos_sample = pos_idx[rng.integers(0, n_pos, size=n_pos)]
            neg_sample = neg_idx[rng.integers(0, n_neg, size=n_neg)]
            p_boot = np.concatenate([y_p[pos_sample], y_p[neg_sample]])
            scores[b] = float(metric_fn(y_boot, p_boot))
    else:
        n_total = y_t.size
        for b in range(n_boot):
            idx = rng.integers(0, n_total, size=n_total)
            scores[b] = float(metric_fn(y_t[idx], y_p[idx]))

    ci_low, ci_high = np.percentile(scores, [2.5, 97.5])
    return BootstrapMetricCI(estimate=estimate, ci_low=float(ci_low), ci_high=float(ci_high))


def evaluate_models_on_test(
    artifacts: dict[str, TrainedModelArtifact],
    X_struct_test: np.ndarray,
    X_full_test: np.ndarray,
    y_test: np.ndarray,
    test_df: pl.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[list[ModelEvaluationResult], list[SubgroupCalibrationRow], str]:
    """Evaluate all trained/calibrated models on held-out test split and audit subgroups."""
    if not artifacts:
        raise ValueError("artifacts dictionary cannot be empty.")

    y_t = np.asarray(y_test, dtype=np.int64).ravel()
    if not (y_t.size == test_df.height == X_struct_test.shape[0] == X_full_test.shape[0]):
        raise ValueError("Test arrays and test_df must have matching row counts.")

    ta_values = [str(v or "").strip().lower() for v in test_df["therapeutic_area"].to_list()]
    sc_values = [str(v or "").strip().upper() for v in test_df["sponsor_class"].to_list()]

    subgroup_masks: list[tuple[str, str, NDArray[np.bool_]]] = [
        (
            "therapeutic_area",
            "Oncology",
            np.asarray([v == "oncology" for v in ta_values], dtype=np.bool_),
        ),
        (
            "therapeutic_area",
            "Cardiology",
            np.asarray([v == "cardiology" for v in ta_values], dtype=np.bool_),
        ),
        (
            "sponsor_group",
            "Industry",
            np.asarray([v == "INDUSTRY" for v in sc_values], dtype=np.bool_),
        ),
        (
            "sponsor_group",
            "Academic/Other",
            np.asarray([v != "INDUSTRY" for v in sc_values], dtype=np.bool_),
        ),
    ]

    results: list[ModelEvaluationResult] = []
    subgroup_rows: list[SubgroupCalibrationRow] = []

    for artifact in artifacts.values():
        y_prob = predict_calibrated_probabilities(artifact, X_struct_test, X_full_test)
        y_prob = np.clip(y_prob, 0.0, 1.0)

        _, bin_pred, bin_true, bin_counts = compute_ece(y_t, y_prob, n_bins=10)
        roc_ci = bootstrap_metric_ci(y_t, y_prob, _metric_roc_auc, n_boot=n_boot, seed=seed)
        pr_ci = bootstrap_metric_ci(y_t, y_prob, _metric_pr_auc, n_boot=n_boot, seed=seed)
        brier_ci = bootstrap_metric_ci(y_t, y_prob, _metric_brier, n_boot=n_boot, seed=seed)
        logloss_ci = bootstrap_metric_ci(y_t, y_prob, _metric_log_loss, n_boot=n_boot, seed=seed)
        ece_ci = bootstrap_metric_ci(y_t, y_prob, _metric_ece, n_boot=n_boot, seed=seed)

        results.append(
            ModelEvaluationResult(
                model_key=artifact.model_key,
                base_model=artifact.base_model,
                calibration_method=artifact.calibration_method,
                n_test=int(y_t.size),
                val_brier_score=float(np.clip(artifact.val_brier_score, 0.0, 1.0)),
                roc_auc=roc_ci,
                pr_auc=pr_ci,
                brier_score=brier_ci,
                log_loss=logloss_ci,
                ece=ece_ci,
                y_true=[int(v) for v in y_t.tolist()],
                y_prob=[float(v) for v in y_prob.tolist()],
                reliability_bin_pred=bin_pred,
                reliability_bin_true=bin_true,
                reliability_bin_counts=bin_counts,
                feature_importances=dict(artifact.feature_importances),
            )
        )

        for subgroup_type, subgroup_value, mask in subgroup_masks:
            n_sub = int(np.sum(mask))
            if n_sub == 0:
                pos_rate = 0.0
                sub_brier = 0.0
                sub_ece = 0.0
            else:
                y_sub = y_t[mask]
                p_sub = y_prob[mask]
                pos_rate = float(np.clip(np.mean(y_sub), 0.0, 1.0))
                sub_brier = _metric_brier(y_sub, p_sub)
                sub_ece = _metric_ece(y_sub, p_sub)

            subgroup_rows.append(
                SubgroupCalibrationRow(
                    model_key=artifact.model_key,
                    base_model=artifact.base_model,
                    calibration_method=artifact.calibration_method,
                    subgroup_type=subgroup_type,
                    subgroup_value=subgroup_value,
                    n_samples=n_sub,
                    positive_rate=pos_rate,
                    brier_score=sub_brier,
                    ece=sub_ece,
                )
            )

    best_model_key = min(
        artifacts.values(),
        key=lambda art: (art.val_brier_score, art.model_key),
    ).model_key

    return results, subgroup_rows, best_model_key


__all__ = [
    "bootstrap_metric_ci",
    "compute_ece",
    "evaluate_models_on_test",
]
