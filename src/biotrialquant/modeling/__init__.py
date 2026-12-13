"""Causal feature engineering, predictive modeling, calibration, and evaluation."""

from biotrialquant.modeling.evaluation import (
    bootstrap_metric_ci,
    compute_ece,
    evaluate_models_on_test,
)
from biotrialquant.modeling.features import (
    BIOMARKER_REGEX,
    STRUCTURED_FEATURE_NAMES,
    CausalFeaturePipeline,
    chronological_split,
    compute_causal_sponsor_features,
)
from biotrialquant.modeling.models import (
    IsotonicCalibrator,
    PlattCalibrator,
    TrainedModelArtifact,
    predict_calibrated_probabilities,
    train_and_calibrate_models,
)

__all__ = [
    "BIOMARKER_REGEX",
    "CausalFeaturePipeline",
    "IsotonicCalibrator",
    "PlattCalibrator",
    "STRUCTURED_FEATURE_NAMES",
    "TrainedModelArtifact",
    "bootstrap_metric_ci",
    "chronological_split",
    "compute_causal_sponsor_features",
    "compute_ece",
    "evaluate_models_on_test",
    "predict_calibrated_probabilities",
    "train_and_calibrate_models",
]
