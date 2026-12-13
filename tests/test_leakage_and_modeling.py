"""Tests for anti-leakage chronological splitting, causal features, and model calibration."""

from __future__ import annotations

import inspect
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import sparse

from biotrialquant.data import build_labeled_trajectories, load_trials_snapshot
from biotrialquant.modeling import (
    CausalFeaturePipeline,
    chronological_split,
    compute_causal_sponsor_features,
    compute_ece,
    evaluate_models_on_test,
    train_and_calibrate_models,
)
from biotrialquant.schemas import BootstrapMetricCI, ModelEvaluationResult

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SNAPSHOT_PATH = REPO_ROOT / "data" / "sample" / "trials_snapshot.parquet"


def _to_polars(df: Any) -> pl.DataFrame:
    """Convert a Polars or Pandas DataFrame into a Polars DataFrame."""
    if isinstance(df, pl.DataFrame):
        return df
    return pl.from_pandas(df)


def _call_with_df_adapter(fn: Any, df: pl.DataFrame, *extra_args: Any, **kwargs: Any) -> Any:
    """Call a modeling function supporting either Polars or Pandas DataFrames."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    ann = str(params[0].annotation) if params else ""
    if "pandas" in ann or "pd.DataFrame" in ann:
        return fn(df.to_pandas(), *extra_args, **kwargs)
    try:
        return fn(df, *extra_args, **kwargs)
    except (TypeError, AttributeError):
        return fn(df.to_pandas(), *extra_args, **kwargs)


def _unpack_split(split_result: Any) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Unpack chronological_split output into (train_df, val_df, test_df) Polars DataFrames."""
    if isinstance(split_result, tuple) and len(split_result) == 3:
        tr, va, te = split_result
    elif isinstance(split_result, dict):
        tr, va, te = split_result["train"], split_result["val"], split_result["test"]
    else:
        tr, va, te = split_result.train, split_result.val, split_result.test
    return _to_polars(tr), _to_polars(va), _to_polars(te)


def _make_synthetic_labeled_df(n_rows: int = 120) -> pl.DataFrame:
    """Generate a deterministic, chronologically ordered synthetic labeled trial dataset."""
    sponsors = [
        ("Alpha Oncology Inc.", "INDUSTRY"),
        ("Beta Therapeutics LLC", "INDUSTRY"),
        ("National Heart Institute", "NIH"),
        ("Gamma Academic Center", "OTHER"),
        ("Delta Biopharma Corp.", "INDUSTRY"),
    ]
    areas = ["Oncology", "Cardiology"]
    phases = ["PHASE1", "PHASE2"]
    allocations = ["RANDOMIZED", "NON_RANDOMIZED", "NA"]
    maskings = ["DOUBLE", "OPEN_LABEL", "NONE"]

    base_start = date(2014, 1, 1)
    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        start_dt = base_start + timedelta(days=i * 30)
        comp_dt = start_dt + timedelta(days=360 + (i % 5) * 30)
        sponsor_name, sponsor_cls = sponsors[i % len(sponsors)]
        area = areas[i % 2]
        phase = phases[(i // 2) % 2]
        enrollment = 40 + (i % 8) * 35 + (40 if sponsor_cls == "INDUSTRY" else 0)
        # Balanced deterministic label pattern with realistic signal across entire timeline
        score = (
            (1 if sponsor_cls == "INDUSTRY" else 0)
            + (1 if enrollment >= 150 else 0)
            + (1 if phase == "PHASE2" else 0)
            + (i % 3)
        )
        label = 1 if score >= 3 else 0
        rows.append(
            {
                "nct_id": f"NCT{90000000 + i:08d}",
                "brief_title": (
                    f"{phase} randomized study of drug_{i} in {area.lower()} patients"
                ),
                "therapeutic_area": area,
                "phase": phase,
                "transition": "PHASE1_TO_PHASE2" if phase == "PHASE1" else "PHASE2_TO_PHASE3",
                "raw_phases": [phase],
                "overall_status": "COMPLETED" if label == 1 or i % 4 != 0 else "TERMINATED",
                "start_date": start_dt,
                "primary_completion_date": comp_dt - timedelta(days=30),
                "completion_date": comp_dt,
                "enrollment_count": enrollment,
                "allocation": allocations[i % len(allocations)],
                "masking": maskings[i % len(maskings)],
                "intervention_model": "PARALLEL" if i % 2 == 0 else "SINGLE_GROUP",
                "num_arms": 2 if i % 2 == 0 else 1,
                "lead_sponsor_name": sponsor_name,
                "sponsor_class": sponsor_cls,
                "interventions": [f"drug_{i}"],
                "primary_drug_key": f"drug_{i}",
                "primary_outcomes": [
                    "Overall Survival" if area == "Oncology" else "Major Adverse Cardiac Events"
                ],
                "eligibility_criteria": (
                    "Inclusion Criteria: Age >= 18 years, ECOG 0-1, adequate organ function."
                ),
                "label": label,
            }
        )
    return pl.DataFrame(rows)


def _find_column(columns: list[str], preferred: tuple[str, ...], tokens: tuple[str, ...]) -> str:
    """Locate a feature column by exact name preference or descriptive substring tokens."""
    for name in preferred:
        if name in columns:
            return name
    for col in columns:
        low = col.lower()
        if all(tok in low for tok in tokens):
            return col
    raise AssertionError(f"Could not find column matching {preferred} / {tokens} in {columns}")


def _assert_finite_matrix(mat: Any) -> None:
    """Verify feature matrix has no NaN or infinite values."""
    if sparse.issparse(mat):
        arr = mat.data
    elif isinstance(mat, pl.DataFrame):
        arr = mat.to_numpy()
    elif hasattr(mat, "to_numpy"):
        arr = mat.to_numpy()
    else:
        arr = np.asarray(mat)
    assert np.all(np.isfinite(arr))


def test_chronological_split_temporal_ordering_invariant() -> None:
    """Verify chronological_split enforces non-overlapping temporal partitions."""
    synthetic_df = _make_synthetic_labeled_df(n_rows=100)
    # Shuffle rows first to prove split sorts chronologically rather than trusting input order
    shuffled_df = synthetic_df.sample(fraction=1.0, shuffle=True, seed=7)

    split_out = _call_with_df_adapter(chronological_split, shuffled_df)
    train_df, val_df, test_df = _unpack_split(split_out)

    assert train_df.height > 0 and val_df.height > 0 and test_df.height > 0
    assert train_df.height + val_df.height + test_df.height == synthetic_df.height

    tr_dates = train_df["start_date"].to_list()
    va_dates = val_df["start_date"].to_list()
    te_dates = test_df["start_date"].to_list()

    assert max(tr_dates) < min(va_dates)
    assert max(va_dates) < min(te_dates)

    if SAMPLE_SNAPSHOT_PATH.exists():
        snapshot = (
            load_trials_snapshot(SAMPLE_SNAPSHOT_PATH)
            if inspect.signature(load_trials_snapshot).parameters
            else load_trials_snapshot()  # type: ignore[call-arg]
        )
        labeled = build_labeled_trajectories(snapshot)  # type: ignore[arg-type]
        labeled_pl = _to_polars(labeled[0] if isinstance(labeled, tuple) else labeled)
        snap_split = _call_with_df_adapter(chronological_split, labeled_pl)
        s_tr, s_va, s_te = _unpack_split(snap_split)
        s_tr_dates = [d for d in s_tr["start_date"].to_list() if d is not None]
        s_va_dates = [d for d in s_va["start_date"].to_list() if d is not None]
        s_te_dates = [d for d in s_te["start_date"].to_list() if d is not None]
        if s_tr_dates and s_va_dates and s_te_dates:
            assert max(s_tr_dates) <= min(s_va_dates) <= max(s_va_dates) <= min(s_te_dates)


def test_causal_sponsor_track_record_invariant() -> None:
    """Verify sponsor prior features only count trials completed strictly before start_date."""
    timeline = pl.DataFrame(
        [
            {
                "nct_id": "NCT10000001",
                "brief_title": "Trial 1",
                "therapeutic_area": "Oncology",
                "phase": "PHASE1",
                "overall_status": "COMPLETED",
                "start_date": date(2016, 1, 1),
                "primary_completion_date": date(2017, 1, 1),
                "completion_date": date(2017, 1, 1),
                "lead_sponsor_name": "Sponsor X Pharma Inc.",
                "sponsor_class": "INDUSTRY",
                "primary_drug_key": "drug_a",
                "label": 1,
            },
            {
                "nct_id": "NCT10000002",
                "brief_title": "Trial 2",
                "therapeutic_area": "Oncology",
                "phase": "PHASE1",
                "overall_status": "COMPLETED",
                "start_date": date(2018, 1, 1),
                "primary_completion_date": date(2020, 1, 1),
                "completion_date": date(2020, 1, 1),
                "lead_sponsor_name": "Sponsor X Pharma Inc.",
                "sponsor_class": "INDUSTRY",
                "primary_drug_key": "drug_b",
                "label": 0,
            },
            {
                "nct_id": "NCT10000003",
                "brief_title": "Trial 3",
                "therapeutic_area": "Oncology",
                "phase": "PHASE1",
                "overall_status": "COMPLETED",
                "start_date": date(2019, 1, 1),
                "primary_completion_date": date(2021, 1, 1),
                "completion_date": date(2021, 1, 1),
                "lead_sponsor_name": "Sponsor X Pharma Inc.",
                "sponsor_class": "INDUSTRY",
                "primary_drug_key": "drug_c",
                "label": 1,
            },
            {
                "nct_id": "NCT10000004",
                "brief_title": "Trial 4",
                "therapeutic_area": "Oncology",
                "phase": "PHASE1",
                "overall_status": "COMPLETED",
                "start_date": date(2022, 1, 1),
                "primary_completion_date": date(2023, 1, 1),
                "completion_date": date(2023, 1, 1),
                "lead_sponsor_name": "Sponsor X Pharma Inc.",
                "sponsor_class": "INDUSTRY",
                "primary_drug_key": "drug_d",
                "label": 0,
            },
        ]
    )

    prior = 0.4
    counts, rates = compute_causal_sponsor_features(timeline, timeline, prior_rate=prior)
    ids = timeline["nct_id"].to_list()
    c = dict(zip(ids, counts.tolist(), strict=True))
    r = dict(zip(ids, rates.tolist(), strict=True))

    assert c["NCT10000001"] == 0
    assert c["NCT10000002"] == 1
    # Trial 2 completed 2020-01-01 AFTER Trial 3 started 2019-01-01 -> must NOT be counted
    assert c["NCT10000003"] == 1
    assert c["NCT10000004"] == 3

    assert math.isclose(r["NCT10000001"], prior, abs_tol=1e-12)
    assert r["NCT10000002"] > r["NCT10000001"]
    assert math.isclose(r["NCT10000003"], r["NCT10000002"], abs_tol=1e-12)
    # Exact Bayesian-smoothed values: (successes + alpha*prior) / (count + alpha), alpha = 5
    assert math.isclose(r["NCT10000002"], (1 + 5 * prior) / (1 + 5), abs_tol=1e-12)
    # Trial 4 sees Trials 1-3 (labels 1, 0, 1 -> 2 successes)
    assert math.isclose(r["NCT10000004"], (2 + 5 * prior) / (3 + 5), abs_tol=1e-12)

    # Order invariance: shuffled rows must yield identical per-NCT features
    shuffled = timeline[[3, 1, 0, 2]]
    s_counts, s_rates = compute_causal_sponsor_features(shuffled, shuffled, prior_rate=prior)
    s_ids = shuffled["nct_id"].to_list()
    sc = dict(zip(s_ids, s_counts.tolist(), strict=True))
    sr = dict(zip(s_ids, s_rates.tolist(), strict=True))
    for nct in ids:
        assert sc[nct] == c[nct]
        assert math.isclose(sr[nct], r[nct], abs_tol=1e-12)


def test_compute_ece_bounds_and_exact_cases() -> None:
    """Verify ECE is bounded in [0, 1] and matches exact calibrated/miscalibrated values."""
    ece_perfect_raw = compute_ece(
        np.array([0, 1, 0, 1], dtype=int),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=float),
    )
    ece_perfect = float(
        ece_perfect_raw[0] if isinstance(ece_perfect_raw, tuple) else ece_perfect_raw
    )
    assert 0.0 <= ece_perfect <= 1.0
    assert math.isclose(ece_perfect, 0.0, abs_tol=1e-9)

    ece_bad_raw = compute_ece(
        np.array([0, 0, 0, 0], dtype=int),
        np.array([0.9, 0.9, 0.9, 0.9], dtype=float),
    )
    ece_bad = float(ece_bad_raw[0] if isinstance(ece_bad_raw, tuple) else ece_bad_raw)
    assert 0.0 <= ece_bad <= 1.0
    assert math.isclose(ece_bad, 0.9, abs_tol=1e-6)


def test_end_to_end_pipeline_calibration_and_bootstrap_cis() -> None:
    """Verify end-to-end CausalFeaturePipeline, model training, calibration, and test evaluation."""
    df = _make_synthetic_labeled_df(n_rows=120)
    train_df, val_df, test_df = _unpack_split(_call_with_df_adapter(chronological_split, df))

    pipeline = CausalFeaturePipeline()
    pipeline.fit(train_df)
    X_struct_train, X_full_train, struct_names, full_names = pipeline.transform(train_df, train_df)
    X_struct_val, X_full_val, _, _ = pipeline.transform(val_df, train_df)
    train_val_df = pl.concat([train_df, val_df], how="vertical_relaxed")
    X_struct_test, X_full_test, _, _ = pipeline.transform(test_df, train_val_df)

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    assert X_full_train.shape[0] == train_df.height
    assert X_full_val.shape[0] == val_df.height
    assert X_full_test.shape[0] == test_df.height
    assert X_full_train.shape[1] == X_full_val.shape[1] == X_full_test.shape[1] > 0
    assert X_struct_train.shape[1] == len(struct_names) > 0
    _assert_finite_matrix(X_struct_train)
    _assert_finite_matrix(X_full_train)
    _assert_finite_matrix(X_full_val)
    _assert_finite_matrix(X_full_test)

    artifacts = train_and_calibrate_models(
        X_struct_train,
        X_full_train,
        y_train,
        X_struct_val,
        X_full_val,
        y_val,
        struct_names,
        full_names,
        seed=42,
    )
    eval_results, _, best_key = evaluate_models_on_test(
        artifacts,
        X_struct_test,
        X_full_test,
        y_test,
        test_df,
        n_boot=200,
        seed=42,
    )
    assert best_key in artifacts
    assert len(eval_results) > 0

    for res in eval_results:
        assert isinstance(res, ModelEvaluationResult)
        assert res.n_test == test_df.height
        assert 0.0 <= res.val_brier_score <= 1.0
        assert len(res.y_prob) == test_df.height
        assert all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in res.y_prob)
        assert 0.0 <= res.ece.estimate <= 1.0
        assert 0.0 <= res.brier_score.estimate <= 1.0
        assert 0.0 <= res.roc_auc.estimate <= 1.0
        assert 0.0 <= res.pr_auc.estimate <= 1.0

        for metric in (res.roc_auc, res.pr_auc, res.brier_score, res.log_loss, res.ece):
            assert isinstance(metric, BootstrapMetricCI)
            assert math.isfinite(metric.ci_low)
            assert math.isfinite(metric.estimate)
            assert math.isfinite(metric.ci_high)
            assert metric.ci_low <= metric.estimate <= metric.ci_high
