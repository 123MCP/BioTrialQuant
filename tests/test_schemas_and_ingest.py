"""Tests for schemas, text/date normalization, data ingestion, and trajectory labeling."""

from __future__ import annotations

import inspect
import math
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import ValidationError

from biotrialquant.data import (
    build_labeled_trajectories,
    compute_empirical_transition_rates,
    load_market_benchmarks,
    load_trials_snapshot,
    parse_study_payload,
    summarize_market_benchmarks,
    wilson_ci,
)
from biotrialquant.schemas import (
    MarketBenchmarkSummary,
    TherapeuticArea,
    TransitionRateSummary,
    TrialRecord,
    normalize_drug_name,
    normalize_sponsor_name,
    parse_ctgov_date,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SNAPSHOT_PATH = REPO_ROOT / "data" / "sample" / "trials_snapshot.parquet"
SAMPLE_BENCHMARKS_PATH = REPO_ROOT / "data" / "sample" / "biotech_benchmarks.csv"
NCT_PATTERN = re.compile(r"^NCT\d{8}$")


def _call_parse_study_payload(
    payload: dict[str, Any],
    therapeutic_area: TherapeuticArea = "Oncology",
) -> TrialRecord | None:
    """Invoke parse_study_payload compatibly whether therapeutic_area is optional or required."""
    sig = inspect.signature(parse_study_payload)
    params = list(sig.parameters.values())
    if len(params) == 1:
        return parse_study_payload(payload)  # type: ignore[call-arg]
    if "therapeutic_area" in sig.parameters:
        return parse_study_payload(payload, therapeutic_area=therapeutic_area)  # type: ignore[call-arg]
    return parse_study_payload(payload, therapeutic_area)  # type: ignore[call-arg]


def _invoke_build_labeled_trajectories(
    records: list[TrialRecord],
) -> tuple[pl.DataFrame, int | None]:
    """Invoke build_labeled_trajectories regardless of list vs DataFrame input or tuple return."""
    sig = inspect.signature(build_labeled_trajectories)
    params = list(sig.parameters.values())
    first_param = params[0] if params else None
    annotation_str = str(first_param.annotation) if first_param is not None else ""

    records_df = pl.DataFrame([r.model_dump() for r in records])
    result: Any
    if "pandas" in annotation_str or "pd.DataFrame" in annotation_str:
        result = build_labeled_trajectories(records_df.to_pandas())  # type: ignore[arg-type]
    elif "DataFrame" in annotation_str:
        result = build_labeled_trajectories(records_df)  # type: ignore[arg-type]
    else:
        try:
            result = build_labeled_trajectories(records)  # type: ignore[arg-type]
        except (TypeError, AttributeError):
            try:
                result = build_labeled_trajectories(records_df)  # type: ignore[arg-type]
            except (TypeError, AttributeError):
                result = build_labeled_trajectories(records_df.to_pandas())  # type: ignore[arg-type]

    censored_count: int | None = None
    if isinstance(result, tuple):
        labeled_raw, censored_raw = result[0], result[1]
        if isinstance(censored_raw, int):
            censored_count = censored_raw
    else:
        labeled_raw = result

    if isinstance(labeled_raw, pl.DataFrame):
        return labeled_raw, censored_count
    return pl.from_pandas(labeled_raw), censored_count


def _extract_label_col(df: pl.DataFrame) -> str:
    """Return the binary target column name in a labeled trajectory table."""
    for candidate in ("label", "target", "progressed", "success"):
        if candidate in df.columns:
            return candidate
    raise AssertionError(f"No recognized label column found in {df.columns}")


def test_normalize_drug_name_strips_noise_and_rejects_comparators() -> None:
    """Verify drug canonicalizer strips prefixes, salts, dosages, and routes."""
    assert normalize_drug_name("Drug: Pembrolizumab (MK-3475) 200 mg IV") == "pembrolizumab"
    assert (
        normalize_drug_name("Biological: Trastuzumab (Herceptin) 8 mg/kg infusion")
        == "trastuzumab"
    )
    assert (
        normalize_drug_name("Drug: Doxorubicin Hydrochloride 50 mg/m2 intravenous")
        == "doxorubicin"
    )
    assert (
        normalize_drug_name("Drug: Atorvastatin Calcium 40 mg oral tablet") == "atorvastatin"
    )
    assert (
        normalize_drug_name("Combination Product: Dabrafenib Mesylate 150 mg capsule")
        == "dabrafenib"
    )

    for comparator in (
        "",
        "placebo",
        "Placebo",
        "Drug: Matched Placebo",
        "Placebo oral tablet",
        "Normal Saline",
        "Other: Normal Saline 0.9% IV",
        "Standard of Care",
        "Drug: Standard of Care",
    ):
        assert normalize_drug_name(comparator) == "", f"Expected empty key for {comparator!r}"


def test_normalize_sponsor_name_and_trial_record_validation() -> None:
    """Verify sponsor normalization and TrialRecord field validators."""
    assert normalize_sponsor_name("Pfizer Inc.") == "pfizer"
    assert normalize_sponsor_name("Moderna Therapeutics, LLC") == "moderna"
    assert normalize_sponsor_name("Bristol-Myers Squibb Pharmaceuticals Co.") == (
        "bristol-myers squibb"
    )

    record = TrialRecord(
        nct_id="nct01234567",
        brief_title="Phase 2 Trial",
        therapeutic_area="Oncology",
        phase="PHASE2",
        overall_status="COMPLETED",
        sponsor_class="industry",  # type: ignore[arg-type]
        interventions=["dexamethasone", "pembrolizumab"],
    )
    assert record.nct_id == "NCT01234567"
    assert record.sponsor_class == "INDUSTRY"
    assert record.primary_drug_key == "pembrolizumab"

    with pytest.raises(ValidationError):
        TrialRecord(
            nct_id="BAD_ID",
            brief_title="Invalid",
            therapeutic_area="Oncology",
            phase="PHASE1",
            overall_status="COMPLETED",
        )


def test_parse_ctgov_date_formats_and_invalid_inputs() -> None:
    """Verify YYYY, YYYY-MM, YYYY-MM-DD, native date/datetime, and invalid inputs."""
    assert parse_ctgov_date("2021-05") == date(2021, 5, 1)
    assert parse_ctgov_date("2020") == date(2020, 1, 1)
    assert parse_ctgov_date("2022-03-14") == date(2022, 3, 14)
    assert parse_ctgov_date(date(2023, 8, 9)) == date(2023, 8, 9)
    assert parse_ctgov_date(datetime(2023, 8, 9, 14, 30)) == date(2023, 8, 9)

    for bad_input in (None, "", "   ", "not-a-date", "1850-01-01", "2150-12-31"):
        assert parse_ctgov_date(bad_input) is None


def test_parse_study_payload_valid_and_missing_fields() -> None:
    """Verify ClinicalTrials.gov v2 JSON parsing on realistic and sparse/invalid payloads."""
    realistic_study: dict[str, Any] = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT04123456",
                "briefTitle": "Phase 2 Study of Examplemab in Non-Small Cell Lung Cancer",
            },
            "statusModule": {
                "overallStatus": "COMPLETED",
                "startDateStruct": {"date": "2019-04-01", "type": "ACTUAL"},
                "primaryCompletionDateStruct": {"date": "2021-05", "type": "ACTUAL"},
                "completionDateStruct": {"date": "2022-01-15", "type": "ACTUAL"},
            },
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": "Example Oncology Inc.", "class": "INDUSTRY"},
            },
            "conditionsModule": {
                "conditions": ["Non-Small Cell Lung Cancer"],
            },
            "designModule": {
                "studyType": "INTERVENTIONAL",
                "phases": ["PHASE2"],
                "designInfo": {
                    "allocation": "RANDOMIZED",
                    "interventionModel": "PARALLEL",
                    "maskingInfo": {"masking": "DOUBLE"},
                },
                "enrollmentInfo": {"count": 120, "type": "ACTUAL"},
            },
            "armsInterventionsModule": {
                "armGroups": [
                    {"label": "Experimental", "type": "EXPERIMENTAL"},
                    {"label": "Placebo Comparator", "type": "PLACEBO_COMPARATOR"},
                ],
                "interventions": [
                    {"type": "DRUG", "name": "Drug: Examplemab 200 mg IV"},
                    {"type": "DRUG", "name": "Dexamethasone 8 mg oral"},
                    {"type": "DRUG", "name": "Matched Placebo"},
                ],
            },
            "outcomesModule": {
                "primaryOutcomes": [{"measure": "Objective Response Rate (ORR)"}],
            },
            "eligibilityModule": {
                "eligibilityCriteria": "Inclusion Criteria:\n- Age >= 18 years",
            },
        }
    }

    parsed = _call_parse_study_payload(realistic_study, therapeutic_area="Oncology")
    assert isinstance(parsed, TrialRecord)
    assert parsed.nct_id == "NCT04123456"
    assert parsed.therapeutic_area == "Oncology"
    assert parsed.phase == "PHASE2"
    assert parsed.overall_status == "COMPLETED"
    assert parsed.start_date == date(2019, 4, 1)
    assert parsed.primary_completion_date == date(2021, 5, 1)
    assert parsed.completion_date == date(2022, 1, 15)
    assert parsed.enrollment_count == 120
    assert parsed.sponsor_class == "INDUSTRY"
    assert parsed.num_arms == 2
    assert parsed.primary_drug_key == "examplemab"
    assert len(parsed.primary_outcomes) == 1

    sparse_study: dict[str, Any] = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT04999999",
                "briefTitle": "Minimal Heart Failure Phase 1 Study",
            },
            "statusModule": {"overallStatus": "RECRUITING"},
            "conditionsModule": {"conditions": ["Heart Failure"]},
            "designModule": {"studyType": "INTERVENTIONAL", "phases": ["PHASE1"]},
        }
    }
    sparse_parsed = _call_parse_study_payload(sparse_study, therapeutic_area="Cardiology")
    assert isinstance(sparse_parsed, TrialRecord)
    assert sparse_parsed.nct_id == "NCT04999999"
    assert sparse_parsed.phase == "PHASE1"
    assert sparse_parsed.start_date is None
    assert sparse_parsed.enrollment_count is None
    assert sparse_parsed.primary_drug_key == ""

    assert _call_parse_study_payload({}, therapeutic_area="Oncology") is None
    assert (
        _call_parse_study_payload(
            {
                "protocolSection": {
                    "identificationModule": {"nctId": "NCT04888888", "briefTitle": "Phase 4"},
                    "statusModule": {"overallStatus": "COMPLETED"},
                    "designModule": {"phases": ["PHASE4"]},
                }
            },
            therapeutic_area="Oncology",
        )
        is None
    )


def test_committed_trials_snapshot_integrity() -> None:
    """Verify committed trials_snapshot.parquet exists, has expected size, counts, and areas."""
    assert SAMPLE_SNAPSHOT_PATH.exists(), f"Missing snapshot at {SAMPLE_SNAPSHOT_PATH}"
    assert SAMPLE_SNAPSHOT_PATH.stat().st_size < 5 * 1024 * 1024

    raw_df = pl.read_parquet(SAMPLE_SNAPSHOT_PATH)
    assert 200 <= raw_df.height <= 600

    loaded = (
        load_trials_snapshot(SAMPLE_SNAPSHOT_PATH)
        if inspect.signature(load_trials_snapshot).parameters
        else load_trials_snapshot()  # type: ignore[call-arg]
    )
    if isinstance(loaded, list):
        assert 200 <= len(loaded) <= 600
        areas = {r.therapeutic_area for r in loaded}
        nct_ids = [r.nct_id for r in loaded]
    else:
        loaded_pl = loaded if isinstance(loaded, pl.DataFrame) else pl.from_pandas(loaded)
        assert 200 <= loaded_pl.height <= 600
        areas = set(loaded_pl["therapeutic_area"].unique().to_list())
        nct_ids = loaded_pl["nct_id"].to_list()

    assert {"Oncology", "Cardiology"}.issubset(areas)
    assert all(isinstance(nct, str) and NCT_PATTERN.fullmatch(nct) for nct in nct_ids)


def test_committed_biotech_benchmarks_and_correlations() -> None:
    """Verify committed biotech_benchmarks.csv contains all 8 tickers and finite correlations."""
    assert SAMPLE_BENCHMARKS_PATH.exists(), f"Missing benchmarks at {SAMPLE_BENCHMARKS_PATH}"

    bench_data = (
        load_market_benchmarks(SAMPLE_BENCHMARKS_PATH)
        if inspect.signature(load_market_benchmarks).parameters
        else load_market_benchmarks()  # type: ignore[call-arg]
    )
    summary = summarize_market_benchmarks(bench_data)
    assert isinstance(summary, MarketBenchmarkSummary)
    assert len(summary.tickers) == 8
    assert "XBI" in summary.tickers
    assert "IBB" in summary.tickers
    assert summary.n_trading_days > 0

    assert math.isfinite(summary.xbi_ibb_corr)
    assert math.isfinite(summary.mean_sponsor_pairwise_corr)
    for t1 in summary.tickers:
        assert math.isfinite(summary.annualized_volatility[t1])
        assert math.isfinite(summary.max_drawdown[t1])
        assert math.isfinite(summary.annualized_return[t1])
        for t2 in summary.tickers:
            corr = summary.correlation_matrix[t1][t2]
            assert math.isfinite(corr)
            assert -1.0 - 1e-6 <= corr <= 1.0 + 1e-6
        assert math.isclose(summary.correlation_matrix[t1][t1], 1.0, abs_tol=1e-6)


def test_build_labeled_trajectories_right_censoring_and_progression() -> None:
    """Verify right-censoring drops unresolved active/recent trials and scores phase progression."""
    today = date.today()
    recent_completed = today - timedelta(days=120)
    recent_start = today - timedelta(days=400)

    records = [
        # 1. Active recruiting without progression -> dropped (censored)
        TrialRecord(
            nct_id="NCT00000001",
            brief_title="Recruiting P1 Alphamab",
            therapeutic_area="Oncology",
            phase="PHASE1",
            overall_status="RECRUITING",
            start_date=date(2025, 1, 1),
            lead_sponsor_name="Sponsor A",
            sponsor_class="INDUSTRY",
            interventions=["alphamab"],
            primary_drug_key="alphamab",
        ),
        # 2. Active not recruiting without progression -> dropped (censored)
        TrialRecord(
            nct_id="NCT00000002",
            brief_title="Active P1 Betamab",
            therapeutic_area="Oncology",
            phase="PHASE1",
            overall_status="ACTIVE_NOT_RECRUITING",
            start_date=date(2024, 6, 1),
            lead_sponsor_name="Sponsor A",
            sponsor_class="INDUSTRY",
            interventions=["betamab"],
            primary_drug_key="betamab",
        ),
        # 3. Recently completed (<24m) without progression -> dropped (censored)
        TrialRecord(
            nct_id="NCT00000003",
            brief_title="Recent Completed P1 Gammamab",
            therapeutic_area="Oncology",
            phase="PHASE1",
            overall_status="COMPLETED",
            start_date=recent_start,
            primary_completion_date=recent_completed,
            completion_date=recent_completed,
            lead_sponsor_name="Sponsor B",
            sponsor_class="INDUSTRY",
            interventions=["gammamab"],
            primary_drug_key="gammamab",
        ),
        # 4. Terminated without next phase -> label 0 (even if recent)
        TrialRecord(
            nct_id="NCT00000004",
            brief_title="Terminated P1 Deltamab",
            therapeutic_area="Oncology",
            phase="PHASE1",
            overall_status="TERMINATED",
            start_date=recent_start,
            primary_completion_date=recent_completed,
            completion_date=recent_completed,
            lead_sponsor_name="Sponsor B",
            sponsor_class="INDUSTRY",
            interventions=["deltamab"],
            primary_drug_key="deltamab",
        ),
        # 5. Completed >24m without next phase -> label 0
        TrialRecord(
            nct_id="NCT00000005",
            brief_title="Old Completed P1 Epsilonmab",
            therapeutic_area="Cardiology",
            phase="PHASE1",
            overall_status="COMPLETED",
            start_date=date(2017, 1, 1),
            primary_completion_date=date(2019, 6, 1),
            completion_date=date(2019, 6, 1),
            lead_sponsor_name="Sponsor C",
            sponsor_class="NIH",
            interventions=["epsilonmab"],
            primary_drug_key="epsilonmab",
        ),
        # 6. P1 followed by strictly later P2 for same drug -> label 1
        TrialRecord(
            nct_id="NCT00000006",
            brief_title="Completed P1 Zetamab",
            therapeutic_area="Oncology",
            phase="PHASE1",
            overall_status="COMPLETED",
            start_date=date(2018, 1, 1),
            primary_completion_date=date(2019, 6, 1),
            completion_date=date(2019, 8, 1),
            lead_sponsor_name="Sponsor D",
            sponsor_class="INDUSTRY",
            interventions=["zetamab"],
            primary_drug_key="zetamab",
        ),
        TrialRecord(
            nct_id="NCT00000007",
            brief_title="Recruiting P2 Zetamab",
            therapeutic_area="Oncology",
            phase="PHASE2",
            overall_status="RECRUITING",
            start_date=date(2020, 3, 1),
            lead_sponsor_name="Sponsor D",
            sponsor_class="INDUSTRY",
            interventions=["zetamab"],
            primary_drug_key="zetamab",
        ),
        # 7. P2 followed by strictly later P3 -> label 1
        TrialRecord(
            nct_id="NCT00000008",
            brief_title="Completed P2 Etamab",
            therapeutic_area="Cardiology",
            phase="PHASE2",
            overall_status="COMPLETED",
            start_date=date(2018, 2, 1),
            primary_completion_date=date(2019, 10, 1),
            completion_date=date(2019, 10, 1),
            lead_sponsor_name="Sponsor E",
            sponsor_class="INDUSTRY",
            interventions=["etamab"],
            primary_drug_key="etamab",
        ),
        TrialRecord(
            nct_id="NCT00000009",
            brief_title="Completed P3 Etamab",
            therapeutic_area="Cardiology",
            phase="PHASE3",
            overall_status="COMPLETED",
            start_date=date(2020, 5, 1),
            primary_completion_date=date(2022, 1, 1),
            completion_date=date(2022, 1, 1),
            lead_sponsor_name="Sponsor E",
            sponsor_class="INDUSTRY",
            interventions=["etamab"],
            primary_drug_key="etamab",
        ),
        # 8. P1 with strictly EARLIER P2 must NOT get label 1
        TrialRecord(
            nct_id="NCT00000010",
            brief_title="Later P1 Thetamab",
            therapeutic_area="Oncology",
            phase="PHASE1",
            overall_status="COMPLETED",
            start_date=date(2020, 6, 1),
            primary_completion_date=date(2021, 6, 1),
            completion_date=date(2021, 6, 1),
            lead_sponsor_name="Sponsor F",
            sponsor_class="OTHER",
            interventions=["thetamab"],
            primary_drug_key="thetamab",
        ),
        TrialRecord(
            nct_id="NCT00000011",
            brief_title="Earlier P2 Thetamab",
            therapeutic_area="Oncology",
            phase="PHASE2",
            overall_status="COMPLETED",
            start_date=date(2019, 1, 1),
            primary_completion_date=date(2020, 1, 1),
            completion_date=date(2020, 1, 1),
            lead_sponsor_name="Sponsor F",
            sponsor_class="OTHER",
            interventions=["thetamab"],
            primary_drug_key="thetamab",
        ),
    ]

    labeled_df, censored_count = _invoke_build_labeled_trajectories(records)
    label_col = _extract_label_col(labeled_df)
    labels_by_nct = {
        row["nct_id"]: int(row[label_col]) for row in labeled_df.to_dicts()
    }

    for censored_nct in ("NCT00000001", "NCT00000002", "NCT00000003", "NCT00000007"):
        assert censored_nct not in labels_by_nct

    assert labels_by_nct["NCT00000004"] == 0
    assert labels_by_nct["NCT00000005"] == 0
    assert labels_by_nct["NCT00000006"] == 1
    assert labels_by_nct["NCT00000008"] == 1
    assert labels_by_nct["NCT00000010"] == 0

    if censored_count is not None:
        assert censored_count >= 4

    rates_sig = inspect.signature(compute_empirical_transition_rates)
    rates_params = list(rates_sig.parameters.values())
    rates_ann = str(rates_params[0].annotation) if rates_params else ""
    if "pandas" in rates_ann or "pd.DataFrame" in rates_ann:
        rates = compute_empirical_transition_rates(labeled_df.to_pandas())  # type: ignore[arg-type]
    else:
        try:
            rates = compute_empirical_transition_rates(labeled_df)  # type: ignore[arg-type]
        except (TypeError, AttributeError):
            rates = compute_empirical_transition_rates(
                labeled_df.to_pandas()  # type: ignore[arg-type]
            )
    assert len(rates) > 0
    for summary in rates:
        assert isinstance(summary, TransitionRateSummary)
        assert 0 <= summary.n_success <= summary.n_trials
        assert 0.0 <= summary.wilson_ci_low <= summary.rate <= summary.wilson_ci_high <= 1.0


def test_wilson_ci_bounds_and_width() -> None:
    """Verify Wilson score interval bounds and width shrinkage with sample size."""
    ci_small = wilson_ci(5, 10)
    ci_large = wilson_ci(50, 100)
    low_s, high_s = float(ci_small[-2]), float(ci_small[-1])
    low_l, high_l = float(ci_large[-2]), float(ci_large[-1])

    assert 0.0 <= low_s <= 0.5 <= high_s <= 1.0
    assert 0.0 <= low_l <= 0.5 <= high_l <= 1.0
    assert (high_l - low_l) < (high_s - low_s)

    ci_zero = wilson_ci(0, 0)
    assert 0.0 <= float(ci_zero[-2]) <= float(ci_zero[-1]) <= 1.0
