"""Polars/DuckDB warehousing, trajectory labeling, and empirical transition rate summaries."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from biotrialquant.schemas import (
    TransitionRateSummary,
    TransitionType,
    TrialRecord,
    is_backbone_or_premed,
    normalize_sponsor_class,
    normalize_sponsor_name,
)

TRIALS_SCHEMA: dict[str, pl.DataType] = {
    "nct_id": pl.String(),
    "brief_title": pl.String(),
    "therapeutic_area": pl.String(),
    "phase": pl.String(),
    "raw_phases": pl.List(pl.String()),
    "overall_status": pl.String(),
    "start_date": pl.Date(),
    "primary_completion_date": pl.Date(),
    "completion_date": pl.Date(),
    "enrollment_count": pl.Int64(),
    "allocation": pl.String(),
    "masking": pl.String(),
    "intervention_model": pl.String(),
    "num_arms": pl.Int64(),
    "lead_sponsor_name": pl.String(),
    "sponsor_class": pl.String(),
    "interventions": pl.List(pl.String()),
    "primary_drug_key": pl.String(),
    "primary_outcomes": pl.List(pl.String()),
    "eligibility_criteria": pl.String(),
}

_NEGATIVE_OUTCOME_STATUSES: frozenset[str] = frozenset({"TERMINATED", "WITHDRAWN", "SUSPENDED"})


def trials_to_polars(records: Sequence[TrialRecord]) -> pl.DataFrame:
    """Convert validated TrialRecord instances into a strictly typed Polars DataFrame."""
    if not records:
        return pl.DataFrame(schema=TRIALS_SCHEMA)
    rows = [record.model_dump() for record in records]
    return pl.DataFrame(rows, schema=TRIALS_SCHEMA)


def persist_trials_duckdb(
    df: pl.DataFrame, db_path: Path | str = ":memory:"
) -> duckdb.DuckDBPyConnection:
    """Persist trials DataFrame into a DuckDB ``trials`` table and return open connection."""
    target = str(db_path)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(target)
    con.register("_trials_df", df)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trials_df")
    con.unregister("_trials_df")
    return con


def save_trials_snapshot(df: pl.DataFrame, path: Path) -> Path:
    """Save trials Polars DataFrame to Parquet, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    return out_path


def load_trials_snapshot(path: Path) -> pl.DataFrame:
    """Load trials Polars DataFrame from a Parquet snapshot."""
    return pl.read_parquet(Path(path))


def wilson_ci(
    n_success: int, n_trials: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval (lower, upper) in [0.0, 1.0]."""
    if n_trials <= 0:
        return (0.0, 0.0)
    success = max(0, min(n_success, n_trials))
    n = float(n_trials)
    p = success / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    low = 0.0 if success == 0 else max(0.0, min(1.0, center - margin))
    high = 1.0 if success == n_trials else max(0.0, min(1.0, center + margin))
    return (low, high)


def _extract_non_backbone_keys(row: dict[str, Any]) -> set[str]:
    """Collect normalized non-backbone drug keys from interventions and primary_drug_key."""
    keys = {
        str(k).strip()
        for k in (row.get("interventions") or [])
        if k and not is_backbone_or_premed(str(k).strip())
    }
    pk = str(row.get("primary_drug_key") or "").strip()
    if pk and not is_backbone_or_premed(pk):
        keys.add(pk)
    return keys


def build_labeled_trajectories(
    df: pl.DataFrame,
    cutoff_date: date | None = None,
    observation_window_months: int = 24,
) -> pl.DataFrame:
    """Link Phase 1->2 and Phase 2->3 progressions and exclude right-censored trials."""
    resolved_cutoff = cutoff_date or date.today()
    out_schema: dict[str, pl.DataType] = {
        **dict(df.schema),
        "transition": pl.String(),
        "label": pl.Int64(),
        "next_phase_start_date": pl.Date(),
    }
    if df.is_empty():
        return pl.DataFrame(schema=out_schema)

    rows = df.to_dicts()

    # Count distinct normalized lead sponsors per primary_drug_key to guard against ambiguous drugs
    drug_sponsors: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        pk = str(row.get("primary_drug_key") or "").strip()
        if pk and not is_backbone_or_premed(pk):
            sp = normalize_sponsor_name(str(row.get("lead_sponsor_name") or ""))
            if sp:
                drug_sponsors[pk].add(sp)
    ambiguous_drugs = {drug for drug, sponsors in drug_sponsors.items() if len(sponsors) > 3}

    # Index potential successor trials (PHASE2 / PHASE3) by (area, phase, non_backbone_drug_key)
    CandidateTuple = tuple[date, str, str]
    candidates_by_key: dict[tuple[str, str, str], list[CandidateTuple]] = defaultdict(list)
    for row in rows:
        phase = str(row.get("phase") or "")
        start_dt = row.get("start_date")
        area = str(row.get("therapeutic_area") or "")
        if phase not in {"PHASE2", "PHASE3"} or not isinstance(start_dt, date):
            continue
        sp = normalize_sponsor_name(str(row.get("lead_sponsor_name") or ""))
        sc = normalize_sponsor_class(str(row.get("sponsor_class") or "OTHER"))
        for key in _extract_non_backbone_keys(row):
            candidates_by_key[(area, phase, key)].append((start_dt, sp, sc))

    min_elapsed_days = observation_window_months * 30
    labeled_rows: list[dict[str, Any]] = []

    for row in rows:
        phase = str(row.get("phase") or "")
        start_dt = row.get("start_date")
        if phase not in {"PHASE1", "PHASE2"} or not isinstance(start_dt, date):
            continue

        area = str(row.get("therapeutic_area") or "")
        next_phase = "PHASE2" if phase == "PHASE1" else "PHASE3"
        transition = "PHASE1_TO_PHASE2" if phase == "PHASE1" else "PHASE2_TO_PHASE3"
        row_sp = normalize_sponsor_name(str(row.get("lead_sponsor_name") or ""))
        row_sc = normalize_sponsor_class(str(row.get("sponsor_class") or "OTHER"))

        matching_next_dates: list[date] = []
        for key in _extract_non_backbone_keys(row):
            is_ambiguous = key in ambiguous_drugs
            for cand_start, cand_sp, cand_sc in candidates_by_key.get((area, next_phase, key), []):
                if cand_start <= start_dt:
                    continue
                if is_ambiguous:
                    same_sponsor = bool(row_sp) and row_sp == cand_sp
                    both_industry = row_sc == "INDUSTRY" and cand_sc == "INDUSTRY"
                    if not (same_sponsor or both_industry):
                        continue
                matching_next_dates.append(cand_start)

        if matching_next_dates:
            label = 1
            next_phase_start_date: date | None = min(matching_next_dates)
        else:
            status = str(row.get("overall_status") or "").strip().upper()
            if status in _NEGATIVE_OUTCOME_STATUSES:
                label = 0
                next_phase_start_date = None
            elif status == "COMPLETED":
                ref_date = (
                    row.get("completion_date")
                    or row.get("primary_completion_date")
                    or start_dt
                )
                if (
                    isinstance(ref_date, date)
                    and (resolved_cutoff - ref_date).days >= min_elapsed_days
                ):
                    label = 0
                    next_phase_start_date = None
                else:
                    continue
            else:
                continue

        out_row = dict(row)
        out_row["transition"] = transition
        out_row["label"] = label
        out_row["next_phase_start_date"] = next_phase_start_date
        labeled_rows.append(out_row)

    if not labeled_rows:
        return pl.DataFrame(schema=out_schema)
    return pl.DataFrame(labeled_rows, schema=out_schema)


def compute_empirical_transition_rates(
    labeled_df: pl.DataFrame,
) -> list[TransitionRateSummary]:
    """Compute empirical transition rates and Wilson 95% CIs by subgroup."""
    if labeled_df.is_empty():
        return []

    grouped = (
        labeled_df.group_by(["transition", "therapeutic_area", "sponsor_class"])
        .agg(
            pl.len().cast(pl.Int64).alias("n_trials"),
            pl.col("label").sum().cast(pl.Int64).alias("n_success"),
        )
        .sort(["transition", "therapeutic_area", "sponsor_class"])
    )

    summaries: list[TransitionRateSummary] = []
    for row in grouped.to_dicts():
        n_trials = int(row["n_trials"])
        n_success = int(row["n_success"])
        rate = n_success / n_trials if n_trials > 0 else 0.0
        ci_low, ci_high = wilson_ci(n_success, n_trials)
        transition_val: TransitionType = (
            "PHASE1_TO_PHASE2"
            if row["transition"] == "PHASE1_TO_PHASE2"
            else "PHASE2_TO_PHASE3"
        )
        summaries.append(
            TransitionRateSummary(
                transition=transition_val,
                therapeutic_area=str(row["therapeutic_area"]),
                sponsor_class=str(row["sponsor_class"]),
                n_trials=n_trials,
                n_success=n_success,
                rate=rate,
                wilson_ci_low=ci_low,
                wilson_ci_high=ci_high,
            )
        )
    return summaries


__all__ = [
    "TRIALS_SCHEMA",
    "build_labeled_trajectories",
    "compute_empirical_transition_rates",
    "load_trials_snapshot",
    "persist_trials_duckdb",
    "save_trials_snapshot",
    "trials_to_polars",
    "wilson_ci",
]
