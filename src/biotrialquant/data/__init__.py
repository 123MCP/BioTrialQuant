"""Data ingestion, DuckDB/Parquet warehousing, and biotech market benchmarks."""

from __future__ import annotations

from biotrialquant.data.ctgov_client import (
    CARDIOLOGY_COND_QUERY,
    CT_GOV_STUDIES_URL,
    DEFAULT_FIELDS,
    INTERVENTIONAL_STUDY_TERM,
    ONCOLOGY_COND_QUERY,
    fetch_trials,
    fetch_trials_async,
    parse_study_payload,
)
from biotrialquant.data.market_data import (
    BENCHMARK_TICKERS,
    SPONSOR_BENCHMARK_TICKERS,
    fetch_and_save_market_benchmarks,
    load_market_benchmarks,
    summarize_market_benchmarks,
)
from biotrialquant.data.warehouse import (
    TRIALS_SCHEMA,
    build_labeled_trajectories,
    compute_empirical_transition_rates,
    load_trials_snapshot,
    persist_trials_duckdb,
    save_trials_snapshot,
    trials_to_polars,
    wilson_ci,
)

__all__ = [
    "BENCHMARK_TICKERS",
    "CARDIOLOGY_COND_QUERY",
    "CT_GOV_STUDIES_URL",
    "DEFAULT_FIELDS",
    "INTERVENTIONAL_STUDY_TERM",
    "ONCOLOGY_COND_QUERY",
    "SPONSOR_BENCHMARK_TICKERS",
    "TRIALS_SCHEMA",
    "build_labeled_trajectories",
    "compute_empirical_transition_rates",
    "fetch_and_save_market_benchmarks",
    "fetch_trials",
    "fetch_trials_async",
    "load_market_benchmarks",
    "load_trials_snapshot",
    "parse_study_payload",
    "persist_trials_duckdb",
    "save_trials_snapshot",
    "summarize_market_benchmarks",
    "trials_to_polars",
    "wilson_ci",
]
