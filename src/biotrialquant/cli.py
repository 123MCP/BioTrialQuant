"""Typer CLI entrypoint for ingestion, reproducible pipeline runs, and simulation."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, cast

import numpy as np
import polars as pl
import typer
from numpy.typing import NDArray

from biotrialquant.data import (
    build_labeled_trajectories,
    compute_empirical_transition_rates,
    fetch_and_save_market_benchmarks,
    fetch_trials,
    load_market_benchmarks,
    load_trials_snapshot,
    persist_trials_duckdb,
    save_trials_snapshot,
    summarize_market_benchmarks,
    trials_to_polars,
)
from biotrialquant.finance import run_sensitivity_sweep, simulate_megafund
from biotrialquant.modeling import (
    CausalFeaturePipeline,
    chronological_split,
    evaluate_models_on_test,
    train_and_calibrate_models,
)
from biotrialquant.reporting import (
    plot_correlation_sensitivity_heatmap,
    plot_megafund_copula_risk,
    plot_model_calibration,
    plot_transition_rates,
)
from biotrialquant.schemas import (
    CopulaType,
    MegafundConfig,
    MegafundSummaryMetrics,
    ModelEvaluationResult,
    ReproduceSummaryReport,
    TransitionRateSummary,
)

DEFAULT_SNAPSHOT_PATH = Path("data/sample/trials_snapshot.parquet")
DEFAULT_MARKET_CSV = Path("data/sample/biotech_benchmarks.csv")
DEFAULT_DB_PATH = Path("data/cache/biotrialquant.duckdb")
DEFAULT_OUTPUT_DIR = Path("outputs")
OFFLINE_SNAPSHOT_CUTOFF_DATE = date(2026, 12, 12)

app = typer.Typer(
    name="biotrialquant",
    help="Clinical trial PoS calibration and MIT LFE biomedical megafund RBO simulation CLI.",
    no_args_is_help=True,
)


def _extract_target_array(df: pl.DataFrame) -> NDArray[np.int64]:
    """Extract binary advancement target vector from a labeled trajectory dataframe."""
    for candidate in (
        "label",
        "y",
        "target",
        "advanced",
        "progressed",
        "success",
        "transition_label",
    ):
        if candidate in df.columns:
            return df[candidate].to_numpy().astype(np.int64)
    raise KeyError(
        f"No recognized binary target column found in trajectory dataframe columns: {df.columns}"
    )


def _compute_date_bounds(df: pl.DataFrame) -> dict[str, str]:
    """Compute min/max chronological bounds for a trial dataframe split."""
    if df.height == 0:
        return {"start": "N/A", "end": "N/A"}
    for col in ("start_date", "completion_date", "primary_completion_date", "trial_start_date"):
        if col in df.columns:
            non_null = df[col].drop_nulls()
            if non_null.len() > 0:
                return {"start": str(non_null.min()), "end": str(non_null.max())}
    return {"start": "N/A", "end": "N/A"}


def _calibrate_megafund_rates(rates: list[TransitionRateSummary]) -> dict[str, float]:
    """Pool empirical transition rates across sponsor classes by transition and therapeutic area."""
    defaults: dict[tuple[str, str], float] = {
        ("PHASE1_TO_PHASE2", "Oncology"): 0.45,
        ("PHASE1_TO_PHASE2", "Cardiology"): 0.55,
        ("PHASE2_TO_PHASE3", "Oncology"): 0.30,
        ("PHASE2_TO_PHASE3", "Cardiology"): 0.38,
    }
    pooled: dict[str, float] = {}
    field_map = {
        ("PHASE1_TO_PHASE2", "Oncology"): "p1_to_p2_oncology",
        ("PHASE1_TO_PHASE2", "Cardiology"): "p1_to_p2_cardiology",
        ("PHASE2_TO_PHASE3", "Oncology"): "p2_to_p3_oncology",
        ("PHASE2_TO_PHASE3", "Cardiology"): "p2_to_p3_cardiology",
    }
    for (trans, area), field_name in field_map.items():
        matching = [
            r
            for r in rates
            if r.transition == trans
            and r.therapeutic_area.lower() == area.lower()
            and r.sponsor_class.upper() != "ALL"
        ]
        total_n = sum(r.n_trials for r in matching)
        total_s = sum(r.n_success for r in matching)
        if total_n > 0:
            rate = float(np.clip(total_s / total_n, 0.01, 0.99))
        else:
            rate = defaults[(trans, area)]
        pooled[field_name] = rate
    return pooled


def _extract_p2_to_p3_probabilities(
    best_eval: ModelEvaluationResult,
    test_df: pl.DataFrame,
) -> NDArray[np.float64]:
    """Filter test-set calibrated probabilities to Phase II->III trajectories when available."""
    probs = np.asarray(best_eval.y_prob, dtype=np.float64)
    if probs.size == 0 or test_df.height != probs.size:
        return probs
    if "transition" in test_df.columns:
        mask = (test_df["transition"] == "PHASE2_TO_PHASE3").to_numpy()
        if int(np.sum(mask)) >= 5:
            return np.asarray(probs[mask], dtype=np.float64)
    if "phase" in test_df.columns:
        mask = (test_df["phase"] == "PHASE2").to_numpy()
        if int(np.sum(mask)) >= 5:
            return np.asarray(probs[mask], dtype=np.float64)
    return probs


def _evaluations_to_polars(evaluations: list[ModelEvaluationResult]) -> pl.DataFrame:
    """Flatten ModelEvaluationResult objects into a clean comparison table."""
    rows: list[dict[str, str | int | float]] = []
    for ev in evaluations:
        rows.append(
            {
                "model_key": ev.model_key,
                "base_model": ev.base_model,
                "calibration_method": ev.calibration_method,
                "n_test": ev.n_test,
                "val_brier_score": round(ev.val_brier_score, 6),
                "roc_auc": round(ev.roc_auc.estimate, 6),
                "roc_auc_ci_low": round(ev.roc_auc.ci_low, 6),
                "roc_auc_ci_high": round(ev.roc_auc.ci_high, 6),
                "pr_auc": round(ev.pr_auc.estimate, 6),
                "pr_auc_ci_low": round(ev.pr_auc.ci_low, 6),
                "pr_auc_ci_high": round(ev.pr_auc.ci_high, 6),
                "brier_score": round(ev.brier_score.estimate, 6),
                "brier_ci_low": round(ev.brier_score.ci_low, 6),
                "brier_ci_high": round(ev.brier_score.ci_high, 6),
                "log_loss": round(ev.log_loss.estimate, 6),
                "log_loss_ci_low": round(ev.log_loss.ci_low, 6),
                "log_loss_ci_high": round(ev.log_loss.ci_high, 6),
                "ece": round(ev.ece.estimate, 6),
                "ece_ci_low": round(ev.ece.ci_low, 6),
                "ece_ci_high": round(ev.ece.ci_high, 6),
            }
        )
    return pl.DataFrame(rows)


def _format_megafund_summary(summary: MegafundSummaryMetrics) -> str:
    """Format a concise human-readable summary block for a Megafund simulation run."""
    lines = [
        f"Copula={summary.copula} | N={summary.n_assets} | rho={summary.rho_intra:.2f} | "
        f"Sims={summary.n_sims:,}",
        f"  Capital Stack (Sr/Mz/Eq) : {summary.senior_share * 100:.0f}% / "
        f"{summary.mezz_share * 100:.0f}% / {summary.equity_share * 100:.0f}% "
        f"(Committed: ${summary.committed_capital_musd:,.1f}M)",
        f"  Expected Approvals       : {summary.expected_approvals:.2f}",
        f"  Expected NPV             : ${summary.expected_npv_musd:,.1f}M "
        f"(SD: ${summary.std_npv_musd:,.1f}M)",
        f"  Portfolio / Equity MOIC  : {summary.expected_portfolio_moic:.2f}x / "
        f"{summary.expected_equity_moic:.2f}x "
        f"(Equity IRR: {summary.expected_equity_irr * 100:.1f}%)",
        f"  Tail Risk (95% / 99% VaR): ${summary.var_95_musd:,.1f}M / ${summary.var_99_musd:,.1f}M "
        f"(CVaR99: ${summary.cvar_99_musd:,.1f}M)",
        f"  Senior Survival / Default: {summary.senior_survival_rate * 100:.2f}% / "
        f"{summary.senior_default_prob * 100:.2f}% "
        f"(Mezz Default: {summary.mezz_default_prob * 100:.2f}%)",
    ]
    return "\n".join(lines)


@app.command()
def ingest(
    limit: Annotated[
        int,
        typer.Option("--limit", min=20, max=5000, help="Target CT.gov trial count."),
    ] = 400,
    save_snapshot: Annotated[
        bool,
        typer.Option(
            "--save-snapshot/--no-save-snapshot",
            help="Save cleaned clinical trials Parquet snapshot.",
        ),
    ] = True,
    snapshot_path: Annotated[
        Path,
        typer.Option("--snapshot-path", help="Parquet snapshot output path."),
    ] = DEFAULT_SNAPSHOT_PATH,
    market_csv: Annotated[
        Path,
        typer.Option("--market-csv", help="Public biotech market benchmarks CSV output path."),
    ] = DEFAULT_MARKET_CSV,
    db_path: Annotated[
        Path,
        typer.Option("--db-path", help="Local DuckDB warehouse path."),
    ] = DEFAULT_DB_PATH,
) -> None:
    """Ingest ClinicalTrials.gov v2 studies & biotech benchmarks into DuckDB and Parquet."""
    typer.echo(f"[ingest] Fetching up to {limit} ClinicalTrials.gov records...")
    records = fetch_trials(limit=limit)
    df = trials_to_polars(records)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = persist_trials_duckdb(df, db_path=db_path)
    con.close()
    typer.echo(f"[ingest] Persisted {df.height} normalized records to DuckDB: {db_path}")

    if save_snapshot:
        saved = save_trials_snapshot(df, snapshot_path)
        typer.echo(f"[ingest] Saved Parquet snapshot: {saved}")

    market_csv.parent.mkdir(parents=True, exist_ok=True)
    prices_df = fetch_and_save_market_benchmarks(market_csv)
    summary = summarize_market_benchmarks(prices_df)
    typer.echo(
        f"[ingest] Saved market benchmarks ({len(summary.tickers)} tickers, "
        f"{summary.n_trading_days} trading days, {summary.start_date}..{summary.end_date}): "
        f"{market_csv}"
    )


@app.command()
def reproduce(
    offline: Annotated[
        bool,
        typer.Option(
            "--offline/--online",
            help="Run deterministically from committed snapshots (default) or live network APIs.",
        ),
    ] = True,
    snapshot_path: Annotated[
        Path,
        typer.Option("--snapshot-path", help="Clinical trials Parquet snapshot path."),
    ] = DEFAULT_SNAPSHOT_PATH,
    market_csv: Annotated[
        Path,
        typer.Option("--market-csv", help="Public biotech benchmarks CSV path."),
    ] = DEFAULT_MARKET_CSV,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Root output directory for tables and 300-DPI figures."),
    ] = DEFAULT_OUTPUT_DIR,
    use_dense_embeddings: Annotated[
        bool,
        typer.Option(
            "--use-dense-embeddings/--no-use-dense-embeddings",
            help="Enable optional sentence-transformer protocol text embeddings.",
        ),
    ] = False,
    n_sims: Annotated[
        int,
        typer.Option(
            "--n-sims",
            min=100,
            max=100_000,
            help="Monte Carlo simulation paths per Megafund run.",
        ),
    ] = 10_000,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for deterministic reproduction."),
    ] = 42,
) -> None:
    """Reproduce full BioTrialQuant pipeline, tables, JSON summary, and 300-DPI figures."""
    t0 = time.perf_counter()

    if offline:
        typer.echo(f"[reproduce] Loading offline snapshots from {snapshot_path} & {market_csv}...")
        trials_df = load_trials_snapshot(snapshot_path)
        prices_df = load_market_benchmarks(market_csv, allow_network_fallback=False)
    else:
        typer.echo("[reproduce] Online mode: fetching live CT.gov & biotech market benchmarks...")
        records = fetch_trials(limit=400, seed=seed)
        trials_df = trials_to_polars(records)
        save_trials_snapshot(trials_df, snapshot_path)
        prices_df = fetch_and_save_market_benchmarks(market_csv)

    con = persist_trials_duckdb(trials_df, db_path=":memory:")
    con.close()

    market_summary = summarize_market_benchmarks(prices_df)
    cutoff = OFFLINE_SNAPSHOT_CUTOFF_DATE if offline else date.today()
    labeled_df = build_labeled_trajectories(trials_df, cutoff_date=cutoff)
    transition_rates = compute_empirical_transition_rates(labeled_df)

    # Counts & chronological split
    oncology_count = (
        trials_df.filter(pl.col("therapeutic_area") == "Oncology").height
        if "therapeutic_area" in trials_df.columns
        else 0
    )
    cardiology_count = (
        trials_df.filter(pl.col("therapeutic_area") == "Cardiology").height
        if "therapeutic_area" in trials_df.columns
        else 0
    )
    if "phase" in trials_df.columns:
        p12_count = trials_df.filter(pl.col("phase").is_in(["PHASE1", "PHASE2"])).height
        censored_count = max(0, p12_count - labeled_df.height)
    else:
        censored_count = max(0, trials_df.height - labeled_df.height)

    train_df, val_df, test_df = chronological_split(labeled_df, train_frac=0.60, val_frac=0.20)
    typer.echo(
        f"[reproduce] Labeled trajectories: {labeled_df.height} "
        f"(train={train_df.height}, val={val_df.height}, test={test_df.height}, "
        f"censored_excluded={censored_count})"
    )

    # Causal feature engineering (train -> val -> test without temporal leakage)
    pipeline = CausalFeaturePipeline(use_dense_embeddings=use_dense_embeddings)
    pipeline.fit(train_df)
    X_struct_train, X_full_train, struct_names, full_names = pipeline.transform(train_df, train_df)
    X_struct_val, X_full_val, _, _ = pipeline.transform(val_df, train_df)
    train_val_df = pl.concat([train_df, val_df], how="vertical_relaxed")
    X_struct_test, X_full_test, _, _ = pipeline.transform(test_df, train_val_df)

    y_train = _extract_target_array(train_df)
    y_val = _extract_target_array(val_df)
    y_test = _extract_target_array(test_df)

    artifacts = train_and_calibrate_models(
        X_struct_train,
        X_full_train,
        y_train,
        X_struct_val,
        X_full_val,
        y_val,
        struct_names,
        full_names,
        seed=seed,
    )
    evaluations, subgroup_audit, best_model_key = evaluate_models_on_test(
        artifacts,
        X_struct_test,
        X_full_test,
        y_test,
        test_df,
        n_boot=1000,
        seed=seed,
    )
    best_eval = next(
        (e for e in evaluations if e.model_key == best_model_key),
        evaluations[0],
    )
    typer.echo(
        f"[reproduce] Best model: {best_model_key} "
        f"(ROC-AUC={best_eval.roc_auc.estimate:.3f}, "
        f"Brier={best_eval.brier_score.estimate:.3f}, "
        f"ECE={best_eval.ece.estimate:.3f})"
    )

    # Megafund calibration & simulation across copula and correlation regimes
    emp_rates = _calibrate_megafund_rates(transition_rates)
    calibrated_p2_p3 = _extract_p2_to_p3_probabilities(best_eval, test_df)

    base_cfg = MegafundConfig(
        n_assets=100,
        rho_intra=0.25,
        copula="student_t",
        n_sims=n_sims,
        p1_to_p2_oncology=emp_rates["p1_to_p2_oncology"],
        p1_to_p2_cardiology=emp_rates["p1_to_p2_cardiology"],
        p2_to_p3_oncology=emp_rates["p2_to_p3_oncology"],
        p2_to_p3_cardiology=emp_rates["p2_to_p3_cardiology"],
        seed=seed,
    )

    sim_indep = simulate_megafund(
        base_cfg.model_copy(update={"copula": "independent", "rho_intra": 0.25}),
        calibrated_pos_p2_to_p3=calibrated_p2_p3,
    )
    sim_gauss = simulate_megafund(
        base_cfg.model_copy(update={"copula": "gaussian", "rho_intra": 0.25}),
        calibrated_pos_p2_to_p3=calibrated_p2_p3,
    )
    sim_t = simulate_megafund(
        base_cfg.model_copy(update={"copula": "student_t", "rho_intra": 0.25}),
        calibrated_pos_p2_to_p3=calibrated_p2_p3,
    )
    sim_t_rho0 = simulate_megafund(
        base_cfg.model_copy(update={"copula": "student_t", "rho_intra": 0.0}),
        calibrated_pos_p2_to_p3=calibrated_p2_p3,
    )
    sim_t_rho50 = simulate_megafund(
        base_cfg.model_copy(update={"copula": "student_t", "rho_intra": 0.50}),
        calibrated_pos_p2_to_p3=calibrated_p2_p3,
    )

    baseline_megafund: dict[str, MegafundSummaryMetrics] = {
        "independent": sim_indep.summary,
        "gaussian": sim_gauss.summary,
        "student_t": sim_t.summary,
        "student_t_rho_0.00": sim_t_rho0.summary,
        "student_t_rho_0.50": sim_t_rho50.summary,
    }

    sensitivity_df = run_sensitivity_sweep(
        calibrated_pos_p2_to_p3=calibrated_p2_p3,
        base_config=base_cfg,
        n_sims=n_sims,
        seed=seed,
    )

    # Export tables & summary JSON
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_comp_df = _evaluations_to_polars(evaluations)
    model_comp_path = tables_dir / "model_comparison.csv"
    model_comp_df.write_csv(model_comp_path)

    sensitivity_csv_path = tables_dir / "megafund_sensitivity.csv"
    sensitivity_df.write_csv(sensitivity_csv_path)

    surv_col = (
        "senior_survival_rate"
        if "senior_survival_rate" in sensitivity_df.columns
        else "senior_survival_rate_pct"
    )
    moic_col = (
        "expected_equity_moic"
        if "expected_equity_moic" in sensitivity_df.columns
        else "equity_moic"
    )
    if sensitivity_df.height > 0:
        surv_arr = sensitivity_df[surv_col].cast(pl.Float64).to_numpy()
        moic_arr = sensitivity_df[moic_col].cast(pl.Float64).to_numpy()
        min_surv = float(np.min(surv_arr))
        max_surv = float(np.max(surv_arr))
        min_moic = float(np.min(moic_arr))
        max_moic = float(np.max(moic_arr))
    else:
        min_surv = max_surv = min_moic = max_moic = 0.0

    elapsed = time.perf_counter() - t0
    report = ReproduceSummaryReport(
        generated_at_utc=datetime.now(UTC).isoformat(),
        offline_mode=offline,
        snapshot_trial_count=trials_df.height,
        snapshot_oncology_count=oncology_count,
        snapshot_cardiology_count=cardiology_count,
        labeled_trajectory_count=labeled_df.height,
        censored_excluded_count=censored_count,
        split_counts={
            "train": train_df.height,
            "val": val_df.height,
            "test": test_df.height,
        },
        split_date_bounds={
            "train": _compute_date_bounds(train_df),
            "val": _compute_date_bounds(val_df),
            "test": _compute_date_bounds(test_df),
        },
        transition_rates=transition_rates,
        market_benchmarks=market_summary,
        best_model_key=best_model_key,
        model_evaluations=evaluations,
        subgroup_audit=subgroup_audit,
        baseline_megafund=baseline_megafund,
        sensitivity_highlights={
            "best_model_key": best_model_key,
            "best_model_roc_auc": round(best_eval.roc_auc.estimate, 6),
            "best_model_brier": round(best_eval.brier_score.estimate, 6),
            "best_model_ece": round(best_eval.ece.estimate, 6),
            "independent_senior_default_prob": round(sim_indep.summary.senior_default_prob, 6),
            "gaussian_senior_default_prob": round(sim_gauss.summary.senior_default_prob, 6),
            "student_t_senior_default_prob": round(sim_t.summary.senior_default_prob, 6),
            "student_t_rho_050_senior_default_prob": round(
                sim_t_rho50.summary.senior_default_prob, 6
            ),
            "student_t_var_99_musd": round(sim_t.summary.var_99_musd, 3),
            "gaussian_var_99_musd": round(sim_gauss.summary.var_99_musd, 3),
            "min_senior_survival_rate": round(min_surv, 6),
            "max_senior_survival_rate": round(max_surv, 6),
            "min_equity_moic": round(min_moic, 6),
            "max_equity_moic": round(max_moic, 6),
            "sweep_row_count": sensitivity_df.height,
        },
        runtime_seconds=round(elapsed, 3),
    )

    summary_json_path = tables_dir / "summary_metrics.json"
    summary_json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    # Generate 4 publication-grade figures (300 DPI)
    fig1 = plot_transition_rates(transition_rates, figures_dir / "fig1_transition_rates.png")
    fig2 = plot_model_calibration(
        evaluations, best_model_key, figures_dir / "fig2_model_calibration.png"
    )
    fig3 = plot_megafund_copula_risk(
        {"independent": sim_indep, "gaussian": sim_gauss, "student_t": sim_t},
        figures_dir / "fig3_megafund_copula_risk.png",
    )
    fig4 = plot_correlation_sensitivity_heatmap(
        sensitivity_df,
        figures_dir / "fig4_correlation_sensitivity_heatmap.png",
        copula="student_t",
    )

    typer.echo(f"[reproduce] Completed in {elapsed:.2f}s")
    typer.echo(
        f"[reproduce] Exported tables: {model_comp_path}, "
        f"{sensitivity_csv_path}, {summary_json_path}"
    )
    typer.echo(f"[reproduce] Exported figures: {fig1}, {fig2}, {fig3}, {fig4}")
    typer.echo("--- Baseline Megafund Comparison (N=100, rho=0.25) ---")
    for label in ("independent", "gaussian", "student_t"):
        typer.echo(_format_megafund_summary(baseline_megafund[label]))


@app.command()
def simulate(
    n_assets: Annotated[
        int,
        typer.Option("--n-assets", min=1, max=500, help="Portfolio asset count."),
    ] = 100,
    rho: Annotated[
        float,
        typer.Option("--rho", min=0.0, max=0.95, help="Intra-mechanism asset correlation."),
    ] = 0.25,
    copula: Annotated[
        str,
        typer.Option("--copula", help="Copula regime: independent | gaussian | student_t"),
    ] = "student_t",
    n_sims: Annotated[
        int,
        typer.Option("--n-sims", min=100, max=100_000, help="Monte Carlo simulation paths."),
    ] = 10_000,
    senior_share: Annotated[
        float,
        typer.Option("--senior-share", min=0.0, max=0.90),
    ] = 0.40,
    mezz_share: Annotated[
        float,
        typer.Option("--mezz-share", min=0.0, max=0.90),
    ] = 0.20,
    oncology_share: Annotated[
        float,
        typer.Option("--oncology-share", min=0.0, max=1.0),
    ] = 0.50,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    snapshot_path: Annotated[
        Path | None,
        typer.Option(
            "--snapshot-path",
            help="Optional trials Parquet snapshot to calibrate transition base rates.",
        ),
    ] = None,
) -> None:
    """Run a custom MIT LFE biomedical megafund Monte Carlo simulation."""
    copula_clean = copula.strip().lower()
    if copula_clean not in ("independent", "gaussian", "student_t"):
        raise typer.BadParameter("copula must be one of: independent, gaussian, student_t")
    if senior_share + mezz_share > 1.0 + 1e-9:
        raise typer.BadParameter("senior_share + mezz_share cannot exceed 1.0")

    emp_rates: dict[str, float] = {}
    if snapshot_path is not None:
        if not snapshot_path.exists():
            raise typer.BadParameter(f"Snapshot path not found: {snapshot_path}")
        trials_df = load_trials_snapshot(snapshot_path)
        labeled_df = build_labeled_trajectories(trials_df)
        rates = compute_empirical_transition_rates(labeled_df)
        emp_rates = _calibrate_megafund_rates(rates)

    cfg = MegafundConfig(
        n_assets=n_assets,
        rho_intra=rho,
        copula=cast(CopulaType, copula_clean),
        n_sims=n_sims,
        senior_share=senior_share,
        mezz_share=mezz_share,
        oncology_share=oncology_share,
        p1_to_p2_oncology=emp_rates.get("p1_to_p2_oncology", 0.45),
        p1_to_p2_cardiology=emp_rates.get("p1_to_p2_cardiology", 0.55),
        p2_to_p3_oncology=emp_rates.get("p2_to_p3_oncology", 0.30),
        p2_to_p3_cardiology=emp_rates.get("p2_to_p3_cardiology", 0.38),
        seed=seed,
    )
    result = simulate_megafund(cfg)
    typer.echo(_format_megafund_summary(result.summary))


if __name__ == "__main__":
    app()
