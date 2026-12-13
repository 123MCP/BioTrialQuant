"""Interactive BioTrialQuant Streamlit + Plotly Analytics & Megafund Simulator."""

from __future__ import annotations

import inspect
import logging
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st
from numpy.typing import NDArray
from sklearn.metrics import precision_recall_curve, roc_curve

from biotrialquant.data import (
    build_labeled_trajectories,
    compute_empirical_transition_rates,
    load_market_benchmarks,
    load_trials_snapshot,
    summarize_market_benchmarks,
)
from biotrialquant.finance import run_sensitivity_sweep, simulate_megafund
from biotrialquant.modeling import (
    CausalFeaturePipeline,
    chronological_split,
    evaluate_models_on_test,
    train_and_calibrate_models,
)
from biotrialquant.schemas import (
    CopulaType,
    MarketBenchmarkSummary,
    MegafundConfig,
    MegafundSimulationResult,
    ModelEvaluationResult,
    ReproduceSummaryReport,
    SubgroupCalibrationRow,
    TransitionRateSummary,
)

DEFAULT_SNAPSHOT_PATH = Path("data/sample/trials_snapshot.parquet")
DEFAULT_MARKET_CSV = Path("data/sample/biotech_benchmarks.csv")
DEFAULT_SUMMARY_JSON = Path("outputs/tables/summary_metrics.json")
logger = logging.getLogger(__name__)
DEFAULT_SENSITIVITY_CSV = Path("outputs/tables/megafund_sensitivity.csv")

_BIOMARKER_RE = re.compile(
    r"\b(?:HER-?2|EGFR|PD-L1|PDL1|BRCA[12]?|KRAS|ALK|BRAF|ROS1|NTRK[123]?|TP53|"
    r"MSI-H|dMMR|mutations?|biomarkers?|genomics?|genetics?|sequencing|ctDNA|"
    r"companion\s+diagnostics?|troponin|nt-probnp|bnp|lvef|targeted)\b",
    flags=re.IGNORECASE,
)

_PLOTLY_SUPPORTS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
_DATAFRAME_SUPPORTS_WIDTH = "width" in inspect.signature(st.dataframe).parameters

_COPULA_UI_MAP: dict[str, CopulaType] = {
    "Independent": "independent",
    "Gaussian": "gaussian",
    "Student-t (df=4)": "student_t",
}


def _plotly_chart(fig: go.Figure, *, key: str | None = None) -> None:
    """Render Plotly figure using non-deprecated width parameter across Streamlit versions."""
    if _PLOTLY_SUPPORTS_WIDTH:
        st.plotly_chart(fig, width="stretch", theme="streamlit", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, theme="streamlit", key=key)


def _render_dataframe(df: Any, *, key: str | None = None) -> None:
    """Render dataframe using non-deprecated width parameter across Streamlit versions."""
    if _DATAFRAME_SUPPORTS_WIDTH:
        st.dataframe(df, width="stretch", hide_index=True, key=key)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True, key=key)


def _apply_transparent_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply light/dark-compatible transparent layout so Streamlit theme controls contrast."""
    fig.update_layout(
        title=title,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=45, r=25, t=55, b=45),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def _wilson_ci(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Compute empirical proportion and 95% Wilson score confidence interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def _extract_target_array(df: pl.DataFrame) -> NDArray[np.int64]:
    """Extract binary transition target column defensively."""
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
    raise KeyError(f"No recognized binary target column found in {df.columns}")


def _calibrate_base_rates(rates: list[TransitionRateSummary]) -> dict[str, float]:
    """Pool empirical transition rates per (transition, therapeutic_area)."""
    defaults: dict[tuple[str, str], float] = {
        ("PHASE1_TO_PHASE2", "Oncology"): 0.45,
        ("PHASE1_TO_PHASE2", "Cardiology"): 0.55,
        ("PHASE2_TO_PHASE3", "Oncology"): 0.30,
        ("PHASE2_TO_PHASE3", "Cardiology"): 0.38,
    }
    field_map = {
        ("PHASE1_TO_PHASE2", "Oncology"): "p1_to_p2_oncology",
        ("PHASE1_TO_PHASE2", "Cardiology"): "p1_to_p2_cardiology",
        ("PHASE2_TO_PHASE3", "Oncology"): "p2_to_p3_oncology",
        ("PHASE2_TO_PHASE3", "Cardiology"): "p2_to_p3_cardiology",
    }
    out: dict[str, float] = {}
    for (trans, area), field_name in field_map.items():
        rows = [
            r
            for r in rates
            if r.transition == trans
            and r.therapeutic_area.lower() == area.lower()
            and r.sponsor_class.upper() != "ALL"
        ]
        n_tot = sum(r.n_trials for r in rows)
        s_tot = sum(r.n_success for r in rows)
        out[field_name] = (
            float(np.clip(s_tot / n_tot, 0.01, 0.99))
            if n_tot > 0
            else defaults[(trans, area)]
        )
    return out


@st.cache_data(show_spinner="Loading trial cohort and biotech benchmarks...")
def _load_cohort_and_market(
    snapshot_path_str: str,
    market_csv_str: str,
) -> tuple[pl.DataFrame, pl.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """Load Parquet trial snapshot, labeled trajectories, transition rates, and market summary."""
    trials_df = load_trials_snapshot(Path(snapshot_path_str))
    labeled_df = build_labeled_trajectories(trials_df)
    rates = compute_empirical_transition_rates(labeled_df)
    prices_df = load_market_benchmarks(Path(market_csv_str), allow_network_fallback=False)
    market_summary = summarize_market_benchmarks(prices_df)
    return (
        trials_df,
        labeled_df,
        [r.model_dump() for r in rates],
        market_summary.model_dump(),
    )


@st.cache_data(show_spinner="Loading or running calibrated PoS model audit...")
def _load_or_run_model_audit(
    snapshot_path_str: str,
    summary_json_str: str,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], str, list[float]]:
    """Load precomputed reproduce JSON if present; otherwise run offline modeling pipeline."""
    summary_path = Path(summary_json_str)
    if summary_path.exists():
        try:
            report = ReproduceSummaryReport.model_validate_json(
                summary_path.read_text(encoding="utf-8")
            )
            best_eval = next(
                (e for e in report.model_evaluations if e.model_key == report.best_model_key),
                report.model_evaluations[0],
            )
            probs = np.asarray(best_eval.y_prob, dtype=float)
            snap_path = Path(snapshot_path_str)
            if snap_path.exists():
                snap_df = load_trials_snapshot(snap_path)
                lbl_df = build_labeled_trajectories(snap_df, cutoff_date=date(2026, 12, 12))
                _, _, te_df = chronological_split(lbl_df, train_frac=0.60, val_frac=0.20)
                if "transition" in te_df.columns and te_df.height == probs.size:
                    mask = (te_df["transition"] == "PHASE2_TO_PHASE3").to_numpy()
                    if int(np.sum(mask)) >= 5:
                        probs = probs[mask]
            return (
                report.best_model_key,
                [e.model_dump() for e in report.model_evaluations],
                [s.model_dump() for s in report.subgroup_audit],
                f"Precomputed (`{summary_path}`)",
                [float(x) for x in probs],
            )
        except Exception as exc:
            logger.warning("Failed to load precomputed summary JSON %s: %s", summary_path, exc)

    trials_df = load_trials_snapshot(Path(snapshot_path_str))
    labeled_df = build_labeled_trajectories(trials_df)
    train_df, val_df, test_df = chronological_split(labeled_df, train_frac=0.60, val_frac=0.20)
    pipeline = CausalFeaturePipeline(use_dense_embeddings=False)
    pipeline.fit(train_df)
    X_s_tr, X_f_tr, s_names, f_names = pipeline.transform(train_df, train_df)
    X_s_va, X_f_va, _, _ = pipeline.transform(val_df, train_df)
    train_val_df = pl.concat([train_df, val_df], how="vertical_relaxed")
    X_s_te, X_f_te, _, _ = pipeline.transform(test_df, train_val_df)

    y_tr = _extract_target_array(train_df)
    y_va = _extract_target_array(val_df)
    y_te = _extract_target_array(test_df)

    artifacts = train_and_calibrate_models(
        X_s_tr, X_f_tr, y_tr, X_s_va, X_f_va, y_va, s_names, f_names, seed=42
    )
    evals, subgroup_rows, best_key = evaluate_models_on_test(
        artifacts, X_s_te, X_f_te, y_te, test_df, n_boot=200, seed=42
    )
    best_eval = next((e for e in evals if e.model_key == best_key), evals[0])

    probs = np.asarray(best_eval.y_prob, dtype=float)
    if "transition" in test_df.columns and test_df.height == probs.size:
        mask = (test_df["transition"] == "PHASE2_TO_PHASE3").to_numpy()
        if int(np.sum(mask)) >= 5:
            probs = probs[mask]

    return (
        best_key,
        [e.model_dump() for e in evals],
        [s.model_dump() for s in subgroup_rows],
        "Live Offline Pipeline Fallback",
        [float(x) for x in probs],
    )


@st.cache_data(show_spinner="Running Megafund Monte Carlo simulation...")
def _run_megafund_cached(
    n_assets: int,
    rho_intra: float,
    copula: CopulaType,
    oncology_share: float,
    senior_share: float,
    mezz_share: float,
    n_sims: int,
    emp_rates: dict[str, float],
    calibrated_probs: tuple[float, ...] | None,
) -> tuple[dict[str, Any], NDArray[np.float64]]:
    """Run cached Megafund simulation for user-selected capital & correlation parameters."""
    cfg = MegafundConfig(
        n_assets=n_assets,
        rho_intra=rho_intra,
        copula=copula,
        oncology_share=oncology_share,
        senior_share=senior_share,
        mezz_share=mezz_share,
        n_sims=n_sims,
        seed=42,
        **emp_rates,
    )
    pos_vec = np.asarray(calibrated_probs, dtype=np.float64) if calibrated_probs else None
    res: MegafundSimulationResult = simulate_megafund(cfg, calibrated_pos_p2_to_p3=pos_vec)
    return res.summary.model_dump(), res.npv_paths


@st.cache_data(show_spinner="Computing correlation sensitivity grid...")
def _run_sensitivity_cached(
    copula: CopulaType,
    oncology_share: float,
    senior_share: float,
    mezz_share: float,
    n_sims: int,
    emp_rates: dict[str, float],
    calibrated_probs: tuple[float, ...] | None,
) -> pl.DataFrame:
    """Load precomputed sensitivity CSV if baseline matches, else run cached sweep."""
    is_baseline = (
        abs(oncology_share - 0.50) < 1e-6
        and abs(senior_share - 0.40) < 1e-6
        and abs(mezz_share - 0.20) < 1e-6
        and DEFAULT_SENSITIVITY_CSV.exists()
    )
    if is_baseline:
        try:
            df = pl.read_csv(DEFAULT_SENSITIVITY_CSV)
            if "copula" in df.columns and df.filter(pl.col("copula") == copula).height > 0:
                return df
        except Exception as exc:
            logger.warning("Failed to read sensitivity CSV %s: %s", DEFAULT_SENSITIVITY_CSV, exc)

    cfg = MegafundConfig(
        n_assets=100,
        rho_intra=0.25,
        copula=copula,
        oncology_share=oncology_share,
        senior_share=senior_share,
        mezz_share=mezz_share,
        n_sims=n_sims,
        seed=42,
        **emp_rates,
    )
    pos_vec = np.asarray(calibrated_probs, dtype=np.float64) if calibrated_probs else None
    return run_sensitivity_sweep(
        calibrated_pos_p2_to_p3=pos_vec,
        base_config=cfg,
        n_sims=min(n_sims, 2500),
        seed=42,
    )


def _compute_biomarker_stratification(labeled_df: pl.DataFrame) -> pl.DataFrame:
    """Compute empirical advancement rates stratified by biomarker mention vs unselected."""
    if labeled_df.height == 0:
        return pl.DataFrame()

    try:
        y_arr = _extract_target_array(labeled_df)
    except KeyError:
        return pl.DataFrame()

    flags: list[str] = []
    if "has_biomarker" in labeled_df.columns:
        flags = [
            "Biomarker-Selected" if bool(v) else "Unselected"
            for v in labeled_df["has_biomarker"].to_list()
        ]
    else:
        elig_col = "eligibility_criteria" if "eligibility_criteria" in labeled_df.columns else None
        title_col = "brief_title" if "brief_title" in labeled_df.columns else None
        eligs = labeled_df[elig_col].to_list() if elig_col else [""] * labeled_df.height
        titles = labeled_df[title_col].to_list() if title_col else [""] * labeled_df.height
        for el, ti in zip(eligs, titles, strict=True):
            text = f"{ti or ''} {el or ''}"
            flags.append("Biomarker-Selected" if _BIOMARKER_RE.search(text) else "Unselected")

    areas = (
        labeled_df["therapeutic_area"].to_list()
        if "therapeutic_area" in labeled_df.columns
        else ["All"] * labeled_df.height
    )
    transitions = (
        labeled_df["transition"].to_list()
        if "transition" in labeled_df.columns
        else ["ALL"] * labeled_df.height
    )

    buckets: dict[tuple[str, str, str], list[int]] = {}
    for area, trans, flag, y in zip(areas, transitions, flags, y_arr, strict=True):
        buckets.setdefault((str(area), str(trans), flag), []).append(int(y))

    rows: list[dict[str, Any]] = []
    for (area, trans, flag), vals in sorted(buckets.items()):
        n_tot = len(vals)
        n_succ = sum(vals)
        rate, ci_lo, ci_hi = _wilson_ci(n_succ, n_tot)
        rows.append(
            {
                "Therapeutic Area": area,
                "Transition": trans,
                "Biomarker Cohort": flag,
                "n_trials": n_tot,
                "n_success": n_succ,
                "Advancement Rate (%)": round(rate * 100.0, 2),
                "Wilson 95% CI Low (%)": round(ci_lo * 100.0, 2),
                "Wilson 95% CI High (%)": round(ci_hi * 100.0, 2),
            }
        )
    return pl.DataFrame(rows)


def _render_tab1_cohort(
    trials_df: pl.DataFrame,
    labeled_df: pl.DataFrame,
    rates: list[TransitionRateSummary],
    market_summary: MarketBenchmarkSummary,
) -> None:
    """Render Tab 1: Clinical Trial Cohort & Biotech Benchmarks."""
    st.subheader("Clinical Trial Cohort Stratification & Public Biotech Benchmarks")

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        area_filter = st.selectbox(
            "Therapeutic Area",
            options=["All", "Oncology", "Cardiology"],
            index=0,
            key="tab1_area",
        )
    with col_f2:
        phase_filter = st.selectbox(
            "Trial Phase",
            options=["All", "PHASE1", "PHASE2", "PHASE3"],
            index=0,
            key="tab1_phase",
        )
    with col_f3:
        sponsor_filter = st.selectbox(
            "Sponsor Class",
            options=["All", "INDUSTRY", "NIH", "OTHER"],
            index=0,
            key="tab1_sponsor",
        )

    filtered_trials = trials_df
    if area_filter != "All" and "therapeutic_area" in filtered_trials.columns:
        filtered_trials = filtered_trials.filter(pl.col("therapeutic_area") == area_filter)
    if phase_filter != "All" and "phase" in filtered_trials.columns:
        filtered_trials = filtered_trials.filter(pl.col("phase") == phase_filter)
    if sponsor_filter != "All" and "sponsor_class" in filtered_trials.columns:
        filtered_trials = filtered_trials.filter(pl.col("sponsor_class") == sponsor_filter)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Snapshot Trials", f"{trials_df.height:,}")
    k2.metric("Filtered Trials", f"{filtered_trials.height:,}")
    k3.metric("Labeled Trajectories", f"{labeled_df.height:,}")
    k4.metric("Mean Biopharma Corr", f"{market_summary.mean_sponsor_pairwise_corr:.3f}")
    k5.metric("XBI–IBB Corr", f"{market_summary.xbi_ibb_corr:.3f}")

    # Filter transition rates
    filtered_rates = [
        r
        for r in rates
        if (area_filter == "All" or r.therapeutic_area == area_filter)
        and (sponsor_filter == "All" or r.sponsor_class == sponsor_filter)
        and (
            phase_filter == "All"
            or (phase_filter == "PHASE1" and r.transition == "PHASE1_TO_PHASE2")
            or (phase_filter == "PHASE2" and r.transition == "PHASE2_TO_PHASE3")
            or phase_filter == "PHASE3"
        )
    ]

    if phase_filter == "PHASE3":
        st.info(
            "Phase III → Regulatory Approval benchmarks are parameterized in the Tab 3 Megafund "
            "simulator (58% Oncology / 64% Cardiology); empirical CT.gov cohort transitions "
            "track Phase I → II and Phase II → III advancement."
        )

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        if filtered_rates:
            fig_rates = go.Figure()
            sponsor_colors = {"INDUSTRY": "#3B82F6", "NIH": "#14B8A6", "OTHER": "#F59E0B"}
            x_labels = [
                f"{r.therapeutic_area} | "
                f"{'I→II' if r.transition == 'PHASE1_TO_PHASE2' else 'II→III'}"
                for r in filtered_rates
            ]
            unique_x = list(dict.fromkeys(x_labels))
            for sponsor in ("INDUSTRY", "NIH", "OTHER"):
                sub = [r for r in filtered_rates if r.sponsor_class == sponsor]
                if not sub:
                    continue
                sub_map = {
                    f"{r.therapeutic_area} | "
                    f"{'I→II' if r.transition == 'PHASE1_TO_PHASE2' else 'II→III'}": r
                    for r in sub
                }
                y_vals: list[float] = []
                err_hi: list[float] = []
                err_lo: list[float] = []
                text_vals: list[str] = []
                for xl in unique_x:
                    item = sub_map.get(xl)
                    if item is None:
                        y_vals.append(0.0)
                        err_hi.append(0.0)
                        err_lo.append(0.0)
                        text_vals.append("n=0")
                    else:
                        y_vals.append(item.rate * 100.0)
                        err_hi.append(max(0.0, item.wilson_ci_high - item.rate) * 100.0)
                        err_lo.append(max(0.0, item.rate - item.wilson_ci_low) * 100.0)
                        text_vals.append(f"{item.rate * 100:.1f}% (n={item.n_trials})")

                fig_rates.add_trace(
                    go.Bar(
                        name=sponsor,
                        x=unique_x,
                        y=y_vals,
                        marker_color=sponsor_colors.get(sponsor, "#64748B"),
                        customdata=text_vals,
                        hovertemplate="%{x}<br>%{fullData.name}: %{customdata}<extra></extra>",
                        error_y=dict(
                            type="data",
                            symmetric=False,
                            array=err_hi,
                            arrayminus=err_lo,
                            visible=True,
                        ),
                    )
                )
            _apply_transparent_layout(
                fig_rates,
                "Empirical Phase Transition Rates (Wilson 95% CI)",
                height=430,
            )
            fig_rates.update_layout(barmode="group", yaxis=dict(title="Rate (%)", range=[0, 115]))
            _plotly_chart(fig_rates, key="tab1_rates_chart")

    with col_right:
        st.markdown("**Empirical Transition Table**")
        rate_rows = [
            {
                "Transition": "Phase I → II"
                if r.transition == "PHASE1_TO_PHASE2"
                else "Phase II → III",
                "Area": r.therapeutic_area,
                "Sponsor": r.sponsor_class,
                "n": r.n_trials,
                "Success": r.n_success,
                "Rate (%)": round(r.rate * 100.0, 2),
                "95% Wilson CI": f"[{r.wilson_ci_low * 100:.1f}%, {r.wilson_ci_high * 100:.1f}%]",
            }
            for r in filtered_rates
        ]
        _render_dataframe(pl.DataFrame(rate_rows), key="tab1_rates_table")

    st.markdown("#### Biomarker-Selected vs. Unselected Cohort Stratification")
    bio_df = _compute_biomarker_stratification(labeled_df)
    if bio_df.height > 0:
        if area_filter != "All":
            bio_df = bio_df.filter(pl.col("Therapeutic Area") == area_filter)
        _render_dataframe(bio_df, key="tab1_biomarker_table")
    else:
        st.caption("No biomarker stratification columns found in labeled trajectories.")

    st.markdown("#### Public Biotech ETFs & Biopharma Sponsor Return Correlations")
    c_heat, c_tbl = st.columns([1.2, 1.0])
    with c_heat:
        tickers = market_summary.tickers
        z_mat = [
            [round(market_summary.correlation_matrix[t1][t2], 3) for t2 in tickers]
            for t1 in tickers
        ]
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=z_mat,
                x=tickers,
                y=tickers,
                zmin=-1.0,
                zmax=1.0,
                colorscale="RdBu",
                reversescale=True,
                text=z_mat,
                texttemplate="%{text:.2f}",
            )
        )
        _apply_transparent_layout(
            fig_corr,
            f"Daily Return Correlation ({market_summary.start_date} to {market_summary.end_date})",
            height=430,
        )
        _plotly_chart(fig_corr, key="tab1_market_corr")

    with c_tbl:
        mkt_rows = [
            {
                "Ticker": t,
                "Ann. Return (%)": round(market_summary.annualized_return.get(t, 0.0) * 100.0, 2),
                "Ann. Volatility (%)": round(
                    market_summary.annualized_volatility.get(t, 0.0) * 100.0, 2
                ),
                "Max Drawdown (%)": round(market_summary.max_drawdown.get(t, 0.0) * 100.0, 2),
            }
            for t in market_summary.tickers
        ]
        _render_dataframe(pl.DataFrame(mkt_rows), key="tab1_market_table")


def _render_tab2_modeling(
    best_model_key: str,
    evaluations: list[ModelEvaluationResult],
    subgroup_audit: list[SubgroupCalibrationRow],
    source_label: str,
) -> None:
    """Render Tab 2: Calibrated PoS Model & Reliability Audit."""
    st.subheader("Zero-Leakage Calibrated PoS Model & Subgroup Reliability Audit")
    st.caption(f"Evaluation source: {source_label} | Winning model: `{best_model_key}`")

    comp_rows = [
        {
            "Model Key": ev.model_key,
            "Base Model": ev.base_model,
            "Calibration": ev.calibration_method,
            "Val Brier": round(ev.val_brier_score, 4),
            "Test ROC-AUC": (
                f"{ev.roc_auc.estimate:.3f} "
                f"[{ev.roc_auc.ci_low:.3f}, {ev.roc_auc.ci_high:.3f}]"
            ),
            "Test PR-AUC": (
                f"{ev.pr_auc.estimate:.3f} "
                f"[{ev.pr_auc.ci_low:.3f}, {ev.pr_auc.ci_high:.3f}]"
            ),
            "Test Brier": (
                f"{ev.brier_score.estimate:.4f} "
                f"[{ev.brier_score.ci_low:.4f}, {ev.brier_score.ci_high:.4f}]"
            ),
            "Log Loss": round(ev.log_loss.estimate, 4),
            "ECE": round(ev.ece.estimate, 4),
        }
        for ev in sorted(evaluations, key=lambda e: e.val_brier_score)
    ]
    _render_dataframe(pl.DataFrame(comp_rows), key="tab2_comp_table")

    # Select featured models (best calibration per base architecture) or all
    show_all = st.checkbox("Overlay all 9 model-calibration combinations on ROC/PR", value=False)
    if show_all or len(evaluations) <= 4:
        roc_models = evaluations
    else:
        by_base: dict[str, ModelEvaluationResult] = {}
        for ev in evaluations:
            cur = by_base.get(ev.base_model)
            if (
                cur is None
                or ev.model_key == best_model_key
                or (cur.model_key != best_model_key and ev.val_brier_score < cur.val_brier_score)
            ):
                by_base[ev.base_model] = ev
        roc_models = list(by_base.values())

    col_roc, col_pr = st.columns(2)
    palette = ["#3B82F6", "#14B8A6", "#EF4444", "#A855F7", "#F59E0B", "#06B6D4"]

    with col_roc:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="#94A3B8"),
                name="Random (0.500)",
            )
        )
        for idx, ev in enumerate(roc_models):
            yt = np.asarray(ev.y_true, dtype=int)
            yp = np.asarray(ev.y_prob, dtype=float)
            if yt.size > 0 and len(np.unique(yt)) >= 2:
                fpr, tpr, _ = roc_curve(yt, yp)
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        line=dict(
                            color=palette[idx % len(palette)],
                            width=3.0 if ev.model_key == best_model_key else 2.0,
                        ),
                        name=f"{ev.model_key} (AUC={ev.roc_auc.estimate:.3f})",
                    )
                )
        _apply_transparent_layout(fig_roc, "Held-Out Test ROC Curves", height=400)
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
        )
        _plotly_chart(fig_roc, key="tab2_roc")

    with col_pr:
        fig_pr = go.Figure()
        if evaluations and evaluations[0].y_true:
            base_rate = float(np.mean(evaluations[0].y_true))
            fig_pr.add_hline(
                y=base_rate,
                line_dash="dash",
                line_color="#94A3B8",
                annotation_text=f"Base Rate ({base_rate:.3f})",
                annotation_position="bottom right",
            )
        for idx, ev in enumerate(roc_models):
            yt = np.asarray(ev.y_true, dtype=int)
            yp = np.asarray(ev.y_prob, dtype=float)
            if yt.size > 0 and len(np.unique(yt)) >= 2:
                prec, rec, _ = precision_recall_curve(yt, yp)
                fig_pr.add_trace(
                    go.Scatter(
                        x=rec,
                        y=prec,
                        mode="lines",
                        line=dict(
                            color=palette[idx % len(palette)],
                            width=3.0 if ev.model_key == best_model_key else 2.0,
                        ),
                        name=f"{ev.model_key} (PR-AUC={ev.pr_auc.estimate:.3f})",
                    )
                )
        _apply_transparent_layout(fig_pr, "Held-Out Test Precision-Recall Curves", height=400)
        fig_pr.update_layout(
            xaxis_title="Recall",
            yaxis_title="Precision",
            legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98),
        )
        _plotly_chart(fig_pr, key="tab2_pr")

    col_rel, col_imp = st.columns(2)
    base_options = list(dict.fromkeys(e.base_model for e in evaluations))
    best_eval = next((e for e in evaluations if e.model_key == best_model_key), evaluations[0])
    default_base_idx = (
        base_options.index(best_eval.base_model)
        if best_eval.base_model in base_options
        else 0
    )

    with col_rel:
        selected_base = st.selectbox(
            "Select Base Model for Calibration Comparison",
            options=base_options,
            index=default_base_idx,
            key="tab2_rel_base",
        )
        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="#94A3B8"),
                name="Perfect Calibration",
            )
        )
        cal_colors = {"none": "#94A3B8", "platt": "#3B82F6", "isotonic": "#14B8A6"}
        for ev in [e for e in evaluations if e.base_model == selected_base]:
            pred = np.asarray(ev.reliability_bin_pred, dtype=float)
            true = np.asarray(ev.reliability_bin_true, dtype=float)
            cnt = np.asarray(ev.reliability_bin_counts, dtype=int)
            mask = (cnt > 0) & np.isfinite(pred) & np.isfinite(true)
            if np.any(mask):
                fig_rel.add_trace(
                    go.Scatter(
                        x=pred[mask],
                        y=true[mask],
                        mode="lines+markers",
                        line=dict(
                            color=cal_colors.get(ev.calibration_method, "#3B82F6"),
                            width=2.4,
                        ),
                        marker=dict(size=8),
                        name=(
                            f"{ev.calibration_method} "
                            f"(ECE={ev.ece.estimate:.3f}, Brier={ev.brier_score.estimate:.3f})"
                        ),
                    )
                )
        _apply_transparent_layout(
            fig_rel,
            f"Reliability Calibration Curve ({selected_base})",
            height=410,
        )
        fig_rel.update_layout(
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Observed Positive Frequency",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
        )
        _plotly_chart(fig_rel, key="tab2_rel_chart")

    with col_imp:
        imp_model_keys = [e.model_key for e in evaluations]
        best_idx = imp_model_keys.index(best_model_key) if best_model_key in imp_model_keys else 0
        selected_imp_key = st.selectbox(
            "Model Feature Importances",
            options=imp_model_keys,
            index=best_idx,
            key="tab2_imp_key",
        )
        imp_eval = next(e for e in evaluations if e.model_key == selected_imp_key)
        imp_items = sorted(
            imp_eval.feature_importances.items(),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:15]
        if imp_items:
            feat_names = [k for k, _ in reversed(imp_items)]
            feat_vals = [float(v) for _, v in reversed(imp_items)]
            fig_imp = go.Figure(
                go.Bar(
                    x=feat_vals,
                    y=feat_names,
                    orientation="h",
                    marker_color="#3B82F6",
                )
            )
            _apply_transparent_layout(
                fig_imp,
                f"Top Feature Importances ({selected_imp_key})",
                height=410,
            )
            fig_imp.update_layout(xaxis_title="Importance / |Coefficient|")
            _plotly_chart(fig_imp, key="tab2_imp_chart")
        else:
            st.info("No feature importances recorded for this model.")

    st.markdown("#### Subgroup Calibration Audit")
    if subgroup_audit:
        audit_models = list(dict.fromkeys(r.model_key for r in subgroup_audit))
        default_audit_idx = (
            audit_models.index(best_model_key) if best_model_key in audit_models else 0
        )
        sel_audit_model = st.selectbox(
            "Filter Subgroup Audit by Model",
            options=audit_models,
            index=default_audit_idx,
            key="tab2_audit_model",
        )
        sub_rows = [
            {
                "Model": r.model_key,
                "Subgroup Dimension": r.subgroup_type,
                "Subgroup Value": r.subgroup_value,
                "Samples": r.n_samples,
                "Positive Rate (%)": round(r.positive_rate * 100.0, 2),
                "Brier Score": round(r.brier_score, 4),
                "ECE": round(r.ece, 4),
            }
            for r in subgroup_audit
            if r.model_key == sel_audit_model
        ]
        _render_dataframe(pl.DataFrame(sub_rows), key="tab2_audit_table")
    else:
        st.caption("Subgroup audit table is empty.")


def _render_tab3_megafund(
    emp_rates: dict[str, float],
    calibrated_p2_p3: list[float],
) -> None:
    """Render Tab 3: Interactive MIT LFE Megafund Simulator."""
    st.subheader("MIT LFE Biomedical Megafund RBO Simulator")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        n_assets = st.slider(
            "Portfolio Size (Assets)", min_value=20, max_value=150, value=100, step=5
        )
        rho_intra = st.slider(
            "Intra-Mechanism Correlation (ρ)",
            min_value=0.00,
            max_value=0.70,
            value=0.25,
            step=0.05,
        )
    with c2:
        copula_label = st.selectbox(
            "Copula Regime",
            options=list(_COPULA_UI_MAP.keys()),
            index=2,
        )
        copula = _COPULA_UI_MAP[copula_label]
        oncology_pct = st.slider("Oncology Mix (%)", min_value=0, max_value=100, value=50, step=5)
    with c3:
        senior_pct = st.slider("Senior Debt (%)", min_value=0, max_value=70, value=40, step=5)
        mezz_pct_raw = st.slider("Mezzanine (%)", min_value=0, max_value=40, value=20, step=5)
    with c4:
        n_sims = st.radio("Simulation Paths", options=[2000, 5000, 10000], index=2, horizontal=True)
        use_ml_pos = st.checkbox(
            "Inject ML-Calibrated P2→P3 PoS",
            value=bool(calibrated_p2_p3),
            disabled=not bool(calibrated_p2_p3),
        )

    effective_mezz_pct = min(mezz_pct_raw, 100 - senior_pct)
    if mezz_pct_raw > effective_mezz_pct:
        st.warning(
            f"Senior ({senior_pct}%) + Mezzanine ({mezz_pct_raw}%) exceeded 100%. "
            f"Clamped Mezzanine to {effective_mezz_pct}% to preserve valid capital stack."
        )
    equity_pct = 100 - senior_pct - effective_mezz_pct
    st.caption(
        f"**Active Capital Stack:** Senior Debt `{senior_pct}%` | "
        f"Mezzanine `{effective_mezz_pct}%` | Residual Equity `{equity_pct}%`"
    )

    pos_tuple = tuple(calibrated_p2_p3) if (use_ml_pos and calibrated_p2_p3) else None
    summary_dict, npv_paths = _run_megafund_cached(
        n_assets=n_assets,
        rho_intra=rho_intra,
        copula=copula,
        oncology_share=oncology_pct / 100.0,
        senior_share=senior_pct / 100.0,
        mezz_share=effective_mezz_pct / 100.0,
        n_sims=n_sims,
        emp_rates=emp_rates,
        calibrated_probs=pos_tuple,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected Portfolio NPV", f"${summary_dict['expected_npv_musd']:,.1f}M")
    m2.metric("Expected Equity MOIC", f"{summary_dict['expected_equity_moic']:.2f}×")
    m3.metric("Expected Equity IRR", f"{summary_dict['expected_equity_irr'] * 100:.1f}%")
    m4.metric("Expected Approvals", f"{summary_dict['expected_approvals']:.2f}")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Senior Default Prob", f"{summary_dict['senior_default_prob'] * 100:.2f}%")
    m6.metric("Mezzanine Default Prob", f"{summary_dict['mezz_default_prob'] * 100:.2f}%")
    m7.metric("95% Portfolio VaR", f"${summary_dict['var_95_musd']:,.1f}M")
    m8.metric("99% Portfolio CVaR", f"${summary_dict['cvar_99_musd']:,.1f}M")

    col_npv, col_tranche = st.columns([1.3, 1.0])
    with col_npv:
        fig_npv = go.Figure()
        hist_color = (
            "#3B82F6"
            if copula == "gaussian"
            else ("#14B8A6" if copula == "independent" else "#EF4444")
        )
        fig_npv.add_trace(
            go.Histogram(
                x=npv_paths,
                nbinsx=60,
                histnorm="probability density",
                marker_color=hist_color,
                opacity=0.68,
                name=f"{copula_label} NPV",
            )
        )
        q05 = float(np.percentile(npv_paths, 5))
        q01 = float(np.percentile(npv_paths, 1))
        fig_npv.add_vline(x=0.0, line_color="#94A3B8", line_width=1.5, annotation_text="NPV=$0")
        fig_npv.add_vline(
            x=q05,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text=f"95% VaR (${summary_dict['var_95_musd']:,.0f}M)",
            annotation_position="top left",
        )
        fig_npv.add_vline(
            x=q01,
            line_dash="dot",
            line_color="#EF4444",
            annotation_text=f"99% VaR (${summary_dict['var_99_musd']:,.0f}M)",
            annotation_position="top right",
        )
        npv_title = (
            f"Simulated Portfolio NPV Distribution "
            f"({copula_label}, N={n_assets}, ρ={rho_intra:.2f})"
        )
        _apply_transparent_layout(
            fig_npv,
            npv_title,
            height=420,
        )
        fig_npv.update_layout(xaxis_title="Portfolio NPV ($M)", yaxis_title="Probability Density")
        _plotly_chart(fig_npv, key="tab3_npv_hist")

    with col_tranche:
        # Capital waterfall & tranche expected vs promised breakdown
        committed = float(summary_dict["committed_capital_musd"])
        sr_prom = float(summary_dict["senior_promised_musd"])
        mz_prom = float(summary_dict["mezz_promised_musd"])
        eq_basis = committed * float(summary_dict["equity_share"])
        sr_exp = sr_prom * (1.0 - float(summary_dict["senior_expected_loss_pct"]) / 100.0)
        tot_exp = float(summary_dict["expected_total_payoff_musd"])
        eq_exp = eq_basis * float(summary_dict["expected_equity_moic"])
        mz_exp = max(0.0, tot_exp - sr_exp - eq_exp)

        tranches = ["Senior Debt", "Mezzanine Debt", "Equity Residual"]
        fig_wf = go.Figure(
            data=[
                go.Bar(
                    name="Committed / Promised ($M)",
                    x=tranches,
                    y=[sr_prom, mz_prom, eq_basis],
                    marker_color="#64748B",
                ),
                go.Bar(
                    name="Expected Payoff ($M)",
                    x=tranches,
                    y=[sr_exp, mz_exp, eq_exp],
                    marker_color="#14B8A6",
                ),
            ]
        )
        _apply_transparent_layout(
            fig_wf,
            "RBO Capital Stack: Promised/Basis vs. Expected Payoff",
            height=420,
        )
        fig_wf.update_layout(barmode="group", yaxis_title="Amount ($ Millions)")
        _plotly_chart(fig_wf, key="tab3_tranche_wf")

    st.markdown("#### Correlation Sensitivity & Diversification Cliff")
    sens_df = _run_sensitivity_cached(
        copula=copula,
        oncology_share=oncology_pct / 100.0,
        senior_share=senior_pct / 100.0,
        mezz_share=effective_mezz_pct / 100.0,
        n_sims=n_sims,
        emp_rates=emp_rates,
        calibrated_probs=pos_tuple,
    )
    if "copula" in sens_df.columns:
        sub_sens = sens_df.filter(pl.col("copula") == copula)
        if sub_sens.height > 0:
            sens_df = sub_sens

    if sens_df.height > 0:
        n_col = "n_assets" if "n_assets" in sens_df.columns else "portfolio_size"
        rho_col = "rho_intra" if "rho_intra" in sens_df.columns else "rho"
        surv_col = (
            "senior_survival_rate"
            if "senior_survival_rate" in sens_df.columns
            else "senior_survival_rate_pct"
        )
        moic_col = (
            "expected_equity_moic"
            if "expected_equity_moic" in sens_df.columns
            else "equity_moic"
        )

        n_vals = sorted({int(v) for v in sens_df[n_col].to_list()})
        rho_vals = sorted({round(float(v), 4) for v in sens_df[rho_col].to_list()})
        raw_s = [float(v) for v in sens_df[surv_col].to_list()]
        is_frac = bool(raw_s) and max(raw_s) <= 1.0 + 1e-6

        surv_mat = [[np.nan for _ in rho_vals] for _ in n_vals]
        moic_mat = [[np.nan for _ in rho_vals] for _ in n_vals]
        n_map = {v: i for i, v in enumerate(n_vals)}
        r_map = {v: j for j, v in enumerate(rho_vals)}
        for row in sens_df.iter_rows(named=True):
            i = n_map[int(row[n_col])]
            j = r_map[round(float(row[rho_col]), 4)]
            sv = float(row[surv_col])
            surv_mat[i][j] = round(sv * 100.0 if is_frac else sv, 1)
            moic_mat[i][j] = round(float(row[moic_col]), 2)

        h1, h2 = st.columns(2)
        with h1:
            fig_h1 = go.Figure(
                data=go.Heatmap(
                    z=surv_mat,
                    x=[f"{r:.2f}" for r in rho_vals],
                    y=[str(n) for n in n_vals],
                    colorscale="YlGnBu",
                    zmax=100.0,
                    text=surv_mat,
                    texttemplate="%{text:.1f}%",
                )
            )
            _apply_transparent_layout(
                fig_h1,
                f"Senior Survival Rate (%) — {copula_label}",
                height=390,
            )
            fig_h1.update_layout(xaxis_title="Correlation (ρ)", yaxis_title="Portfolio Size (N)")
            _plotly_chart(fig_h1, key="tab3_heat_surv")
        with h2:
            fig_h2 = go.Figure(
                data=go.Heatmap(
                    z=moic_mat,
                    x=[f"{r:.2f}" for r in rho_vals],
                    y=[str(n) for n in n_vals],
                    colorscale="YlOrRd",
                    text=moic_mat,
                    texttemplate="%{text:.2f}×",
                )
            )
            _apply_transparent_layout(
                fig_h2,
                f"Expected Equity MOIC (×) — {copula_label}",
                height=390,
            )
            fig_h2.update_layout(xaxis_title="Correlation (ρ)", yaxis_title="Portfolio Size (N)")
            _plotly_chart(fig_h2, key="tab3_heat_moic")


def main() -> None:
    """Streamlit multipage-tab application entry point."""
    st.set_page_config(
        page_title="BioTrialQuant | Clinical PoS & Megafund RBO",
        page_icon="🧬",
        layout="wide",
    )
    st.title("BioTrialQuant: Clinical Trial PoS Calibration & MIT LFE Megafund Engine")
    st.markdown(
        "Empirical Phase I→II and II→III advancement analytics, zero-leakage calibrated ML "
        "Probability of Success (PoS), and Research-Backed Obligations (RBO) tail-risk simulation."
    )

    if not DEFAULT_SNAPSHOT_PATH.exists() or not DEFAULT_MARKET_CSV.exists():
        st.error(
            "Required offline data snapshots (`data/sample/trials_snapshot.parquet` and "
            "`data/sample/biotech_benchmarks.csv`) were not found. "
            "Run `biotrialquant ingest` first."
        )
        return

    trials_df, labeled_df, rate_dicts, market_dict = _load_cohort_and_market(
        str(DEFAULT_SNAPSHOT_PATH),
        str(DEFAULT_MARKET_CSV),
    )
    rates = [TransitionRateSummary.model_validate(d) for d in rate_dicts]
    market_summary = MarketBenchmarkSummary.model_validate(market_dict)
    emp_rates = _calibrate_base_rates(rates)

    best_key, eval_dicts, subgroup_dicts, source_label, cal_p2_p3 = _load_or_run_model_audit(
        str(DEFAULT_SNAPSHOT_PATH),
        str(DEFAULT_SUMMARY_JSON),
    )
    evaluations = [ModelEvaluationResult.model_validate(d) for d in eval_dicts]
    subgroup_audit = [SubgroupCalibrationRow.model_validate(d) for d in subgroup_dicts]

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Cohort & Biotech Benchmarks",
            "2. Calibrated PoS & Reliability Audit",
            "3. MIT LFE Megafund Simulator",
        ]
    )

    with tab1:
        _render_tab1_cohort(trials_df, labeled_df, rates, market_summary)
    with tab2:
        _render_tab2_modeling(best_key, evaluations, subgroup_audit, source_label)
    with tab3:
        _render_tab3_megafund(emp_rates, cal_p2_p3)


if __name__ == "__main__":
    main()
