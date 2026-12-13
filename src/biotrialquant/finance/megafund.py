"""Vectorized MIT LFE biomedical megafund RBO Monte Carlo simulation and risk analytics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import ndtri, stdtrit

from biotrialquant.finance.copula import build_block_correlation_matrix
from biotrialquant.schemas import (
    CopulaType,
    MegafundConfig,
    MegafundSimulationResult,
    MegafundSummaryMetrics,
)

_SPV_CASH_YIELD = 0.03

_SWEEP_SCHEMA: dict[str, pl.DataType] = {
    "n_assets": pl.Int64(),
    "rho_intra": pl.Float64(),
    "copula": pl.String(),
    "n_sims": pl.Int64(),
    "senior_share": pl.Float64(),
    "mezz_share": pl.Float64(),
    "equity_share": pl.Float64(),
    "committed_capital_musd": pl.Float64(),
    "expected_rd_cost_pv_musd": pl.Float64(),
    "senior_promised_musd": pl.Float64(),
    "mezz_promised_musd": pl.Float64(),
    "expected_approvals": pl.Float64(),
    "expected_total_payoff_musd": pl.Float64(),
    "expected_npv_musd": pl.Float64(),
    "std_npv_musd": pl.Float64(),
    "expected_portfolio_moic": pl.Float64(),
    "expected_equity_moic": pl.Float64(),
    "expected_equity_irr": pl.Float64(),
    "prob_positive_equity_return": pl.Float64(),
    "var_95_musd": pl.Float64(),
    "var_99_musd": pl.Float64(),
    "cvar_95_musd": pl.Float64(),
    "cvar_99_musd": pl.Float64(),
    "senior_default_prob": pl.Float64(),
    "senior_survival_rate": pl.Float64(),
    "senior_expected_loss_pct": pl.Float64(),
    "mezz_default_prob": pl.Float64(),
}


def compute_var_cvar(losses: NDArray[np.float64], alpha: float) -> tuple[float, float]:
    """Compute discrete Value-at-Risk and exact Rockafellar-Uryasev Expected Shortfall (CVaR).

    Guarantees ``CVaR_alpha >= VaR_alpha`` and monotonicity across confidence levels even when
    the discrete loss distribution exhibits point-mass ties.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    arr = np.asarray(losses, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("losses must be non-empty.")

    var = float(np.quantile(arr, alpha))
    cvar = float(var + np.mean(np.maximum(arr - var, 0.0)) / (1.0 - alpha))
    return var, cvar


def _resolve_p2_probabilities(
    config: MegafundConfig,
    is_oncology: NDArray[np.bool_],
    calibrated_pos_p2_to_p3: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Assign per-asset Phase 2 -> Phase 3 probabilities deterministically."""
    if calibrated_pos_p2_to_p3 is not None:
        raw = np.asarray(calibrated_pos_p2_to_p3, dtype=np.float64).ravel()
        valid = raw[np.isfinite(raw)]
        if valid.size > 0:
            n_assets = config.n_assets
            quantiles = (np.arange(n_assets, dtype=np.float64) + 0.5) / float(n_assets)
            sampled = np.quantile(valid, quantiles)
            return np.asarray(np.clip(sampled, 0.03, 0.92), dtype=np.float64)

    return np.where(
        is_oncology,
        config.p2_to_p3_oncology,
        config.p2_to_p3_cardiology,
    ).astype(np.float64)


def _copula_thresholds(
    probs: NDArray[np.float64],
    copula: CopulaType,
    df: float,
) -> NDArray[np.float64]:
    """Invert marginal CDF once on ``probs`` so stage indicators avoid N*M CDF calls."""
    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0 - eps)
    inv_vals = (
        np.asarray(ndtri(clipped), dtype=np.float64)
        if copula == "gaussian"
        else np.asarray(stdtrit(df, clipped), dtype=np.float64)
    )
    return np.where(
        probs <= eps,
        -np.inf,
        np.where(probs > 1.0 - eps, np.inf, inv_vals),
    ).astype(np.float64)


def _sample_stage_passes(
    cholesky_l: NDArray[np.float64],
    n_sims: int,
    probs: NDArray[np.float64],
    copula: CopulaType,
    rng: np.random.Generator,
    df: float,
    radial_scale: NDArray[np.float64] | None,
) -> NDArray[np.bool_]:
    """Sample stage pass indicators bit-identical to ``sample_copula_uniforms(...) < probs``."""
    n_assets = cholesky_l.shape[0]
    eps = 1e-12
    if copula == "independent":
        return np.asarray(
            rng.uniform(eps, 1.0 - eps, size=(n_sims, n_assets)) < probs[None, :],
            dtype=np.bool_,
        )

    z = rng.standard_normal((n_sims, n_assets)) @ cholesky_l.T
    thresholds = _copula_thresholds(probs, copula, df)
    if copula == "gaussian":
        return np.asarray(z < thresholds[None, :], dtype=np.bool_)

    assert radial_scale is not None
    return np.asarray(z < (radial_scale * thresholds[None, :]), dtype=np.bool_)


def simulate_megafund(
    config: MegafundConfig,
    calibrated_pos_p2_to_p3: NDArray[np.float64] | None = None,
) -> MegafundSimulationResult:
    """Run a fully vectorized MIT LFE biomedical megafund RBO Monte Carlo simulation.

    Notes
    -----
    - ``committed_capital_musd`` is anchored analytically to expected R&D PV so capital sizing
      and debt tranche claims remain invariant across copula specifications.
    - ``senior_expected_loss_pct`` is reported in percentage points (0.0 to 100.0).
    """
    rng = np.random.default_rng(config.seed)
    n_assets = config.n_assets
    n_sims = config.n_sims

    n_onc = round(n_assets * config.oncology_share)
    is_oncology = np.zeros(n_assets, dtype=np.bool_)
    is_oncology[:n_onc] = True

    p1 = np.where(
        is_oncology, config.p1_to_p2_oncology, config.p1_to_p2_cardiology
    ).astype(np.float64)
    p2 = _resolve_p2_probabilities(config, is_oncology, calibrated_pos_p2_to_p3)
    p3 = np.where(
        is_oncology, config.p3_to_approval_oncology, config.p3_to_approval_cardiology
    ).astype(np.float64)

    _, cholesky_l = build_block_correlation_matrix(
        n_assets=n_assets,
        n_clusters=config.n_clusters,
        rho_intra=config.rho_intra,
        inter_cluster_ratio=config.inter_cluster_ratio,
    )

    # Independent per-stage radial shocks (multivariate-t per stage).
    radial_scales: list[NDArray[np.float64] | None] = [None, None, None]
    if config.copula == "student_t":
        radial_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 9973]))
        radial_scales = [
            np.sqrt(
                radial_rng.chisquare(df=config.student_t_df, size=(n_sims, 1))
                / config.student_t_df
            )
            for _ in range(3)
        ]

    pass_p1 = _sample_stage_passes(
        cholesky_l=cholesky_l,
        n_sims=n_sims,
        probs=p1,
        copula=config.copula,
        rng=rng,
        df=config.student_t_df,
        radial_scale=radial_scales[0],
    )
    pass_p2 = pass_p1 & _sample_stage_passes(
        cholesky_l=cholesky_l,
        n_sims=n_sims,
        probs=p2,
        copula=config.copula,
        rng=rng,
        df=config.student_t_df,
        radial_scale=radial_scales[1],
    )
    approved = pass_p2 & _sample_stage_passes(
        cholesky_l=cholesky_l,
        n_sims=n_sims,
        probs=p3,
        copula=config.copula,
        rng=rng,
        df=config.student_t_df,
        radial_scale=radial_scales[2],
    )

    n_p2_paths = np.sum(pass_p1, axis=1, dtype=np.int64)
    n_p3_paths = np.sum(pass_p2, axis=1, dtype=np.int64)
    n_approvals_paths = np.sum(approved, axis=1, dtype=np.int64)

    r = config.discount_rate
    horizon = config.fund_horizon_years
    r_cash = _SPV_CASH_YIELD

    d1 = config.duration_p1_years
    d2 = config.duration_p2_years
    d3 = config.duration_p3_years
    t1 = 0.5 * d1
    t2 = d1 + 0.5 * d2
    t3 = d1 + d2 + 0.5 * d3

    c1_pv = config.cost_p1_musd * ((1.0 + r) ** (-t1))
    c2_pv = config.cost_p2_musd * ((1.0 + r) ** (-t2))
    c3_pv = config.cost_p3_musd * ((1.0 + r) ** (-t3))

    expected_rd_pv = float(np.sum(c1_pv + p1 * c2_pv + (p1 * p2) * c3_pv))
    committed_capital_musd = float(
        expected_rd_pv * (1.0 + config.capital_buffer_ratio + config.overhead_reserve_ratio)
    )
    overhead_pv = float(expected_rd_pv * config.overhead_reserve_ratio)

    rd_cost_pv_paths = (
        float(n_assets) * c1_pv + n_p2_paths * c2_pv + n_p3_paths * c3_pv
    ).astype(np.float64)

    z_comm = rng.standard_normal((n_sims, n_assets))
    pv_comm_t0 = config.commercial_pv_median_musd * np.exp(config.commercial_pv_sigma * z_comm)
    gross_pv_t0 = np.sum(approved * pv_comm_t0, axis=1, dtype=np.float64)

    npv_paths = (gross_pv_t0 - rd_cost_pv_paths - overhead_pv).astype(np.float64)
    loss_paths = (-npv_paths).astype(np.float64)

    cash_terminal = committed_capital_musd * ((1.0 + r_cash) ** horizon)
    c1_term = config.cost_p1_musd * ((1.0 + r_cash) ** (horizon - t1))
    c2_term = config.cost_p2_musd * ((1.0 + r_cash) ** (horizon - t2))
    c3_term = config.cost_p3_musd * ((1.0 + r_cash) ** (horizon - t3))
    rd_terminal_paths = float(n_assets) * c1_term + n_p2_paths * c2_term + n_p3_paths * c3_term
    overhead_terminal = overhead_pv * ((1.0 + r_cash) ** horizon)
    approval_terminal_paths = gross_pv_t0 * ((1.0 + r) ** horizon)

    total_payoff_paths = np.maximum(
        0.0, cash_terminal - rd_terminal_paths - overhead_terminal + approval_terminal_paths
    ).astype(np.float64)

    senior_promised = float(
        committed_capital_musd * config.senior_share * ((1.0 + config.senior_coupon) ** horizon)
    )
    mezz_promised = float(
        committed_capital_musd * config.mezz_share * ((1.0 + config.mezz_coupon) ** horizon)
    )

    senior_payoff_paths = np.minimum(total_payoff_paths, senior_promised).astype(np.float64)
    mezz_payoff_paths = np.minimum(
        np.maximum(total_payoff_paths - senior_payoff_paths, 0.0),
        mezz_promised,
    ).astype(np.float64)
    equity_payoff_paths = np.maximum(
        total_payoff_paths - senior_payoff_paths - mezz_payoff_paths,
        0.0,
    ).astype(np.float64)

    var_95, cvar_95 = compute_var_cvar(loss_paths, 0.95)
    var_99, cvar_99 = compute_var_cvar(loss_paths, 0.99)

    expected_total_payoff = float(np.mean(total_payoff_paths))
    expected_portfolio_moic = (
        expected_total_payoff / committed_capital_musd
        if committed_capital_musd > 1e-12
        else 0.0
    )

    equity_capital = committed_capital_musd * config.equity_share
    if equity_capital > 1e-12:
        expected_equity_moic = float(np.mean(equity_payoff_paths)) / equity_capital
        expected_equity_irr = (
            float(expected_equity_moic ** (1.0 / horizon) - 1.0)
            if expected_equity_moic > 0.0
            else -1.0
        )
        prob_positive_equity_return = float(np.mean(equity_payoff_paths > equity_capital))
    else:
        expected_equity_moic = 0.0
        expected_equity_irr = 0.0
        prob_positive_equity_return = 0.0

    tol = 1e-9
    if senior_promised > 1e-12:
        senior_default_prob = float(np.mean(senior_payoff_paths < senior_promised - tol))
        senior_survival_rate = float(1.0 - senior_default_prob)
        senior_expected_loss_pct = (
            100.0
            * float(np.mean(np.maximum(senior_promised - senior_payoff_paths, 0.0)))
            / senior_promised
        )
    else:
        senior_default_prob = 0.0
        senior_survival_rate = 1.0
        senior_expected_loss_pct = 0.0

    if mezz_promised > 1e-12:
        mezz_default_prob = float(np.mean(mezz_payoff_paths < mezz_promised - tol))
    else:
        mezz_default_prob = 0.0

    std_npv = float(np.std(npv_paths, ddof=1)) if n_sims > 1 else 0.0

    summary = MegafundSummaryMetrics(
        n_assets=n_assets,
        rho_intra=float(config.rho_intra),
        copula=config.copula,
        n_sims=n_sims,
        senior_share=float(config.senior_share),
        mezz_share=float(config.mezz_share),
        equity_share=float(config.equity_share),
        committed_capital_musd=committed_capital_musd,
        expected_rd_cost_pv_musd=float(np.mean(rd_cost_pv_paths)),
        senior_promised_musd=senior_promised,
        mezz_promised_musd=mezz_promised,
        expected_approvals=float(np.mean(n_approvals_paths)),
        expected_total_payoff_musd=expected_total_payoff,
        expected_npv_musd=float(np.mean(npv_paths)),
        std_npv_musd=std_npv,
        expected_portfolio_moic=expected_portfolio_moic,
        expected_equity_moic=expected_equity_moic,
        expected_equity_irr=expected_equity_irr,
        prob_positive_equity_return=prob_positive_equity_return,
        var_95_musd=var_95,
        var_99_musd=var_99,
        cvar_95_musd=cvar_95,
        cvar_99_musd=cvar_99,
        senior_default_prob=senior_default_prob,
        senior_survival_rate=senior_survival_rate,
        senior_expected_loss_pct=senior_expected_loss_pct,
        mezz_default_prob=mezz_default_prob,
    )

    return MegafundSimulationResult(
        config=config,
        summary=summary,
        total_payoff_paths=total_payoff_paths,
        senior_payoff_paths=senior_payoff_paths,
        mezz_payoff_paths=mezz_payoff_paths,
        equity_payoff_paths=equity_payoff_paths,
        npv_paths=npv_paths,
        loss_paths=loss_paths,
        n_approvals_paths=n_approvals_paths,
    )


def run_sensitivity_sweep(
    calibrated_pos_p2_to_p3: NDArray[np.float64] | None = None,
    n_assets_grid: Sequence[int] = (30, 50, 100, 150),
    rho_grid: Sequence[float] = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65),
    copulas: Sequence[CopulaType] = ("gaussian", "student_t"),
    base_config: MegafundConfig | None = None,
    n_sims: int = 10_000,
    seed: int = 42,
) -> pl.DataFrame:
    """Evaluate Megafund RBO risk and return metrics across a grid of N, rho, and copulas."""
    base = base_config if base_config is not None else MegafundConfig()
    base_dict = base.model_dump()

    rows: list[dict[str, object]] = []
    for copula in copulas:
        for n_assets in n_assets_grid:
            for rho in rho_grid:
                cfg = MegafundConfig(
                    **(
                        base_dict
                        | {
                            "n_assets": int(n_assets),
                            "rho_intra": float(rho),
                            "copula": copula,
                            "n_sims": int(n_sims),
                            "seed": int(seed),
                        }
                    )
                )
                result = simulate_megafund(cfg, calibrated_pos_p2_to_p3=calibrated_pos_p2_to_p3)
                rows.append(result.summary.model_dump())

    return pl.DataFrame(rows, schema=_SWEEP_SCHEMA)


__all__ = [
    "compute_var_cvar",
    "run_sensitivity_sweep",
    "simulate_megafund",
]
