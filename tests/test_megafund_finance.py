"""Tests for copula sampling, RBO waterfall accounting identities, tail risk, and speed."""

from __future__ import annotations

import inspect
import time
from typing import Any

import numpy as np
import pytest

from biotrialquant.finance import (
    build_block_correlation_matrix,
    compute_var_cvar,
    run_sensitivity_sweep,
    sample_copula_uniforms,
    simulate_megafund,
)
from biotrialquant.schemas import MegafundConfig, MegafundSimulationResult, MegafundSummaryMetrics


@pytest.mark.parametrize(
    ("senior_share", "mezz_share"),
    [
        (0.40, 0.20),
        (0.00, 0.00),
        (0.70, 0.25),
    ],
)
def test_rbo_waterfall_accounting_identity(senior_share: float, mezz_share: float) -> None:
    """Verify senior + mezz + equity payoff equals total portfolio payoff on every path."""
    cfg = MegafundConfig(
        n_assets=100,
        n_clusters=10,
        rho_intra=0.25,
        copula="student_t",
        student_t_df=4.0,
        n_sims=2_000,
        senior_share=senior_share,
        mezz_share=mezz_share,
        seed=42,
    )
    res = simulate_megafund(cfg)
    assert isinstance(res, MegafundSimulationResult)
    assert res.total_payoff_paths.shape == (cfg.n_sims,)
    assert res.senior_payoff_paths.shape == (cfg.n_sims,)
    assert res.mezz_payoff_paths.shape == (cfg.n_sims,)
    assert res.equity_payoff_paths.shape == (cfg.n_sims,)

    reconstructed = res.senior_payoff_paths + res.mezz_payoff_paths + res.equity_payoff_paths
    assert np.allclose(reconstructed, res.total_payoff_paths, atol=1e-6)
    assert np.all(res.senior_payoff_paths >= -1e-9)
    assert np.all(res.mezz_payoff_paths >= -1e-9)
    assert np.all(res.equity_payoff_paths >= -1e-9)
    assert np.all(res.senior_payoff_paths <= res.summary.senior_promised_musd + 1e-6)
    assert np.all(res.mezz_payoff_paths <= res.summary.mezz_promised_musd + 1e-6)


def test_tail_risk_monotonicity_correlation_and_student_t_copula() -> None:
    """Verify VaR/CVaR ordering, rho monotonicity, and Student-t excess tail risk."""
    g_zero = simulate_megafund(
        MegafundConfig(
            n_assets=100,
            n_clusters=10,
            rho_intra=0.0,
            copula="gaussian",
            n_sims=10_000,
            seed=42,
        )
    )
    g_high = simulate_megafund(
        MegafundConfig(
            n_assets=100,
            n_clusters=10,
            rho_intra=0.50,
            copula="gaussian",
            n_sims=10_000,
            seed=42,
        )
    )

    for res in (g_zero, g_high):
        s = res.summary
        assert s.cvar_99_musd >= s.var_99_musd >= s.var_95_musd
        assert s.cvar_95_musd >= s.var_95_musd
        assert s.cvar_99_musd >= s.cvar_95_musd

    assert g_high.summary.senior_default_prob > g_zero.summary.senior_default_prob
    assert g_high.summary.std_npv_musd > g_zero.summary.std_npv_musd

    g_matched = simulate_megafund(
        MegafundConfig(
            n_assets=100,
            n_clusters=10,
            rho_intra=0.35,
            copula="gaussian",
            n_sims=10_000,
            seed=42,
        )
    )
    t_matched = simulate_megafund(
        MegafundConfig(
            n_assets=100,
            n_clusters=10,
            rho_intra=0.35,
            copula="student_t",
            student_t_df=4.0,
            n_sims=10_000,
            seed=42,
        )
    )

    assert (
        t_matched.summary.cvar_99_musd
        >= t_matched.summary.var_99_musd
        >= t_matched.summary.var_95_musd
    )
    assert t_matched.summary.cvar_95_musd >= t_matched.summary.var_95_musd
    assert t_matched.summary.cvar_99_musd > g_matched.summary.cvar_99_musd
    assert t_matched.summary.senior_default_prob > g_matched.summary.senior_default_prob


def test_megafund_cpu_performance_budget() -> None:
    """Verify 10,000-path 100-asset Student-t copula simulation finishes under 5.0 seconds."""
    cfg = MegafundConfig(n_assets=100, n_sims=10_000, copula="student_t")
    start = time.perf_counter()
    res = simulate_megafund(cfg)
    elapsed = time.perf_counter() - start

    assert res.total_payoff_paths.shape == (10_000,)
    assert elapsed < 5.0, f"Simulation took {elapsed:.3f}s, exceeding 5.0s budget"


def test_correlation_matrix_copula_uniforms_var_cvar_and_sweep() -> None:
    """Verify block correlation PSD structure, copula uniforms, VaR/CVaR, and sensitivity sweep."""
    corr_sig = inspect.signature(build_block_correlation_matrix)
    corr_kwargs: dict[str, Any] = {}
    if "inter_cluster_ratio" in corr_sig.parameters:
        corr_kwargs["inter_cluster_ratio"] = 0.25
    corr_res = build_block_correlation_matrix(20, 4, 0.40, **corr_kwargs)  # type: ignore[call-arg]
    if isinstance(corr_res, tuple):
        corr_arr = np.asarray(corr_res[0], dtype=float)
        chol_arr = np.asarray(corr_res[1], dtype=float)
    else:
        corr_arr = np.asarray(corr_res, dtype=float)
        chol_arr = np.linalg.cholesky(corr_arr)
    assert corr_arr.shape == (20, 20)
    assert np.allclose(corr_arr, corr_arr.T, atol=1e-10)
    assert np.allclose(np.diag(corr_arr), 1.0, atol=1e-10)
    assert np.all(corr_arr >= -1e-10) and np.all(corr_arr <= 1.0 + 1e-10)
    eigvals = np.linalg.eigvalsh(corr_arr)
    assert np.min(eigvals) >= -1e-9

    copula_sig = inspect.signature(sample_copula_uniforms)
    copula_kwargs: dict[str, Any] = {}
    for pname in copula_sig.parameters:
        low = pname.lower()
        if low in ("n_sims", "num_sims"):
            copula_kwargs[pname] = 500
        elif low in ("cholesky_factor", "chol", "cholesky"):
            copula_kwargs[pname] = chol_arr
        elif low in ("corr", "corr_matrix", "correlation_matrix"):
            copula_kwargs[pname] = corr_arr
        elif low in ("copula", "copula_type"):
            copula_kwargs[pname] = "student_t"
        elif low in ("df", "student_t_df", "nu"):
            copula_kwargs[pname] = 4.0
        elif low == "rng":
            copula_kwargs[pname] = np.random.default_rng(42)
        elif low == "seed":
            copula_kwargs[pname] = 42
        elif low == "config":
            copula_kwargs[pname] = MegafundConfig(
                n_assets=20,
                n_clusters=4,
                rho_intra=0.40,
                copula="student_t",
                n_sims=500,
                seed=42,
            )
    uniforms = np.asarray(sample_copula_uniforms(**copula_kwargs), dtype=float)  # type: ignore[arg-type]
    assert uniforms.shape == (500, 20)
    assert np.all(np.isfinite(uniforms))
    assert np.all((uniforms >= 0.0) & (uniforms <= 1.0))

    losses = np.arange(1.0, 101.0, dtype=float)
    var_sig = inspect.signature(compute_var_cvar)
    if len(var_sig.parameters) >= 2:
        var95, cvar95 = compute_var_cvar(losses, 0.95)  # type: ignore[misc]
        var99, cvar99 = compute_var_cvar(losses, 0.99)  # type: ignore[misc]
    else:
        res_var = compute_var_cvar(losses)  # type: ignore[call-arg]
        if isinstance(res_var, dict):
            var95, cvar95 = float(res_var["var_95"]), float(res_var["cvar_95"])
            var99, cvar99 = float(res_var["var_99"]), float(res_var["cvar_99"])
        else:
            var95, cvar95, var99, cvar99 = (float(x) for x in res_var)
    assert cvar99 >= var99 >= var95
    assert cvar95 >= var95
    assert cvar99 >= cvar95

    sweep_sig = inspect.signature(run_sensitivity_sweep)
    sweep_cfg = MegafundConfig(n_assets=40, n_clusters=4, n_sims=300, seed=42)
    if "base_config" in sweep_sig.parameters:
        sweep_out = run_sensitivity_sweep(base_config=sweep_cfg)  # type: ignore[call-arg]
    elif "config" in sweep_sig.parameters:
        sweep_out = run_sensitivity_sweep(config=sweep_cfg)  # type: ignore[call-arg]
    elif len(sweep_sig.parameters) >= 1:
        sweep_out = run_sensitivity_sweep(sweep_cfg)  # type: ignore[call-arg]
    else:
        sweep_out = run_sensitivity_sweep()  # type: ignore[call-arg]

    if isinstance(sweep_out, list):
        assert len(sweep_out) > 0
        assert all(isinstance(row, (MegafundSummaryMetrics, dict)) for row in sweep_out)
    else:
        assert len(sweep_out) > 0
