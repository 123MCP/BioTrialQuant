"""Publication-grade 300-DPI Matplotlib and Seaborn figure generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from biotrialquant.schemas import (  # noqa: E402
    MegafundSimulationResult,
    ModelEvaluationResult,
    TransitionRateSummary,
)

# Colorblind-safe publication palette
_SPONSOR_COLORS: dict[str, str] = {
    "INDUSTRY": "#1D4ED8",  # Deep navy-blue
    "NIH": "#0F766E",  # Teal
    "OTHER": "#D97706",  # Warm amber
}

_COPULA_LABELS: dict[str, str] = {
    "independent": "Independent",
    "gaussian": "Gaussian",
    "student_t": "Student-t (df=4)",
}

_COPULA_COLORS: dict[str, str] = {
    "independent": "#0F766E",  # Teal
    "gaussian": "#1D4ED8",  # Blue
    "student_t": "#B91C1C",  # Crimson
}

_MODEL_PALETTE: list[str] = [
    "#1D4ED8",
    "#0F766E",
    "#B91C1C",
    "#7C3AED",
    "#D97706",
    "#0369A1",
]

_CALIBRATION_STYLES: dict[str, tuple[str, str, str, str]] = {
    "none": ("Uncalibrated (Raw)", "#64748B", "--", "o"),
    "platt": ("Platt Scaling", "#1D4ED8", "-", "s"),
    "isotonic": ("Isotonic Regression", "#0F766E", "-", "^"),
}


def _apply_pub_style(ax: Any) -> None:
    """Apply clean publication axes styling with subtle horizontal/major gridlines."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B", labelsize=9.5)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def _format_model_name(base_model: str, calibration_method: str | None = None) -> str:
    """Format model identifiers into readable figure labels."""
    base_aliases = {
        "logreg_structured": "LogReg (Structured)",
        "logreg_nlp": "LogReg (+ NLP)",
        "lightgbm_nlp": "LightGBM (+ NLP)",
    }
    if base_model in base_aliases:
        pretty_base = base_aliases[base_model]
    else:
        pretty_base = base_model.replace("_", " ").title()
        pretty_base = (
            pretty_base.replace("Lgb", "LightGBM")
            .replace("Lightgbm", "LightGBM")
            .replace("Logreg", "LogReg")
            .replace("Nlp", "NLP")
            .replace("Histgb", "HistGradientBoosting")
            .replace("Gbdt", "GBDT")
            .replace("Rf", "Random Forest")
        )
    if calibration_method is None:
        return pretty_base
    cal_map = {"none": "Raw", "platt": "Platt", "isotonic": "Isotonic"}
    return f"{pretty_base} [{cal_map.get(calibration_method, calibration_method)}]"


def _safe_rate_pct(value: float) -> float:
    """Convert probability in [0, 1] or percentage in [0, 100] consistently to percent."""
    return value * 100.0 if value <= 1.0 + 1e-6 else value


def plot_transition_rates(rates: list[TransitionRateSummary], output_path: Path) -> Path:
    """Generate Fig 1: Phase I->II & II->III transition rates with Wilson 95% CIs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    fig.patch.set_facecolor("#FFFFFF")

    try:
        transitions: list[tuple[str, str]] = [
            ("PHASE1_TO_PHASE2", "Phase I → Phase II Transition Rate"),
            ("PHASE2_TO_PHASE3", "Phase II → Phase III Transition Rate"),
        ]
        sponsor_order = ["INDUSTRY", "NIH", "OTHER"]
        discovered_areas = list(dict.fromkeys(r.therapeutic_area for r in rates))
        area_order = discovered_areas if discovered_areas else ["Oncology", "Cardiology"]

        lookup: dict[tuple[str, str, str], TransitionRateSummary] = {
            (r.transition, r.therapeutic_area, r.sponsor_class): r for r in rates
        }

        bar_width = 0.24
        x_base = np.arange(len(area_order), dtype=float)

        for ax, (trans_key, panel_title) in zip(axes, transitions, strict=True):
            _apply_pub_style(ax)
            ax.grid(axis="x", visible=False)

            for s_idx, sponsor in enumerate(sponsor_order):
                offsets = x_base + (s_idx - 1.0) * bar_width
                heights: list[float] = []
                err_low: list[float] = []
                err_high: list[float] = []
                n_labels: list[str] = []

                for area in area_order:
                    item = lookup.get((trans_key, area, sponsor))
                    if item is None or item.n_trials == 0:
                        heights.append(0.0)
                        err_low.append(0.0)
                        err_high.append(0.0)
                        n_labels.append("n=0")
                    else:
                        pct = item.rate * 100.0
                        lo = max(0.0, item.rate - item.wilson_ci_low) * 100.0
                        hi = max(0.0, item.wilson_ci_high - item.rate) * 100.0
                        heights.append(pct)
                        err_low.append(lo)
                        err_high.append(hi)
                        n_labels.append(f"{pct:.1f}%\n(n={item.n_trials})")

                color = _SPONSOR_COLORS.get(sponsor, "#475569")
                ax.bar(
                    offsets,
                    heights,
                    width=bar_width * 0.90,
                    color=color,
                    edgecolor="#0F172A",
                    linewidth=0.6,
                    label=sponsor.title() if sponsor != "NIH" else "NIH",
                    alpha=0.92,
                    yerr=[err_low, err_high],
                    capsize=4,
                    error_kw={"ecolor": "#1E293B", "elinewidth": 1.3, "capthick": 1.2},
                )

                for x_pos, h_val, hi_err, lbl in zip(
                    offsets, heights, err_high, n_labels, strict=True
                ):
                    if lbl == "n=0":
                        ax.text(
                            x_pos,
                            2.0,
                            "n=0",
                            ha="center",
                            va="bottom",
                            fontsize=7.5,
                            color="#64748B",
                        )
                    else:
                        y_text = min(105.0, h_val + hi_err + 2.2)
                        ax.text(
                            x_pos,
                            y_text,
                            lbl,
                            ha="center",
                            va="bottom",
                            fontsize=7.8,
                            color="#0F172A",
                            fontweight="normal",
                        )

            ax.set_xticks(x_base)
            ax.set_xticklabels(area_order, fontsize=10.5, fontweight="bold")
            ax.set_title(panel_title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
            ax.set_ylim(0.0, 118.0)
            ax.set_yticks([0, 20, 40, 60, 80, 100])

        axes[0].set_ylabel("Empirical Advancement Rate (%)", fontsize=10.5, fontweight="bold")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            title="Sponsor Class",
            loc="upper center",
            bbox_to_anchor=(0.5, 0.93),
            ncol=3,
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=9.5,
            title_fontsize=9.5,
        )
        fig.suptitle(
            "Clinical Trial Phase Transition Rates Across Therapeutic Area & Sponsor Class",
            fontsize=13.5,
            fontweight="bold",
            color="#0F172A",
            y=1.01,
        )
        fig.text(
            0.5,
            -0.01,
            "Error bars represent asymmetric 95% Wilson score confidence intervals. "
            "Censored ongoing trials without sufficient follow-up are excluded.",
            ha="center",
            fontsize=8.5,
            color="#475569",
        )
        fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.87))
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def plot_model_calibration(
    evaluations: list[ModelEvaluationResult],
    best_model_key: str,
    output_path: Path,
) -> Path:
    """Generate Fig 2: 3-panel ROC, Precision-Recall, and Reliability Calibration diagnostic."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_roc, ax_pr, ax_rel) = plt.subplots(
        1,
        3,
        figsize=(17.0, 5.5),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.12], "wspace": 0.27},
    )
    fig.patch.set_facecolor("#FFFFFF")

    try:
        for ax in (ax_roc, ax_pr, ax_rel):
            _apply_pub_style(ax)

        if not evaluations:
            for ax, title in zip(
                (ax_roc, ax_pr, ax_rel),
                ("ROC Curves", "Precision-Recall Curves", "Reliability Diagram"),
                strict=True,
            ):
                ax.text(0.5, 0.5, "No model evaluations available", ha="center", va="center")
                ax.set_title(title)
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            return output_path

        best_eval = next(
            (e for e in evaluations if e.model_key == best_model_key),
            min(evaluations, key=lambda e: e.val_brier_score),
        )

        # Select representative evaluation per base architecture for clean ROC & PR comparison
        if len(evaluations) <= 4:
            featured_models = list(evaluations)
        else:
            by_base: dict[str, ModelEvaluationResult] = {}
            for ev in evaluations:
                cur = by_base.get(ev.base_model)
                if (
                    cur is None
                    or ev.model_key == best_model_key
                    or (
                        cur.model_key != best_model_key
                        and ev.val_brier_score < cur.val_brier_score
                    )
                ):
                    by_base[ev.base_model] = ev
            featured_models = list(by_base.values())

        # Sort so best model is drawn last (on top)
        featured_models.sort(key=lambda e: e.model_key == best_model_key)

        # Panel 1 & 2: ROC & Precision-Recall Curves
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", lw=1.2, label="Random (0.500)")

        base_positive_rate = float(np.mean(best_eval.y_true)) if best_eval.y_true else 0.5
        ax_pr.axhline(
            base_positive_rate,
            linestyle="--",
            color="#94A3B8",
            lw=1.2,
            label=f"Base Rate ({base_positive_rate:.3f})",
        )

        for idx, ev in enumerate(featured_models):
            color = _MODEL_PALETTE[idx % len(_MODEL_PALETTE)]
            is_best = ev.model_key == best_model_key
            lw = 2.4 if is_best else 1.7
            alpha = 0.98 if is_best else 0.82
            prefix = "★ " if is_best else ""
            label_base = f"{prefix}{_format_model_name(ev.base_model, ev.calibration_method)}"

            y_true = np.asarray(ev.y_true, dtype=int)
            y_prob = np.asarray(ev.y_prob, dtype=float)
            if y_true.size > 0 and len(np.unique(y_true)) >= 2:
                fpr, tpr, _ = roc_curve(y_true, y_prob)
                ax_roc.plot(
                    fpr,
                    tpr,
                    color=color,
                    lw=lw,
                    alpha=alpha,
                    label=(
                        f"{label_base}\n"
                        f"  AUC {ev.roc_auc.estimate:.3f} "
                        f"[{ev.roc_auc.ci_low:.3f}, {ev.roc_auc.ci_high:.3f}]"
                    ),
                )
                prec, rec, _ = precision_recall_curve(y_true, y_prob)
                ax_pr.plot(
                    rec,
                    prec,
                    color=color,
                    lw=lw,
                    alpha=alpha,
                    label=(
                        f"{label_base}\n"
                        f"  PR-AUC {ev.pr_auc.estimate:.3f} "
                        f"[{ev.pr_auc.ci_low:.3f}, {ev.pr_auc.ci_high:.3f}]"
                    ),
                )
            else:
                ax_roc.text(0.5, 0.5, "Single-class test split", ha="center", va="center")
                ax_pr.text(0.5, 0.5, "Single-class test split", ha="center", va="center")

        ax_roc.set_xlim(-0.02, 1.02)
        ax_roc.set_ylim(-0.02, 1.02)
        ax_roc.set_xlabel("False Positive Rate", fontsize=10, fontweight="bold")
        ax_roc.set_ylabel("True Positive Rate", fontsize=10, fontweight="bold")
        ax_roc.set_title("A. Held-Out ROC Discrimination", fontsize=11.5, fontweight="bold", pad=10)
        ax_roc.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="#F8FAFC")

        ax_pr.set_xlim(-0.02, 1.02)
        ax_pr.set_ylim(-0.02, 1.05)
        ax_pr.set_xlabel("Recall", fontsize=10, fontweight="bold")
        ax_pr.set_ylabel("Precision", fontsize=10, fontweight="bold")
        ax_pr.set_title("B. Precision-Recall Curves", fontsize=11.5, fontweight="bold", pad=10)
        ax_pr.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#F8FAFC")

        # Panel 3: Reliability Diagram (Raw vs Platt vs Isotonic) for winning base model
        cal_candidates = [e for e in evaluations if e.base_model == best_eval.base_model]
        if not cal_candidates:
            cal_candidates = list(evaluations)
        method_rank = {"none": 0, "platt": 1, "isotonic": 2}
        cal_candidates.sort(key=lambda e: method_rank.get(e.calibration_method, 9))

        ax_rel.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="#334155",
            lw=1.3,
            label="Perfect Calibration (y = x)",
        )

        # Subtle background bin-density histogram for the best model
        if best_eval.reliability_bin_counts and best_eval.reliability_bin_pred:
            counts = np.asarray(best_eval.reliability_bin_counts, dtype=float)
            total_cnt = max(1.0, float(counts.sum()))
            centers = np.asarray(best_eval.reliability_bin_pred, dtype=float)
            valid = counts > 0
            if np.any(valid):
                bin_w = 1.0 / max(len(counts), 5) * 0.75
                ax_rel.bar(
                    centers[valid],
                    (counts[valid] / total_cnt) * 0.35,
                    width=bin_w,
                    color="#CBD5E1",
                    alpha=0.45,
                    edgecolor="none",
                    label="Test Bin Density (scaled)",
                    zorder=1,
                )

        for ev in cal_candidates:
            pred_arr = np.asarray(ev.reliability_bin_pred, dtype=float)
            true_arr = np.asarray(ev.reliability_bin_true, dtype=float)
            cnt_arr = np.asarray(ev.reliability_bin_counts, dtype=int)
            mask = (
                (cnt_arr > 0)
                & np.isfinite(pred_arr)
                & np.isfinite(true_arr)
            )
            if not np.any(mask):
                continue
            style_label, color, ls, marker = _CALIBRATION_STYLES.get(
                ev.calibration_method, (ev.calibration_method, "#1D4ED8", "-", "o")
            )
            lw = 2.4 if ev.model_key == best_model_key else 1.7
            ax_rel.plot(
                pred_arr[mask],
                true_arr[mask],
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=6.0,
                linewidth=lw,
                zorder=3 if ev.model_key == best_model_key else 2,
                label=(
                    f"{style_label} "
                    f"(ECE={ev.ece.estimate:.3f}, Brier={ev.brier_score.estimate:.3f})"
                ),
            )

        ax_rel.set_xlim(-0.02, 1.02)
        ax_rel.set_ylim(-0.02, 1.08)
        ax_rel.set_xlabel("Mean Predicted Probability", fontsize=10, fontweight="bold")
        ax_rel.set_ylabel("Observed Positive Frequency", fontsize=10, fontweight="bold")
        ax_rel.set_title(
            f"C. Reliability Diagram ({_format_model_name(best_eval.base_model)})",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
        )
        ax_rel.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#F8FAFC")

        fig.suptitle(
            "Held-Out Chronological Test Discrimination & Probability Calibration Audit",
            fontsize=13.5,
            fontweight="bold",
            color="#0F172A",
            y=0.98,
        )
        fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.13)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def plot_megafund_copula_risk(
    sim_results: dict[str, MegafundSimulationResult],
    output_path: Path,
) -> Path:
    """Generate Fig 3: Copula NPV tail distributions & Senior/Mezzanine default probabilities."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_dist, ax_def) = plt.subplots(
        1,
        2,
        figsize=(14.2, 5.6),
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.25},
    )
    fig.patch.set_facecolor("#FFFFFF")

    try:
        _apply_pub_style(ax_dist)
        _apply_pub_style(ax_def)

        preferred_order = ["independent", "gaussian", "student_t"]
        ordered_keys = [k for k in preferred_order if k in sim_results]
        if not ordered_keys:
            ordered_keys = list(sim_results.keys())[:3]
        else:
            for k in sim_results:
                if k not in ordered_keys and len(ordered_keys) < 3 and "rho_" not in k:
                    ordered_keys.append(k)

        if not ordered_keys:
            ax_dist.text(0.5, 0.5, "No simulation results", ha="center", va="center")
            ax_def.text(0.5, 0.5, "No simulation results", ha="center", va="center")
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            return output_path

        # Left Panel: NPV Distributions + 95% / 99% VaR tail cutoffs
        all_npvs = np.concatenate([sim_results[k].npv_paths for k in ordered_keys])
        x_lo = float(np.percentile(all_npvs, 0.2))
        x_hi = float(np.percentile(all_npvs, 99.8))
        if x_hi <= x_lo:
            x_lo -= 100.0
            x_hi += 100.0
        pad = 0.08 * (x_hi - x_lo)
        x_grid = np.linspace(x_lo - pad, x_hi + pad, 500)

        max_density = 0.0
        for key in ordered_keys:
            res = sim_results[key]
            npv = np.asarray(res.npv_paths, dtype=float)
            copula_name = res.config.copula
            label = _COPULA_LABELS.get(copula_name, key)
            color = _COPULA_COLORS.get(copula_name, "#334155")

            if np.std(npv) > 1e-8 and len(npv) >= 5:
                kde = gaussian_kde(npv)
                density = kde(x_grid)
                max_density = max(max_density, float(np.max(density)))
                ax_dist.plot(
                    x_grid,
                    density,
                    color=color,
                    lw=2.2,
                    label=f"{label} (E[NPV]=${res.summary.expected_npv_musd:,.0f}M)",
                )
                ax_dist.fill_between(x_grid, 0.0, density, color=color, alpha=0.11)
            else:
                ax_dist.hist(npv, bins=25, density=True, color=color, alpha=0.35, label=label)

        # Plot 95% and 99% VaR vertical reference lines for focal copulas (Student-t & Gaussian)
        ref_key = "student_t" if "student_t" in ordered_keys else ordered_keys[-1]
        ref_res = sim_results[ref_key]
        q05_ref = float(np.percentile(ref_res.npv_paths, 5))
        q01_ref = float(np.percentile(ref_res.npv_paths, 1))
        ref_label = _COPULA_LABELS.get(ref_res.config.copula, ref_key)
        ref_color = _COPULA_COLORS.get(ref_res.config.copula, "#B91C1C")

        ax_dist.axvline(0.0, color="#0F172A", linestyle="-", lw=1.1, alpha=0.65, label="NPV = $0")
        ax_dist.axvline(
            q05_ref,
            color=ref_color,
            linestyle="--",
            lw=1.7,
            label=f"{ref_label} 95% VaR (${ref_res.summary.var_95_musd:,.0f}M)",
        )
        ax_dist.axvline(
            q01_ref,
            color=ref_color,
            linestyle=":",
            lw=2.0,
            label=f"{ref_label} 99% VaR (${ref_res.summary.var_99_musd:,.0f}M)",
        )

        # Also show Gaussian 99% VaR cutoff if Gaussian is present for direct visual contrast
        if "gaussian" in ordered_keys and ref_key != "gaussian":
            g_res = sim_results["gaussian"]
            g_q01 = float(np.percentile(g_res.npv_paths, 1))
            ax_dist.axvline(
                g_q01,
                color=_COPULA_COLORS["gaussian"],
                linestyle=":",
                lw=1.6,
                alpha=0.85,
                label=f"Gaussian 99% VaR (${g_res.summary.var_99_musd:,.0f}M)",
            )

        ax_dist.set_xlim(x_lo - pad, x_hi + pad)
        if max_density > 0:
            ax_dist.set_ylim(0.0, max_density * 1.32)
        ax_dist.set_xlabel(
            "Portfolio Net Present Value ($ Millions)",
            fontsize=10,
            fontweight="bold",
        )
        ax_dist.set_ylabel("Probability Density", fontsize=10, fontweight="bold")
        ax_dist.set_title(
            "A. Portfolio NPV Distribution & Tail Risk Across Copulas",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
        )
        ax_dist.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#F8FAFC")

        # Right Panel: Grouped Bar Chart of Senior & Mezzanine Default Probabilities (%)
        ax_def.grid(axis="x", visible=False)
        x_pos = np.arange(len(ordered_keys), dtype=float)
        width = 0.34

        senior_defs = [
            _safe_rate_pct(sim_results[k].summary.senior_default_prob) for k in ordered_keys
        ]
        mezz_defs = [
            _safe_rate_pct(sim_results[k].summary.mezz_default_prob) for k in ordered_keys
        ]
        x_labels = [
            _COPULA_LABELS.get(sim_results[k].config.copula, k) for k in ordered_keys
        ]

        bars_sr = ax_def.bar(
            x_pos - width / 2.0,
            senior_defs,
            width=width * 0.92,
            color="#1E3A8A",
            edgecolor="#0F172A",
            linewidth=0.7,
            label="Senior Debt Tranche",
        )
        bars_mz = ax_def.bar(
            x_pos + width / 2.0,
            mezz_defs,
            width=width * 0.92,
            color="#D97706",
            edgecolor="#0F172A",
            linewidth=0.7,
            label="Mezzanine Tranche",
        )

        max_def = max([1.0, *senior_defs, *mezz_defs])
        for bar_group in (bars_sr, bars_mz):
            for bar in bar_group:
                val = float(bar.get_height())
                ax_def.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + max_def * 0.02,
                    f"{val:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#0F172A",
                )

        ax_def.set_xticks(x_pos)
        ax_def.set_xticklabels(x_labels, fontsize=9.8, fontweight="bold")
        ax_def.set_ylim(0.0, max_def * 1.24)
        ax_def.set_ylabel("Tranche Default Probability (%)", fontsize=10, fontweight="bold")
        ax_def.set_title(
            "B. Tranche Default Risk Under Tail Dependence",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
        )
        ax_def.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#F8FAFC")

        sample_cfg = sim_results[ordered_keys[0]].config
        fig.suptitle(
            f"MIT LFE Biomedical Megafund RBO Risk: Copula Regime Comparison "
            f"(N={sample_cfg.n_assets}, ρ={sample_cfg.rho_intra:.2f})",
            fontsize=13.5,
            fontweight="bold",
            color="#0F172A",
            y=0.98,
        )
        fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.13)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def plot_correlation_sensitivity_heatmap(
    sensitivity_df: pl.DataFrame,
    output_path: Path,
    copula: str = "student_t",
) -> Path:
    """Generate Fig 4: Senior survival rate (%) & Expected Equity MOIC sensitivity heatmaps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_surv, ax_moic) = plt.subplots(1, 2, figsize=(14.4, 5.8))
    fig.patch.set_facecolor("#FFFFFF")

    try:
        df = sensitivity_df
        if "copula" in df.columns:
            filtered = df.filter(pl.col("copula") == copula)
            if filtered.height > 0:
                df = filtered

        if df.height == 0:
            for ax in (ax_surv, ax_moic):
                ax.text(0.5, 0.5, "Empty sensitivity dataframe", ha="center", va="center")
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            return output_path

        n_col = "n_assets" if "n_assets" in df.columns else "portfolio_size"
        rho_col = "rho_intra" if "rho_intra" in df.columns else "rho"
        surv_col = (
            "senior_survival_rate"
            if "senior_survival_rate" in df.columns
            else "senior_survival_rate_pct"
        )
        moic_col = (
            "expected_equity_moic"
            if "expected_equity_moic" in df.columns
            else "equity_moic"
        )

        n_vals = sorted({int(v) for v in df[n_col].to_list()}, reverse=True)
        rho_vals = sorted({round(float(v), 4) for v in df[rho_col].to_list()})

        surv_grid = np.full((len(n_vals), len(rho_vals)), np.nan, dtype=float)
        moic_grid = np.full((len(n_vals), len(rho_vals)), np.nan, dtype=float)

        raw_surv_vals = [float(v) for v in df[surv_col].to_list() if v is not None]
        is_fraction = bool(raw_surv_vals) and max(raw_surv_vals) <= 1.0 + 1e-6

        n_idx_map = {v: i for i, v in enumerate(n_vals)}
        rho_idx_map = {v: j for j, v in enumerate(rho_vals)}

        for row in df.iter_rows(named=True):
            ni = n_idx_map[int(row[n_col])]
            rj = rho_idx_map[round(float(row[rho_col]), 4)]
            s_val = float(row[surv_col])
            surv_grid[ni, rj] = s_val * 100.0 if is_fraction else s_val
            moic_grid[ni, rj] = float(row[moic_col])

        y_labels = [str(n) for n in n_vals]
        x_labels = [f"{r:.2f}" for r in rho_vals]

        finite_surv = surv_grid[np.isfinite(surv_grid)]
        surv_vmin = max(0.0, float(np.min(finite_surv)) - 2.0) if finite_surv.size else 0.0

        sns.heatmap(
            surv_grid,
            ax=ax_surv,
            annot=True,
            fmt=".1f",
            cmap="YlGnBu",
            vmin=surv_vmin,
            vmax=100.0,
            xticklabels=x_labels,
            yticklabels=y_labels,
            linewidths=0.7,
            linecolor="#FFFFFF",
            cbar_kws={"label": "Senior Survival Rate (%)"},
        )
        ax_surv.set_title(
            "A. Senior Tranche Survival Rate (%)",
            fontsize=11.5,
            fontweight="bold",
            color="#0F172A",
            pad=10,
        )
        ax_surv.set_xlabel("Intra-Mechanism Correlation (ρ)", fontsize=10, fontweight="bold")
        ax_surv.set_ylabel("Portfolio Size (n_assets)", fontsize=10, fontweight="bold")

        sns.heatmap(
            moic_grid,
            ax=ax_moic,
            annot=True,
            fmt=".2f",
            cmap="YlOrRd",
            xticklabels=x_labels,
            yticklabels=y_labels,
            linewidths=0.7,
            linecolor="#FFFFFF",
            cbar_kws={"label": "Expected Equity MOIC (×)"},
        )
        ax_moic.set_title(
            "B. Expected Equity Tranche MOIC (×)",
            fontsize=11.5,
            fontweight="bold",
            color="#0F172A",
            pad=10,
        )
        ax_moic.set_xlabel("Intra-Mechanism Correlation (ρ)", fontsize=10, fontweight="bold")
        ax_moic.set_ylabel("Portfolio Size (n_assets)", fontsize=10, fontweight="bold")

        copula_title = _COPULA_LABELS.get(copula, copula)
        fig.suptitle(
            f"Megafund Diversification Cliff: Portfolio Size vs. Correlation ({copula_title})",
            fontsize=13.5,
            fontweight="bold",
            color="#0F172A",
            y=1.01,
        )
        fig.text(
            0.5,
            -0.01,
            "Senior debt survival degrades sharply in small, highly correlated portfolios "
            "(lower-right quadrant).",
            ha="center",
            fontsize=8.5,
            color="#475569",
        )
        fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.94))
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


__all__ = [
    "plot_correlation_sensitivity_heatmap",
    "plot_megafund_copula_risk",
    "plot_model_calibration",
    "plot_transition_rates",
]
