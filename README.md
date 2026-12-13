# BioTrialQuant: Calibrated Clinical Trial Probability of Success & Biomedical Megafund Tail-Risk Engine

> **Research Brief & Reproducible Quantitative Pipeline**  
> Integrating empirical ClinicalTrials.gov v2 phase-transition survival analysis, zero-leakage calibrated Probability of Success (PoS) modeling, and MIT LFE Research-Backed Obligations (RBO) securitized megafund Monte Carlo simulation.

---

## 1. Executive Motivation

Early-stage biomedical R&D exhibits severe binary attrition, long development horizons (7–10+ years), and skewed payoff convexity—leading traditional equity markets to underfund translational oncology and cardiology pipelines. Building on the **MIT Laboratory for Financial Engineering (LFE)** biomedical megafund architecture (Fernandez, Stein, & Lo, *Nature Biotechnology*, 2012), pooling 50–150 uncorrelated or weakly correlated clinical assets within a securitized Special Purpose Vehicle (SPV) financed by **Senior Debt**, **Mezzanine Debt**, and **Residual Equity** unlocks institutional fixed-income capital for drug discovery.

However, standard megafund underwriting frequently relies on two fragile assumptions:
1. **Uncalibrated or naive clinical PoS estimates**, which distort expected tranche cashflows when phase-advancement models suffer from temporal leakage or miscalibrated confidence scores; and
2. **Gaussian or independent failure assumptions**, which catastrophically understate **tail dependence**—shared biological mechanism failures, regulatory regime shifts, or capital-market freezes—that trigger simultaneous defaults across Senior and Mezzanine RBO tranches.

**BioTrialQuant** resolves both gaps in a single deterministic, CPU-only, offline-reproducible research codebase (`reproduce --offline` runtime: `13.05s`).

---

## 2. Methodology & Zero-Leakage Architecture

### 2.1 Clinical Cohort & Biotech Benchmark Ingestion (`biotrialquant.data`)
- **ClinicalTrials.gov v2 & DuckDB/Parquet Warehouse:** Ingests real Oncology and Cardiology interventional trials across Phase I, II, and III, normalizes drug interventions and sponsor classes (`INDUSTRY`, `NIH`, `OTHER`), and constructs forward-looking Phase I→II and Phase II→III advancement trajectories with strict right-censoring exclusion (24-month post-completion observation window) and **95% Wilson score confidence intervals**.
- **Public Biotech Market Benchmarks:** Tracks `1,255` trading days (`2021-12-13` to `2026-12-11`) across biotech ETFs (`XBI`, `IBB`) and six large-cap biopharma sponsors (`LLY`, `MRK`, `BMY`, `PFE`, `AMGN`, `GILD`) to ground empirical correlation assumptions.

### 2.2 Strict Temporal Zero-Leakage Modeling (`biotrialquant.modeling`)
- **Chronological 60 / 20 / 20 Split:** Labeled trial trajectories are partitioned strictly by `start_date` with zero date ties across Train (`2010-01-01` to `2017-07-26`), Validation (`2017-07-31` to `2019-09-09`), and held-out Test (`2019-09-15` to `2025-10-30`).
- **Causal Point-in-Time Features:** Historical sponsor trial counts and Bayesian-smoothed success rates are computed strictly over prior completed trials (`completion_date < target_start_date`), paired with structured design covariates (enrollment, arms, masking, randomization, biomarker regex stratification) and `TfidfVectorizer` + `TruncatedSVD(16)` eligibility text features fitted strictly on Train.
- **Model Grid & Post-Hoc Calibration:** Evaluates 3 model families × 3 calibration schemes (**Raw**, **Platt Scaling**, **Isotonic Regression**) fitted on Validation and audited on the untouched Test split using **1,000-resample stratified bootstrap 95% CIs** for ROC-AUC, PR-AUC, Brier Score, Log Loss, and Expected Calibration Error (ECE).

### 2.3 Copula-Driven MIT LFE Megafund RBO Engine (`biotrialquant.finance`)
- **Hierarchical Mechanism Correlation:** Simulates multi-stage R&D progression (Phase I → Phase II → Phase III → Approval) across mechanism clusters with intra-cluster correlation $\rho_{\text{intra}}$ and inter-cluster spillover $\rho_{\text{inter}} = 0.25\,\rho_{\text{intra}}$.
- **Copula Regimes:** Compares **Independent**, **Gaussian**, and **Student-$t$ ($\nu = 4$)** copulas (with independent per-stage radial shocks and Common Random Numbers across Gaussian vs. Student-$t$ latent normals) to isolate lower-tail dependence and default clustering.
- **RBO Capital Waterfall:** Allocates SPV terminal collateral across **Senior Debt** (`40%`, `5%` coupon), **Mezzanine Debt** (`20%`, `8%` coupon), and **Residual Equity** (`40%`), enforcing exact pathwise waterfall conservation ($\text{Senior}_m + \text{Mezz}_m + \text{Equity}_m = V_m$).

---

## 3. Quantitative Results (Verified from `outputs/tables/summary_metrics.json`)

### 3.1 Cohort, Phase Transition Rates & Market Benchmark Summary
| Metric | Value | Source |
|---|---:|---|
| Snapshot Trials (`Total / Oncology / Cardiology`) | `400 / 200 / 200` | `summary_metrics.json` |
| Labeled Phase Transitions (`Censored Excluded`) | `248` (`50` excluded) | `summary_metrics.json` |
| Chronological Split (`Train / Val / Test`) | `149 / 49 / 50` | `summary_metrics.json` |
| XBI–IBB Daily Return Correlation / Mean Biopharma Sponsor Corr | `0.911 / 0.400` | `summary_metrics.json` |

| Transition | Therapeutic Area | Sponsor Class | Successes / $n$ | Empirical Rate | Wilson 95% CI |
|---|---|---|---:|---:|---:|
| Phase I → II | Cardiology | `INDUSTRY` | `13 / 22` | `59.09%` | `[38.73%, 76.74%]` |
| Phase I → II | Cardiology | `OTHER` | `1 / 10` | `10.00%` | `[1.79%, 40.42%]` |
| Phase I → II | Oncology | `INDUSTRY` | `7 / 35` | `20.00%` | `[10.04%, 35.89%]` |
| Phase I → II | Oncology | `NIH` | `4 / 4` | `100.00%` | `[51.01%, 100.00%]` |
| Phase I → II | Oncology | `OTHER` | `9 / 34` | `26.47%` | `[14.60%, 43.12%]` |
| Phase II → III | Cardiology | `INDUSTRY` | `11 / 24` | `45.83%` | `[27.89%, 64.93%]` |
| Phase II → III | Cardiology | `OTHER` | `7 / 38` | `18.42%` | `[9.22%, 33.42%]` |
| Phase II → III | Oncology | `INDUSTRY` | `3 / 11` | `27.27%` | `[9.75%, 56.56%]` |
| Phase II → III | Oncology | `NIH` | `0 / 6` | `0.00%` | `[0.00%, 39.03%]` |
| Phase II → III | Oncology | `OTHER` | `7 / 64` | `10.94%` | `[5.40%, 20.90%]` |

### 3.2 Held-Out Test Model & Calibration Comparison (`outputs/tables/model_comparison.csv`)

Selection strictly minimizes Validation Brier (`logreg_nlp__isotonic`: `0.156`). Because the held-out Test split (`n = 50`) contains only `7` positive advancements (`14.00%` vs. `32.65%` in Validation), confidence intervals are wide and uncalibrated `logreg_nlp__none` achieves higher Test discrimination (`0.870` vs. `0.821` ROC-AUC) and lower Test Brier (`0.109` vs. `0.169`) than Validation-selected Isotonic calibration.

| Model & Calibration | Val Brier | Test ROC-AUC [95% CI] | Test PR-AUC [95% CI] | Test Brier [95% CI] | Test ECE [95% CI] |
|---|---:|---:|---:|---:|---:|
| `logreg_structured__none` | `0.214` | `0.867 [0.764, 0.950]` | `0.403 [0.286, 0.738]` | `0.108 [0.080, 0.144]` | `0.113 [0.092, 0.211]` |
| `logreg_structured__platt` | `0.203` | `0.867 [0.764, 0.950]` | `0.403 [0.286, 0.738]` | `0.138 [0.117, 0.162]` | `0.191 [0.168, 0.258]` |
| `logreg_structured__isotonic` | `0.172` | `0.762 [0.603, 0.902]` | `0.331 [0.176, 0.599]` | `0.175 [0.117, 0.253]` | `0.217 [0.171, 0.314]` |
| `logreg_nlp__none` | `0.205` | `0.870 [0.764, 0.957]` | `0.409 [0.293, 0.746]` | `0.109 [0.080, 0.147]` | `0.146 [0.113, 0.236]` |
| `logreg_nlp__platt` | `0.197` | `0.870 [0.764, 0.957]` | `0.409 [0.293, 0.746]` | `0.137 [0.112, 0.167]` | `0.223 [0.184, 0.300]` |
| **`logreg_nlp__isotonic` (Val-Selected)** | **`0.156`** | `0.821 [0.666, 0.952]` | `0.380 [0.217, 0.726]` | `0.169 [0.113, 0.248]` | `0.201 [0.141, 0.270]` |
| `lightgbm_nlp__none` | `0.253` | `0.774 [0.628, 0.904]` | `0.332 [0.220, 0.681]` | `0.118 [0.087, 0.152]` | `0.107 [0.071, 0.198]` |
| `lightgbm_nlp__platt` | `0.219` | `0.774 [0.628, 0.904]` | `0.332 [0.220, 0.681]` | `0.148 [0.143, 0.154]` | `0.183 [0.174, 0.191]` |
| `lightgbm_nlp__isotonic` | `0.198` | `0.669 [0.510, 0.822]` | `0.211 [0.146, 0.365]` | `0.158 [0.135, 0.198]` | `0.168 [0.141, 0.203]` |

### 3.3 Baseline MIT LFE Megafund Risk ($N = 100$, Committed Capital $K = \$3,938.3\text{M}$, 10,000 Paths)
| Copula & Correlation Regime | Expected NPV ($M) | Equity MOIC | Equity IRR | 99% VaR ($M) | 99% CVaR ($M) | Senior Default Prob | Mezz Default Prob |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent ($\rho = 0.00$) | `4030.3` | `7.65x` | `28.96%` | `2178.0` | `2534.4` | `0.98%` | `2.88%` |
| Gaussian ($\rho = 0.25$) | `4041.4` | `7.72x` | `29.10%` | `2684.7` | `2972.3` | `3.78%` | `8.56%` |
| Student-$t$ ($\nu = 4$, $\rho = 0.25$) | `4023.2` | `7.72x` | `29.10%` | `2800.8` | `3056.8` | `5.23%` | `10.22%` |
| Student-$t$ Zero Corr ($\rho = 0.00$) | `4012.0` | `7.64x` | `28.94%` | `2499.4` | `2756.4` | `1.87%` | `4.88%` |
| Student-$t$ High Stress ($\rho = 0.50$) | `3999.5` | `7.77x` | `29.21%` | `3144.5` | `3508.1` | `10.01%` | `17.19%` |

Across the 48-cell sensitivity sweep (`outputs/tables/megafund_sensitivity.csv`), Senior Tranche Survival spans `71.89%` to `99.89%`, and Expected Equity MOIC spans `7.57x` to `8.10x`.

### 3.4 Publication Figures (`outputs/figures/`, 300 DPI)
- **Figure 1 — Empirical Phase Transition Rates & Wilson 95% CIs:**  
  ![Figure 1](outputs/figures/fig1_transition_rates.png)
- **Figure 2 — Held-Out ROC, Precision-Recall, & Reliability Calibration:**  
  ![Figure 2](outputs/figures/fig2_model_calibration.png)
- **Figure 3 — Megafund NPV Tail Distributions & Tranche Default Risk Across Copulas:**  
  ![Figure 3](outputs/figures/fig3_megafund_copula_risk.png)
- **Figure 4 — Diversification Cliff (`n_assets` vs. $\rho_{\text{intra}}$ Sensitivity Heatmap):**  
  ![Figure 4](outputs/figures/fig4_correlation_sensitivity_heatmap.png)

---

## 4. PowerShell Quickstart (Offline Reproducibility)

All commands use the project virtual environment Python executable:

```powershell
# 1. Verify CLI entry point
.\.venv\Scripts\python.exe -m biotrialquant --help

# 2. Reproduce full pipeline deterministically from committed snapshots (no network calls)
.\.venv\Scripts\python.exe -m biotrialquant reproduce --offline

# 3. Run the automated test suite
.\.venv\Scripts\pytest.exe -v

# 4. Run a custom Megafund RBO stress simulation
.\.venv\Scripts\python.exe -m biotrialquant simulate --n-assets 100 --rho 0.35 --copula student_t --n-sims 10000

# 5. Launch the interactive Streamlit + Plotly analytics workbench
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

---

## 5. Honest Limitations & Future Directions

1. **Small Held-Out Test Positive Count & Temporal Base-Rate Shift:** The chronological held-out Test split (`2019-09-15` to `2025-10-30`, `n = 50`) contains only `7` positive advancements (`14.00%` positive rate vs. `32.65%` in the `n = 49` Validation split), yielding wide bootstrap confidence intervals (`0.666`–`0.952` ROC-AUC for the Validation-selected model) and causing non-parametric Isotonic calibration (`49` calibration points) to underperform raw `logreg_nlp` on Test Brier (`0.169` vs. `0.109`). Scaling snapshot ingestion (`--limit 3000`) mitigates calibration variance.
2. **Registry Reporting & Survivorship Bias:** ClinicalTrials.gov records under-report silent early terminations by private sponsors and lack standardized asset-level linkage from Phase III completion to FDA NDA/BLA approval; Phase III→Approval transitions therefore rely on calibrated literature priors rather than direct registry linkage.
3. **Static Copula vs. Dynamic Macroeconomic Regimes:** The Student-$t$ ($\nu=4$) copula captures symmetric tail co-movement in trial outcomes, whereas real biotech capital markets exhibit dynamic regime switching, milestone-contingent equity dilution, and staggered R&D capital calls.
4. **Commercial PV & R&D Cost Dispersion:** Trial cost outlays and post-approval commercial present values follow stylized parametric distributions (`commercial_pv_median_musd = 950`, lognormal $\sigma = 0.75$) rather than indication-specific peak sales forecasts or patent-cliff erosion curves.
5. **Future Extensions:** Incorporating FDA Orange Book / Drugs@FDA approval linkages, molecular target / pathway graph embeddings for dynamic intra-cluster $\rho_{ij}$ estimation, and multi-period stochastic interest-rate discounting for RBO tranche pricing.
