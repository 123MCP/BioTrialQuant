# BioTrialQuant: Clinical Trial Success & Biotech Megafund Risk Engine

> **What This Project Does**  
> BioTrialQuant predicts whether clinical trials will advance to the next phase, then uses those probabilities to stress-test a diversified biotech "megafund" financed with bonds and equity. Everything runs offline on a standard CPU in about 13 seconds.

---

## 1. Why Build This?

Developing new drugs takes 7 to 10+ years, and most early-stage trials fail. Because the payoffs are so lopsided—huge rewards if a drug succeeds, total loss if it fails—traditional stock investors often avoid funding early oncology and cardiology research.

One solution, proposed by the **MIT Laboratory for Financial Engineering (LFE)** (Fernandez, Stein, & Lo, *Nature Biotechnology*, 2012), is a **biotech megafund**. By pooling 50 to 150 clinical programs into a single fund and issuing **Senior Debt**, **Mezzanine Debt**, and **Equity** (called Research-Backed Obligations, or RBOs), the fund can attract large bond investors.

In practice, two mistakes can break a megafund model:
1. **Overconfident or leaky success predictions.** If a model accidentally uses future information or outputs poorly calibrated probabilities, expected cashflows look better than they really are.
2. **Ignoring correlated failures.** Standard models often assume trials fail independently. In reality, a shared biological mechanism, an FDA policy shift, or a market freeze can cause many trials to fail together—wiping out Senior and Mezzanine bondholders at the same time.

**BioTrialQuant** fixes both issues in one reproducible, offline-ready Python pipeline (`reproduce --offline` runs in `13.05s`).

---

## 2. How It Works

### 2.1 Clinical Trial Data & Market Benchmarks (`biotrialquant.data`)
- **ClinicalTrials.gov v2 & Local Warehouse:** Pulls real Oncology and Cardiology interventional trials across Phases I, II, and III. It standardizes drug names and sponsor types (`INDUSTRY`, `NIH`, `OTHER`), then builds Phase I→II and Phase II→III advancement labels. Trials without a full 24-month follow-up window are excluded to avoid right-censoring bias, and **95% Wilson confidence intervals** are computed for every group.
- **Biotech Market Benchmarks:** Tracks `1,255` trading days (`2021-12-13` to `2026-12-11`) for biotech ETFs (`XBI`, `IBB`) and six major pharma sponsors (`LLY`, `MRK`, `BMY`, `PFE`, `AMGN`, `GILD`) to ground correlation assumptions in real market data.

### 2.2 Zero-Leakage Success Modeling (`biotrialquant.modeling`)
- **Strict Time-Based Split:** Trials are sorted by `start_date` and split 60 / 20 / 20 with no date overlap: Train (`2010-01-01` to `2017-07-26`), Validation (`2017-07-31` to `2019-09-09`), and Test (`2019-09-15` to `2025-10-30`).
- **Point-in-Time Features Only:** Sponsor track records (prior trial counts and Bayesian-smoothed success rates) only look at trials that finished *before* the target trial started (`completion_date < target_start_date`). These are combined with trial design features (enrollment, number of arms, masking, randomization, biomarker keywords) and `TfidfVectorizer` + `TruncatedSVD(16)` text features fit only on Train.
- **Model & Calibration Audit:** Tests 3 model families × 3 calibration methods (**Raw**, **Platt Scaling**, **Isotonic Regression**). Calibration is fit on Validation, and final metrics are measured on the untouched Test set using **1,000 stratified bootstrap resamples** for ROC-AUC, PR-AUC, Brier Score, Log Loss, and Expected Calibration Error (ECE).

### 2.3 Megafund Monte Carlo & Copula Risk (`biotrialquant.finance`)
- **Clustered Trial Correlations:** Simulates multi-stage drug development (Phase I → Phase II → Phase III → Approval) across biological mechanism clusters, with within-cluster correlation $\rho_{\text{intra}}$ and cross-cluster spillover $\rho_{\text{inter}} = 0.25\,\rho_{\text{intra}}$.
- **Tail-Risk Copulas:** Compares **Independent**, **Gaussian**, and **Student-$t$ ($\nu = 4$)** copulas (using Common Random Numbers across Gaussian and Student-$t$ runs) to measure how fat-tailed co-movement increases simultaneous defaults.
- **RBO Cashflow Waterfall:** Splits terminal fund value across **Senior Debt** (`40%`, `5%` coupon), **Mezzanine Debt** (`20%`, `8%` coupon), and **Residual Equity** (`40%`), conserving total cashflow on every simulated path ($\text{Senior}_m + \text{Mezz}_m + \text{Equity}_m = V_m$).

---

## 3. Key Results (from `outputs/tables/summary_metrics.json`)

### 3.1 Trial Cohort, Transition Rates & Market Correlations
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

### 3.2 Held-Out Test Model Comparison (`outputs/tables/model_comparison.csv`)

Model selection picks the lowest Validation Brier score (`logreg_nlp__isotonic`: `0.156`). Because the Test split (`n = 50`) has only `7` positive trials (`14.00%` vs. `32.65%` in Validation), confidence intervals are wide, and raw `logreg_nlp__none` scores better on Test ROC-AUC (`0.870` vs. `0.821`) and Test Brier (`0.109` vs. `0.169`) than Validation-selected Isotonic calibration.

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

### 3.3 Baseline Megafund Risk ($N = 100$, Capital $K = \$3,938.3\text{M}$, 10,000 Paths)
| Copula & Correlation Regime | Expected NPV ($M) | Equity MOIC | Equity IRR | 99% VaR ($M) | 99% CVaR ($M) | Senior Default Prob | Mezz Default Prob |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent ($\rho = 0.00$) | `4030.3` | `7.65x` | `28.96%` | `2178.0` | `2534.4` | `0.98%` | `2.88%` |
| Gaussian ($\rho = 0.25$) | `4041.4` | `7.72x` | `29.10%` | `2684.7` | `2972.3` | `3.78%` | `8.56%` |
| Student-$t$ ($\nu = 4$, $\rho = 0.25$) | `4023.2` | `7.72x` | `29.10%` | `2800.8` | `3056.8` | `5.23%` | `10.22%` |
| Student-$t$ Zero Corr ($\rho = 0.00$) | `4012.0` | `7.64x` | `28.94%` | `2499.4` | `2756.4` | `1.87%` | `4.88%` |
| Student-$t$ High Stress ($\rho = 0.50$) | `3999.5` | `7.77x` | `29.21%` | `3144.5` | `3508.1` | `10.01%` | `17.19%` |

Across the 48-cell sensitivity sweep (`outputs/tables/megafund_sensitivity.csv`), Senior Tranche Survival ranges from `71.89%` to `99.89%`, and Expected Equity MOIC ranges from `7.57x` to `8.10x`.

### 3.4 Figures (`outputs/figures/`, 300 DPI)
- **Figure 1 — Empirical Phase Transition Rates & Wilson 95% CIs:**  
  ![Figure 1](outputs/figures/fig1_transition_rates.png)
- **Figure 2 — Held-Out ROC, Precision-Recall, & Calibration:**  
  ![Figure 2](outputs/figures/fig2_model_calibration.png)
- **Figure 3 — Megafund NPV Tail Distributions & Tranche Default Risk:**  
  ![Figure 3](outputs/figures/fig3_megafund_copula_risk.png)
- **Figure 4 — Diversification Cliff (`n_assets` vs. $\rho_{\text{intra}}$ Heatmap):**  
  ![Figure 4](outputs/figures/fig4_correlation_sensitivity_heatmap.png)

---

## 4. PowerShell Quickstart (Offline)

Run all commands using the project's virtual environment:

```powershell
# 1. Check CLI help
.\.venv\Scripts\python.exe -m biotrialquant --help

# 2. Reproduce the full pipeline offline from saved snapshots
.\.venv\Scripts\python.exe -m biotrialquant reproduce --offline

# 3. Run the test suite
.\.venv\Scripts\pytest.exe -v

# 4. Run a custom Megafund stress simulation
.\.venv\Scripts\python.exe -m biotrialquant simulate --n-assets 100 --rho 0.35 --copula student_t --n-sims 10000

# 5. Open the interactive Streamlit dashboard
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

---

## 5. Using the Interactive App

BioTrialQuant includes a local Streamlit + Plotly dashboard (`app/streamlit_app.py`) for exploring trial data, model performance, and megafund risk without writing code.

### Launching the App
From the repository root, run:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```
Streamlit will print a local URL (typically `http://localhost:8501`) and open it in your browser. Make sure you have run `reproduce --offline` at least once so `data/sample/` and `outputs/tables/` are populated.

### What You Can Do Inside
- **Explore Trial Transition Rates:** Filter Oncology and Cardiology trials by phase and sponsor type (`INDUSTRY`, `NIH`, `OTHER`), and view empirical advancement rates with 95% Wilson confidence intervals.
- **Inspect Model Calibration:** Compare Raw, Platt Scaling, and Isotonic Regression models on the held-out Test set with interactive ROC, Precision-Recall, and reliability curves.
- **Simulate a Megafund:** Adjust portfolio size (`n_assets`), within-cluster correlation ($\rho$), and copula regime (**Independent**, **Gaussian**, or **Student-$t$**) to see how tail dependence changes Expected NPV, Equity MOIC/IRR, 99% VaR/CVaR, and Senior/Mezzanine default probabilities.

---

## 6. Limitations & Next Steps

1. **Small Test Set & Base-Rate Shift:** The Test split (`2019-09-15` to `2025-10-30`, `n = 50`) has only `7` positive advancements (`14.00%` vs. `32.65%` in Validation). That creates wide confidence intervals (`0.666`–`0.952` ROC-AUC) and causes Isotonic calibration (fit on `49` Validation points) to trail raw `logreg_nlp` on Test Brier (`0.169` vs. `0.109`). Ingesting more trials (`--limit 3000`) reduces this variance.
2. **Registry Reporting Gaps:** ClinicalTrials.gov under-reports quiet early terminations by private sponsors and lacks direct links from Phase III completion to FDA approval, so Phase III→Approval uses literature priors.
3. **Static Copula vs. Dynamic Markets:** The Student-$t$ ($\nu=4$) copula models symmetric tail risk in trial outcomes, whereas real biotech markets also have regime shifts, milestone-based equity dilution, and staggered capital calls.
4. **Stylized Cost & Revenue Distributions:** Trial costs and post-approval commercial values use parametric distributions (`commercial_pv_median_musd = 950`, lognormal $\sigma = 0.75$) rather than disease-specific sales forecasts or patent-cliff curves.
5. **Future Work:** Link FDA Orange Book / Drugs@FDA approvals, add target/pathway graph features to estimate pairwise $\rho_{ij}$, and support multi-period stochastic interest-rate discounting.
