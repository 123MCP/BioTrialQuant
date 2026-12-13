"""Shared Pydantic v2 schemas, dataclasses, and canonical text/date normalizers."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TherapeuticArea = Literal["Oncology", "Cardiology"]
TrialPhase = Literal["PHASE1", "PHASE2", "PHASE3"]
SponsorClass = Literal["INDUSTRY", "NIH", "OTHER"]
CopulaType = Literal["independent", "gaussian", "student_t"]
TransitionType = Literal["PHASE1_TO_PHASE2", "PHASE2_TO_PHASE3"]
CalibrationMethod = Literal["none", "platt", "isotonic"]

_INTERVENTION_PREFIX_RE = re.compile(
    r"^(?:drug|biological|biologic|combination product|genetic|"
    r"other|procedure|radiation|device)\s*:\s*",
    flags=re.IGNORECASE,
)
_PAREN_RE = re.compile(r"\(([^)]*)\)")
_DOSAGE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg/kg|mg/m2|mg/m\^2|mg|mcg|ug|µg|g|kg|ml|l|iu|u|units?|%|mmol|mol)\b(?:/[a-z0-9]+)?",
    flags=re.IGNORECASE,
)
_ADMIN_FORM_RE = re.compile(
    r"\b(?:oral|intravenous|iv|subcutaneous|sc|sub-q|intramuscular|im|intratumoral|"
    r"topical|tablet|tablets|capsule|capsules|injection|infusion|solution|suspension|"
    r"lyophilized|powder|extended[- ]release|film[- ]coated|for injection)\b",
    flags=re.IGNORECASE,
)
_SALT_SUFFIX_RE = re.compile(
    r"\b(?:dihydrochloride|hydrochloride|hcl|disodium|sodium|potassium|calcium|"
    r"mesylate|besylate|tosylate|acetate|sulfate|sulphate|phosphate|citrate|"
    r"maleate|fumarate|tartrate|succinate|bromide|chloride|hydrate|monohydrate|"
    r"trihydrate|hemihydrate)\b",
    flags=re.IGNORECASE,
)
_PUNCT_RE = re.compile(r"[^a-z0-9\s-]+")
_MULTISPACE_RE = re.compile(r"\s+")
_SPONSOR_SUFFIX_RE = re.compile(
    r"\b(?:incorporated|inc|limited|ltd|llc|corp|corporation|co|company|plc|gmbh|ag|"
    r"sa|nv|bv|pharmaceuticals|pharmaceutical|pharma|biopharma|biotherapeutics|"
    r"therapeutics|biosciences|biotech|laboratories|labs|oncology)\b",
    flags=re.IGNORECASE,
)

NON_INVESTIGATIONAL_COMPARATORS: frozenset[str] = frozenset(
    {
        "",
        "placebo",
        "matched placebo",
        "matching placebo",
        "saline",
        "normal saline",
        "standard of care",
        "standard care",
        "soc",
        "usual care",
        "best supportive care",
        "vehicle",
        "observation",
        "no intervention",
        "sham",
        "control",
        "active comparator",
        "sugar pill",
        "water",
        "dextrose",
    }
)

BACKBONE_OR_PREMED_DRUGS: frozenset[str] = frozenset(
    {
        "dexamethasone",
        "prednisone",
        "prednisolone",
        "methylprednisolone",
        "hydrocortisone",
        "folic acid",
        "leucovorin",
        "diphenhydramine",
        "acetaminophen",
        "paracetamol",
        "ondansetron",
        "granisetron",
        "filgrastim",
        "pegfilgrastim",
        "heparin",
        "aspirin",
        "lidocaine",
        "mesna",
        "mannitol",
        "vitamin b12",
    }
)


def parse_ctgov_date(raw: str | date | datetime | None) -> date | None:
    """Parse ClinicalTrials.gov date strings (YYYY, YYYY-MM, YYYY-MM-DD) safely."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    parts = text.split("-")
    try:
        year = int(parts[0][:4])
        if year < 1900 or year > 2100:
            return None
        month = int(parts[1][:2]) if len(parts) >= 2 and parts[1] else 1
        month = max(1, min(12, month))
        max_day = calendar.monthrange(year, month)[1]
        day = int(parts[2][:2]) if len(parts) >= 3 and parts[2] else 1
        day = max(1, min(max_day, day))
        return date(year, month, day)
    except (ValueError, IndexError):
        return None


def _strip_parentheticals(text: str) -> str:
    """Strip parenthetical aliases when the outside stem has sufficient substance."""
    outside = _PAREN_RE.sub(" ", text).strip()
    if len(re.sub(r"[^a-z0-9]", "", outside)) >= 4:
        return outside
    return _PAREN_RE.sub(r" \1 ", text).strip()


def normalize_drug_name(raw: str) -> str:
    """Normalize a drug intervention name into a canonical lowercase key.

    Strips prefixes, dosages, administration forms, salt suffixes, and punctuation.
    Returns ``""`` for placebos, saline, standard-of-care, and non-drug comparators.
    """
    if not raw:
        return ""
    text = _INTERVENTION_PREFIX_RE.sub("", raw.strip()).lower()
    text = _strip_parentheticals(text)
    text = _DOSAGE_RE.sub(" ", text)
    text = _ADMIN_FORM_RE.sub(" ", text)
    text = _SALT_SUFFIX_RE.sub(" ", text)
    text = _PUNCT_RE.sub(" ", text)
    text = _MULTISPACE_RE.sub(" ", text).strip(" -")

    if not text or text in NON_INVESTIGATIONAL_COMPARATORS:
        return ""
    tokens = text.split()
    if "placebo" in tokens or "saline" in tokens:
        return ""
    if text.startswith("standard of care") or text.startswith("matched placebo"):
        return ""
    return text


def is_backbone_or_premed(drug_key: str) -> bool:
    """Return True if normalized drug key represents a generic backbone or premedication."""
    if not drug_key:
        return True
    return drug_key in BACKBONE_OR_PREMED_DRUGS


def normalize_sponsor_name(raw: str) -> str:
    """Normalize a lead sponsor name by stripping corporate suffixes and punctuation."""
    if not raw:
        return ""
    text = raw.lower().strip()
    text = _PUNCT_RE.sub(" ", text)
    text = _SPONSOR_SUFFIX_RE.sub(" ", text)
    return _MULTISPACE_RE.sub(" ", text).strip(" -")


def normalize_sponsor_class(raw: str | None) -> SponsorClass:
    """Map ClinicalTrials.gov sponsor agency classes into canonical 3-way enum."""
    upper = (raw or "OTHER").strip().upper()
    if upper == "INDUSTRY":
        return "INDUSTRY"
    if upper == "NIH":
        return "NIH"
    return "OTHER"


class TrialRecord(BaseModel):
    """Validated ClinicalTrials.gov v2 study record."""

    model_config = ConfigDict(extra="ignore")

    nct_id: str
    brief_title: str
    therapeutic_area: TherapeuticArea
    phase: TrialPhase
    raw_phases: list[str] = Field(default_factory=list)
    overall_status: str
    start_date: date | None = None
    primary_completion_date: date | None = None
    completion_date: date | None = None
    enrollment_count: int | None = Field(default=None, ge=0)
    allocation: str = "NA"
    masking: str = "NONE"
    intervention_model: str = "SINGLE_GROUP"
    num_arms: int = Field(default=1, ge=0)
    lead_sponsor_name: str = ""
    sponsor_class: SponsorClass = "OTHER"
    interventions: list[str] = Field(default_factory=list)
    primary_drug_key: str = ""
    primary_outcomes: list[str] = Field(default_factory=list)
    eligibility_criteria: str = ""

    @field_validator("nct_id")
    @classmethod
    def _validate_nct_id(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not re.fullmatch(r"NCT\d{8}", cleaned):
            raise ValueError(f"Invalid NCT identifier: {value!r}")
        return cleaned

    @field_validator("sponsor_class", mode="before")
    @classmethod
    def _coerce_sponsor_class(cls, value: str | None) -> SponsorClass:
        return normalize_sponsor_class(value)

    @field_validator("start_date", "primary_completion_date", "completion_date", mode="before")
    @classmethod
    def _coerce_dates(cls, value: str | date | datetime | None) -> date | None:
        return parse_ctgov_date(value)

    @model_validator(mode="after")
    def _ensure_primary_drug_key(self) -> TrialRecord:
        if not self.primary_drug_key and self.interventions:
            non_backbone = [k for k in self.interventions if k and not is_backbone_or_premed(k)]
            if non_backbone:
                self.primary_drug_key = non_backbone[0]
            else:
                non_empty = [k for k in self.interventions if k]
                self.primary_drug_key = non_empty[0] if non_empty else ""
        return self


class TransitionRateSummary(BaseModel):
    """Empirical phase transition rate with Wilson 95% confidence interval."""

    transition: TransitionType
    therapeutic_area: str
    sponsor_class: str
    n_trials: int = Field(ge=0)
    n_success: int = Field(ge=0)
    rate: float = Field(ge=0.0, le=1.0)
    wilson_ci_low: float = Field(ge=0.0, le=1.0)
    wilson_ci_high: float = Field(ge=0.0, le=1.0)


class MarketBenchmarkSummary(BaseModel):
    """Summary risk/return and correlation statistics for public biotech benchmarks."""

    tickers: list[str]
    start_date: str
    end_date: str
    n_trading_days: int = Field(ge=0)
    annualized_volatility: dict[str, float]
    max_drawdown: dict[str, float]
    annualized_return: dict[str, float]
    correlation_matrix: dict[str, dict[str, float]]
    mean_sponsor_pairwise_corr: float
    xbi_ibb_corr: float


class BootstrapMetricCI(BaseModel):
    """Point estimate paired with stratified bootstrap 95% confidence interval."""

    estimate: float
    ci_low: float
    ci_high: float

    @model_validator(mode="after")
    def _check_ordering(self) -> BootstrapMetricCI:
        self.ci_low = float(min(self.ci_low, self.estimate))
        self.ci_high = float(max(self.ci_high, self.estimate))
        return self


class SubgroupCalibrationRow(BaseModel):
    """Calibration metrics audited across clinical or sponsor subgroups."""

    model_key: str
    base_model: str
    calibration_method: CalibrationMethod
    subgroup_type: str
    subgroup_value: str
    n_samples: int = Field(ge=0)
    positive_rate: float = Field(ge=0.0, le=1.0)
    brier_score: float = Field(ge=0.0, le=1.0)
    ece: float = Field(ge=0.0, le=1.0)


class ModelEvaluationResult(BaseModel):
    """Held-out test evaluation metrics, reliability bins, and importances for one model."""

    model_key: str
    base_model: str
    calibration_method: CalibrationMethod
    n_test: int = Field(ge=0)
    val_brier_score: float = Field(ge=0.0, le=1.0)
    roc_auc: BootstrapMetricCI
    pr_auc: BootstrapMetricCI
    brier_score: BootstrapMetricCI
    log_loss: BootstrapMetricCI
    ece: BootstrapMetricCI
    y_true: list[int]
    y_prob: list[float]
    reliability_bin_pred: list[float]
    reliability_bin_true: list[float]
    reliability_bin_counts: list[int]
    feature_importances: dict[str, float] = Field(default_factory=dict)


class MegafundConfig(BaseModel):
    """Configuration for the MIT LFE biomedical megafund Monte Carlo simulation."""

    n_assets: int = Field(default=100, ge=1, le=500)
    n_clusters: int = Field(default=10, ge=1, le=100)
    rho_intra: float = Field(default=0.25, ge=0.0, le=0.95)
    inter_cluster_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    copula: CopulaType = "student_t"
    student_t_df: float = Field(default=4.0, gt=2.0)
    n_sims: int = Field(default=10_000, ge=100, le=100_000)
    oncology_share: float = Field(default=0.50, ge=0.0, le=1.0)

    p1_to_p2_oncology: float = Field(default=0.45, ge=0.0, le=1.0)
    p1_to_p2_cardiology: float = Field(default=0.55, ge=0.0, le=1.0)
    p2_to_p3_oncology: float = Field(default=0.30, ge=0.0, le=1.0)
    p2_to_p3_cardiology: float = Field(default=0.38, ge=0.0, le=1.0)
    p3_to_approval_oncology: float = Field(default=0.58, ge=0.0, le=1.0)
    p3_to_approval_cardiology: float = Field(default=0.64, ge=0.0, le=1.0)

    cost_p1_musd: float = Field(default=15.0, ge=0.0)
    cost_p2_musd: float = Field(default=40.0, ge=0.0)
    cost_p3_musd: float = Field(default=120.0, ge=0.0)

    duration_p1_years: float = Field(default=1.5, ge=0.0)
    duration_p2_years: float = Field(default=2.5, ge=0.0)
    duration_p3_years: float = Field(default=3.0, ge=0.0)

    discount_rate: float = Field(default=0.10, ge=0.0, le=0.50)
    fund_horizon_years: float = Field(default=8.0, gt=0.0)
    commercial_pv_median_musd: float = Field(default=950.0, gt=0.0)
    commercial_pv_sigma: float = Field(default=0.75, ge=0.0)

    senior_share: float = Field(default=0.40, ge=0.0, le=0.90)
    mezz_share: float = Field(default=0.20, ge=0.0, le=0.90)
    senior_coupon: float = Field(default=0.05, ge=0.0, le=0.50)
    mezz_coupon: float = Field(default=0.08, ge=0.0, le=0.50)
    capital_buffer_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    overhead_reserve_ratio: float = Field(default=0.05, ge=0.0, le=0.50)
    seed: int = 42

    @property
    def equity_share(self) -> float:
        """Residual equity fraction after Senior and Mezzanine debt shares."""
        return max(0.0, 1.0 - self.senior_share - self.mezz_share)

    @model_validator(mode="after")
    def _validate_capital_stack(self) -> MegafundConfig:
        if self.senior_share + self.mezz_share > 1.0 + 1e-9:
            raise ValueError(
                f"senior_share ({self.senior_share}) + mezz_share ({self.mezz_share}) "
                "cannot exceed 1.0."
            )
        return self


class MegafundSummaryMetrics(BaseModel):
    """Serializable summary statistics for one Megafund simulation configuration."""

    n_assets: int
    rho_intra: float
    copula: CopulaType
    n_sims: int
    senior_share: float
    mezz_share: float
    equity_share: float
    committed_capital_musd: float
    expected_rd_cost_pv_musd: float
    senior_promised_musd: float
    mezz_promised_musd: float
    expected_approvals: float
    expected_total_payoff_musd: float
    expected_npv_musd: float
    std_npv_musd: float
    expected_portfolio_moic: float
    expected_equity_moic: float
    expected_equity_irr: float
    prob_positive_equity_return: float
    var_95_musd: float
    var_99_musd: float
    cvar_95_musd: float
    cvar_99_musd: float
    senior_default_prob: float
    senior_survival_rate: float
    senior_expected_loss_pct: float
    mezz_default_prob: float


@dataclass(slots=True)
class MegafundSimulationResult:
    """Full vectorized simulation paths and summary metrics for a Megafund run."""

    config: MegafundConfig
    summary: MegafundSummaryMetrics
    total_payoff_paths: NDArray[np.float64]
    senior_payoff_paths: NDArray[np.float64]
    mezz_payoff_paths: NDArray[np.float64]
    equity_payoff_paths: NDArray[np.float64]
    npv_paths: NDArray[np.float64]
    loss_paths: NDArray[np.float64]
    n_approvals_paths: NDArray[np.int64]


class ReproduceSummaryReport(BaseModel):
    """Master reproducible artifact exported to outputs/tables/summary_metrics.json."""

    generated_at_utc: str
    offline_mode: bool
    snapshot_trial_count: int
    snapshot_oncology_count: int
    snapshot_cardiology_count: int
    labeled_trajectory_count: int
    censored_excluded_count: int
    split_counts: dict[str, int]
    split_date_bounds: dict[str, dict[str, str]]
    transition_rates: list[TransitionRateSummary]
    market_benchmarks: MarketBenchmarkSummary
    best_model_key: str
    model_evaluations: list[ModelEvaluationResult]
    subgroup_audit: list[SubgroupCalibrationRow]
    baseline_megafund: dict[str, MegafundSummaryMetrics]
    sensitivity_highlights: dict[str, float | int | str]
    runtime_seconds: float


__all__ = [
    "BACKBONE_OR_PREMED_DRUGS",
    "BootstrapMetricCI",
    "CalibrationMethod",
    "CopulaType",
    "MarketBenchmarkSummary",
    "MegafundConfig",
    "MegafundSimulationResult",
    "MegafundSummaryMetrics",
    "ModelEvaluationResult",
    "NON_INVESTIGATIONAL_COMPARATORS",
    "ReproduceSummaryReport",
    "SponsorClass",
    "SubgroupCalibrationRow",
    "TherapeuticArea",
    "TransitionRateSummary",
    "TransitionType",
    "TrialPhase",
    "TrialRecord",
    "is_backbone_or_premed",
    "normalize_drug_name",
    "normalize_sponsor_name",
    "normalize_sponsor_class",
    "parse_ctgov_date",
]
