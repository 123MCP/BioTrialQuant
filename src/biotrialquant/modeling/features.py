"""Causal feature engineering and chronological splitting for clinical trial PoS modeling."""

from __future__ import annotations

import hashlib
import logging
import re
from bisect import bisect_left
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from biotrialquant.schemas import normalize_sponsor_name

logger = logging.getLogger(__name__)

BIOMARKER_REGEX: re.Pattern[str] = re.compile(
    r"\b(?:"
    r"HER-?2|EGFR|PD-L1|PDL1|BRCA[12]?|KRAS|ALK|BRAF|ROS1|NTRK[123]?|TP53|"
    r"MSI-H|dMMR|mutations?|biomarkers?|genomics?|genetics?|sequencing|"
    r"ctDNA|companion\s+diagnostics?"
    r")\b",
    flags=re.IGNORECASE,
)

STRUCTURED_FEATURE_NAMES: tuple[str, ...] = (
    "log1p_enrollment",
    "is_randomized",
    "is_blinded",
    "num_arms",
    "is_industry_sponsor",
    "is_oncology",
    "is_phase2_to_3",
    "planned_duration_months",
    "has_biomarker_stratification",
    "eligibility_char_len",
    "exclusion_criterion_count",
    "sponsor_prior_trial_count",
    "sponsor_prior_success_rate",
)

_DAYS_PER_MONTH = 365.25 / 12.0
_EXCLUSION_HEADER_RE = re.compile(r"exclusion\s+criteria\s*:?", flags=re.IGNORECASE)
_INCLUSION_HEADER_RE = re.compile(
    r"\n\s*(?:key\s+)?inclusion\s+criteria\s*:?",
    flags=re.IGNORECASE,
)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*\u2022]+|\d+[.)])\s+\S")


def _count_exclusion_criteria(eligibility_criteria: str) -> float:
    """Count distinct exclusion items inside a trial's eligibility criteria text."""
    if not eligibility_criteria:
        return 0.0
    exc_match = _EXCLUSION_HEADER_RE.search(eligibility_criteria)
    if exc_match is None:
        return 0.0
    section = eligibility_criteria[exc_match.end() :]
    inc_match = _INCLUSION_HEADER_RE.search(section)
    if inc_match is not None:
        section = section[: inc_match.start()]

    raw_lines = section.splitlines()
    non_empty = [line.strip() for line in raw_lines if line.strip()]
    if not non_empty:
        return 0.0
    if len(non_empty) == 1 and non_empty[0].lower().rstrip(".") in {"none", "na", "n/a", "nil"}:
        return 0.0

    bullet_count = sum(1 for line in raw_lines if _BULLET_LINE_RE.match(line))
    if bullet_count > 0:
        return float(bullet_count)
    if len(non_empty) == 1 and ";" in non_empty[0]:
        parts = [part.strip() for part in non_empty[0].split(";") if part.strip()]
        return float(len(parts))
    return float(len(non_empty))


def chronological_split(
    df: pl.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Sort strictly by ``(start_date, nct_id)`` and split into train/val/test without date ties.

    Whenever at least 3 distinct ``start_date`` values exist, split boundaries are shifted to
    unique-date block boundaries so ``max(train.start_date) < min(val.start_date)`` and
    ``max(val.start_date) < min(test.start_date)`` while ensuring all 3 splits are non-empty.
    """
    if train_frac <= 0.0 or val_frac <= 0.0 or train_frac + val_frac >= 1.0:
        raise ValueError(
            f"Invalid split fractions: train_frac={train_frac}, val_frac={val_frac}."
        )
    if df.height < 3:
        raise ValueError(f"chronological_split requires at least 3 rows, got {df.height}.")
    if df["start_date"].null_count() > 0:
        raise ValueError("chronological_split requires non-null start_date for all rows.")

    sorted_df = df.sort(["start_date", "nct_id"])
    dates = sorted_df["start_date"].to_list()
    n = len(dates)

    block_ends: list[int] = []
    for idx in range(1, n):
        if dates[idx] != dates[idx - 1]:
            block_ends.append(idx)
    block_ends.append(n)

    k_unique = len(block_ends)
    t_train = n * train_frac
    t_val = n * val_frac
    t_test = n * (1.0 - train_frac - val_frac)
    t1 = t_train
    t2 = t_train + t_val

    def _split_loss(i1: int, i2: int) -> tuple[float, float, int, int]:
        return (
            abs(i1 - t_train) + abs((i2 - i1) - t_val) + abs((n - i2) - t_test),
            abs(i1 - t_train),
            i1,
            i2,
        )

    best_i1: int
    best_i2: int

    if k_unique >= 3:
        idx1 = bisect_left(block_ends, t1, hi=k_unique - 2)
        idx2 = bisect_left(block_ends, t2, hi=k_unique - 1)
        cand_a = sorted(
            {max(0, min(k_unique - 3, j)) for j in range(idx1 - 4, idx1 + 5)}
            | {0, k_unique - 3}
        )
        best_pair: tuple[int, int] | None = None
        best_score: tuple[float, float, int, int] | None = None
        for a in cand_a:
            cand_b = sorted(
                {max(a + 1, min(k_unique - 2, j)) for j in range(idx2 - 4, idx2 + 5)}
                | {a + 1, k_unique - 2}
            )
            for b in cand_b:
                if b <= a or b > k_unique - 2:
                    continue
                i1 = block_ends[a]
                i2 = block_ends[b]
                score = _split_loss(i1, i2)
                if best_score is None or score < best_score:
                    best_score = score
                    best_pair = (i1, i2)
        assert best_pair is not None
        best_i1, best_i2 = best_pair
    elif k_unique == 2:
        e0 = block_ends[0]
        candidates: list[tuple[int, int]] = []
        if n - e0 >= 2:
            i2_cand = max(e0 + 1, min(n - 1, int(round(t2))))
            candidates.append((e0, i2_cand))
        if e0 >= 2:
            i1_cand = max(1, min(e0 - 1, int(round(t1))))
            candidates.append((i1_cand, e0))
        best_i1, best_i2 = min(candidates, key=lambda pair: _split_loss(pair[0], pair[1]))
    else:
        best_i1 = max(1, min(n - 2, int(round(t1))))
        best_i2 = max(best_i1 + 1, min(n - 1, int(round(t2))))

    return (
        sorted_df.slice(0, best_i1),
        sorted_df.slice(best_i1, best_i2 - best_i1),
        sorted_df.slice(best_i2, n - best_i2),
    )


def compute_causal_sponsor_features(
    target_df: pl.DataFrame,
    history_df: pl.DataFrame,
    prior_rate: float,
    smoothing_alpha: float = 5.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute strictly causal prior trial counts and Bayesian-smoothed success rates per sponsor.

    Only historical trials ``h`` from the same normalized sponsor with ``h.nct_id != row.nct_id``,
    ``h_comp = h.completion_date or h.primary_completion_date`` strictly before ``target_start``,
    and ``(h.next_phase_start_date is None or h.next_phase_start_date < target_start)`` are used.
    """
    n_target = target_df.height
    if n_target == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    by_sponsor: dict[str, list[tuple[date, str, int]]] = {}
    if history_df.height > 0:
        cols = [
            "nct_id",
            "lead_sponsor_name",
            "completion_date",
            (
                "primary_completion_date"
                if "primary_completion_date" in history_df.columns
                else pl.lit(None, dtype=pl.Date).alias("primary_completion_date")
            ),
            (
                "next_phase_start_date"
                if "next_phase_start_date" in history_df.columns
                else pl.lit(None, dtype=pl.Date).alias("next_phase_start_date")
            ),
            "label",
        ]
        hist_rows = history_df.select(cols).iter_rows()
        for h_nct, h_sponsor, h_comp_d, h_pcomp_d, h_next_d, h_label in hist_rows:
            sponsor_norm = normalize_sponsor_name(str(h_sponsor or ""))
            if not sponsor_norm or h_label is None:
                continue
            h_comp = h_comp_d if h_comp_d is not None else h_pcomp_d
            if h_comp is None:
                continue
            eff_date = h_comp if h_next_d is None else max(h_comp, h_next_d)
            by_sponsor.setdefault(sponsor_norm, []).append((eff_date, str(h_nct), int(h_label)))

    sponsor_index: dict[str, tuple[list[date], list[int], dict[str, list[tuple[int, int]]]]] = {}
    for sponsor_norm, entries in by_sponsor.items():
        entries.sort(key=lambda item: item[0])
        dates_list: list[date] = []
        prefix_successes: list[int] = [0]
        nct_positions: dict[str, list[tuple[int, int]]] = {}
        running = 0
        for idx, (eff_d, nct_id, lbl) in enumerate(entries):
            dates_list.append(eff_d)
            running += lbl
            prefix_successes.append(running)
            nct_positions.setdefault(nct_id, []).append((idx, lbl))
        sponsor_index[sponsor_norm] = (dates_list, prefix_successes, nct_positions)

    counts = np.zeros(n_target, dtype=np.float64)
    rates = np.full(n_target, float(prior_rate), dtype=np.float64)

    target_rows = target_df.select(["nct_id", "start_date", "lead_sponsor_name"]).iter_rows()
    for i, (t_nct, t_start, t_sponsor) in enumerate(target_rows):
        sponsor_norm = normalize_sponsor_name(str(t_sponsor or ""))
        if not sponsor_norm or t_start is None or sponsor_norm not in sponsor_index:
            continue
        dates_list, prefix_successes, nct_positions = sponsor_index[sponsor_norm]
        k = bisect_left(dates_list, t_start)
        if k == 0:
            continue
        prior_count = k
        prior_successes = prefix_successes[k]

        t_nct_str = str(t_nct)
        if t_nct_str in nct_positions:
            for pos, lbl in nct_positions[t_nct_str]:
                if pos < k:
                    prior_count -= 1
                    prior_successes -= lbl

        if prior_count <= 0:
            continue

        counts[i] = float(prior_count)
        denom = prior_count + smoothing_alpha
        if denom > 0.0:
            rates[i] = float((prior_successes + smoothing_alpha * prior_rate) / denom)

    return counts, rates


def _extract_texts(df: pl.DataFrame) -> list[str]:
    """Build combined clinical text documents from brief_title and eligibility_criteria."""
    rows = df.select(["brief_title", "eligibility_criteria"]).iter_rows()
    return [f"{title or ''} {elig or ''}".strip() for title, elig in rows]


def _compute_raw_durations_months(df: pl.DataFrame) -> list[float | None]:
    """Compute non-negative planned trial durations in months (None if missing)."""
    durations: list[float | None] = []
    rows = df.select(["start_date", "primary_completion_date", "completion_date"]).iter_rows()
    for start_d, pcomp_d, comp_d in rows:
        end_d = pcomp_d if pcomp_d is not None else comp_d
        if start_d is None or end_d is None:
            durations.append(None)
            continue
        delta_days = (end_d - start_d).days
        durations.append(float(max(0.0, delta_days / _DAYS_PER_MONTH)))
    return durations


class CausalFeaturePipeline:
    """Leakage-free feature transformer combining structured covariates, causal history, and NLP."""

    def __init__(
        self,
        use_dense_embeddings: bool = False,
        n_nlp_components: int = 16,
        smoothing_alpha: float = 5.0,
        random_state: int = 42,
        cache_dir: Path | None = None,
    ) -> None:
        self.use_dense_embeddings = use_dense_embeddings
        self.n_nlp_components = n_nlp_components
        self.smoothing_alpha = smoothing_alpha
        self.random_state = random_state
        self.cache_dir = cache_dir

        self._fitted = False
        self.train_prior_rate_: float = 0.5
        self.median_enrollment_: float = 50.0
        self.median_duration_months_: float = 24.0
        self.scaler_: StandardScaler = StandardScaler()
        self.vectorizer_: TfidfVectorizer | None = None
        self.svd_: TruncatedSVD | None = None
        self.pca_: PCA | None = None
        self._dense_model: Any = None
        self._using_dense_backend: bool = False
        self._nlp_dim: int = 0
        self.structured_feature_names_: list[str] = list(STRUCTURED_FEATURE_NAMES)
        self.full_feature_names_: list[str] = list(STRUCTURED_FEATURE_NAMES)

    def _build_raw_structured_matrix(
        self,
        df: pl.DataFrame,
        history_df: pl.DataFrame,
    ) -> NDArray[np.float64]:
        """Assemble unscaled 13-column structured covariate matrix for ``df``."""
        n = df.height
        if n == 0:
            return np.zeros((0, len(STRUCTURED_FEATURE_NAMES)), dtype=np.float64)

        prior_counts, prior_rates = compute_causal_sponsor_features(
            target_df=df,
            history_df=history_df,
            prior_rate=self.train_prior_rate_,
            smoothing_alpha=self.smoothing_alpha,
        )
        raw_durations = _compute_raw_durations_months(df)

        mat = np.zeros((n, len(STRUCTURED_FEATURE_NAMES)), dtype=np.float64)
        rows = df.select(
            [
                "brief_title",
                "therapeutic_area",
                "enrollment_count",
                "allocation",
                "masking",
                "num_arms",
                "sponsor_class",
                "eligibility_criteria",
                "transition",
            ]
        ).iter_rows()

        for i, row in enumerate(rows):
            (
                brief_title,
                therapeutic_area,
                enrollment_count,
                allocation,
                masking,
                num_arms,
                sponsor_class,
                eligibility_criteria,
                transition,
            ) = row
            enroll = (
                float(max(0, int(enrollment_count)))
                if enrollment_count is not None
                else self.median_enrollment_
            )
            alloc_upper = str(allocation or "").strip().upper()
            mask_upper = str(masking or "").strip().upper()
            is_blinded = (
                0.0
                if (
                    not mask_upper
                    or mask_upper in {"NA", "OPEN_LABEL", "OPEN LABEL"}
                    or mask_upper.startswith("NONE")
                )
                else 1.0
            )
            arms = float(max(0, int(num_arms))) if num_arms is not None else 1.0
            is_industry = 1.0 if str(sponsor_class or "").strip().upper() == "INDUSTRY" else 0.0
            is_oncology = 1.0 if str(therapeutic_area or "").strip().lower() == "oncology" else 0.0
            is_p23 = 1.0 if str(transition or "").strip().upper() == "PHASE2_TO_PHASE3" else 0.0
            raw_dur = raw_durations[i]
            dur = raw_dur if raw_dur is not None else self.median_duration_months_

            elig_str = str(eligibility_criteria or "")
            combined_text = f"{brief_title or ''} {elig_str}".strip()
            has_biomarker = 1.0 if BIOMARKER_REGEX.search(combined_text) is not None else 0.0

            mat[i, 0] = float(np.log1p(enroll))
            mat[i, 1] = 1.0 if alloc_upper == "RANDOMIZED" else 0.0
            mat[i, 2] = is_blinded
            mat[i, 3] = arms
            mat[i, 4] = is_industry
            mat[i, 5] = is_oncology
            mat[i, 6] = is_p23
            mat[i, 7] = float(dur)
            mat[i, 8] = has_biomarker
            mat[i, 9] = float(len(elig_str))
            mat[i, 10] = _count_exclusion_criteria(elig_str)
            mat[i, 11] = prior_counts[i]
            mat[i, 12] = prior_rates[i]

        return mat

    def _encode_dense_texts(self, texts: list[str]) -> NDArray[np.float64]:
        """Encode texts with cached MiniLM embeddings."""
        cache_root = self.cache_dir if self.cache_dir is not None else Path("data/cache")
        cache_root.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:16]
        cache_path = cache_root / f"minilm_{digest}_{len(texts)}.npy"
        if cache_path.exists():
            cached = np.load(cache_path)
            if cached.shape[0] == len(texts):
                return np.asarray(cached, dtype=np.float64)

        embeddings = self._dense_model.encode(texts, show_progress_bar=False)
        arr = np.asarray(embeddings, dtype=np.float64)
        np.save(cache_path, arr)
        return arr

    def _fit_nlp(self, texts: list[str], n_rows: int) -> list[str]:
        """Fit dense embeddings + PCA (when enabled and available) or TF-IDF + SVD."""
        self.vectorizer_ = None
        self.svd_ = None
        self.pca_ = None
        self._dense_model = None
        self._using_dense_backend = False
        self._nlp_dim = 0

        if self.n_nlp_components <= 0 or n_rows == 0:
            return []

        if self.use_dense_embeddings:
            try:
                from sentence_transformers import SentenceTransformer

                self._dense_model = SentenceTransformer("all-MiniLM-L6-v2")
                embeddings = self._encode_dense_texts(texts)
                n_comp = min(self.n_nlp_components, embeddings.shape[0], embeddings.shape[1])
                if n_comp >= 1:
                    self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
                    self.pca_.fit(embeddings)
                    self._using_dense_backend = True
                    self._nlp_dim = n_comp
                    return [f"nlp_pca_{idx}" for idx in range(n_comp)]
            except Exception as exc:  # pragma: no cover - optional dependency fallback
                logger.warning("Dense embedding backend unavailable (%s); using TF-IDF+SVD.", exc)
                self._dense_model = None
                self.pca_ = None

        min_df = 2 if n_rows >= 40 else 1
        configs: list[tuple[int, str | None]] = [(min_df, "english")]
        if min_df != 1:
            configs.append((1, "english"))
        configs.append((1, None))

        tfidf_matrix: Any = None
        for cfg_min_df, cfg_stop in configs:
            vec = TfidfVectorizer(
                max_features=1500,
                ngram_range=(1, 2),
                min_df=cfg_min_df,
                stop_words=cfg_stop,
            )
            try:
                candidate = vec.fit_transform(texts)
            except ValueError:
                continue
            if candidate.shape[1] >= 2 or (cfg_min_df == 1 and cfg_stop is None):
                self.vectorizer_ = vec
                tfidf_matrix = candidate
                break

        if self.vectorizer_ is None or tfidf_matrix is None or tfidf_matrix.shape[1] == 0:
            self.vectorizer_ = None
            self._nlp_dim = 0
            return []

        n_samples, n_features = tfidf_matrix.shape
        if n_features >= 2 and n_samples >= 2:
            n_comp = max(1, min(self.n_nlp_components, n_features - 1, n_samples))
            self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            self.svd_.fit(tfidf_matrix)
            self._nlp_dim = n_comp
        else:
            self.svd_ = None
            self._nlp_dim = int(n_features)

        return [f"nlp_svd_{idx}" for idx in range(self._nlp_dim)]

    def _transform_nlp(self, texts: list[str]) -> NDArray[np.float64]:
        """Transform text list into low-dimensional NLP feature matrix."""
        n = len(texts)
        if n == 0 or self._nlp_dim == 0:
            return np.zeros((n, self._nlp_dim), dtype=np.float64)

        if self._using_dense_backend and self._dense_model is not None and self.pca_ is not None:
            embeddings = self._encode_dense_texts(texts)
            return np.asarray(self.pca_.transform(embeddings), dtype=np.float64)

        if self.vectorizer_ is None:
            return np.zeros((n, 0), dtype=np.float64)

        tfidf = self.vectorizer_.transform(texts)
        if self.svd_ is not None:
            return np.asarray(self.svd_.transform(tfidf), dtype=np.float64)
        return np.asarray(tfidf.toarray(), dtype=np.float64)

    def fit(
        self,
        train_df: pl.DataFrame,
        history_df: pl.DataFrame | None = None,
    ) -> CausalFeaturePipeline:
        """Fit imputers, feature scaler, and NLP reducer strictly on ``train_df``."""
        if train_df.height == 0:
            raise ValueError("CausalFeaturePipeline.fit requires non-empty train_df.")

        label_mean = train_df["label"].mean()
        self.train_prior_rate_ = float(label_mean) if isinstance(label_mean, (int, float)) else 0.5

        non_null_enroll = train_df.select(pl.col("enrollment_count").drop_nulls()).to_series()
        if non_null_enroll.len() > 0:
            enroll_vals = non_null_enroll.to_numpy().astype(np.float64)
            self.median_enrollment_ = float(max(0.0, np.median(enroll_vals)))
        else:
            self.median_enrollment_ = 50.0

        raw_durations = [d for d in _compute_raw_durations_months(train_df) if d is not None]
        self.median_duration_months_ = (
            float(np.median(np.asarray(raw_durations, dtype=np.float64)))
            if raw_durations
            else 24.0
        )

        hist = train_df if history_df is None else history_df
        X_struct_raw = self._build_raw_structured_matrix(train_df, hist)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(X_struct_raw)

        texts = _extract_texts(train_df)
        nlp_names = self._fit_nlp(texts, train_df.height)
        self.structured_feature_names_ = list(STRUCTURED_FEATURE_NAMES)
        self.full_feature_names_ = self.structured_feature_names_ + nlp_names
        self._fitted = True
        return self

    def transform(
        self,
        split_df: pl.DataFrame,
        history_df: pl.DataFrame,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str], list[str]]:
        """Transform ``split_df`` using strictly causal sponsor history from ``history_df``."""
        if not self._fitted:
            raise RuntimeError("CausalFeaturePipeline must be fit before calling transform().")

        if split_df.height == 0:
            return (
                np.zeros((0, len(self.structured_feature_names_)), dtype=np.float64),
                np.zeros((0, len(self.full_feature_names_)), dtype=np.float64),
                list(self.structured_feature_names_),
                list(self.full_feature_names_),
            )

        X_struct_raw = self._build_raw_structured_matrix(split_df, history_df)
        X_struct = np.asarray(self.scaler_.transform(X_struct_raw), dtype=np.float64)
        X_nlp = self._transform_nlp(_extract_texts(split_df))
        X_full = np.hstack([X_struct, X_nlp]) if X_nlp.shape[1] > 0 else X_struct.copy()

        return (
            X_struct,
            X_full,
            list(self.structured_feature_names_),
            list(self.full_feature_names_),
        )

    def fit_transform(
        self,
        train_df: pl.DataFrame,
        history_df: pl.DataFrame | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str], list[str]]:
        """Fit strictly on ``train_df`` and return transformed matrices for ``train_df``."""
        hist = train_df if history_df is None else history_df
        return self.fit(train_df, hist).transform(train_df, hist)


__all__ = [
    "BIOMARKER_REGEX",
    "STRUCTURED_FEATURE_NAMES",
    "CausalFeaturePipeline",
    "chronological_split",
    "compute_causal_sponsor_features",
]
