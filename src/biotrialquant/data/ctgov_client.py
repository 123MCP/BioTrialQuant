"""Asynchronous ClinicalTrials.gov API v2 client and payload parser."""

from __future__ import annotations

import asyncio
import logging
import random
from collections import defaultdict
from typing import Any

import httpx
from pydantic import ValidationError

from biotrialquant.schemas import (
    TherapeuticArea,
    TrialPhase,
    TrialRecord,
    is_backbone_or_premed,
    normalize_drug_name,
    normalize_sponsor_class,
)

logger = logging.getLogger(__name__)

CT_GOV_STUDIES_URL = "https://clinicaltrials.gov/api/v2/studies"
ONCOLOGY_COND_QUERY = "cancer OR carcinoma OR leukemia OR lymphoma OR melanoma"
CARDIOLOGY_COND_QUERY = (
    "heart failure OR coronary artery disease OR atrial fibrillation OR myocardial infarction"
)
INTERVENTIONAL_STUDY_TERM = (
    "AREA[StudyType]INTERVENTIONAL AND "
    "(AREA[Phase]PHASE1 OR AREA[Phase]PHASE2 OR AREA[Phase]PHASE3) AND "
    "(AREA[InterventionType]DRUG OR AREA[InterventionType]BIOLOGICAL) AND "
    "AREA[StartDate]RANGE[2010-01-01, 2025-12-31]"
)
DEFAULT_FIELDS = (
    "NCTId,BriefTitle,OverallStatus,StartDateStruct,PrimaryCompletionDateStruct,"
    "CompletionDateStruct,LeadSponsorName,LeadSponsorClass,DesignModule,"
    "ArmsInterventionsModule,PrimaryOutcome,EligibilityCriteria"
)

_DRUG_LIKE_TYPES: frozenset[str] = frozenset(
    {"DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT", "GENETIC"}
)
_RESOLVED_STATUSES: frozenset[str] = frozenset(
    {"COMPLETED", "TERMINATED", "WITHDRAWN", "SUSPENDED"}
)
_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def _map_phases(raw_phases: list[str]) -> TrialPhase | None:
    """Map raw ClinicalTrials.gov phase list into canonical TrialPhase."""
    phase_set = {p.strip().upper() for p in raw_phases if p}
    if "PHASE1" in phase_set and "PHASE2" in phase_set:
        return "PHASE1"
    if "PHASE2" in phase_set and "PHASE3" in phase_set:
        return "PHASE2"
    if "PHASE1" in phase_set:
        return "PHASE1"
    if "PHASE2" in phase_set:
        return "PHASE2"
    if "PHASE3" in phase_set:
        return "PHASE3"
    return None


def _dedup_normalized_drugs(raw_names: list[str]) -> list[str]:
    """Normalize intervention names, deduplicate in order, and drop non-drug comparators."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in raw_names:
        key = normalize_drug_name(raw)
        if key and key not in seen:
            seen.add(key)
            cleaned.append(key)
    return cleaned


def _extract_interventions(aim: dict[str, Any]) -> tuple[list[str], str]:
    """Extract normalized intervention keys prioritizing EXPERIMENTAL armGroups."""
    raw_arm_groups = aim.get("armGroups") or []
    arm_groups = [a for a in raw_arm_groups if isinstance(a, dict)]
    raw_interventions = [i for i in (aim.get("interventions") or []) if isinstance(i, dict)]

    exp_arms = [
        a for a in arm_groups if str(a.get("type", "")).strip().upper() == "EXPERIMENTAL"
    ]
    exp_labels = {str(a.get("label", "")).strip() for a in exp_arms if a.get("label")}
    exp_arm_norm_names = {
        normalize_drug_name(str(name))
        for a in exp_arms
        for name in (a.get("interventionNames") or [])
        if name
    }
    exp_arm_norm_names.discard("")

    exp_drug_names: list[str] = []
    exp_other_names: list[str] = []
    for iv in raw_interventions:
        iv_name = str(iv.get("name", "")).strip()
        if not iv_name:
            continue
        labels = {str(lbl).strip() for lbl in (iv.get("armGroupLabels") or []) if lbl}
        in_exp = bool(labels & exp_labels) or (
            not labels and normalize_drug_name(iv_name) in exp_arm_norm_names
        )
        if not in_exp:
            continue
        iv_type = iv.get("type")
        if iv_type is None or str(iv_type).strip().upper() in _DRUG_LIKE_TYPES:
            exp_drug_names.append(iv_name)
        else:
            exp_other_names.append(iv_name)

    interventions = _dedup_normalized_drugs(exp_drug_names)
    if not interventions and exp_arms:
        arm_raw_names = [
            str(name)
            for a in exp_arms
            for name in (a.get("interventionNames") or [])
            if name
        ]
        drug_prefixed = [
            name
            for name in arm_raw_names
            if ":" not in name
            or name.split(":", 1)[0].strip().lower()
            in {"drug", "biological", "biologic", "combination product", "genetic"}
        ]
        interventions = _dedup_normalized_drugs(drug_prefixed or arm_raw_names)

    if not interventions:
        fallback_drugs = [
            str(iv.get("name", "")).strip()
            for iv in raw_interventions
            if iv.get("name")
            and (iv.get("type") is None or str(iv.get("type")).strip().upper() in _DRUG_LIKE_TYPES)
        ]
        interventions = _dedup_normalized_drugs(fallback_drugs)

    if not interventions and exp_other_names:
        interventions = _dedup_normalized_drugs(exp_other_names)

    primary_drug_key = next(
        (k for k in interventions if not is_backbone_or_premed(k)),
        interventions[0] if interventions else "",
    )
    return interventions, primary_drug_key


def parse_study_payload(
    study: dict[str, Any], therapeutic_area: TherapeuticArea
) -> TrialRecord | None:
    """Parse one ClinicalTrials.gov v2 study JSON object into a validated TrialRecord."""
    if not isinstance(study, dict):
        return None
    ps = study.get("protocolSection")
    if not isinstance(ps, dict):
        return None

    ident = ps.get("identificationModule") or {}
    status_mod = ps.get("statusModule") or {}
    design_mod = ps.get("designModule") or {}
    sponsor_mod = ps.get("sponsorCollaboratorsModule") or {}
    aim = ps.get("armsInterventionsModule") or {}
    outcomes_mod = ps.get("outcomesModule") or {}
    elig_mod = ps.get("eligibilityModule") or {}

    nct_id = ident.get("nctId")
    overall_status = status_mod.get("overallStatus")
    if not nct_id or not overall_status:
        return None

    raw_phases = [str(p).strip() for p in (design_mod.get("phases") or []) if p]
    mapped_phase = _map_phases(raw_phases)
    if mapped_phase is None:
        return None

    interventions, primary_drug_key = _extract_interventions(aim)

    design_info = design_mod.get("designInfo") or {}
    masking_info = design_info.get("maskingInfo") or {}
    enrollment_info = design_mod.get("enrollmentInfo") or {}
    lead_sponsor = sponsor_mod.get("leadSponsor") or {}
    arm_groups = [a for a in (aim.get("armGroups") or []) if isinstance(a, dict)]

    raw_enrollment = enrollment_info.get("count")
    enrollment_count: int | None = None
    if raw_enrollment is not None:
        try:
            parsed_count = int(raw_enrollment)
            if parsed_count >= 0:
                enrollment_count = parsed_count
        except (TypeError, ValueError):
            enrollment_count = None

    primary_outcomes = [
        str(po.get("measure")).strip()
        for po in (outcomes_mod.get("primaryOutcomes") or [])
        if isinstance(po, dict) and po.get("measure")
    ]

    try:
        return TrialRecord(
            nct_id=str(nct_id),
            brief_title=str(ident.get("briefTitle") or "").strip(),
            therapeutic_area=therapeutic_area,
            phase=mapped_phase,
            raw_phases=raw_phases,
            overall_status=str(overall_status).strip().upper(),
            start_date=(status_mod.get("startDateStruct") or {}).get("date"),
            primary_completion_date=(status_mod.get("primaryCompletionDateStruct") or {}).get(
                "date"
            ),
            completion_date=(status_mod.get("completionDateStruct") or {}).get("date"),
            enrollment_count=enrollment_count,
            allocation=str(design_info.get("allocation") or "NA"),
            masking=str(masking_info.get("masking") or "NONE"),
            intervention_model=str(design_info.get("interventionModel") or "SINGLE_GROUP"),
            num_arms=len(arm_groups) if arm_groups else 1,
            lead_sponsor_name=str(lead_sponsor.get("name") or "").strip(),
            sponsor_class=normalize_sponsor_class(
                str(lead_sponsor.get("class")) if lead_sponsor.get("class") is not None else None
            ),
            interventions=interventions,
            primary_drug_key=primary_drug_key,
            primary_outcomes=primary_outcomes,
            eligibility_criteria=str(elig_mod.get("eligibilityCriteria") or "").strip(),
        )
    except (ValidationError, ValueError, TypeError):
        return None


async def _get_page_with_retry(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    params: dict[str, str | int],
    rng: random.Random,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Perform GET request with semaphore concurrency control and exponential backoff + jitter."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            async with semaphore:
                response = await client.get(CT_GOV_STUDIES_URL, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            delay = min(30.0, (1.0 * (2**attempt)) + rng.uniform(0.1, 0.5))
            await asyncio.sleep(delay)
            continue

        if response.status_code == 200 and response.content:
            payload = response.json()
            if isinstance(payload, dict):
                return payload
            raise ValueError("Unexpected non-object JSON payload from ClinicalTrials.gov")

        if response.status_code in _RETRYABLE_STATUSES and attempt < max_retries:
            retry_after_raw = response.headers.get("Retry-After")
            retry_after = 0.0
            if retry_after_raw is not None:
                try:
                    retry_after = float(retry_after_raw)
                except ValueError:
                    retry_after = 0.0
            backoff = (1.0 * (2**attempt)) + rng.uniform(0.1, 0.5)
            delay = min(30.0, max(retry_after, backoff))
            logger.debug(
                "CT.gov status %s on attempt %s/%s; sleeping %.2fs",
                response.status_code,
                attempt + 1,
                max_retries,
                delay,
            )
            await asyncio.sleep(delay)
            continue

        response.raise_for_status()

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Exhausted retries fetching ClinicalTrials.gov studies")


async def _fetch_area_studies(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    therapeutic_area: TherapeuticArea,
    cond_query: str,
    raw_target: int,
    rng: random.Random,
    *,
    stop_on_parsed_count: bool = False,
) -> list[TrialRecord]:
    """Paginate ClinicalTrials.gov v2 studies for one therapeutic area."""
    records: list[TrialRecord] = []
    seen_nct: set[str] = set()
    raw_fetched = 0
    page_token: str | None = None

    while (len(records) if stop_on_parsed_count else raw_fetched) < raw_target:
        remaining = raw_target - (len(records) if stop_on_parsed_count else raw_fetched)
        page_size = 100 if stop_on_parsed_count or remaining >= 100 else max(1, remaining)
        params: dict[str, str | int] = {
            "query.cond": cond_query,
            "query.term": INTERVENTIONAL_STUDY_TERM,
            "fields": DEFAULT_FIELDS,
            "pageSize": page_size,
        }
        if page_token is not None:
            params["pageToken"] = page_token

        data = await _get_page_with_retry(client, semaphore, params, rng)
        studies = data.get("studies") or []
        if not studies:
            break

        raw_fetched += len(studies)
        for study in studies:
            rec = parse_study_payload(study, therapeutic_area)
            if rec is None or rec.overall_status == "UNKNOWN" or rec.nct_id in seen_nct:
                continue
            seen_nct.add(rec.nct_id)
            records.append(rec)

        next_token = data.get("nextPageToken")
        if not next_token:
            break
        page_token = str(next_token)
        await asyncio.sleep(0.25)

    if stop_on_parsed_count:
        return records[:raw_target]
    return records


def _sample_complete_drug_clusters(
    records: list[TrialRecord],
    area_target: int,
    rng: random.Random,
) -> list[TrialRecord]:
    """Deterministically sample complete drug clusters with ~88% resolved / ~12% active mix."""
    if area_target <= 0 or not records:
        return []
    if len(records) <= area_target:
        return list(records)

    clusters_map: dict[str, list[TrialRecord]] = defaultdict(list)
    for rec in records:
        if rec.primary_drug_key and not is_backbone_or_premed(rec.primary_drug_key):
            clusters_map[rec.primary_drug_key].append(rec)
        else:
            clusters_map[f"__empty__{rec.nct_id}"].append(rec)

    clusters = list(clusters_map.items())
    rng.shuffle(clusters)

    active_target = max(1, round(area_target * 0.12)) if area_target >= 8 else 0
    resolved_target = area_target - active_target

    def _cluster_priority(item: tuple[str, list[TrialRecord]]) -> tuple[int, int, int, int, int]:
        key, grp = item
        is_named = not key.startswith("__empty__")
        phases = {r.phase for r in grp}
        has_prog = ("PHASE1" in phases and "PHASE2" in phases) or (
            "PHASE2" in phases and "PHASE3" in phases
        )
        has_p12 = any(r.phase in {"PHASE1", "PHASE2"} for r in grp)
        n_res = sum(r.overall_status in _RESOLVED_STATUSES for r in grp)
        res_ratio = n_res / len(grp)
        return (
            1 if (is_named and has_prog and res_ratio >= 0.70) else 0,
            1 if (is_named and has_prog and res_ratio >= 0.45) else 0,
            1 if (is_named and len(grp) >= 2 and has_p12 and res_ratio >= 0.70) else 0,
            1 if (is_named and res_ratio == 1.0 and has_p12) else 0,
            1 if (is_named and res_ratio >= 0.70) else 0,
        )

    clusters.sort(key=_cluster_priority, reverse=True)

    selected: list[TrialRecord] = []
    chosen_keys: set[str] = set()
    res_count = 0
    act_count = 0

    # Pass 1: select resolved & multi-phase progression clusters within both resolved/active caps
    for key, grp in clusters:
        if len(selected) >= area_target:
            break
        n_grp = len(grp)
        if len(selected) + n_grp > area_target:
            continue
        n_res = sum(r.overall_status in _RESOLVED_STATUSES for r in grp)
        n_act = n_grp - n_res
        if res_count + n_res <= resolved_target and act_count + n_act <= active_target:
            selected.extend(grp)
            chosen_keys.add(key)
            res_count += n_res
            act_count += n_act

    # Pass 2: fill the ~12% active/recruiting budget so right-censoring exclusion is exercised
    remaining_active = [(k, g) for k, g in clusters if k not in chosen_keys]
    remaining_active.sort(
        key=lambda item: (
            sum(
                r.overall_status not in _RESOLVED_STATUSES and r.phase in {"PHASE1", "PHASE2"}
                for r in item[1]
            ),
            sum(r.overall_status not in _RESOLVED_STATUSES for r in item[1]),
        ),
        reverse=True,
    )
    for key, grp in remaining_active:
        if act_count >= active_target or len(selected) >= area_target:
            break
        n_grp = len(grp)
        n_res = sum(r.overall_status in _RESOLVED_STATUSES for r in grp)
        n_act = n_grp - n_res
        if n_act == 0:
            continue
        if len(selected) + n_grp <= area_target and act_count + n_act <= active_target + 2:
            selected.extend(grp)
            chosen_keys.add(key)
            res_count += n_res
            act_count += n_act

    # Pass 3: top up any remaining capacity with unselected complete clusters
    for key, grp in clusters:
        if len(selected) >= area_target:
            break
        if key in chosen_keys:
            continue
        if len(selected) + len(grp) <= area_target:
            selected.extend(grp)
            chosen_keys.add(key)

    return selected


async def fetch_trials_async(limit: int = 400, seed: int = 42) -> list[TrialRecord]:
    """Fetch balanced Oncology & Cardiology Phase 1-3 interventional trials from CT.gov v2."""
    if limit <= 0:
        return []

    rng = random.Random(seed)
    semaphore = asyncio.Semaphore(4)
    onco_target = limit // 2
    cardio_target = limit - onco_target

    if limit <= 1000:
        candidate_pool = min(max(limit * 5, 2000), 3000)
        onco_pool_target = candidate_pool // 2
        cardio_pool_target = candidate_pool - onco_pool_target
        stop_on_parsed = False
    else:
        onco_pool_target = onco_target
        cardio_pool_target = cardio_target
        stop_on_parsed = True

    async with httpx.AsyncClient(timeout=30.0) as client:
        onco_records, cardio_records = await asyncio.gather(
            _fetch_area_studies(
                client,
                semaphore,
                "Oncology",
                ONCOLOGY_COND_QUERY,
                onco_pool_target,
                random.Random(rng.randint(0, 2**31 - 1)),
                stop_on_parsed_count=stop_on_parsed,
            ),
            _fetch_area_studies(
                client,
                semaphore,
                "Cardiology",
                CARDIOLOGY_COND_QUERY,
                cardio_pool_target,
                random.Random(rng.randint(0, 2**31 - 1)),
                stop_on_parsed_count=stop_on_parsed,
            ),
        )

    # Deduplicate cross-area NCT IDs deterministically while preserving area balance
    onco_ids = {r.nct_id for r in onco_records}
    cardio_records = [r for r in cardio_records if r.nct_id not in onco_ids]

    if limit > 1000:
        combined = onco_records[:onco_target] + cardio_records[:cardio_target]
        return combined[:limit]

    sampled_onco = _sample_complete_drug_clusters(
        onco_records, onco_target, random.Random(seed + 1)
    )
    sampled_cardio = _sample_complete_drug_clusters(
        cardio_records, cardio_target, random.Random(seed + 2)
    )

    combined = sampled_onco + sampled_cardio
    if len(combined) < limit:
        picked_ids = {r.nct_id for r in combined}
        leftovers = [r for r in onco_records + cardio_records if r.nct_id not in picked_ids]
        rng.shuffle(leftovers)
        combined.extend(leftovers[: limit - len(combined)])

    return combined[:limit]


def fetch_trials(limit: int = 400, seed: int = 42) -> list[TrialRecord]:
    """Synchronous wrapper around ``fetch_trials_async``."""
    return asyncio.run(fetch_trials_async(limit=limit, seed=seed))


__all__ = [
    "CARDIOLOGY_COND_QUERY",
    "CT_GOV_STUDIES_URL",
    "DEFAULT_FIELDS",
    "INTERVENTIONAL_STUDY_TERM",
    "ONCOLOGY_COND_QUERY",
    "fetch_trials",
    "fetch_trials_async",
    "parse_study_payload",
]
