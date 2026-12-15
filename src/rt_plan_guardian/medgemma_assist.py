"""Local MedGemma 2 Prescription-Intent Cross-Checker & AAPM TG-263 ROI Semantic Mapper.

Closes two of AAPM TG-275's highest-RPN failure modes that pure DICOM-only plan checkers cannot
catch because the DICOM plan is internally self-consistent:
  1. `audit_plan_against_prescription_note(ctx, note_text)`:
     MedGemma 2 extracts the physician's unstructured prescription intent (total dose in Gy,
     fractions, radiation modality, laterality L/R, anatomical site, bolus intent), and then
     deterministic code verifies that intent against the DICOM `RTPLAN` / `RTSTRUCT`.
  2. `suggest_tg263_mappings_with_medgemma(roi_names, allowed_names)`:
     Maps non-conforming clinic ROI names (flagged by `STRUCT-006`) strictly onto verified names
     inside `allowed_names` (zero invented names allowed), always flagging `needs_human_review=True`.

NOT A MEDICAL DEVICE. For physics QA decision support and academic research only.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .context import PlanContext
from .plan_model import brachy_setups
from .rules.base import treatment_beams

ChatFn = Callable[[str, str], str]

_JSON_BLOCK = re.compile(r"\{[\s\S]*\}")
_THOUGHT_BLOCK = re.compile(r"<(?:thought|think)>[\s\S]*?</(?:thought|think)>", re.IGNORECASE)


def _parse_json_object(raw: str) -> dict[str, Any]:
    cleaned = _THOUGHT_BLOCK.sub("", raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


class OllamaMedGemmaClient:
    """Zero-dependency stdlib HTTP client for local Ollama MedGemma 2."""

    def __init__(
        self,
        model: str = "medgemma2",
        base_url: str = "http://127.0.0.1:11434",
        *,
        timeout: float = 90.0,
        think: bool = False,
        chat_fn: ChatFn | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.think = think
        self._chat_fn = chat_fn

    def chat_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if self._chat_fn is not None:
            return _parse_json_object(self._chat_fn(system_prompt, user_prompt))

        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "think": self.think,
            "options": {"temperature": 0.0, "num_predict": 2048},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"MedGemma 2 local Ollama request failed ({self.base_url}, model={self.model!r}): {exc}"
            ) from exc
        content = str((data.get("message") or {}).get("content") or "")
        return _parse_json_object(content)


@dataclass(frozen=True)
class PrescriptionIntent:
    """Structured clinical prescription intent extracted from a radiation oncology MD note."""

    total_dose_gy: float | None
    n_fractions: int | None
    modality: str | None  # "PHOTON" | "ELECTRON" | "PROTON" | "ION" | "BRACHY" | None
    laterality: str | None  # "LEFT" | "RIGHT" | "BILATERAL" | "MIDLINE" | None
    target_site: str | None
    bolus_expected: bool | None
    verbatim_quote: str = ""


@dataclass(frozen=True)
class IntentDiscrepancy:
    """One deterministic discrepancy between MD clinical intent and the DICOM RTPLAN/RTSTRUCT."""

    field: str
    severity: str  # "ERROR" | "WARNING"
    expected_from_note: Any
    observed_in_dicom: Any
    explanation: str


@dataclass(frozen=True)
class PrescriptionIntentAudit:
    """Complete auditable result of cross-checking a DICOM plan against a physician prescription note."""

    case_id: str
    intent: PrescriptionIntent
    discrepancies: list[IntentDiscrepancy] = field(default_factory=list)
    verdict: str = "CONCORDANT"  # "CONCORDANT" | "DISCREPANT" | "INCOMPLETE_NOTE"

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "verdict": self.verdict,
            "intent": {
                "total_dose_gy": self.intent.total_dose_gy,
                "n_fractions": self.intent.n_fractions,
                "modality": self.intent.modality,
                "laterality": self.intent.laterality,
                "target_site": self.intent.target_site,
                "bolus_expected": self.intent.bolus_expected,
                "verbatim_quote": self.intent.verbatim_quote,
            },
            "discrepancies": [
                {
                    "field": d.field,
                    "severity": d.severity,
                    "expected_from_note": d.expected_from_note,
                    "observed_in_dicom": d.observed_in_dicom,
                    "explanation": d.explanation,
                }
                for d in self.discrepancies
            ],
        }


_RX_INTENT_SYSTEM = (
    "You are a radiation oncology clinical physics QA abstractor. Given a physician's prescription "
    "or treatment-intent note, extract structured intent into STRICT JSON.\n"
    "RULES:\n"
    "1. Convert total dose to Gy (100 cGy = 1.0 Gy; e.g., 5000 cGy -> 50.0, 7000 cGy -> 70.0).\n"
    "2. `modality` must be one of: 'PHOTON', 'ELECTRON', 'PROTON', 'ION', 'BRACHY', or null.\n"
    "   (IMRT, VMAT, 3D-CRT, SBRT, SRS, X-ray, MV -> 'PHOTON'; MeV electron -> 'ELECTRON'; "
    "    proton/PBS/IMPT -> 'PROTON'; HDR/LDR/brachy -> 'BRACHY').\n"
    "3. `laterality` must be 'LEFT', 'RIGHT', 'BILATERAL', 'MIDLINE', or null.\n"
    "4. `bolus_expected`: true if bolus IS ordered/required, false if explicitly NOT ordered/no bolus, "
    "   or null if bolus is not mentioned.\n"
    "5. Use null for any field not clearly stated. NEVER invent values.\n"
    "Return ONLY valid JSON:\n"
    '{"total_dose_gy": float|null, "n_fractions": int|null, '
    '"modality": "PHOTON"|"ELECTRON"|"PROTON"|"ION"|"BRACHY"|null, '
    '"laterality": "LEFT"|"RIGHT"|"BILATERAL"|"MIDLINE"|null, '
    '"target_site": str|null, "bolus_expected": bool|null, "verbatim_quote": str}'
)


def extract_prescription_intent_with_medgemma(
    note_text: str,
    *,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
) -> PrescriptionIntent:
    """Extract structured clinical prescription intent from a free-text MD note via MedGemma 2."""
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    d = mg.chat_json(_RX_INTENT_SYSTEM, f"Physician prescription note:\n{note_text}")

    raw_dose = d.get("total_dose_gy")
    dose_gy: float | None = None
    if raw_dose is not None:
        try:
            dose_gy = float(raw_dose)
            if dose_gy > 300.0:
                dose_gy /= 100.0
        except (TypeError, ValueError):
            dose_gy = None

    raw_fx = d.get("n_fractions")
    n_fx: int | None = None
    if raw_fx is not None:
        try:
            n_fx = round(float(raw_fx))
        except (TypeError, ValueError):
            n_fx = None

    raw_mod = str(d.get("modality") or "").strip().upper()
    modality = raw_mod if raw_mod in {"PHOTON", "ELECTRON", "PROTON", "ION", "BRACHY"} else None

    raw_lat = str(d.get("laterality") or "").strip().upper()
    laterality = raw_lat if raw_lat in {"LEFT", "RIGHT", "BILATERAL", "MIDLINE"} else None

    raw_bolus = d.get("bolus_expected")
    bolus_expected = raw_bolus if isinstance(raw_bolus, bool) else None

    target_site = str(d.get("target_site") or "").strip() or None
    quote = str(d.get("verbatim_quote") or "").strip()

    return PrescriptionIntent(
        total_dose_gy=dose_gy,
        n_fractions=n_fx,
        modality=modality,
        laterality=laterality,
        target_site=target_site,
        bolus_expected=bolus_expected,
        verbatim_quote=quote,
    )


def _infer_dicom_laterality(ctx: PlanContext) -> str | None:
    """Deterministically infer plan laterality from RTPlanLabel, target labels, and PTV/CTV/GTV ROI names."""
    tokens: list[str] = []
    plan = ctx.get("rtplan")
    if plan is not None:
        tokens.append(str(plan.get("RTPlanLabel", "") or ""))
        tokens.append(str(plan.get("RTPlanName", "") or ""))
        for t in ctx.declared_targets():
            tokens.append(t.label)
    for roi in ctx.rois.values():
        if re.search(r"\b(?:ptv|ctv|gtv|breast|chestwall|lung|parotid|hip|eye)\b", roi.name, re.I):
            tokens.append(roi.name)

    has_left = False
    has_right = False
    for tok in tokens:
        if re.search(r"(?:^|[_\-\s])(?:left|lt|l)(?:$|[_\-\s\d])", tok, re.I):
            has_left = True
        if re.search(r"(?:^|[_\-\s])(?:right|rt|r)(?:$|[_\-\s\d])", tok, re.I):
            has_right = True
    if has_left and has_right:
        return "BILATERAL"
    if has_left:
        return "LEFT"
    if has_right:
        return "RIGHT"
    return None


def _plan_has_bolus(ctx: PlanContext) -> bool:
    plan = ctx.get("rtplan")
    if plan is not None:
        for beam in treatment_beams(plan):
            if int(beam.get("NumberOfBoli", 0) or 0) > 0:
                return True
            if list(beam.get("ReferencedBolusSequence", [])):
                return True
    return any("bolus" in roi.name.lower() for roi in ctx.rois.values())


def audit_plan_against_prescription_note(
    ctx: PlanContext,
    note_text: str,
    *,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
    dose_tol_gy: float = 0.25,
) -> PrescriptionIntentAudit:
    """Deterministically verify a DICOM RTPLAN/RTSTRUCT against an MD clinical prescription note."""
    intent = extract_prescription_intent_with_medgemma(
        note_text, client=client, model=model, base_url=base_url
    )
    discs: list[IntentDiscrepancy] = []

    plan = ctx.get("rtplan")
    if plan is None:
        return PrescriptionIntentAudit(
            case_id=ctx.case_id,
            intent=intent,
            discrepancies=[
                IntentDiscrepancy(
                    field="rtplan",
                    severity="ERROR",
                    expected_from_note="RTPLAN present",
                    observed_in_dicom="missing",
                    explanation="Cannot verify prescription intent without an RTPLAN file.",
                )
            ],
            verdict="DISCREPANT",
        )

    # 1. Total prescription dose check
    targets = [t for t in ctx.declared_targets() if t.prescription_gy is not None]
    dicom_doses = sorted(
        {round(float(t.prescription_gy), 3) for t in targets if t.prescription_gy is not None}
    )
    if (
        intent.total_dose_gy is not None
        and dicom_doses
        and all(abs(d - intent.total_dose_gy) > dose_tol_gy for d in dicom_doses)
    ):
        discs.append(
            IntentDiscrepancy(
                field="total_dose_gy",
                severity="ERROR",
                expected_from_note=intent.total_dose_gy,
                observed_in_dicom=dicom_doses,
                explanation=(
                    f"Physician note prescribes {intent.total_dose_gy:g} Gy, but DICOM RTPLAN "
                    f"TargetPrescriptionDose is {dicom_doses} Gy."
                ),
            )
        )

    # 2. Fraction count check
    fgs = list(plan.get("FractionGroupSequence", []))
    dicom_fx = sorted(
        {
            int(fg.NumberOfFractionsPlanned)
            for fg in fgs
            if fg.get("NumberOfFractionsPlanned") is not None
        }
    )
    if intent.n_fractions is not None and dicom_fx and intent.n_fractions not in dicom_fx:
        discs.append(
            IntentDiscrepancy(
                field="n_fractions",
                severity="ERROR",
                expected_from_note=intent.n_fractions,
                observed_in_dicom=dicom_fx,
                explanation=(
                    f"Physician note orders {intent.n_fractions} fractions, but DICOM RTPLAN "
                    f"FractionGroupSequence plans {dicom_fx} fractions."
                ),
            )
        )

    # 3. Modality check
    beams = treatment_beams(plan)
    setups = brachy_setups(plan)
    dicom_mods: set[str] = set()
    for b in beams:
        rad = str(b.get("RadiationType", "") or "").upper()
        if rad:
            dicom_mods.add(rad)
    if setups:
        dicom_mods.add("BRACHY")
    if intent.modality is not None and dicom_mods and intent.modality not in dicom_mods:
        discs.append(
            IntentDiscrepancy(
                field="modality",
                severity="ERROR",
                expected_from_note=intent.modality,
                observed_in_dicom=sorted(dicom_mods),
                explanation=(
                    f"Physician note orders {intent.modality}, but DICOM RTPLAN beams use "
                    f"{sorted(dicom_mods)}."
                ),
            )
        )

    # 4. Laterality check (AAPM TG-275 highest-RPN wrong-side error!)
    dicom_lat = _infer_dicom_laterality(ctx)
    if (
        intent.laterality in {"LEFT", "RIGHT"}
        and dicom_lat in {"LEFT", "RIGHT"}
        and intent.laterality != dicom_lat
    ):
        discs.append(
            IntentDiscrepancy(
                field="laterality",
                severity="ERROR",
                expected_from_note=intent.laterality,
                observed_in_dicom=dicom_lat,
                explanation=(
                    f"CRITICAL LATERALITY MISMATCH: Physician note specifies {intent.laterality}, "
                    f"but DICOM plan/target labels indicate {dicom_lat}."
                ),
            )
        )

    # 5. Bolus check
    if intent.bolus_expected is not None:
        has_bolus = _plan_has_bolus(ctx)
        if intent.bolus_expected != has_bolus:
            discs.append(
                IntentDiscrepancy(
                    field="bolus",
                    severity="ERROR" if intent.bolus_expected else "WARNING",
                    expected_from_note=intent.bolus_expected,
                    observed_in_dicom=has_bolus,
                    explanation=(
                        "Physician note orders bolus, but no bolus is referenced in RTPLAN/RTSTRUCT."
                        if intent.bolus_expected
                        else "Physician note explicitly states no bolus, but bolus is present in RTPLAN/RTSTRUCT."
                    ),
                )
            )

    if intent.total_dose_gy is None and intent.n_fractions is None and intent.laterality is None:
        verdict = "INCOMPLETE_NOTE"
    elif discs:
        verdict = "DISCREPANT"
    else:
        verdict = "CONCORDANT"
    return PrescriptionIntentAudit(
        case_id=ctx.case_id,
        intent=intent,
        discrepancies=discs,
        verdict=verdict,
    )


@dataclass(frozen=True)
class ROIMappingSuggestion:
    """One MedGemma 2 TG-263 ROI mapping suggestion constrained strictly to the supplied nomenclature list."""

    original_name: str
    suggested_tg263: str | None
    confidence: float
    rationale: str
    needs_human_review: bool = True


_TG263_MAP_SYSTEM = (
    "You are an AAPM TG-263 radiotherapy structure-naming specialist. Given a list of non-standard "
    "clinic ROI names and a closed list of ALLOWED TG-263 names, map each non-standard ROI to the "
    "single best matching name from ALLOWED_NAMES (or null if no safe anatomical match exists).\n"
    "CRITICAL RULES:\n"
    "1. Every `suggested_tg263` MUST appear verbatim in ALLOWED_NAMES (never invent a name).\n"
    "2. Respect laterality strictly: Left/Lt/L -> `_L`, Right/Rt/R -> `_R`. NEVER flip Left and Right!\n"
    "3. Return ONLY valid JSON: "
    '{"mappings": [{"original": str, "suggested_tg263": str|null, "confidence": float, "rationale": str}]}'
)


def suggest_tg263_mappings_with_medgemma(
    roi_names: Sequence[str],
    allowed_names: Sequence[str],
    *,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
) -> list[ROIMappingSuggestion]:
    """Suggest verified AAPM TG-263 mappings for non-conforming ROI names using local MedGemma 2."""
    allowed_list = list(dict.fromkeys(str(n).strip() for n in allowed_names if str(n).strip()))
    allowed_exact = {n: n for n in allowed_list}
    allowed_fold = {n.casefold(): n for n in allowed_list}

    non_conforming = [r for r in roi_names if r not in allowed_exact]
    if not non_conforming or not allowed_list:
        return []

    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    by_orig: dict[str, dict[str, Any]] = {}
    # Chunk into batches of 8 ROIs so large structure sets never exceed output token limits.
    batch_size = 8
    for i in range(0, len(non_conforming), batch_size):
        batch = non_conforming[i : i + batch_size]
        user_prompt = (
            f"NON_CONFORMING_ROIS: {json.dumps(batch)}\n\nALLOWED_NAMES: {json.dumps(allowed_list)}"
        )
        raw = mg.chat_json(_TG263_MAP_SYSTEM, user_prompt)
        for item in raw.get("mappings") or []:
            if isinstance(item, dict) and item.get("original"):
                by_orig[str(item["original"])] = item

    suggestions: list[ROIMappingSuggestion] = []
    for roi in non_conforming:
        item = by_orig.get(roi) or {}
        cand = str(item.get("suggested_tg263") or "").strip()
        # Mechanical closed-vocabulary guardrail: reject any invented name not in allowed_names!
        verified = allowed_exact.get(cand) or allowed_fold.get(cand.casefold())
        try:
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0
        suggestions.append(
            ROIMappingSuggestion(
                original_name=roi,
                suggested_tg263=verified,
                confidence=conf if verified else 0.0,
                rationale=str(
                    item.get("rationale")
                    or ("No valid match in allowed list." if not verified else "")
                ).strip(),
                needs_human_review=True,
            )
        )
    return suggestions
