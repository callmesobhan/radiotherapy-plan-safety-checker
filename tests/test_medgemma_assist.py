"""Offline unit tests for rt-plan-guardian MedGemma 2 prescription-intent audit & TG-263 ROI mapper."""

from __future__ import annotations

import json
from pathlib import Path

from rt_plan_guardian.loader import load_cases
from rt_plan_guardian.medgemma_assist import (
    OllamaMedGemmaClient,
    audit_plan_against_prescription_note,
    suggest_tg263_mappings_with_medgemma,
)
from rt_plan_guardian.synthetic import make_case


def test_rx_intent_audit_catches_laterality_dose_and_fraction_mismatches(tmp_path: Path) -> None:
    case_dir = tmp_path / "photon_case"
    make_case(technique="photon").write(case_dir)
    ctx = load_cases([case_dir]).cases[0]
    assert ctx.plan is not None
    # Give the synthetic plan an explicit Left laterality label
    ctx.plan.RTPlanLabel = "HN_LEFT_IMRT"

    # 1. Concordant physician note -> CONCORDANT (synthetic photon plan is 60 Gy / 30 fx PHOTON)
    rx_targets = [t for t in ctx.declared_targets() if t.prescription_gy is not None]
    rx_gy = float(rx_targets[0].prescription_gy)  # type: ignore[arg-type]
    n_fx = int(ctx.plan.FractionGroupSequence[0].NumberOfFractionsPlanned)

    def concordant_chat(_s: str, _u: str) -> str:
        return json.dumps(
            {
                "total_dose_gy": rx_gy,
                "n_fractions": n_fx,
                "modality": "PHOTON",
                "laterality": "LEFT",
                "target_site": "head and neck",
                "bolus_expected": False,
                "verbatim_quote": f"Left H&N {rx_gy} Gy / {n_fx} fx photon IMRT, no bolus",
            }
        )

    ok_audit = audit_plan_against_prescription_note(
        ctx, "concordant", client=OllamaMedGemmaClient(chat_fn=concordant_chat)
    )
    assert ok_audit.verdict == "CONCORDANT"
    assert ok_audit.discrepancies == []

    # 2. Discrepant note: RIGHT side, wrong dose (+10 Gy), wrong fx, PROTON modality, bolus ordered!
    def discrepant_chat(_s: str, _u: str) -> str:
        return json.dumps(
            {
                "total_dose_gy": rx_gy + 10.0,
                "n_fractions": n_fx + 5,
                "modality": "PROTON",
                "laterality": "RIGHT",
                "target_site": "right parotid",
                "bolus_expected": True,
                "verbatim_quote": "Right parotid proton plan with 0.5 cm bolus",
            }
        )

    bad_audit = audit_plan_against_prescription_note(
        ctx, "discrepant", client=OllamaMedGemmaClient(chat_fn=discrepant_chat)
    )
    assert bad_audit.verdict == "DISCREPANT"
    fields = {d.field for d in bad_audit.discrepancies}
    assert {"total_dose_gy", "n_fractions", "modality", "laterality", "bolus"} <= fields


def test_tg263_mapper_enforces_closed_vocabulary_and_human_review_flag() -> None:
    allowed = ["SpinalCord", "Brainstem", "Parotid_L", "Parotid_R", "Lung_R", "OpticChiasm"]
    non_std = ["Lt_Parotid_new", "R_Lung_eval", "Hallucinated_Organ", "SpinalCord"]

    def fake_map(_s: str, _u: str) -> str:
        return json.dumps(
            {
                "mappings": [
                    {
                        "original": "Lt_Parotid_new",
                        "suggested_tg263": "Parotid_L",
                        "confidence": 0.96,
                        "rationale": "Left parotid",
                    },
                    {
                        "original": "R_Lung_eval",
                        "suggested_tg263": "Lung_R",
                        "confidence": 0.94,
                        "rationale": "Right lung",
                    },
                    # Model invents a name NOT in allowed list -> MUST be rejected to None!
                    {
                        "original": "Hallucinated_Organ",
                        "suggested_tg263": "FakeOrgan_X",
                        "confidence": 0.88,
                        "rationale": "invented",
                    },
                ]
            }
        )

    sugs = suggest_tg263_mappings_with_medgemma(
        non_std, allowed, client=OllamaMedGemmaClient(chat_fn=fake_map)
    )
    by_orig = {s.original_name: s for s in sugs}
    assert "SpinalCord" not in by_orig  # already valid
    assert by_orig["Lt_Parotid_new"].suggested_tg263 == "Parotid_L"
    assert by_orig["R_Lung_eval"].suggested_tg263 == "Lung_R"
    assert by_orig["Hallucinated_Organ"].suggested_tg263 is None
    assert all(s.needs_human_review is True for s in sugs)
