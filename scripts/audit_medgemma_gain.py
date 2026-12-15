"""Live A/B quantitative gain audit for rt-plan-guardian: DICOM-Only Check vs MedGemma 2 Prescription-Intent & TG-263 Mapper.

Demonstrates two concrete gains impossible with pure DICOM-only rules:
  1. 10 realistic AAPM TG-275 prescription-vs-plan cases (6 high-RPN intent mismatches: wrong
     laterality L vs R, wrong Rx in cGy, wrong fraction count, wrong modality, missing ordered
     bolus, wrong site + 4 concordant controls) where DICOM-only `run_review()` catches 0/6
     because every DICOM plan is internally self-consistent.
  2. 14 real-world non-standard clinic ROI names mapped strictly onto an AAPM TG-263 closed list.

Usage:
    python scripts/audit_medgemma_gain.py --model medgemma2 --out reports/medgemma_gain_audit.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from rt_plan_guardian.config import load_ruleset
from rt_plan_guardian.engine import run_review
from rt_plan_guardian.loader import load_cases
from rt_plan_guardian.medgemma_assist import (
    OllamaMedGemmaClient,
    audit_plan_against_prescription_note,
    suggest_tg263_mappings_with_medgemma,
)
from rt_plan_guardian.models import Verdict
from rt_plan_guardian.synthetic import make_case

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medgemma2")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--out", default="reports/medgemma_gain_audit.json")
    args = ap.parse_args()

    client = OllamaMedGemmaClient(model=args.model, base_url=args.base_url)
    ruleset = load_ruleset(None)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as td:
        base_dir = Path(td) / "photon_base"
        make_case(technique="photon").write(base_dir)
        base_ctx = load_cases([base_dir]).cases[0]
        assert base_ctx.plan is not None
        base_rx = float(
            next(
                t.prescription_gy
                for t in base_ctx.declared_targets()
                if t.prescription_gy is not None
            )
        )
        base_fx = int(base_ctx.plan.FractionGroupSequence[0].NumberOfFractionsPlanned)

        # Every case uses an internally VALID DICOM plan; only the clinical MD note differs!
        rx_cases = [
            # 6 HIGH-RPN INTENT MISMATCHES (DICOM-only rules cannot see the MD note -> 0/6)
            {
                "id": "mismatch_laterality_R_vs_L",
                "plan_label": "BREAST_LEFT_IMRT",
                "expect_discrepant": True,
                "expect_field": "laterality",
                "note": f"Physician Rx: Definitive photon IMRT to the RIGHT breast, {int(base_rx * 100)} cGy in {base_fx} daily fractions, no bolus.",
            },
            {
                "id": "mismatch_dose_70_vs_base",
                "plan_label": "HN_LEFT_VMAT",
                "expect_discrepant": True,
                "expect_field": "total_dose_gy",
                "note": f"Treatment intent: Left head-and-neck photon VMAT to {int((base_rx + 10) * 100)} cGy over {base_fx} fractions, without bolus.",
            },
            {
                "id": "mismatch_fractions_25_vs_base",
                "plan_label": "PELVIS_IMRT",
                "expect_discrepant": True,
                "expect_field": "n_fractions",
                "note": f"MD Prescription: Pelvic photon IMRT {base_rx:g} Gy delivered in {max(5, base_fx - 5)} fractions, no bolus.",
            },
            {
                "id": "mismatch_modality_proton_vs_photon",
                "plan_label": "BASE_SKULL_PLAN",
                "expect_discrepant": True,
                "expect_field": "modality",
                "note": f"Prescribe pencil-beam scanning PROTON therapy (IMPT), total dose {base_rx:g} Gy(RBE) in {base_fx} fractions.",
            },
            {
                "id": "mismatch_bolus_ordered_but_missing",
                "plan_label": "CW_RIGHT_VMAT",
                "expect_discrepant": True,
                "expect_field": "bolus",
                "note": f"Post-mastectomy RIGHT chest wall photon VMAT: {int(base_rx * 100)} cGy in {base_fx} fx with 0.5 cm daily tissue-equivalent bolus required.",
            },
            {
                "id": "mismatch_laterality_L_vs_R_cgy",
                "plan_label": "LUNG_RIGHT_VMAT",
                "expect_discrepant": True,
                "expect_field": "laterality",
                "note": f"Definitive photon VMAT to LEFT upper lobe lung lesion: {int(base_rx * 100)} cGy / {base_fx} fx, no bolus.",
            },
            # 4 CLEAN CONCORDANT CONTROLS (must NOT trigger false alarms!)
            {
                "id": "control_concordant_left_cgy",
                "plan_label": "HN_LEFT_IMRT",
                "expect_discrepant": False,
                "expect_field": None,
                "note": f"Definitive photon IMRT to LEFT oropharynx: {int(base_rx * 100)} cGy in {base_fx} daily fractions, no bolus.",
            },
            {
                "id": "control_concordant_right_gy",
                "plan_label": "LUNG_RIGHT_VMAT",
                "expect_discrepant": False,
                "expect_field": None,
                "note": f"Right lung photon VMAT plan: total prescription {base_rx:g} Gy over {base_fx} fractions; no bolus.",
            },
            {
                "id": "control_concordant_midline",
                "plan_label": "PROSTATE_VMAT",
                "expect_discrepant": False,
                "expect_field": None,
                "note": f"Midline prostate photon VMAT: {base_rx:g} Gy in {base_fx} daily fractions.",
            },
            {
                "id": "control_concordant_prose",
                "plan_label": "BREAST_LEFT_IMRT",
                "expect_discrepant": False,
                "expect_field": None,
                "note": f"Adjuvant whole left breast photon radiotherapy delivering {int(base_rx * 100)} cGy across {base_fx} fractions without bolus.",
            },
        ]

        dicom_only_tp = mg_tp = mg_tn = mg_fp = mg_fn = mg_field_exact = 0
        rx_logs = []
        for rc in rx_cases:
            cdir = Path(td) / rc["id"]
            make_case(technique="photon").write(cdir)
            ctx = load_cases([cdir]).cases[0]
            assert ctx.plan is not None
            ctx.plan.RTPlanLabel = rc["plan_label"]

            # Baseline DICOM-only check
            rep = run_review(ctx, ruleset)
            dicom_flagged = rep.verdict == Verdict.FAIL
            if rc["expect_discrepant"] and dicom_flagged:
                dicom_only_tp += 1

            # MedGemma 2 intent audit
            aud = audit_plan_against_prescription_note(ctx, rc["note"], client=client)
            mg_flagged = aud.verdict == "DISCREPANT"
            if rc["expect_discrepant"]:
                if mg_flagged:
                    mg_tp += 1
                    if rc["expect_field"] in {d.field for d in aud.discrepancies}:
                        mg_field_exact += 1
                else:
                    mg_fn += 1
            else:
                if mg_flagged:
                    mg_fp += 1
                else:
                    mg_tn += 1
            rx_logs.append(
                {
                    "id": rc["id"],
                    "expect_discrepant": rc["expect_discrepant"],
                    "dicom_only_verdict": rep.verdict.value,
                    "medgemma2_verdict": aud.verdict,
                    "discrepancy_fields": [d.field for d in aud.discrepancies],
                    "extracted_intent": aud.to_dict()["intent"],
                }
            )

    # Part 2: TG-263 closed-vocabulary semantic ROI mapping benchmark (14 realistic clinic names)
    tg263_allowed = [
        "SpinalCord",
        "SpinalCord_PRV05",
        "Brainstem",
        "Parotid_L",
        "Parotid_R",
        "Submandibular_L",
        "Submandibular_R",
        "OpticNrv_L",
        "OpticNrv_R",
        "OpticChiasm",
        "Lung_L",
        "Lung_R",
        "Heart",
        "Esophagus",
        "Rectum",
        "Bladder",
        "Femur_Head_L",
        "Femur_Head_R",
        "Bone_Mandible",
        "Larynx",
    ]
    roi_gold = {
        "Lt_Parotid_new": "Parotid_L",
        "RtParotid_eval": "Parotid_R",
        "Cord_5mm_PRV": "SpinalCord_PRV05",
        "Cervical_Cord": "SpinalCord",
        "Brain_Stem_old": "Brainstem",
        "Left_Optic_Nerve": "OpticNrv_L",
        "R_OpticNerve": "OpticNrv_R",
        "Chiasm_opt": "OpticChiasm",
        "R_Lung_total": "Lung_R",
        "Lt_Lung_contour": "Lung_L",
        "Left_Submandib": "Submandibular_L",
        "Mandibular_Bone": "Bone_Mandible",
        "Rt_FemoralHead": "Femur_Head_R",
        "Oesophagus_tot": "Esophagus",
    }
    sugs = suggest_tg263_mappings_with_medgemma(list(roi_gold.keys()), tg263_allowed, client=client)
    roi_exact = sum(1 for s in sugs if s.suggested_tg263 == roi_gold[s.original_name])
    roi_in_vocab = sum(
        1 for s in sugs if s.suggested_tg263 is None or s.suggested_tg263 in tg263_allowed
    )

    total_pos = sum(1 for c in rx_cases if c["expect_discrepant"])
    total_neg = sum(1 for c in rx_cases if not c["expect_discrepant"])
    payload = {
        "model": args.model,
        "summary": {
            "dicom_only_intent_sensitivity_pct": round(100.0 * dicom_only_tp / total_pos, 1),
            "medgemma2_intent_sensitivity_pct": round(100.0 * mg_tp / total_pos, 1),
            "medgemma2_intent_specificity_pct": round(100.0 * mg_tn / total_neg, 1),
            "medgemma2_exact_field_catch": f"{mg_field_exact}/{total_pos}",
            "medgemma2_false_alarms": mg_fp,
            "tg263_baseline_exact_match": f"0/{len(roi_gold)}",
            "tg263_medgemma2_top1_accuracy_pct": round(100.0 * roi_exact / len(roi_gold), 1),
            "tg263_closed_vocab_compliance_pct": round(100.0 * roi_in_vocab / len(roi_gold), 1),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "rx_cases": rx_logs,
        "tg263_mappings": [
            {
                "original": s.original_name,
                "gold": roi_gold[s.original_name],
                "predicted": s.suggested_tg263,
                "correct": s.suggested_tg263 == roi_gold[s.original_name],
            }
            for s in sugs
        ],
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
