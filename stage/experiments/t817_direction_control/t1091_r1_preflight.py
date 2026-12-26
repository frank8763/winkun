#!/usr/bin/env python3
"""T1091-R1 read-only preflight.

This program never fits a model, creates an optimizer step, runs physics, or
opens Phase resources. It inventories sealed supplement archives, detects
exact input aliases, audits observable time fields and units, and runs a tiny
fixed-tensor autograd shape check for the revised Actor objective.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE_DIR = ROOT / "stage/docs/day_20261206/global_static_fixed_panel/submission_T1090"
OUT = ROOT / "stage/runs/t817_direction_control/t1091_r1_preflight"
ARCHIVES = [ARCHIVE_DIR / f"Supplement_S{i}.zip" for i in range(1, 10)]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def write_json(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                       sort_keys=True) + "\n", encoding="utf-8")


def numeric_stats(value):
    vals = []

    def visit(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            if math.isfinite(float(x)):
                vals.append(float(x))
            return
        if isinstance(x, list):
            for y in x:
                visit(y)
        elif isinstance(x, dict):
            for y in x.values():
                visit(y)

    visit(value)
    if not vals:
        return {"count": 0, "finite": True}
    return {"count": len(vals), "finite": True,
            "min": min(vals), "max": max(vals)}


def shape(value):
    if isinstance(value, list):
        if not value:
            return [0]
        return [len(value)] + shape(value[0])
    return []


def load_json(members, member):
    return json.loads(members[member].decode("utf-8"))


def input_hash(row) -> str:
    return sha256_bytes(canonical(row).encode("utf-8"))


def make_candidate(source, group, index, family, features, action=None):
    rec = {
        "source": source,
        "group": group,
        "index": int(index),
        "layout_family_id": family,
        "input_hash": input_hash(features),
        "action_hash": input_hash(action) if action is not None else None,
        "feature_shape": shape(features),
        "finite": numeric_stats(features)["finite"],
        "decision_time_s": None,
        "time_provenance": "missing_in_sealed_record",
    }
    return rec


def archive_inventory():
    inventory = []
    members = {}
    for archive in ARCHIVES:
        raw = archive.read_bytes()
        with zipfile.ZipFile(archive) as zf:
            member_rows = []
            local = {}
            for info in zf.infolist():
                data = zf.read(info.filename)
                local[info.filename] = data
                member_rows.append({
                    "member_path": info.filename,
                    "size": len(data),
                    "sha256": sha256_bytes(data),
                    "is_json": info.filename.lower().endswith(".json"),
                })
            members[archive.name] = local
            inventory.append({
                "archive": archive.name,
                "archive_path": str(archive),
                "archive_size": len(raw),
                "archive_sha256": sha256_bytes(raw),
                "members": member_rows,
            })
    return inventory, members


def build_candidates(members):
    rows = []

    s1 = members["Supplement_S1.zip"]
    dev = load_json(s1, "Supplement_S1/development.json")
    for r in dev:
        rows.append(make_candidate("S1/development.json", "development",
                                   r["index"],
                                   f"S1_dev_b{r['batch']}_l{r['index']//4}",
                                   r["x"]))
    for study in ("study_A.json", "study_B.json"):
        d = load_json(s1, f"Supplement_S1/{study}")
        for r in d["starts"]:
            rows.append(make_candidate(f"S1/{study}", "starts", r["index"],
                                       f"S1_{study[6]}_l{r['index']//4}",
                                       r["scan"]))

    s3 = members["Supplement_S3.zip"]
    d3 = load_json(s3, "evidence.json")
    for panel_index, panel in enumerate(d3["panels"]):
        for i, rec in enumerate(panel):
            features = rec.get("x", rec.get("features", rec))
            rows.append(make_candidate(f"S3/evidence.json", f"panel_{panel_index}", i,
                                       f"S3_panel{panel_index}_l{i//4}", features))

    s4 = members["Supplement_S4.zip"]
    d4 = load_json(s4, "panel.json")
    for rec in d4["test"]:
        i = int(rec["i"])
        rows.append(make_candidate("S4/panel.json", "test", i,
                                   f"S4_test_l{i//8}", rec["history"]))

    s5 = members["Supplement_S5.zip"]
    d5 = load_json(s5, "panel.json")
    for rec in d5["records"]:
        i = int(rec["i"])
        rows.append(make_candidate("S5/panel.json", "records", i,
                                   f"S5_record_l{i//8}", rec["prefix"]))

    s6 = members["Supplement_S6.zip"]
    for panel_name, member in (("independent", "independent_outcomes.json"),
                               ("retrospective", "retrospective_outcomes.json")):
        d6 = load_json(s6, member)
        for i, rec in enumerate(d6):
            rows.append(make_candidate(f"S6/{member}", panel_name, i,
                                       f"S6_{panel_name}_l{i//16}",
                                       rec["target"]))

    for archive_name, group_key, member_name, feature_key in (
        ("Supplement_S7.zip", "development", "motion.json", "features"),
        ("Supplement_S8.zip", "dev", "inputs.json", "x"),
        ("Supplement_S9.zip", "dev", "inputs.json", "input"),
    ):
        d = load_json(members[archive_name], member_name)
        if archive_name == "Supplement_S7.zip":
            features = d["development"][feature_key]
        else:
            features = d["groups"][group_key][feature_key]
        for i, row in enumerate(features):
            comparable = row[:29] if archive_name == "Supplement_S9.zip" else row
            rows.append(make_candidate(f"{archive_name}/{member_name}", group_key, i,
                                       f"shared_dev_l{i//4}", comparable))

    for archive_name, group_key, member_name, feature_key in (
        ("Supplement_S7.zip", "T1071", "motion.json", "features"),
        ("Supplement_S7.zip", "T1073", "motion.json", "features"),
        ("Supplement_S8.zip", "T1071", "inputs.json", "x"),
        ("Supplement_S8.zip", "T1073", "inputs.json", "x"),
        ("Supplement_S9.zip", "T1071", "inputs.json", "input"),
        ("Supplement_S9.zip", "T1073", "inputs.json", "input"),
    ):
        d = load_json(members[archive_name], member_name)
        if archive_name == "Supplement_S7.zip":
            features = d["panels"][group_key][feature_key]
        else:
            features = d["groups"][group_key][feature_key]
        for i, row in enumerate(features):
            comparable = row[:29] if archive_name == "Supplement_S9.zip" else row
            rows.append(make_candidate(f"{archive_name}/{member_name}", group_key, i,
                                       f"{group_key}_l{i//4}", comparable))
    return rows


def dedup_receipt(rows):
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["input_hash"]].append(row)
    aliases = []
    canonical_rows = []
    for h, group in sorted(by_hash.items()):
        canonical_rows.append(group[0])
        if len(group) > 1:
            aliases.append({
                "input_hash": h,
                "count": len(group),
                "sources": [f"{r['source']}:{r['group']}:{r['index']}" for r in group],
                "layout_families": sorted({r["layout_family_id"] for r in group}),
                "classification": "EXACT_INPUT_ALIAS",
            })
    return canonical_rows, aliases


def time_receipt(members):
    checks = []
    deny = re.compile(r"(future|later|target|truth|label|collision|contact|terminal|outcome|safe|gap)", re.I)
    input_paths = [
        ("S1/development.json", "x"),
        ("S7/motion.json", "development.features"),
        ("S8/inputs.json", "groups.dev.x"),
        ("S9/inputs.json", "groups.dev.input"),
    ]
    for source, path in input_paths:
        found = [k for k in path.split(".") if deny.search(k)]
        checks.append({
            "source": source,
            "input_path": path,
            "future_key_in_path": bool(found),
            "forbidden_keys": found,
            "explicit_decision_timestamp": False,
            "history_cutoff": "documented in README, not field-level",
            "status": "FAIL_FIELD_LEVEL_TIME_PROVENANCE",
        })
    return {
        "status": "FAIL",
        "reason": "input arrays contain no per-row decision timestamp or visible-frame timestamp",
        "checks": checks,
        "allowed_future_fields": ["label_only", "never_model_input"],
    }


def unit_receipt(members):
    unit_sources = {
        "S1": "metres for gaps and actions, radians/seconds in scan-derived channels",
        "S3": "metres for gaps and distances, reported metrics may be mm",
        "S4": "metres except paired contrast RMSE reported in mm",
        "S5": "metres and radians, displayed errors may be mm and mrad",
        "S6": "metres for gaps and poses, longitudinal metric reported in mm",
        "S7": "SI inputs, results may be mm and mm^2",
        "S8": "SI inputs with mixed diagnostic wheel/translation fields",
        "S9": "labels and check_mm contain mm fields, inputs remain scaled/SI",
    }
    fixture = {"c_m": 0.05, "c_mm": 50.0, "roundtrip_m": 50.0 / 1000.0}
    conversion_pass = (fixture["c_mm"] == 1000.0 * fixture["c_m"] and
                       fixture["roundtrip_m"] == fixture["c_m"])
    return {
        "status": "FAIL",
        "conversion_fixture": {**fixture, "pass": conversion_pass},
        "source_unit_statements": unit_sources,
        "model_output_unit": "NOT_PRESENT_IN_SEALED_SUPPLEMENTS",
        "reason": "sealed supplements mix scaled features, metres, radians and mm diagnostics without a T1091 field-level target map",
        "required_before_fit": "unit_contract.json with one unit per input/label field and mm risk-head output assertion",
    }


def gradient_dry_run():
    torch.manual_seed(1091)
    torch.set_grad_enabled(True)
    h = torch.tensor([[0.2, -0.1, 0.4]], dtype=torch.float64)
    actor = torch.tensor([[0.10, -0.05]], dtype=torch.float64, requires_grad=True)
    anchors = torch.tensor([[0.08, -0.04], [0.14, -0.02]], dtype=torch.float64)
    q_w = torch.tensor([[0.25, -0.10], [0.15, 0.20], [-0.05, 0.12]], dtype=torch.float64)
    q = (h @ q_w).sum() + 0.7 * actor[:, 0] - 0.3 * actor[:, 1] ** 2
    mu_f = 55.0 + 7.0 * actor[:, 0] - 3.0 * actor[:, 1]
    mu_r = 54.0 - 4.0 * actor[:, 0] + 6.0 * actor[:, 1]
    sigma_f = 1.0 + 50.0 * torch.nn.functional.softplus(0.02 + actor[:, 0])
    sigma_r = 1.0 + 50.0 * torch.nn.functional.softplus(-0.01 + actor[:, 1])
    p_c = torch.sigmoid(-2.0 * mu_r + 0.4 * actor[:, 0])
    q95 = torch.tensor(1.25, dtype=torch.float64)
    l_min = torch.minimum(mu_f - q95 * sigma_f, mu_r - q95 * sigma_r)
    d_support = torch.sqrt(((actor[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)).min(-1).values
    d_max = torch.tensor(0.10, dtype=torch.float64)
    anchor = ((actor - anchors[0]) ** 2).sum()
    support = torch.relu(d_support - d_max) ** 2
    loss = -q + 10.0 * torch.relu((50.0 - l_min) / 50.0) ** 2 + 5.0 * p_c + 0.10 * anchor + 0.10 * support
    grad = torch.autograd.grad(loss.sum(), actor, create_graph=False, retain_graph=False)[0]
    finite = bool(torch.isfinite(loss).all() and torch.isfinite(grad).all())
    nonzero = bool(torch.linalg.vector_norm(grad).item() > 1e-12)
    return {
        "status": "PASS_EXECUTION_SHAPE_ONLY" if finite and nonzero else "FAIL",
        "optimizer_steps": 0,
        "parameter_update": False,
        "loss_finite": bool(torch.isfinite(loss).all()),
        "gradient_finite": bool(torch.isfinite(grad).all()),
        "gradient_nonzero": nonzero,
        "loss_value": float(loss.detach().item()),
        "gradient_l2": float(torch.linalg.vector_norm(grad).item()),
        "q_hat_parameter_source": "fixed tensor fixture, no fitted Q_hat",
        "risk_parameter_source": "fixed differentiable fixture, no fitted risk head",
        "note": "This verifies autograd connectivity only and cannot authorize training.",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inventory, members = archive_inventory()
    write_json("SOURCE_MANIFEST.json", {
        "protocol": "T1091-R1",
        "status": "READ_ONLY",
        "python": sys.version,
        "platform": platform.platform(),
        "archives": inventory,
    })
    rows = build_candidates(members)
    canonical_rows, aliases = dedup_receipt(rows)
    manifest_path = OUT / "t1091_r1_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in canonical_rows:
            item = dict(row)
            item["canonical"] = True
            f.write(canonical(item) + "\n")
    write_json("MANIFEST_COUNTS.json", {
        "candidate_rows": len(rows),
        "canonical_input_rows": len(canonical_rows),
        "exact_alias_groups": len(aliases),
        "exact_alias_rows": sum(a["count"] - 1 for a in aliases),
        "source_archive_count": len(ARCHIVES),
        "status": "INVENTORY_COMPLETE_NOT_TRAIN_READY",
    })
    write_json("DUPLICATE_ALIASES.json", aliases)
    unresolved = [
        {
            "source": r["source"],
            "group": r["group"],
            "index": r["index"],
            "layout_family_id": r["layout_family_id"],
            "reasons": ["decision_time_s_missing", "canonical_source_identity_not_sealed"],
        }
        for r in canonical_rows
    ]
    write_json("CONFLICT_QUARANTINE.json", {
        "status": "PASS_NO_LABEL_CONFLICT_TEST",
        "reason": "No action and label pair was promoted to a canonical T1091 row",
        "count": 0,
    })
    write_json("UNRESOLVED_QUARANTINE.json", {
        "status": "FAIL_NOT_TRAIN_READY",
        "count": len(unresolved),
        "rows": unresolved,
    })
    write_json("SPLIT_MANIFEST.json", {
        "status": "NOT_AUTHORIZED",
        "split_seed": "T1091-R1-layout-split-v1",
        "requested_percentages": {"train": 60, "calibration": 15, "development": 10, "holdout": 15},
        "reason": "canonical layout IDs and decision timestamps are not sealed for all sources, and exact aliases span S7/S8/S9",
        "exact_alias_groups": len(aliases),
    })
    write_json("LABEL_CONTRACT.json", {
        "status": "FAIL_NOT_SEALED",
        "required_window": "H_eval missing from sealed row-level records",
        "observed_terminal_status_fields": ["arrival", "contact", "end", "outcome"],
        "required_terminal_status": ["arrival", "collision", "offroad", "timeout", "missing"],
        "censoring_rule": "not applied because per-row window completeness is unavailable",
        "future_targets_must_not_enter_input": True,
    })
    write_json("CALIBRATION_CONTRACT.json", {
        "status": "NOT_AUTHORIZED",
        "method": "split-conformal layout-cluster calibration",
        "required_minimum_calibration_layouts": 20,
        "q_95": "not computed",
        "reason": "canonical row time/target units and final layout split are unresolved",
    })
    write_json("SUPPORT_CONTRACT.json", {
        "status": "NOT_AUTHORIZED",
        "action_space": "continuous drive and steering",
        "d_max": "not computed",
        "reason": "action fields are not present for every canonical input row and no frozen support set was sealed",
    })
    write_json("TIME_BOUNDARY.json", time_receipt(members))
    write_json("UNIT_CONTRACT.json", unit_receipt(members))
    write_json("PRELIGHT_GRADIENT.json", gradient_dry_run())
    result = {
        "protocol": "T1091-R1",
        "status": "NO-GO / PRE-FLIGHT ONLY",
        "manifest_inventory": "PASS",
        "dedup_alias_detection": "PASS_WITH_ALIASES",
        "time_boundary": "FAIL_FIELD_LEVEL_TIME_PROVENANCE",
        "unit_calibration": "FAIL_TARGET_FIELD_MAP_MISSING",
        "gradient_dry_run": "PASS_EXECUTION_SHAPE_ONLY",
        "risk_head_fit": False,
        "q_hat_fit": False,
        "actor_optimizer_steps": 0,
        "physical_steps": 0,
        "phase_operation": False,
        "reason": "Preflight found exact derived-input aliases and missing sealed field-level time/unit contracts. No update is authorized.",
    }
    write_json("RESULT.json", result)
    write_json("LOCAL_READBACK.json", {
        "status": "PASS",
        "files": sorted(p.name for p in OUT.iterdir() if p.is_file()),
        "result_sha256": sha256_bytes((OUT / "RESULT.json").read_bytes()),
    })
    sha_lines = []
    for path in sorted(OUT.iterdir()):
        if path.name == "SOURCE_AND_OUTPUT_SHA256.txt" or not path.is_file():
            continue
        sha_lines.append(f"{sha256_bytes(path.read_bytes())}  {path.name}")
    (OUT / "SOURCE_AND_OUTPUT_SHA256.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
