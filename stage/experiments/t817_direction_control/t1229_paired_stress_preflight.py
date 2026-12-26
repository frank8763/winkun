"""T1229 bounded preflight. No physics or optimization is run here."""
import json
import os
import time
from pathlib import Path

from t1178_control import BASE, D, E, R, S, health, locked, put, rel, sha

TASK = "T1229"
DIRECTORY = "t1229_paired_stress_risk"
PROTO = D / "T1229_PAIRED_STRESS_RISK_PROTOCOL.md"
OUT = R / DIRECTORY


def main():
    with locked():
        prior = sha(S)
        assert not OUT.exists(), OUT
        assert PROTO.is_file()
        admission = health()
        OUT.mkdir()
        source_paths = [PROTO, Path(__file__).resolve(), E / "t1178_control.py",
                        E / "t1229_paired_stress_capture.py",
                        E / "t1228_paired_risk_capture.py",
                        D / "T1097_RETURNS_PROTOCOL.md", D / "T1098_READOUT_PROTOCOL.md",
                        R / "t1225_t1091_r1_formal_reregistration" / "RESULT.json"]
        pins = {rel(p): sha(p) for p in source_paths}
        reg = dict(**BASE, task=TASK, status="PREFLIGHT_READY_NO_TRAIN", protocol=rel(PROTO),
                   prior_status=prior, pins=pins,
                   split={"TRAIN": 24, "CALIBRATION": 12, "DEVELOPMENT": 12, "HOLDOUT": 12},
                   members_per_family=2, branch="B0", post_observation_lateral_delta_mps=0.16,
                   max_physics_steps=86400, max_wall_seconds=900, max_bytes=256 * 2**20,
                   training_authorized=False, admission=admission, created_ns=time.time_ns())
        put(OUT / "REGISTRATION.json", reg)
        pre = dict(**BASE, task=TASK, status="PASS_PREFLIGHT_NO_TRAIN",
                   registration=sha(OUT / "REGISTRATION.json"), source_pins=pins,
                   frozen_split=reg["split"], frozen_intervention={"pair": True, "post_observation_only": True,
                   "delta_mps": 0.16, "alternating_sign_by_family_index": True},
                   gates={"complete_window_events_min": 20, "coverage_min": 0.95,
                          "wilson95_lower_min": 0.90, "ece_max": 0.05, "q_ranking_min": 0.95,
                          "behavior_support_required": True}, resources=admission)
        put(OUT / "PREFLIGHT.json", pre)
        result = dict(**BASE, task=TASK, status="PREFLIGHT_READY_NO_TRAIN",
                      registration=sha(OUT / "REGISTRATION.json"), preflight=sha(OUT / "PREFLIGHT.json"),
                      new_physics=0, new_labels=0, training_authorized=False,
                      next_step="UNIQUE_PHYSICAL_CAPTURE_AFTER_PREFLIGHT", resources=admission)
        put(OUT / "RESULT.json", result)
        put(OUT / "REPORT.md", "# T1229 预检报告\n\n" + json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        entry = ("2026-12-24 **T1229 配对横向应力块预检通过，尚未采集，训练仍 NO-GO。** "
                 "已冻结新族分区、0.16 m/s 事后偏移、B0 分支和 86,400 步预算。\n"
                 "[协议](day_20261206/global_static_fixed_panel/T1229_PAIRED_STRESS_RISK_PROTOCOL.md) · "
                 "[登记](../runs/t817_direction_control/t1229_paired_stress_risk/REGISTRATION.json) · "
                 "[预检](../runs/t817_direction_control/t1229_paired_stress_risk/PREFLIGHT.json)\n\n")
        old = S.read_bytes(); pending = S.with_name('.t1229.preflight.status.pending')
        assert not pending.exists() and sha(S) == prior
        with pending.open('xb') as f: f.write(entry.encode() + old); f.flush(); os.fsync(f.fileno())
        os.replace(pending, S)
        put(OUT / "STATUS_ENTRY.md", entry)
        print(json.dumps({"task": TASK, "status": result["status"], "status_sha": sha(S)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
