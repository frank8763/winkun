"""T1228 bounded preflight. It registers the paired evidence block only."""
import json
import os
import time
from pathlib import Path

from t1178_control import BASE, D, E, R, S, health, locked, put, rel, sha

TASK = "T1228"
DIRECTORY = "t1228_paired_lateral_risk"
PROTO = D / "T1228_PAIRED_LATERAL_RISK_PROTOCOL.md"
OUT = R / DIRECTORY


def main():
    with locked():
        prior = sha(S)
        if OUT.exists():
            failures = list(OUT.glob("FAILURE_*.json"))
            assert failures and not list(OUT.glob("REGISTRATION.json")), OUT
        else:
            OUT.mkdir()
        assert PROTO.is_file()
        admission = health()
        source_paths = [
            PROTO,
            Path(__file__).resolve(),
            E / "t1178_control.py",
            E / "t1097_returns.py",
            E / "t1098_data.py",
            D / "T1097_RETURNS_PROTOCOL.md",
            D / "T1098_READOUT_PROTOCOL.md",
            R / "t1225_t1091_r1_formal_reregistration" / "RESULT.json",
        ]
        pins = {rel(p): sha(p) for p in source_paths}
        registration = dict(
            **BASE,
            task=TASK,
            status="PREFLIGHT_READY_NO_TRAIN",
            protocol=rel(PROTO),
            prior_status=prior,
            pins=pins,
            split={"TRAIN": 24, "CALIBRATION": 12, "DEVELOPMENT": 12, "HOLDOUT": 12},
            members_per_family=2,
            branch="B0",
            post_observation_lateral_delta_mps=0.04,
            max_physics_steps=86400,
            max_wall_seconds=900,
            max_bytes=256 * 2**20,
            new_prediction=False,
            new_labels=False,
            training_authorized=False,
            admission=admission,
            created_ns=time.time_ns(),
        )
        put(OUT / "REGISTRATION.json", registration)
        preflight = dict(
            **BASE,
            task=TASK,
            status="PASS_PREFLIGHT_NO_TRAIN",
            registration=sha(OUT / "REGISTRATION.json"),
            source_pins=pins,
            frozen_split=registration["split"],
            frozen_intervention={
                "member_pair": True,
                "post_observation_only": True,
                "delta_mps": 0.04,
                "alternating_sign_by_family_hash": True,
            },
            gates={
                "complete_window_events_min": 20,
                "coverage_min": 0.95,
                "wilson95_lower_min": 0.90,
                "ece_max": 0.05,
                "q_ranking_min": 0.95,
                "behavior_support_required": True,
            },
            resources=admission,
        )
        put(OUT / "PREFLIGHT.json", preflight)
        result = dict(
            **BASE,
            task=TASK,
            status="PREFLIGHT_READY_NO_TRAIN",
            registration=sha(OUT / "REGISTRATION.json"),
            preflight=sha(OUT / "PREFLIGHT.json"),
            new_physics=0,
            new_labels=0,
            training_authorized=False,
            next_step="UNIQUE_PHYSICAL_CAPTURE_AFTER_PREFLIGHT",
            resources=admission,
        )
        put(OUT / "RESULT.json", result)
        report = (
            "# T1228 预检报告\n\n"
            "T1228 已完成唯一登记和资源预检。配对横向干预的族分区、偏移、B0 分支、预算和正式风险门已冻结。"
            "本块尚未采集轨迹、未读取标签、未拟合风险头、未更新 Actor/Critic。下一步只能按该登记执行一次物理采集，"
            "若资源或分区契约变化则停止并保留失败原件。\n"
        )
        put(OUT / "REPORT.md", report)
        entry = (
            "2026-12-24 **T1228 配对横向干预风险证据块预检通过，尚未采集，训练仍 NO-GO。** "
            "已冻结 24/12/12/12 族分区、基线与横向成员、0.04 m/s 事后偏移、B0 分支和 86,400 步预算。"
            "本块无物理步、无标签、无拟合、无 Actor/Critic 更新。下一步仅可执行一次唯一物理采集，"
            "并在预测封存后读取标签。\n"
            f"[协议]({rel(PROTO)}) · [登记](../runs/t817_direction_control/{DIRECTORY}/REGISTRATION.json) · "
            f"[预检](../runs/t817_direction_control/{DIRECTORY}/PREFLIGHT.json) · "
            f"[结果](../runs/t817_direction_control/{DIRECTORY}/RESULT.json)\n\n"
        )
        old = S.read_bytes()
        pending = S.with_name(".t1228.status.pending")
        assert sha(S) == prior and not pending.exists()
        raw = entry.encode() + old
        with pending.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        assert pending.read_bytes() == raw and S.read_bytes() == old
        os.replace(pending, S)
        assert S.read_bytes() == raw
        sha_lines = []
        for p in sorted(OUT.iterdir()):
            if p.is_file():
                sha_lines.append(f"{sha(p)}  {rel(p)}\n")
        sha_lines.append(f"{sha(S)}  {rel(S)}\n")
        put(OUT / "SHA256.txt", "".join(sha_lines))
        readback = {"status": "PASS", "status_before": prior, "status_after": sha(S), "items": len(sha_lines)}
        put(OUT / "LOCAL_READBACK.json", readback)
        put(OUT / "RECEIPT.sha256", f"{sha(OUT / 'SHA256.txt')}  {rel(OUT / 'SHA256.txt')}\n")
        print(json.dumps({"task": TASK, "status": "PASS_PREFLIGHT_NO_TRAIN", "status_sha": sha(S)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
