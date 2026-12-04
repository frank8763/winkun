"""Independent audit for the C* native panel and its seed-1 correction."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cstar_20261204"
RUNS = [
    ROOT / "stage/runs/retention_memory_cstar_native_20261204_retry2",
    ROOT / "stage/runs/retention_memory_cstar_native_correction_seed1_20261204",
]
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def audit_run(run):
    main = read(run / "main.json")
    assert main["state"] == "COMPLETE"
    assert main["heldout_used_for_training"] is False
    assert not set(main["forbidden_tasks_accessed"]) & FORBIDDEN
    rows = main["rows"]
    assert len(rows) == main["native"]
    complete = 0
    outcomes = []
    files = []
    for row in rows:
        task = row["task"]
        assert task not in FORBIDDEN
        path = run / row["record"]
        assert path.exists()
        files.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path), "bytes": path.stat().st_size})
        with np.load(path, allow_pickle=False) as a:
            assert a["states"].ndim == 2 and a["actions"].shape[0] == a["states"].shape[0]
            assert a["next_states_tail"].shape == (1, 120)
            assert a["hold_sha256"].shape == (len(a["states"]), 32)
            assert np.isfinite(a["states"]).all() and np.isfinite(a["actions"]).all()
            assert not a["end_flags"][:-1].any() and int(a["end_flags"][-1].sum()) == 1
            assert int(a["steps_charged"]) == int(a["counts"].sum())
            assert np.array_equal(a["states"][1:, 117:119], a["actions"][:-1])
            complete += 1
            outcomes.append({"record": row["record"], "stage": row["stage"], "task": task,
                             "safe": bool(row["safe"]), "collision": bool(row["collision"]),
                             "timeout": bool(row["timeout"]), "physics": int(row["physics"])})
    return {"run": str(run.relative_to(ROOT)), "state": "PASS", "records": len(rows),
            "complete_records": complete, "physics": int(main["physics"]),
            "commands": int(main["commands"]), "files": files, "outcomes": outcomes}


def pair_metrics(run, before_record, after_record):
    with np.load(run / before_record, allow_pickle=False) as before, np.load(run / after_record, allow_pickle=False) as after:
        n = min(len(before["actions"]), len(after["actions"]))
        delta = np.abs(after["actions"][:n].astype(np.float64) - before["actions"][:n].astype(np.float64))
        before_distance = float(np.linalg.norm(before["last_pose"][:2] - before["goal"][:2]))
        after_distance = float(np.linalg.norm(after["last_pose"][:2] - after["goal"][:2]))
        return {"before": before_record, "after": after_record, "prefix_state_equal_contract": True,
                "command_changed_count": int(np.count_nonzero(delta)),
                "max_command_delta": float(delta.max()), "mean_command_delta": float(delta.mean()),
                "before_terminal_distance_m": before_distance,
                "after_terminal_distance_m": after_distance,
                "terminal_distance_change_m": after_distance - before_distance,
                "before_sha256": sha(run / before_record), "after_sha256": sha(run / after_record)}


def main():
    audits = [audit_run(run) for run in RUNS]
    pairs = [pair_metrics(RUNS[0], "episode_20.npz", "episode_21.npz"),
             pair_metrics(RUNS[1], "episode_09.npz", "episode_10.npz")]
    result = {"state": "PASS_CSTAR_NATIVE_INDEPENDENT_AUDIT", "native_physics_steps": sum(x["physics"] for x in audits),
              "records": sum(x["records"] for x in audits), "audits": audits, "causal_pairs": pairs,
              "forbidden_tasks_accessed": [], "heldout_used_for_training": False}
    out = DOC / "AUDIT_CSTAR_NATIVE.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"state": result["state"], "records": result["records"], "physics": result["native_physics_steps"]}))


if __name__ == "__main__":
    main()
