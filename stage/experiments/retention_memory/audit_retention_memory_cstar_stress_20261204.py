"""Independent audit for the U/G/C* retention stress panel."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cstar_stress_20261204"
RUN = ROOT / "stage/runs/retention_memory_cstar_stress_20261204_retry3"
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    main = json.loads((RUN / "main.json").read_text())
    assert main["state"] == "COMPLETE"
    assert main["heldout_used_for_training"] is False
    assert not set(main["forbidden_tasks_accessed"]) & FORBIDDEN
    rows = main["rows"]
    files, outcomes = [], []
    for row in rows:
        assert row["task"] not in FORBIDDEN
        path = RUN / row["record"]
        with np.load(path, allow_pickle=False) as payload:
            assert payload["states"].ndim == 2
            assert payload["actions"].shape[0] == payload["states"].shape[0]
            assert payload["next_states_tail"].shape == (1, 120)
            assert payload["hold_sha256"].shape == (len(payload["states"]), 32)
            assert np.isfinite(payload["states"]).all() and np.isfinite(payload["actions"]).all()
            assert not payload["end_flags"][:-1].any() and int(payload["end_flags"][-1].sum()) == 1
            assert int(payload["steps_charged"]) == int(payload["counts"].sum())
            assert np.array_equal(payload["states"][1:, 117:119], payload["actions"][:-1])
        files.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path), "bytes": path.stat().st_size})
        outcomes.append({"seed": int(row["seed"]), "arm": row["arm"], "role": row["role"],
                         "task": row["task"], "safe": bool(row["safe"]),
                         "collision": bool(row["collision"]), "timeout": bool(row["timeout"]),
                         "physics": int(row["physics"])})
    by_arm = {}
    for arm in main["arms"]:
        arm_rows = [x for x in outcomes if x["arm"] == arm]
        old = [x for x in arm_rows if x["role"] in ("old_a", "old_b")]
        new = [x for x in arm_rows if x["role"] in ("recent", "heldout")]
        by_arm[arm] = {"old_safe": sum(x["safe"] for x in old), "old_total": len(old),
                       "new_safe": sum(x["safe"] for x in new), "new_total": len(new),
                       "lost_old_tasks": [x["task"] for x in old if not x["safe"]]}
    result = {"state": "PASS_CSTAR_STRESS_INDEPENDENT_AUDIT", "records": len(rows),
              "physics": int(main["physics"]), "commands": int(main["commands"]),
              "files": files, "outcomes": outcomes, "by_arm": by_arm,
              "heldout_used_for_training": False, "forbidden_tasks_accessed": []}
    (DOC / "AUDIT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"state": result["state"], "records": result["records"],
                      "physics": result["physics"], "by_arm": by_arm}))


if __name__ == "__main__":
    main()
