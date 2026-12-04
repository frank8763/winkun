"""Independent audit for the C-minus causal ablation."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_cminus_20261204"
RUN = ROOT / "stage/runs/retention_memory_cminus_20261204"
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    main = json.loads((RUN / "main.json").read_text())
    assert main["state"] == "COMPLETE" and main["heldout_used_for_training"] is False
    assert not set(main["forbidden_tasks_accessed"]) & FORBIDDEN
    rows, files, outcomes = main["rows"], [], []
    for row in rows:
        assert row["task"] not in FORBIDDEN
        path = RUN / row["record"]
        with np.load(path, allow_pickle=False) as a:
            assert a["states"].ndim == 2 and a["actions"].shape[0] == a["states"].shape[0]
            assert a["next_states_tail"].shape == (1, 120)
            assert a["hold_sha256"].shape == (len(a["states"]), 32)
            assert np.isfinite(a["states"]).all() and np.isfinite(a["actions"]).all()
            assert not a["end_flags"][:-1].any() and int(a["end_flags"][-1].sum()) == 1
            assert int(a["steps_charged"]) == int(a["counts"].sum())
            assert np.array_equal(a["states"][1:, 117:119], a["actions"][:-1])
        files.append({"path": str(path.relative_to(ROOT)), "sha256": sha(path), "bytes": path.stat().st_size})
        outcomes.append({"arm": row["arm"], "task": row["task"], "safe": bool(row["safe"]),
                         "collision": bool(row["collision"]), "timeout": bool(row["timeout"]),
                         "physics": int(row["physics"])})
    by_arm = {}
    for arm in main["arms"]:
        subset = [row for row in outcomes if row["arm"] == arm]
        by_arm[arm] = {"safe": sum(row["safe"] for row in subset), "total": len(subset),
                       "failures": [row for row in subset if not row["safe"]]}
    result = {"state": "PASS_CMINUS_INDEPENDENT_AUDIT", "records": len(rows),
              "physics": int(main["physics"]), "commands": int(main["commands"]),
              "files": files, "outcomes": outcomes, "by_arm": by_arm,
              "heldout_used_for_training": False, "forbidden_tasks_accessed": []}
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "AUDIT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"state": result["state"], "records": result["records"], "physics": result["physics"], "by_arm": by_arm}))


if __name__ == "__main__": main()
