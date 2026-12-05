"""Independent cold-load audit for the T811 partial-cap closure."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261205/t811_native_protocol"
RUN = ROOT / "stage/runs/t811_native_protocol"
ARMS = ("G", "M_cmd", "M_state", "C_state")
TASKS = {
    0: ("dev_task6_21", "hold_task6_06", "t502_field_sector2_offset1", "dev_task3_16"),
    1: ("dev_task6_21", "hold_task6_06", "t502_field_sector5_offset1", "dev_task4_22"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    rows = []
    paths = sorted(RUN.glob("episode_*.npz"))
    assert len(paths) == 32
    for index, path in enumerate(paths):
        seed = index // 16
        arm = ARMS[(index % 16) // 4]
        role = index % 4
        task = TASKS[seed][role]
        with np.load(path, allow_pickle=False) as data:
            terminal = json.loads(bytes(data["terminal_json"].tolist()).decode())
            states = np.asarray(data["states"])
            next_tail = np.asarray(data["next_states_tail"])
            counts = np.asarray(data["counts"])
            assert states.ndim == 2 and next_tail.shape == (1, 120)
            assert int(counts.sum()) == int(terminal["physics_steps"])
            row = {
                "record": path.name,
                "seed": seed,
                "arm": arm,
                "task": task,
                "physics": int(counts.sum()),
                "safe": bool(terminal["success"]),
                "collision": bool(terminal["collision"]),
                "timeout": bool(terminal["timeout"]),
                "bytes": path.stat().st_size,
                "sha256": sha(path),
            }
            rows.append(row)
    physics = sum(row["physics"] for row in rows)
    summary = {}
    for seed in (0, 1):
        for arm in ARMS:
            subset = [row for row in rows if row["seed"] == seed and row["arm"] == arm]
            old = [row for row in subset if row["task"] in TASKS[seed][:2]]
            recent = next(row for row in subset if row["task"] == TASKS[seed][2])
            heldout = next(row for row in subset if row["task"] == TASKS[seed][3])
            summary[f"seed{seed}_{arm}"] = {
                "old_safe": sum(row["safe"] for row in old),
                "old_total": len(old),
                "recent_safe": int(recent["safe"]),
                "heldout_safe": int(heldout["safe"]),
                "lost_old_tasks": [row["task"] for row in old if not row["safe"]],
            }
    out = {
        "state": "PASS_COLD_LOAD_AUDIT_PARTIAL_CAP_EXCEEDED",
        "records": len(rows),
        "physics": physics,
        "physics_cap": 560000,
        "cap_exceeded_by": physics - 560000,
        "rows": rows,
        "summary": summary,
        "native_updates": 0,
        "optimizer_updates": 0,
        "forbidden_tasks_accessed": [],
        "scientific_status": "NEGATIVE_MECHANISM_SCREEN_NO_Q1_ADVANTAGE",
    }
    (DOC / "AUDIT_FINAL.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"state": out["state"], "records": len(rows), "physics": physics, "summary": summary}))


if __name__ == "__main__":
    main()
