"""Zero-physics alignment diagnosis for T811 native records."""
from pathlib import Path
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


def load(index):
    with np.load(RUN / f"episode_{index:02d}.npz", allow_pickle=False) as data:
        terminal = json.loads(bytes(data["terminal_json"].tolist()).decode())
        return {"actions": np.asarray(data["actions"], dtype=np.float64), "locations": np.asarray(data["locations"], dtype=np.float64), "terminal": terminal}


def first_difference(a, b, tolerance=1e-8):
    n = min(len(a), len(b))
    delta = np.max(np.abs(a[:n] - b[:n]), axis=tuple(range(1, a.ndim))) if a.ndim > 1 else np.abs(a[:n] - b[:n])
    changed = np.flatnonzero(delta > tolerance)
    return (int(changed[0]) if len(changed) else None, float(delta.max()) if len(delta) else 0.0, int(np.count_nonzero(delta > tolerance)))


def main():
    rows = []
    for seed in (0, 1):
        for role, task in enumerate(TASKS[seed]):
            base_index = seed * 16 + role
            baseline = load(base_index)
            for arm_index, arm in enumerate(ARMS):
                current = load(seed * 16 + arm_index * 4 + role)
                action_first, action_max, action_count = first_difference(current["actions"], baseline["actions"])
                location_first, location_max, location_count = first_difference(current["locations"], baseline["locations"])
                rows.append({
                    "seed": seed,
                    "task": task,
                    "arm": arm,
                    "baseline_arm": "G",
                    "safe": bool(current["terminal"]["success"]),
                    "collision": bool(current["terminal"]["collision"]),
                    "timeout": bool(current["terminal"]["timeout"]),
                    "action_first_difference": action_first,
                    "action_max_difference": action_max,
                    "action_changed_steps": action_count,
                    "location_first_difference": location_first,
                    "location_max_difference": location_max,
                    "location_changed_steps": location_count,
                })
    out = {
        "state": "COMPLETE_ZERO_PHYSICS_T811_ALIGNMENT_DIAGNOSIS",
        "native_physics_steps": 0,
        "rows": rows,
        "interpretation": "G is the same-panel reference. Alignment is descriptive and does not establish causality.",
    }
    (DOC / "DIAGNOSIS.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
