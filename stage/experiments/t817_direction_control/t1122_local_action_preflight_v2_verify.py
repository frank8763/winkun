"""Independent read-only verifier for the T1122 v2 scientific rejection.

The verifier recreates the cards and geometry bound without importing the v2
designer.  It never starts a simulator and never changes a model parameter.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import t1091_r1_exporter as x

ROOT = x.ROOT
RUN = ROOT / "stage/runs/t817_direction_control/t1122_local_action_preflight_v2"
RESULT = RUN / "FAILURE_RECEIPT.json"
CAP = 900
D_MAX = 0.0618029965255788
NOMINAL = np.array([0.5557450056, 0.0724224746])
ACTION_OFFSETS = np.array([
    [0.0, 0.0], [-0.035, 0.0], [0.035, 0.0], [0.0, -0.035],
    [0.0, 0.035], [-0.025, -0.025], [-0.025, 0.025],
    [0.025, -0.025], [0.025, 0.025],
])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design_cards():
    cards = {}
    for index in range(4):
        uniform = np.random.default_rng([11221219, index]).uniform
        mirror = 1 if index % 2 == 0 else -1
        x0 = float(uniform(-3.15, -2.10))
        y0 = float(uniform(-0.35, 0.35))
        front_x = 0.90 + float(uniform(-0.03, 0.03))
        rear_x = 0.25 + float(uniform(-0.03, 0.03))
        front_y = 0.40 + float(uniform(-0.03, 0.03))
        rear_y = 0.40 + float(uniform(-0.03, 0.03))
        front_speed = 0.20 + float(uniform(-0.015, 0.015))
        rear_speed = 0.20 + float(uniform(-0.015, 0.015))
        goal = [x0 + float(uniform(1.75, 1.95)),
                y0 + mirror * float(uniform(-0.04, 0.04))]
        family = f"T1122C-F{index:04d}"
        for speed_variant in range(2):
            cards[f"{family}-V{speed_variant}"] = {
                "family": family,
                "speed": speed_variant,
                "mirror": mirror,
                "pose": [x0, y0, 0.0],
                "goal": goal,
                "origin": [
                    [x0 + front_x, y0 + mirror * front_y],
                    [x0 + rear_x, y0 - mirror * rear_y],
                    [x0 + 2.85, y0 + mirror * 1.10],
                    [x0 + 3.15, y0 - mirror * 1.60],
                    [x0 + 3.65, y0 + mirror * 0.18],
                ],
                "velocity": [
                    [0.0, -mirror * front_speed],
                    [0.0, mirror * rear_speed / (1.0 if speed_variant == 1 else 1.24)],
                    [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
                ],
                "radius": [0.22, 0.22, 0.21, 0.21, 0.21],
                "limit": CAP,
                "split": "NEW_CRITICAL_DIAGNOSTIC",
            }
    return cards


def geometry_upper(card):
    origins = np.asarray(card["origin"][:2], dtype=float)
    velocities = np.asarray(card["velocity"][:2], dtype=float)
    best = math.inf
    for step in range(CAP + 1):
        distance_mm = np.linalg.norm(
            (origins[0] + 0.002 * step * velocities[0])
            - (origins[1] + 0.002 * step * velocities[1])
        ) * 1000.0 - 650.0
        best = min(best, float(distance_mm))
    return best


def main():
    recorded = json.loads(RESULT.read_text())
    cards = design_cards()
    actions = NOMINAL + ACTION_OFFSETS
    distances = np.linalg.norm(actions - NOMINAL, axis=1)
    upper = {key: geometry_upper(card) for key, card in cards.items()}
    assert list(cards) == list(recorded["cards"])
    assert np.allclose(actions, np.asarray(recorded["actions"]), rtol=0, atol=1e-15)
    assert np.allclose(distances, np.asarray(recorded["action_distances"]), rtol=0, atol=1e-15)
    for key, card in cards.items():
        assert card == recorded["cards"][key]
        assert abs(upper[key] - recorded["geometry_upper_mm"][key]) < 1e-9
        assert upper[key] < 50.0
    assert all(value is False for value in recorded["geometry_feasible"].values())
    assert max(distances) < D_MAX
    result = {
        "status": "PASS_INDEPENDENT_FAILURE_RECHECK",
        "decision": "STOP_BEFORE_PHYSICAL",
        "failure_reason": "all eight near-critical cards have geometry upper bound below 50 mm",
        "result_sha": sha(RESULT),
        "families": [f"T1122C-F{i:04d}" for i in range(4)],
        "cards": len(cards),
        "geometry_upper_mm": upper,
        "geometry_feasible": {key: False for key in cards},
        "geometry_feasible_count": 0,
        "max_action_distance": float(max(distances)),
        "d_max": D_MAX,
        "physical_steps": 0,
        "parameters_updated": 0,
        "optimizer_steps": 0,
        "actor_updates": 0,
        "closed_loop_benefit": "NOT_MEASURED",
        "remote": "NOT_VERIFIED",
        "resources": x.Guard().stats(),
        **x.identity(),
    }
    with (RUN / "INDEPENDENT_VERIFY.json").open("x") as handle:
        json.dump(result, handle, sort_keys=True, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    with x.locked():
        main()
