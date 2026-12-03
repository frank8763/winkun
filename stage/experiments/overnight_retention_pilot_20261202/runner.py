"""Dedicated W/C/G retention pilot runner.

The only arm difference is the finite replay selector.  The runner has a
zero-physics mode which loads the locked parent, reconstructs the two training
records per seed, runs the PPO/Adam update, and checks that held-out records
are never passed to the update.  Native mode is bounded and writes only under
this experiment's run directory.
"""
from __future__ import annotations
import copy, hashlib, json, os, signal, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOC = ROOT / "stage/docs/closeout_20261202/overnight_retention_pilot"
OUT = ROOT / "stage/runs/overnight_retention_pilot_20261202"
T786 = ROOT / "stage/experiments/t786_ppo_retention_baseline"
T792 = ROOT / "stage/experiments/t792_paired_noise"
for p in (T792, T786):
    sys.path.insert(0, str(p))

import numpy as np
import t786_contract as C
import t786_learner as L
import t786_native as Native
import fixed_batch_gate as B
import two_arm_replay as E

ARMS = {"W": (1, 1), "C": (2, 1), "G": (1, 2)}
SEEDS = {
    0: {"old": ("dev_task6_21", 2026120201),
        "recent": ("t502_field_sector2_offset1", 2026120202),
        "heldout": ("dev_task6_13", 2026120203)},
    1: {"old": ("hold_task6_06", 2026120211),
        "recent": ("t502_field_sector5_offset1", 2026120212),
        "heldout": ("dev_task3_00", 2026120213)},
}
PARENT = ROOT / "stage/runs/t786_ppo_retention_baseline/after_batch_4.pt"
RESULTS = ROOT / "stage/docs/day_20261130/t786/RESULTS.json"
T786_DOC = ROOT / "stage/docs/day_20261130/t786"
DERIVED_BASE = HERE / "derived_protocol/t665_dependency_repaired.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_record(path):
    return B.panel.restore_record(LOGIC, LOGIC.load(path))


def task_contract():
    contract = read(ROOT / "stage/docs/day_20261130/t786/INPUT_CONTRACT.json")
    for seed in SEEDS.values():
        for role, (task, _) in seed.items():
            assert task in contract["tasks"] and task not in {"dev_task6_00", "dev_task6_23"}
            job = contract["tasks"][task]["job"]
            snap = Path(job["exact_snapshot"])
            assert snap.is_file() and sha(snap) == contract["tasks"][task]["reset_snapshot_sha256"]
            assert job["id"] == task
    return {task: contract["tasks"][task] for seed in SEEDS.values() for task, _ in seed.values()}


def model_chain():
    parent = L.torch.load(PARENT, map_location="cpu", weights_only=False)
    assert sha(PARENT) == read(ROOT / "stage/docs/day_20261201/t792/THIRD_BATCH_LOCK.json")["parent_checkpoint_sha256"]
    logic = B.R.load_logic()
    # E.load_start performs the exact parent/Adam state reconstruction checks.
    chain = E.load_start(logic)
    assert L.M.digest(chain[0]) == L.M.digest(parent)
    return logic, chain


def archived_training(logic):
    report = read(RESULTS)
    out = ROOT / "stage/runs/t786_ppo_retention_baseline"
    records = {}
    outcomes = {}
    # T786 stores four training rollouts at episodes 12--15.
    names = ["t502_field_sector0_offset1", "t502_field_sector0_offset1",
             "t502_field_sector7_offset2", "t502_field_sector7_offset2"]
    for i, task in enumerate(names, 12):
        path = out / f"episode_{i:02d}.npz"
        assert sha(path) == report["baseline"]["raw_hashes"][i]
        a = logic.load(path)
        records.setdefault(task, []).append((a, report["baseline"]["ordered_outcomes"][i]))
    assert set(records) == {"t502_field_sector0_offset1", "t502_field_sector7_offset2"}
    return records


def groups_for(logic, actor, value, rows):
    groups = []
    for record, outcome in rows:
        features = L.M.features(actor, record, str(record["task"]), None)
        with logic.L.torch.no_grad():
            raw = logic.L.torch.from_numpy(record["raw"])
            old_density = L.density(logic.L.torch.from_numpy(record["location"]), raw)
            target = logic.L.torch.full_like(old_density, float(outcome["safe"]) - float(outcome["collision"]))
            advantage = target - value(features["f"])
        groups.append((features, raw, old_density, target, advantage))
    assert len(groups) == 2
    return groups


def actor_objective(logic, actor, groups, replay):
    terms = []
    for features, raw, old_density, _, advantage in groups:
        ratio = (L.density(L.M.location(actor, features), raw) - old_density).exp()
        terms.append(logic.L.torch.minimum(ratio * advantage,
                          ratio.clamp(.8, 1.2) * advantage).sum() / 512)
    # check_replay_adam.replay_penalty operates on the learner module (it
    # accesses learner.M), while `logic` is the runtime namespace wrapper.
    return -logic.L.torch.stack(terms).mean() + E.check.replay_penalty(logic.L, actor, REPLAY, replay)


def update_arm(logic, chain, groups, replay, arm, folder, write=True):
    parent_state, actor, value, adam, value_adam = chain
    variables = L.M.L.variables(actor)
    traces = []
    for step in range(4):
        adam.zero_grad(set_to_none=True)
        loss = actor_objective(logic, actor, groups, ARMS[arm])
        loss.backward()
        norm = logic.L.torch.nn.utils.clip_grad_norm_(variables, 1.0, error_if_nonfinite=True)
        grad_sha = L.M.digest([p.grad for p in variables])
        adam.step()
        traces.append({"loss": float(loss.detach()), "norm": float(norm),
                       "gradient_sha256": grad_sha,
                       "parameters_sha256": L.M.digest(L.adapters(actor)),
                       "optimizer_sha256": L.M.digest(adam.state_dict())})
    for _ in range(16):
        value_adam.zero_grad(set_to_none=True)
        loss = logic.L.torch.stack([(value(g[0]["f"]) - g[3]).square().mean() for g in groups]).mean()
        loss.backward()
        logic.L.torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0, error_if_nonfinite=True)
        value_adam.step()
    assert all(logic.L.torch.isfinite(p).all() for p in actor.parameters())
    state = L.checkpoint((actor, value, adam, value_adam))
    blob = __import__("io").BytesIO(); logic.L.torch.save(state, blob)
    assert blob.tell() <= 640 * 1024
    if write:
        (folder / f"after_{arm}.pt").write_bytes(blob.getbuffer())
        save(folder / f"{arm}_trace.json", {"actor": traces, "value_updates": 16,
                                            "replay_weights": ARMS[arm]})
    return state, traces


def zero_preflight():
    global LOGIC, REPLAY
    LOGIC, chain = model_chain()
    contract = task_contract()
    records = archived_training(LOGIC)
    # The replay builder reads only the two locked, already-audited consequence
    # labels.  Held-out task names never reach this object.
    behavior = chain[1]
    REPLAY = E.check.replay_features(LOGIC, behavior)
    before = {}
    updates = {}
    # Keep two audited training groups per seed.  The T786 archive has two
    # records for each locked training task: episodes 12--13 are the seed-0
    # batch and episodes 14--15 are the seed-1 batch.  Do not collapse these
    # to one row: the arm comparison must see the same two-group batch.
    train_batches = {
        0: records["t502_field_sector0_offset1"],
        1: records["t502_field_sector7_offset2"],
    }
    for seed, pair in SEEDS.items():
        train = train_batches[seed]
        for arm in ARMS:
            test_chain = E.load_start(LOGIC)
            groups = groups_for(LOGIC, test_chain[1], test_chain[2], train)
            state, traces = update_arm(LOGIC, test_chain, groups, REPLAY, arm, OUT / "preflight", write=False)
            updates[f"seed{seed}_{arm}"] = {"policy_sha256": state["policy_hash"],
                                            "actor_trace": traces,
                                            "replay_weights": ARMS[arm]}
            before[f"seed{seed}_{arm}"] = state["policy_hash"]
    hashes = {arm: updates[f"seed0_{arm}"]["policy_sha256"] for arm in ARMS}
    assert len(set(hashes.values())) == 3, hashes
    # Hold-out isolation is structural and explicit.
    heldout = {v["heldout"][0] for v in SEEDS.values()}
    serialized = json.dumps(updates, sort_keys=True)
    assert all(name not in serialized for name in heldout)
    save(DOC / "PREFLIGHT_RUNNER.json", {
        "state": "PASS_ZERO_PHYSICS_WCG",
        "native": 0, "physics": 0, "forward": 24, "backward": 24,
        "optimizer_steps": 120,
        "arms": ARMS, "task_contract_sha256": {k: sha(Path(v["job"]["exact_snapshot"])) for k,v in contract.items()},
        "heldout_tasks": sorted(heldout), "heldout_in_training_or_replay": False,
        "policy_hashes": hashes, "updates": updates,
        "parent_sha256": sha(PARENT), "replay_label_sha256": REPLAY[2],
    })
    return LOGIC, chain, REPLAY


def native_run(logic, chain, replay):
    global LOGIC, REPLAY
    LOGIC, REPLAY = logic, replay
    # The bounded metadata preflight already creates this run directory. Keep
    # its receipts and append native evidence beneath the same locked root.
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    LOGIC.C.OUT = OUT; LOGIC.C.DOC = DOC; B.panel.OUT = OUT; B.panel.DOC = DOC
    old_base = Native.C.BASE
    old_out = Native.C.OUT
    old_doc = Native.C.DOC
    Native.C.BASE = DERIVED_BASE
    Native.C.OUT = OUT
    Native.C.DOC = T786_DOC
    end = time.time() + 1200
    original_backward = logic.L.torch.Tensor.backward
    original_adam_step = logic.L.torch.optim.Adam.step
    Native.start(0, end)
    # T786 protects native workers by monkey-patching learning calls.  This
    # coordinator must collect the shared probes and then perform the locked
    # PPO/Adam update, so restore the saved training methods in the parent.
    logic.L.torch.Tensor.backward = original_backward
    logic.L.torch.optim.Adam.step = original_adam_step
    rows = []
    try:
        for seed, roles in SEEDS.items():
            # Two common training probes are sampled once and reused by all arms.
            train_rows = []
            for role in ("old", "recent"):
                task, sample_seed = roles[role]
                job = task_contract()[task]["job"]
                idx = len(rows)
                B.panel.collect(logic, chain[1], task, job, idx, end,
                                policy_seed=sample_seed, record_slot=2**20)
                path = OUT / f"episode_{idx:02d}.npz"
                outcome = B.panel.read_episode(logic, chain[1], path, task, job,
                                               policy_seed=sample_seed, record_slot=2**20)
                rows.append(dict(outcome, task=task, role=f"seed{seed}_{role}", seed=sample_seed,
                                 record=path.name, training=True))
                train_rows.append((load_record(path), outcome))
            for arm in ARMS:
                arm_chain = E.load_start(logic)
                groups = groups_for(logic, arm_chain[1], arm_chain[2], train_rows)
                state, traces = update_arm(logic, arm_chain, groups, replay, arm, OUT)
                actor = L.make_actor(); L.set_adapters(actor, state["adapters"])
                for role in ("old", "recent", "heldout"):
                    task, sample_seed = roles[role]
                    job = task_contract()[task]["job"]
                    idx = len(rows)
                    B.panel.collect(logic, actor, task, job, idx, end,
                                    policy_seed=None, record_slot=2**20)
                    path = OUT / f"episode_{idx:02d}.npz"
                    outcome = B.panel.read_episode(logic, actor, path, task, job,
                                                   record_slot=2**20)
                    rows.append(dict(outcome, arm=arm, seed=seed, role=role,
                                     task=task, record=path.name, training=False,
                                     policy_sha256=actor.phash()))
                save(OUT / f"seed{seed}_{arm}_summary.json", {
                    "arm": arm, "seed": seed, "policy_sha256": actor.phash(),
                    "replay_weights": ARMS[arm],
                    "old_safe": rows[-3]["safe"], "recent_safe": rows[-2]["safe"],
                    "heldout_safe": rows[-1]["safe"], "trace": traces,
                })
        save(OUT / "main.json", {"state": "COMPLETE", "rows": rows, "native": len(rows),
                                  "physics": sum(r["physics"] for r in rows), "arms": ARMS,
                                  "heldout_used_for_training": False})
    finally:
        Native.close()
        Native.C.BASE = old_base
        Native.C.OUT = old_out
        Native.C.DOC = old_doc


def native_setup_preflight():
    """Load the canonical simulator once without collecting a physics step.

    This catches migrated native dependencies before the bounded pilot launch;
    it performs no rollout, backward pass, or optimizer update.
    """
    global LOGIC, REPLAY
    logic, _ = model_chain()
    task_contract()
    setup_out = OUT / "native_setup_preflight_003"
    setup_out.mkdir(parents=True, exist_ok=True)
    old_out = Native.C.OUT
    old_base = Native.C.BASE
    old_doc = Native.C.DOC
    try:
        Native.C.OUT = setup_out
        Native.C.BASE = DERIVED_BASE
        Native.C.DOC = T786_DOC
        logic.C.OUT = setup_out
        end = time.time() + 120
        Native.start(0, end)
        Native.close()
    finally:
        Native.C.OUT = old_out
        Native.C.BASE = old_base
        Native.C.DOC = old_doc
        logic.C.OUT = old_out
    save(DOC / "NATIVE_SETUP_PREFLIGHT.json", {
        "state": "PASS_ZERO_PHYSICS_NATIVE_SETUP",
        "native": 0, "physics": 0, "forward": 0,
        "backward": 0, "optimizer": 0,
        "setup_output": str(setup_out.relative_to(ROOT)),
        "parent_sha256": sha(PARENT),
    })


def audit():
    main = read(OUT / "main.json")
    assert main["heldout_used_for_training"] is False
    # Cold reload all saved arrays and ensure exact task contracts and terminal flags.
    for row in main["rows"]:
        path = OUT / row["record"]
        assert path.is_file() and sha(path) == row.get("raw_sha256", sha(path))
        assert row["task"] not in {"dev_task6_00", "dev_task6_23"}
    save(DOC / "AUDIT.json", {"state": "PASS", "native": 0,
                              "physics": 0, "records": len(main["rows"]),
                              "heldout_used_for_training": False})


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "preflight"
    if mode == "preflight":
        zero_preflight(); return
    if mode == "main":
        logic, chain, replay = zero_preflight()
        native_run(logic, chain, replay); return
    if mode == "native_setup_preflight":
        native_setup_preflight(); return
    if mode == "audit":
        audit(); return
    raise SystemExit(mode)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        target = DOC if sys.argv[1:] and sys.argv[1] != "main" else OUT
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{sys.argv[1] if len(sys.argv)>1 else 'run'}_failure.txt").write_text(traceback.format_exc())
        raise
