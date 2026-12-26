"""Index the frozen, original Stage static-navigation tasks and matching originals."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUNS, DOCS = ROOT / "stage/runs", ROOT / "stage/docs"
DOC = DOCS / "day_20261206/global_static_fixed_panel"
T665 = RUNS / "t665_remaining_verification/protocol.json"
T502 = RUNS / "t502_fullfield_probe/probe/cases.jsonl"
T786 = RUNS / "t786_ppo_retention_baseline"
T787 = RUNS / "t787_old_retention"
T865 = RUNS / "t817_direction_control/t865_narrow_training_root_reference"
POLICY = "31e2b8176e0a2f98aa1c67a4666b3937902a265a24ed1c7b09173d090c9eef05"
CHECKPOINT = "2ce98eb607d9806ba9aa497e1d98b3b69ed869ccd7196051aad2d34d656fb45c"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def reset_values(obs, integral, scene, goal):
    return dict(scene_sha256=scene, initial120_sha256=sha256(obs.tobytes()).hexdigest(),
                integration_sha256=sha256(integral.tobytes()).hexdigest(), goal_xy=goal.tolist())


def outcome(flags, poses, field):
    assert not flags[:-1].any() and flags[-1].sum() == 1
    event = ("collision", "arrival", "timeout")[int(np.flatnonzero(flags[-1])[0])]
    return "boundary" if field and np.abs(poses[:, :2]).max() > 7. else event


def field_sources(jobs, pins):
    evidence = {}
    for line in T502.read_text().splitlines():
        row = json.loads(line)
        if row["role"] != "FROZEN_FULLFIELD24":
            continue
        name = row["job_id"]
        job = jobs[name]
        assert row["request"]["job"] == {k: v for k, v in job.items() if k != "initial_contract"}
        assert row["complete"] and row["seed"] is None
        source = Path(row["path"])
        assert sha(source) == row["sha256"]
        with np.load(source, allow_pickle=False) as raw:
            reset = reset_values(raw["states"][0], raw["initial_native_integration"],
                                 bytes(raw["scene_sha256"]).hex(), raw["task_goal_xy"])
            event = outcome(raw["end_flags"], np.vstack((raw["poses"], raw["next_poses"][-1])), True)
            assert row["physics"] == int(raw["native_counts"].sum()) <= job["case"]["step_cap"]
        assert job.get("initial_contract", reset) == reset
        pins[relative(source)] = row["sha256"]
        evidence[name] = dict(reset=reset, outcome=event, steps=row["physics"],
                              record=relative(source), record_sha256=row["sha256"])
    assert len(evidence) == 24
    return evidence


def candidate_sources(jobs, fields, pins):
    sources, references = [], {}
    baseline_doc = DOCS / "day_20261130/t786/RESULTS.json"
    baseline = read(baseline_doc)["baseline"]
    baseline_contract = read(baseline_doc.with_name("INPUT_CONTRACT.json"))["tasks"]
    old_doc = DOCS / "day_20261130/t787/RESULTS.json"
    old = read(old_doc)["results"]
    old_contract = read(T787 / "INPUT_CONTRACT.json")["tasks"]
    narrow_doc = DOCS / "day_20261206/t865_narrow_training_root_reference"
    narrow_path = T865 / "main_result.json"
    narrow = read(narrow_path)
    assert narrow["policy_sha256"] == old["candidate_policy"] == POLICY
    assert narrow["rows"] == read(T865 / "audit_result.json")["rows"]
    index = narrow_doc / "RESTORE_INDEX.json"
    assert sha(index) == read(narrow_doc / "BACKUP_READBACK_RECEIPT.json")["restore_index"]["sha256"]
    narrow_rows = {row["path"]: row["sha256"] for row in read(index)["members"]}
    for i in range(16, 22):
        sources.append((T786 / f"episode_{i:02d}.npz", baseline["raw_hashes"][i], baseline_doc, baseline_contract))
    for row in old["paired_rows"]:
        sources.append((T787 / row["record"], row["sha256"], old_doc, old_contract))
    for i, row in enumerate(narrow["rows"]):
        path = T865 / f"episode_{i:02d}.npz"
        assert narrow_rows[relative(path)] == row["raw_sha256"]
        sources.append((path, row["raw_sha256"], narrow_path, None))

    for path, digest, audit, contract in sources:
        assert sha(path) == digest
        with np.load(path, allow_pickle=False) as raw:
            name, policy = raw["task"].item(), raw["policy"].item()
            assert policy == POLICY and name not in references
            reset = reset_values(raw["states"][0], raw["initial"], raw["scene"].item(), raw["goal"])
            job, is_field = jobs[name], name in fields
            if contract is None:
                assert not raw["stochastic"].any() and int(raw["step_cap"]) == job["case"]["step_cap"]
            else:
                assert raw["seed"].item() == -1
                archived = contract[name]["job"]
                assert {k: v for k, v in job.items() if k != "initial_contract"} == {
                    k: v for k, v in archived.items() if k != "initial_contract"}
                assert reset == archived["initial_contract"]
            if is_field:
                assert reset == fields[name]["reset"]
            steps = int(raw["counts"].sum())
            assert steps <= job["case"]["step_cap"]
            event = outcome(raw["flags"], np.vstack((raw["poses"], raw["last_pose"])), is_field)
        references[name] = dict(outcome=event, steps=steps, source=relative(path),
                                sha256=digest, audited_report=relative(audit))
        pins[relative(path)], pins[relative(audit)] = digest, sha(audit)
    for path in (baseline_doc.with_name("INPUT_CONTRACT.json"), T787 / "INPUT_CONTRACT.json", index, T865 / "audit_result.json"):
        pins[relative(path)] = sha(path)
    return references


def build():
    base = read(T665)
    jobs = {job["id"]: job for job in base["evaluation_jobs"]}
    assert len(jobs) == 407 and len(base["before_success_ids"]) == 384
    model = T786 / "after_batch_4.pt"
    assert sha(model) == CHECKPOINT
    pins = {relative(path): sha(path) for path in (Path(__file__).resolve(), T665, T502, model)}
    fields = field_sources(jobs, pins)
    candidates = candidate_sources(jobs, fields, pins)
    rows, grouped = [], {}
    success = set(base["before_success_ids"])
    for name, job in jobs.items():
        original = fields.get(name)
        baseline = original["outcome"] if original else "arrival" if name in success else "nonarrival"
        assert (baseline == "arrival") == (name in success)
        candidate = candidates.get(name)
        cohort = f"fullfield_{job['sector_offset']}" if original else str(int(job["case"]["distance_m"]))
        rows.append(dict(id=name, cohort=cohort, distance_m=job["case"]["distance_m"],
                         step_cap=job["case"]["step_cap"], T501=baseline, T786=candidate,
                         original_global_reset=original, job=job))
        grouped.setdefault(cohort, Counter()).update(["tasks", f"T501_{baseline}",
                                                       f"T786_{candidate['outcome']}" if candidate else "T786_missing"])
    return dict(scope="original Stage static panel, frozen T501 and T786", policy=POLICY,
                checkpoint_sha256=CHECKPOINT, tasks=rows, grouped=grouped, inputs_sha256=pins)


if __name__ == "__main__":
    output = build()
    DOC.mkdir(parents=True, exist_ok=True)
    with (DOC / "FIXED_PANEL.json").open("x") as stream:
        json.dump(output, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(output["grouped"], ensure_ascii=False, indent=2))
