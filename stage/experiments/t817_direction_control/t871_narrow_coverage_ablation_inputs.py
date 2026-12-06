"""Match nominal and perturbed deterministic labels at eight fixed time blocks."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import t853_t786_matched_response_manifest as matched
from three_arm_backup import RECEIPT_STATE, sync


DOC = matched.DOC.with_name("t871_narrow_coverage_ablation_inputs")
RUN = matched.RUN.with_name("t871_narrow_coverage_ablation_inputs")
WIDE_PARENT_DOC = DOC.with_name("t870_wide_parent_old_baseline")
NARROW_RESULT = DOC.with_name("t858_frozen_response_panel")
ROOT = matched.ROOT
supervisor = matched.supervisor


def digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def load(path, sha, policy, ownership, np):
    file = ROOT/path
    assert sync.file_sha(file) == sha
    with np.load(file, allow_pickle=False) as src:
        record = {key: src[key] for key in ("policy","ownership","states","actions","native_counts",
                                           "stochastic","end_flags","raw_actions")}
    assert record["policy"].item() == policy
    assert np.flatnonzero(record["ownership"]).tolist() == ownership and not record["stochastic"].any()
    assert record["end_flags"][-1].tolist() == [False,True,False] and not record["end_flags"][:-1].any()
    assert record["actions"].dtype == np.float32
    assert np.array_equal(record["states"][1:,117:119],record["actions"][:-1])
    return record


def index(path, sha, record, rows):
    return dict(path=path, sha256=sha, rows=rows.tolist(), complete_history_start_row=0,
                executable_f32_label_sha256=digest(record["actions"][rows]),
                complete_prefix_states_sha256=digest(record["states"][:int(rows.max())+1]))


def family_manifest(family, auth, np):
    policy = auth["policy_sha256"]
    assert family["policy_sha256"] == policy
    cut = family["forced_row"]
    center_path, center_sha = family["nominal_path"], family["nominal_sha256"]
    center = load(center_path, center_sha, policy, [], np)
    branches, inputs = [], []
    for side in matched.BRANCHES:
        entry = family["branch_label_index"][side]
        trace = load(entry["path"],entry["sha256"],policy,[cut],np)
        branches.append(trace)
        inputs.append(entry)
    first = cut+1
    stop = min(len(r["actions"]) for r in (center,*branches))
    span = stop-first-1
    blocks = auth["blocks_per_family"]
    if span < 2*blocks:
        return dict(family=family["family"], task=family["task"], qualified=False,
                    reason="INSUFFICIENT_POST_FORK_TIME_BLOCKS", shared_rows=[first,stop])
    starts = first+((2*np.arange(blocks)+1)*span)//(2*blocks)
    nominal = np.stack((starts,starts+1),axis=1).ravel()
    assert int(nominal[-1]) < stop and np.all(np.diff(starts) >= 2)
    for trace in (center,*branches):
        assert np.all(trace["native_counts"][:int(nominal[-1])] == 100)
    negative, positive = branches
    diff = negative["actions"][starts].view(np.uint32) != positive["actions"][starts].view(np.uint32)
    center_clip = (np.abs(center["raw_actions"][nominal])>1).sum(axis=0)
    fork_clip = np.stack([(np.abs(trace["raw_actions"][starts])>1).sum(axis=0) for trace in branches]).sum(axis=0)
    return dict(family=family["family"], task=family["task"], qualified=bool(diff.any()), shared_rows=[first,stop],
                paired_start_steps=(starts*100).tolist(), center_start_steps=(nominal*100).tolist(),
                center_command_saturated=center_clip.tolist(), perturbed_command_saturated=fork_clip.tolist(),
                pairs_different_per_axis=diff.sum(axis=0).tolist(), labels_per_arm=2*blocks,
                nominal=index(center_path,center_sha,center,nominal),
                perturbed={side:index(entry["path"],entry["sha256"],trace,starts)
                           for side,entry,trace in zip(matched.BRANCHES,inputs,branches,strict=True)})


def solve(auth):
    isolation = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    for folder in (matched.DOC, WIDE_PARENT_DOC, NARROW_RESULT):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    original = sync.read(matched.RUN/"main_result.json")
    assert original["train_only"] and [r["family"] for r in original["families"]] == auth["source_families"]

    import numpy as np

    results = []
    for family in original["families"]:
        supervisor.check_resources()
        results.append(family_manifest(family,auth,np))
    assert time.time() < auth["stop_epoch"]
    count = sum(row.get("labels_per_arm",0) for row in results)
    assert count <= auth["max_labels_per_arm"]
    encoded = json.dumps(results,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return dict(state="NARROW_COVERAGE_ABLATION_INPUTS_MEASURED", families=results,
                qualified=all(row["qualified"] for row in results),
                manifest_sha256=hashlib.sha256(encoded).hexdigest(), family_weight=.5,
                perturbation_weights=[.5,.75], native_physics_steps=0, optimizer_steps=0, model_calls=0,
                duration_contract=dict(native=0,physics=0,commands=0,labels_per_arm=count),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC,supervisor.RUN,supervisor.ENTRY = DOC,RUN,Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
