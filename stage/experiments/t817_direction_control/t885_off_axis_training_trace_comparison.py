"""Compare the exact paired training-root traces without simulation or learning."""

import argparse
import json
from pathlib import Path
import time

from three_arm_backup import RECEIPT_STATE, sync
import t874_narrow_outcome_trace_comparison as trace
import t884_off_axis_t786_training_nominal as nominal


ROOT = nominal.ROOT
DOC = nominal.DOC.with_name("t885_off_axis_training_trace_comparison")
RUN = nominal.RUN.with_name(DOC.name)
supervisor = nominal.supervisor
NARROW = ("t847_t786_old_training_nominal", "t837_deterministic_donor_goal")
EXACT_FIELDS = ("states", "actions", "poses", "next_poses", "native_counts", "end_flags",
                "hidden_before", "hold_sha256", "final_native_integration")


def checked_receipt(doc):
    assert sync.read(doc/"EXECUTION.json")["audit_pass"]
    assert sync.read(doc/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE


def exact_fields(left,right):
    with trace.np.load(left,allow_pickle=False) as a, trace.np.load(right,allow_pickle=False) as b:
        result = {}
        for key in EXACT_FIELDS:
            assert key in a and key in b
            x,y = a[key],b[key]
            result[key] = x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        return result


def solve(auth):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    assert auth["tasks"] == list(nominal.TASKS) and auth["threshold_m"] == .01
    checked_receipt(nominal.DOC)
    off = sync.read(nominal.RUN/"main_result.json")
    assert not off["missing"] and [row["task"] for row in off["rows"]] == auth["tasks"]
    assert off["policy_sha256"] == auth["policy_sha256"]
    jobs = sync.read(nominal.RUN/"INPUT_CONTRACT.json")["tasks"]
    rows = []
    for index,(task,source,off_row) in enumerate(zip(nominal.TASKS,NARROW,off["rows"],strict=True)):
        supervisor.check_resources()
        assert time.time() < auth["stop_epoch"]
        doc,run = DOC.with_name(source),RUN.with_name(source)
        checked_receipt(doc)
        narrow = sync.read(run/"main_result.json")["row"]
        assert narrow["task"] == task and narrow["safe"]
        saved = sync.read(run/"INPUT_CONTRACT.json")
        narrow_job = saved["tasks"][task]["job"] if "tasks" in saved else saved
        off_job = jobs[task]["job"]
        assert narrow_job["id"] == off_job["id"] == task
        assert narrow_job["case"]["step_cap"] == off_job["case"]["step_cap"]
        assert narrow_job["initial_contract"]["scene_sha256"] == auth["narrow_scene_sha256"]
        assert off_job["initial_contract"]["scene_sha256"] == auth["scene_sha256"]
        narrow_path,off_path = run/"episode_00.npz",nominal.RUN/f"episode_{index:02d}.npz"
        a,narrow_stats = trace.load_checked(task,narrow_path,dict(narrow,policy_sha256=auth["policy_sha256"]),narrow_job)
        b,off_stats = trace.load_checked(task,off_path,dict(off_row,policy_sha256=auth["policy_sha256"]),off_job)
        for key in ("initial","goal"):
            assert a[key].tobytes() == b[key].tobytes()
        fields = exact_fields(narrow_path,off_path)
        rows.append(dict(task=task,narrow=narrow_stats,off_axis=off_stats,byte_identical_fields=fields,
                         all_checked_fields_byte_identical=all(fields.values()),
                         aligned=trace.compare(a,b,auth["threshold_m"])))
    assert time.time() < auth["stop_epoch"]
    archived = sum(row[label]["physics"] for row in rows for label in ("narrow","off_axis"))
    return dict(state="OFF_AXIS_TRAINING_TRACES_COMPARED",rows=rows,model_calls=0,native_physics_steps=0,
                optimizer_steps=0,duration_contract=dict(native=0,physics=0,commands=0,archived_records=4,
                                                        archived_physics=archived),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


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
