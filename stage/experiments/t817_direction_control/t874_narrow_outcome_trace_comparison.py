"""Describe divergence in fixed, already audited narrow-layout evaluation traces."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from three_arm_backup import RECEIPT_STATE, sync
import t849_t792_saved_recovery_provenance as baseline
import t858_frozen_response_panel as full
import t862_layout_trace_comparison as trace
import t873_narrow_coverage_frozen_panel as sparse


ROOT = full.ROOT
DOC = sparse.DOC.with_name("t874_narrow_outcome_trace_comparison")
RUN = sparse.RUN.with_name("t874_narrow_outcome_trace_comparison")
supervisor = full.supervisor
TASKS = (sparse.TASKS[0],sparse.TASKS[3])
PAIRS = (("sparse_nominal","sparse_perturbed"),("sparse_perturbed","sparse_weighted"),
         ("full_perturbed","sparse_perturbed"),("full_weighted","sparse_weighted"))


def source_index():
    sources = []
    for experiment,id_map in (
        (sparse,{"nominal":"sparse_nominal","perturbed":"sparse_perturbed","response_weighted":"sparse_weighted"}),
        (full,{"ordinary":"full_perturbed","response_weighted":"full_weighted"}),
    ):
        output = sync.read(experiment.RUN/"main_result.json")
        assert not output["missing"] and len(output["rows"]) == len(experiment.REQUESTS)
        for index,((task,arm),row) in enumerate(zip(experiment.REQUESTS,output["rows"],strict=True)):
            assert (task,arm) == (row["task"],row["arm"])
            if task in TASKS:
                sources.append((task,id_map[arm],experiment.RUN/f"episode_{index:02d}.npz",row))
    valid = sync.read(baseline.RUN/"main_result.json")
    for task,slot in zip(TASKS,(4,8),strict=True):
        row = next(row for row in valid["panels"]["W"] if row["task"] == task)
        sources.append((task,"w_prime",baseline.RAW/f"episode_{slot:02d}.npz",dict(row,raw_sha256=row["sha256"])))
    return sources


def load_checked(task,path,outcome,job):
    assert sync.file_sha(path) == outcome["raw_sha256"]
    a = trace.record(path,True)
    identity = job["initial_contract"]
    assert a["task"].item() == task and a["policy"].item() == outcome["policy_sha256"]
    assert a["scene"].item() == identity["scene_sha256"]
    assert baseline.checksum(a["states"][0]) == identity["initial120_sha256"]
    assert baseline.checksum(a["initial"]) == identity["integration_sha256"]
    assert a["goal"].tolist() == identity["goal_xy"]
    assert int(a["times"][-1]) == outcome["physics"]
    assert np.all(a["durations"][:-1] == 100)
    with np.load(path,allow_pickle=False) as raw:
        assert int(raw["step_cap"]) == job["case"]["step_cap"]
        assert raw["seed"].tolist() == [-1,-1]
        assert np.isfinite(a["poses"]).all() and np.isfinite(a["actions"]).all()
        assert bool((raw["max_abs_xy"] > 7).any()) == outcome["boundary"]
    collision,goal,timeout = map(bool,a["flags"][-1])
    assert collision == outcome["collision"] and timeout == outcome["timeout"]
    assert (goal and not outcome["boundary"] and not collision and not timeout) == outcome["safe"]
    metrics = trace.distances(a)
    if "remaining_m" in outcome:
        assert abs(outcome["remaining_m"]-metrics["terminal_distance_m"]) < 1e-12
    return a,dict(policy_sha256=outcome["policy_sha256"],raw_sha256=outcome["raw_sha256"],
                  physics=outcome["physics"],collision=collision,goal=goal,timeout=timeout,
                  boundary=outcome["boundary"],safe=outcome["safe"],**metrics)


def compare(a,b,threshold):
    count = min(len(a["actions"]),len(b["actions"]))
    step = a["times"][:count]
    assert np.array_equal(step,b["times"][:count])
    commands = [x["actions"][:count] for x in (a,b)]
    differences = (commands[0].view(np.uint32) != commands[1].view(np.uint32)).any(axis=1)
    packets = (a["states"][:count].view(np.uint32) != b["states"][:count].view(np.uint32)).any(axis=1)
    separation = np.linalg.norm(a["poses"][:count,:2]-b["poses"][:count,:2],axis=1)
    heading = a["poses"][:count,2] != b["poses"][:count,2]
    changes = np.abs(commands[0].astype(np.float64)-commands[1])
    first_command_index = np.flatnonzero(differences)
    return dict(common_decisions=count,last_common_start_step=int(step[-1]),
                first_packet_difference_step=trace.first_step(packets,step),
                first_command_difference_step=trace.first_step(differences,step),
                first_position_difference_step=trace.first_step(separation>0,step),
                first_heading_difference_step=trace.first_step(heading,step),
                first_cm_separation_step=trace.first_step(separation>=threshold,step),
                max_aligned_position_difference_m=float(separation.max()),
                first_command_absolute_difference=changes[first_command_index[0]].tolist()
                if first_command_index.size else None,
                max_aligned_command_difference=changes.max(axis=0).tolist(),
                unpaired_steps=[int(x["times"][-1])-min(int(a["times"][-1]),int(b["times"][-1])) for x in (a,b)])


def solve(auth,audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    for folder in (sparse.DOC,full.DOC,baseline.DOC):
        assert sync.read(folder/"EXECUTION.json")["audit_pass"]
        assert sync.read(folder/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    assert auth["tasks"] == list(TASKS) and auth["threshold_m"] == .01
    sources = source_index()
    assert len(sources) == auth["archived_records"] == 12
    contract = sync.read(sparse.RUN/"INPUT_CONTRACT.json")
    legacy = sync.read(full.RUN/"INPUT_CONTRACT.json")
    old = sync.read(baseline.FIXED/"INPUT_CONTRACT.json")
    indexed = {task:{} for task in TASKS}
    for task,label,path,outcome in sources:
        supervisor.check_resources()
        job = contract["tasks"][task]["job"]
        assert job == legacy["tasks"][task]["job"] == old["tasks"][task]["job"]
        assert job["initial_contract"]["scene_sha256"] == auth["scene_sha256"]
        indexed[task][label] = load_checked(task,path,outcome,job)
    stage = "audit" if audit else "main"
    series = RUN/f"{stage}_trajectory_points.csv"
    with series.open("x",newline="") as file:
        writer = csv.writer(file,lineterminator="\n")
        writer.writerow(("task","configuration","physics_step","x_m","y_m","yaw_rad","goal_x_m","goal_y_m","sample"))
        for task, entries in indexed.items():
            for label,(data,_) in entries.items():
                positions = np.concatenate((data["poses"],data["terminal_pose"][None]))
                for index,(step,pose) in enumerate(zip(data["times"],positions,strict=True)):
                    writer.writerow((task,label,int(step),*map(float,pose),*map(float,data["goal"]),
                                     "terminal" if index == len(positions)-1 else "decision"))
    comparisons = {}
    outcomes = {}
    for task, entries in indexed.items():
        comparisons[task] = [dict(left=left,right=right,
                                  **compare(entries[left][0],entries[right][0],auth["threshold_m"]))
                             for left,right in PAIRS]
        outcomes[task] = {label:row for label,(_,row) in entries.items()}
    assert time.time() < auth["stop_epoch"]
    accounted = sum(row["physics"] for family in outcomes.values() for row in family.values())
    return dict(state="NARROW_CLOSED_LOOP_TRACE_DIFFERENCES_MEASURED", outcomes=outcomes, comparisons=comparisons,
                series_sha256=sync.file_sha(series),series_bytes=series.stat().st_size,model_calls=0,
                native_physics_steps=0,optimizer_steps=0,
                duration_contract=dict(native=0,physics=0,commands=0,archived_records=len(sources),
                                       archived_physics=accounted),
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
        result = solve(auth,args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
