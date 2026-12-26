"""Compare the two frozen controllers' feedback on fixed paired training histories."""

import argparse
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "response_feedback"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor
EPSILON = 1e-6


def load_branch(family, label):
    index = family["branch_label_index"][label]
    path = core.ROOT / index["path"]
    assert core.sha(path.read_bytes()) == index["sha256"]
    with np.load(path, allow_pickle=False) as disk:
        arrays = {key:disk[key] for key in (
            "states", "actions", "policy", "task", "seed", "native_counts", "ownership",
            "end_flags", "hold_sha256", "scene", "initial_native_integration", "task_goal_xy",
            "max_abs_xy")}
    start, stop = index["start_row"], index["stop_row_exclusive"]
    assert index["complete_history_start_row"] == 0 and stop-start == family["pairs"]
    assert arrays["task"].item() == family["task"] and arrays["policy"].item() == family["policy_sha256"]
    assert arrays["seed"].tolist() == [-1,-1] and np.flatnonzero(arrays["ownership"]).tolist() == [start-1]
    assert arrays["end_flags"][-1].tolist() == [0,1,0] and not arrays["end_flags"][:-1].any()
    assert float(arrays["max_abs_xy"].max()) <= 7.
    assert type(start) is int and stop <= len(arrays["states"])
    assert core.same(arrays["states"][1:, 117:119], arrays["actions"][:-1])
    assert core.sha(arrays["actions"][start:stop].tobytes()) == index["executable_f32_label_sha256"]
    assert int(arrays["native_counts"][stop-1]) == index["last_hold_physics_steps"]
    return arrays, slice(start,stop)


def predictions(torch, models, states, audit, check):
    with torch.no_grad():
        if audit:
            output = []
            for actor in models:
                actor.reset_noise()
                actor.sample = False
                carry = None
                rows = []
                for state in states:
                    check()
                    action, _, carry, _ = actor.step(torch.from_numpy(state[None]),carry)
                    rows.append(action[0].numpy().copy())
                output.append(rows)
            return np.stack(output,axis=1)
        mix = core.Mixture(torch,*models)
        rows = []
        for state in states:
            check()
            rows.append(mix.commands(state))
        return np.asarray(rows)


def axis_statistics(keep, adapt):
    keep_active, adapt_active = np.abs(keep)>EPSILON, np.abs(adapt)>EPSILON
    same_sign = np.signbit(keep) == np.signbit(adapt)
    both_active = keep_active & adapt_active
    difference = keep - adapt
    values = lambda x: round(float(x),10)
    adapt_rms = float(np.sqrt(np.mean(adapt**2)))
    difference_rms = float(np.sqrt(np.mean(difference**2)))
    return dict(
        same_direction=int(np.count_nonzero(both_active & same_sign)),
        opposite_direction=int(np.count_nonzero(both_active & ~same_sign)),
        t501_near_zero=int(np.count_nonzero(~keep_active & adapt_active)),
        t786_near_zero=int(np.count_nonzero(keep_active & ~adapt_active)),
        both_near_zero=int(np.count_nonzero(~keep_active & ~adapt_active)),
        t501_first=values(keep[0]), t786_first=values(adapt[0]),
        t501_median_absolute=values(np.median(np.abs(keep))),
        t786_median_absolute=values(np.median(np.abs(adapt))),
        t786_rms=values(adapt_rms), difference_rms=values(difference_rms),
        difference_peak=values(np.abs(difference).max()),
        relative_rms=values(difference_rms/adapt_rms) if adapt_rms>EPSILON else None)


def analyze(torch, models, family, audit, check):
    negative, rows = load_branch(family,"negative")
    positive, positive_rows = load_branch(family,"positive")
    assert positive_rows == rows
    forced = rows.start-1
    for key in ("scene", "initial_native_integration", "task_goal_xy"):
        assert core.same(negative[key],positive[key])
    for key, end in (("states",rows.start), ("hold_sha256",forced), ("actions",forced)):
        assert core.same(negative[key][:end],positive[key][:end])
    delta_forced = (positive["actions"][forced].astype(np.float64) -
                    negative["actions"][forced].astype(np.float64))
    assert np.allclose(delta_forced, [0.,.10], rtol=0.,atol=2e-7)
    starts = [np.r_[0,np.cumsum(branch["native_counts"][:-1])][rows] for branch in (negative,positive)]
    assert core.same(*starts)
    branches = []
    for archive in (negative,positive):
        output = predictions(torch,models,archive["states"][:rows.stop],audit,check)
        autonomous = archive["ownership"][:rows.stop] == 0
        assert core.same(output[autonomous,1],archive["actions"][:rows.stop][autonomous])
        branches.append(output[rows].astype(np.float64))
    delta = branches[1]-branches[0]
    metrics = {label:axis_statistics(delta[:,0,axis],delta[:,1,axis])
               for axis,label in enumerate(("drive","steer"))}
    assert all(sum(x[k] for k in ("same_direction","opposite_direction","t501_near_zero","t786_near_zero","both_near_zero"))
               == family["pairs"] for x in metrics.values())
    return dict(task=family["task"], pairs=family["pairs"], first_aligned_physics_step=int(starts[0][0]),
                causal_rows=2*rows.stop, archive_physics=[int(a["native_counts"].sum()) for a in (negative,positive)],
                axes=metrics, responses_sha256=core.sha(delta.tobytes()))


def solve(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    cutoff = min(auth["stop_epoch"],time.time()+limit)-5.
    check = make_guard(cutoff,audit=True)
    sources = core.read(DOC/"SOURCES.json")
    assert sources["data_role"] == "training_only" and sources["permitted_new_physics"] == 0
    assert [item["pairs"] for item in sources["families"]] == [94,66]

    from g_seed0_pressure import modules

    _, logic, _, _ = modules()
    logic.Native.start = logic.Native.collect = core.forbid
    keep, adapt, backbone = core.load_models(logic,auth)
    summaries = [analyze(logic.L.torch,(keep,adapt),item,audit,check) for item in sources["families"]]
    ratios = [row["axes"]["steer"]["relative_rms"] for row in summaries]
    indistinct = all(x is not None and x <= .10 for x in ratios)
    causal = sum(row["causal_rows"] for row in summaries)
    assert causal == 640
    return dict(state="FROZEN_BRANCH_PAIRED_FEEDBACK_MEASURED", family_summaries=summaries,
                small_relative_steering_difference=indistinct, causal_rows=causal,
                new_native=0,native_physics_steps=0,optimizer_steps=0,
                backbone_sha256=backbone, elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
