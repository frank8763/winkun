"""Validate a buffered KL projector and conditionally run one new paired sequence."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import supervise_model_validation as supervisor
import three_arm_driver as driver
import three_arm_overnight as archived
from three_arm_backup import RECEIPT_STATE, sync


ROOT = archived.ROOT
DOC = ROOT / "stage/docs/day_20261206/t817_kl_repair"
OUTPUT = ROOT / "stage/runs/t817_direction_control/kl_solver_comparison"
ENTRY = Path(__file__).resolve()
OFFLINE = "archived-qualification"
ARCHIVES = ("s1-b1", "s2-b1", "s3-b1")
BLOCKS = ("block-1", "block-2", "block-3")
SEEDS = tuple(tuple(range(n,n+4)) for n in (2026120637,2026120641,2026120645))
INNER_FACTOR = 0.9999
ORIGINAL_PROJECT = archived.project


def paths(label):
    return DOC/label, OUTPUT/label


def guarded(deadline):
    assert time.time() < deadline
    try:
        archived.isolated()
    except RuntimeError as exc:
        if str(exc) != "Other research line overlaps Stage physical cores":
            raise
        supervisor.wait_for_clear_cores(deadline)
        archived.isolated()


def buffered_project(logic, original, actor, params, proposal, groups, anchor, floor, name, auth, guard):
    if name != "K":
        return ORIGINAL_PROJECT(logic, original, actor, params, proposal, groups, anchor, floor, name, auth, guard)
    learner = logic.L
    torch = learner.torch
    vector = torch.nn.utils.parameters_to_vector
    states, features, reference, _ = anchor
    limit = auth["kl_mean_limit"]
    radius = auth["shared_projection_radius"]
    target = limit*INNER_FACTOR
    max_attempts = auth["shared_max_linear_proposals"]
    trace = []
    for attempt in range(max_attempts+1):
        guard()
        offset = (vector(params).detach()-proposal).numpy()
        measured = archived.metric(logic, original, actor, groups, states, reference)
        correction = float(np.linalg.norm(offset))
        accepted = measured["kl_mean"] <= limit and measured["ppo"] >= floor and correction <= radius
        trace.append(dict(measured, accepted=accepted, correction_norm=correction))
        if accepted or attempt == max_attempts:
            return accepted, trace
        location = learner.M.location(actor, features)
        kl = (location-torch.from_numpy(reference)).square().sum(-1).mean()/(2*auth["sigma"]**2)
        kl_gradient = vector(torch.autograd.grad(kl, params)).detach().numpy()
        ppo_gradient = original.ppo_gradient(learner, actor, groups, params).numpy()
        ppo_rhs = float(ppo_gradient @ offset + floor-measured["ppo"]+64*np.finfo(np.float64).eps)
        kl_rhs = float(measured["kl_mean"]-target-kl_gradient @ offset)
        delta, note = archived.closest_point(np.stack((ppo_gradient,-kl_gradient)), np.array((ppo_rhs,kl_rhs)),
                                             radius, working_set_polish=True)
        trace[-1].update(linearized=note, kl_linear_target=target)
        if delta is None:
            return False, trace
        original.copy_vector(torch, params, proposal+torch.from_numpy(delta))
    raise AssertionError("Projection budget exhausted")


def qualification(audit):
    doc, run = paths(OFFLINE)
    auth = sync.read(doc/"AUTHORIZATION.json")
    assert auth["archives"] == list(ARCHIVES) and auth["inner_factor"] == INNER_FACTOR
    assert auth["max_native"] == auth["max_physics"] == auth["max_optimizer_steps"] == 0
    deadline = auth["stop_epoch"]
    isolation = supervisor.wait_for_clear_cores(deadline)
    started = time.monotonic()
    def guard():
        guarded(deadline)

    panel, logic, _, _ = archived.modules()
    import outcome_margin as original

    p, learner = panel.P, logic.L
    torch = learner.torch
    def forbid(*_args, **_kwargs):
        raise RuntimeError("Archived qualification permits projection gradients only")
    logic.Native.start = logic.Native.collect = torch.optim.Adam.step = torch.Tensor.backward = forbid

    contract = p.read(archived.DOC/"DRAFT_CONTRACT.json")
    protection = contract["protection"]
    assert all(auth[key] == val for key,val in protection.items())
    actor, value, _, _ = archived.unchanged_parent(learner, p, logic, original, contract)
    params = tuple(learner.M.L.variables(actor))
    vector = torch.nn.utils.parameters_to_vector
    initial = vector(params).detach().clone()
    history = p.checked(dict(path=str(archived.PRIOR/"episode_03.npz"),
                             sha256=contract["inputs"]["anchor_record_sha256"]))
    old = panel.restore_record(logic, logic.load(history))
    reference = archived.means(learner, actor, old["states"])
    assert np.array_equal(reference, old["locations"]) and len(reference) == contract["inputs"]["anchor_rows"]
    features = learner.M.features(actor, old, contract["inputs"]["anchor_task"], contract["inputs"]["anchor_record_sha256"])
    anchor = (old["states"], features, reference, old["actions"].astype(np.float64))
    new_task = contract["evaluation"]["order"][-1]
    cases = {}
    for label in ARCHIVES:
        guard()
        source_doc, source = archived.paths(label)
        source_auth = p.read(source_doc/"AUTHORIZATION.json")
        result = p.read(source/"main_result.json")
        assert source_auth["shared"] and result["first_raw_proposals_equal"]
        job = p.read(source/"INPUT_CONTRACT.json")["tasks"][new_task]["job"]
        original.copy_vector(torch, params, initial)
        data, observed = [], []
        for i, seed in enumerate(source_auth["seeds"]):
            guard()
            row = result["rows"][i]
            assert row["seed"] == seed and row["task"] == new_task and row["arm"] == "shared"
            file = p.checked(dict(path=str(source/f"episode_{i:02d}.npz"),sha256=row["raw_sha256"]))
            measured = panel.read_episode(logic,actor,file,new_task,job,record_slot=archived.SLOT,policy_seed=seed)
            assert all(row[key] == value for key,value in measured.items())
            observed.append(measured)
            data.append(panel.restore_record(logic,logic.load(file)))
        groups = panel.E.common_batch(learner,actor,value,data,observed)
        advantage = torch.from_numpy(np.load(source/"K_advantages_01.npy",allow_pickle=False))
        assert torch.allclose(torch.cat([grp[-1] for grp in groups]),advantage,atol=1e-12,rtol=1e-12)
        lengths = [grp[-1].numel() for grp in groups]
        groups = [(*grp[:-1],a) for grp,a in zip(groups,advantage.split(lengths),strict=True)]
        study_trace = result["traces"]["K"]
        assert learner.M.digest([grp[-1] for grp in groups]) == study_trace["advantages_sha256"]
        before = initial
        seen, ledger = {}, []
        for step,saved in enumerate(study_trace["actor"],1):
            guard()
            proposal = torch.from_numpy(np.load(source/f"K_actor_proposal_{step:02d}.npy",allow_pickle=False))
            accepted = torch.from_numpy(np.load(source/f"K_actor_accepted_{step:02d}.npy",allow_pickle=False))
            proposal_sha = p.sha(proposal.numpy().tobytes())
            assert proposal_sha == saved["raw_proposal_vector_sha256"]
            key = (p.sha(before.numpy().tobytes()),proposal_sha,saved["raw_adam_state_sha256"])
            if key in seen:
                record = ledger[seen[key]-1]
                assert saved["accepted"] == record["old_accept"] and torch.equal(accepted,before)
                ledger.append(dict(step=step,duplicate_of=record["step"],old_accept=saved["accepted"],
                                   new_accept=record["new_accept"]))
                before = accepted
                continue
            seen[key] = step
            original.copy_vector(torch,params,before)
            previous = original.projection.ppo_objective(learner,actor,groups)
            original.copy_vector(torch,params,proposal)
            raw = archived.metric(logic,original,actor,groups,anchor[0],anchor[2])
            assert all(raw[k] == saved["proposal"][k] for k in raw)
            floor = max(previous,raw["ppo"])
            old_will_accept, old_trace = ORIGINAL_PROJECT(logic,original,actor,params,proposal,groups,anchor,
                                                          floor,"K",auth,guard)
            assert old_trace == saved["iterations"]
            assert old_will_accept == saved["accepted"]
            if old_will_accept:
                assert torch.equal(vector(params).detach(),accepted)
            else:
                assert torch.equal(accepted,before)
            original.copy_vector(torch,params,proposal)
            new_will_accept, new_trace = buffered_project(logic,original,actor,params,proposal,groups,anchor,
                                                          floor,"K",auth,guard)
            candidate = vector(params).detach()
            step_norm = float((candidate-before).norm())
            new_will_accept = bool(new_will_accept and step_norm > 0)
            if old_will_accept:
                assert new_will_accept and torch.equal(candidate,accepted)
            witness = {}
            if new_will_accept:
                verified = archived.metric(logic,original,actor,groups,anchor[0],anchor[2])
                correction = float((candidate-proposal).norm())
                assert verified["kl_mean"] <= auth["kl_mean_limit"]
                assert verified["ppo"] >= floor and correction <= auth["shared_projection_radius"]
                witness = dict(verified,correction=correction,step_norm=step_norm,policy_sha256=actor.phash())
                if not old_will_accept:
                    file = run/f"{label}-step-{step}-candidate.npy"
                    if audit:
                        assert np.array_equal(candidate.numpy(),np.load(file,allow_pickle=False))
                    else:
                        with file.open("xb") as stream:
                            np.save(stream,candidate.numpy(),allow_pickle=False)
                    witness["vector_sha256"] = sync.file_sha(file)
            ledger.append(dict(step=step,old_accept=old_will_accept,new_accept=new_will_accept,
                               proposal_sha256=proposal_sha,ppo_floor=floor,old_trace=old_trace,
                               new_trace=new_trace,witness=witness))
            before = accepted
        cases[label] = dict(ledger=ledger,unique_proposals=len(seen),
            rescued_unique_proposals=sum("duplicate_of" not in x and not x["old_accept"] and x["new_accept"] for x in ledger))
    passed = cases[ARCHIVES[0]]["rescued_unique_proposals"] > 0 and any(
        cases[label]["rescued_unique_proposals"] > 0 for label in ARCHIVES[1:])
    return dict(state="REPAIRED_KL_QUALIFIED" if passed else "REPAIRED_KL_NOT_QUALIFIED",
                gate_pass=passed,cases=cases,labels=list(ARCHIVES),inner_factor=INNER_FACTOR,
                duration_contract=dict(native=0,physics=0,commands=0),
                native_physics_steps=0,optimizer_steps=0,elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolation)


def archive_inputs(root):
    inputs = dict(root["fixed_inputs_sha256"])
    for label in ARCHIVES:
        doc, run = archived.paths(label)
        assert sync.read(doc/"EXECUTION.json")["audit_pass"]
        assert sync.read(doc/"BACKUP_READBACK_RECEIPT.json")["state"] == RECEIPT_STATE
        known = {row["path"]:row["sha256"] for row in sync.read(doc/"RESTORE_INDEX.json")["members"]}
        for path in (doc/"AUTHORIZATION.json",doc/"BACKUP_READBACK_RECEIPT.json"):
            inputs[str(path.relative_to(ROOT))] = sync.file_sha(path)
        files = [run/name for name in ("main_result.json","INPUT_CONTRACT.json","K_advantages_01.npy")]
        files += [run/f"episode_{i:02d}.npz" for i in range(4)]
        files += [run/f"K_actor_{kind}_{step:02d}.npy" for kind in ("proposal","accepted") for step in range(1,5)]
        for path in files:
            rel = str(path.relative_to(ROOT))
            inputs[rel] = sync.file_sha(path)
            assert inputs[rel] == known[rel]
    return inputs


def register_offline(root, protection):
    doc, _ = paths(OFFLINE)
    auth_file = doc/"AUTHORIZATION.json"
    if auth_file.exists():
        return sync.read(auth_file)
    now = time.time()
    auth = dict(protection,state="REGISTERED_ZERO_PHYSICS_KL_QUALIFICATION",
                unit="stage-t817-kl-repair-archived-qualification.service",preflight=False,seeds=[],
                archives=list(ARCHIVES),inner_factor=INNER_FACTOR,
                max_native=0,max_physics=0,max_commands=0,max_optimizer_steps=0,
                run_bytes_max=2*2**20,max_file_bytes=768*1024,main_limit_s=120,audit_limit_s=120,
                transport_limit_s=180,result_files=dict(main="main_result.json",audit="audit_result.json"),
                start_epoch=now,scout_wait_stop_epoch=now+350,stop_epoch=now+700,outer_stop=now+920,
                inputs_sha256=archive_inputs(root))
    doc.mkdir(exist_ok=True)
    with auth_file.open("x") as stream:
        json.dump(auth,stream,indent=2,allow_nan=False)
        stream.write("\n")
    return auth


def start(label, auth):
    doc, evidence = paths(label)
    intent = doc/"LAUNCH_INTENT.json"
    if intent.exists():
        assert sync.read(intent)["unit"] == auth["unit"]
        return
    assert not evidence.exists()
    driver.git_publish([doc/"AUTHORIZATION.json"],f"Lock T817 KL comparison {label}",auth["scout_wait_stop_epoch"])
    assert driver.activity(auth["unit"],auth["outer_stop"])["MainPID"] == "0"
    remaining = int(auth["stop_epoch"]-time.time())
    assert remaining > auth["main_limit_s"]+auth["audit_limit_s"]+100
    with intent.open("x") as stream:
        json.dump(dict(unit=auth["unit"],epoch=time.time()),stream)
    driver.call(["systemd-run","--user",f"--unit={auth['unit']}","-p",f"WorkingDirectory={ROOT}",
                 "-p","MemoryMax=8G","-p","MemorySwapMax=0","-p","CPUQuota=100%",
                 "-p","AllowedCPUs=14","-p","Nice=19","-p",f"RuntimeMaxSec={remaining}",
                 "/usr/bin/env",*driver.ENV,"taskset","-c","14",sys.executable,str(ENTRY),
                 "--label",label,"--supervise"],auth["outer_stop"],limit=15)


def summarize(records, missing, qualification_state, stop_reason):
    verdicts = {arm:dict(old_failures=[],new_safe=[],actor_steps=0,actor_move_l2=0) for arm in archived.ARMS}
    for data in records:
        for arm, row in data["verdicts"].items():
            verdict = verdicts[arm]
            verdict["old_failures"].append(row["old_lost"])
            verdict["new_safe"].append(row["new_safe"])
            verdict["actor_steps"] += row["accepted_updates"]
            verdict["actor_move_l2"] += sum(step["step_norm"] for step in data["traces"][arm]["actor"])
    for verdict in verdicts.values():
        verdict["joint_pass"] = (len(records)==3 and not any(verdict["old_failures"])
                                 and all(verdict["new_safe"][-2:]))
    return dict(state=stop_reason,qualification=qualification_state,missing=missing,arms=verdicts,
                counts={k:sum(row["duration_contract"][k] for row in records)
                        for k in ("native","physics","commands")})


def drive():
    assert os.sched_getaffinity(0) == {14}
    driver.paths,driver.OUTPUT = paths,OUTPUT
    driver.UNIT_PREFIX = "stage-t817-kl-repair-"
    root_file = DOC/"AUTHORIZATION.json"
    root = sync.read(root_file)
    root["fixed_inputs_sha256"][str(root_file.relative_to(ROOT))] = sync.file_sha(root_file)
    contract = sync.read(archived.DOC/"DRAFT_CONTRACT.json")
    assert root["fresh_training_seeds"] == [list(group) for group in SEEDS]
    assert set(seed for group in SEEDS for seed in group).isdisjoint(
        seed for series in contract["prospective_seed_groups"] for group in series for seed in group)
    used = int(driver.call(["du","-sb",str(OUTPUT.parents[1])],root["all_stop"]).split()[0])
    assert used+root["max_reserved_bytes"]+root["minimum_margin_bytes"] < root["runs_admission_bytes"]
    with (OUTPUT/"comparison_driver.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        offline = register_offline(root,contract["protection"])
        start(OFFLINE,offline)
        audited = driver.closeout(OFFLINE,root,offline)
        qualification_state = "INCOMPLETE"
        passed = False
        if audited:
            result = sync.read(paths(OFFLINE)[1]/"main_result.json")
            qualification_state = result["state"]
            passed = result["gate_pass"]
        complete, missing = [], list(BLOCKS)
        reason = "QUALIFICATION_GATE_NOT_PASSED"
        previous = None
        if passed:
            reason = "BLOCK_ENUMERATION_COMPLETE"
            for label,seeds,batch in zip(BLOCKS,SEEDS,contract["batches"],strict=True):
                auth = driver.register(label,list(seeds),batch,previous,OFFLINE,contract,root)
                start(label,auth)
                if not driver.closeout(label,root,auth):
                    reason = "BLOCK_AUDIT_INCOMPLETE"
                    break
                result = sync.read(paths(label)[1]/"main_result.json")
                complete.append(result)
                missing.remove(label)
                previous = label
                if label == BLOCKS[0] and result["verdicts"]["K"]["accepted_updates"] == 0:
                    reason = "K_NO_NONZERO_FIRST_BATCH_UPDATE"
                    break
        summary = summarize(complete,missing,qualification_state,reason)
        sync.save(DOC/"RESULTS.json",summary)
        driver.git_publish([DOC/"RESULTS.json"],"Summarize the bounded T817 repaired-K comparison",root["all_stop"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label",choices=(OFFLINE,*BLOCKS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--drive",action="store_true")
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    if args.drive:
        drive()
    else:
        doc, run = paths(args.label)
        if args.supervise:
            auth = sync.read(doc/"AUTHORIZATION.json")
            supervisor.DOC,supervisor.RUN,supervisor.ENTRY = doc,run,ENTRY
            supervisor.ENTRY_ARGS = ("--label",args.label)
            supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
            supervisor.PAUSE_ON_OVERLAP = True
            supervisor.main()
        else:
            if args.label == OFFLINE:
                result = qualification(args.audit)
            else:
                archived.paths,archived.project = paths,buffered_project
                result = archived.solve(args.label,args.audit)
            with (run/("audit_result.json" if args.audit else "main_result.json")).open("x") as stream:
                json.dump(result,stream,indent=2,allow_nan=False,default=archived.primitive)
                stream.write("\n")
