"""Compare an equal-size positive replay correction and consequence margins."""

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
import three_arm_overnight as study
from three_arm_backup import RECEIPT_STATE, sync
from three_arm_kl_repair import guarded


ROOT = study.ROOT
DOC = ROOT/"stage/docs/day_20261206/t818_recovery_memory"
OUTPUT = ROOT/"stage/runs/t817_direction_control/t818_recovery_memory"
SOURCE_DOC = ROOT/"stage/docs/day_20261206/t817_kl_repair"
SOURCE = ROOT/"stage/runs/t817_direction_control/kl_solver_comparison"
ENTRY = Path(__file__).resolve()
OFFLINE, NATIVE = "qualification", "closed-loop"
RECOVERY = "qualification-audit-recovery"
NATIVE_RECOVERY = "closed-loop-entry-recovery"
PARTIAL_AUDIT = "partial-closed-loop-audit"
ARMS = ("P","D")
TASKS = ("dev_task6_21","hold_task6_06","t502_field_sector0_offset1")
LABELS = ("seed2","seed3")
ROW_INDEXES = (12,15,18)


def paths(label):
    return DOC/label, OUTPUT/label


def load_source(learner, p, label):
    source = SOURCE/label
    result = p.read(source/"main_result.json")
    row = result["checkpoints"]["U"]
    saved = learner.torch.load(p.checked(dict(path=str(source/"U.pt"),sha256=row["file_sha256"])),
                               map_location="cpu",weights_only=True)
    assert learner.M.digest(saved) == row["state_sha256"]
    actor, value, _, _ = study.clone_state(learner,saved)
    assert actor.phash() == row["policy_sha256"]
    return result, actor, value


def source_panels(before, after):
    def extract(result):
        rows = [result["rows"][i] for i in ROW_INDEXES]
        assert tuple(row["task"] for row in rows) == TASKS
        assert all(row["arm"]=="U" and row["seed"] is None for row in rows)
        return rows
    previous, final = extract(before), extract(after)
    assert [row["safe"] for row in previous] == [True,True,False]
    assert [row["safe"] for row in final] == [False,True,True] and final[0]["collision"]
    return previous, final


def qualification(auth, run, audit, started, isolation):
    panel, logic, _, _ = study.modules()
    import outcome_margin as original
    from seed2_qualified_label import load as seed2

    p, learner, torch = panel.P, logic.L, logic.L.torch
    def forbid(*_args,**_kwargs):
        raise RuntimeError("T818 qualification permits projection gradients and saved inputs only")
    logic.Native.start = logic.Native.collect = torch.Tensor.backward = torch.optim.Adam.step = forbid
    deadline = auth["stop_epoch"]
    def guard():
        guarded(deadline)

    before, parent, value = load_source(learner,p,"block-2")
    after, actor, _ = load_source(learner,p,"block-3")
    source_panels(before,after)
    assert learner.M.L.fixed_hash(parent) == learner.M.L.fixed_hash(actor)
    params = tuple(learner.M.L.variables(actor))
    flat = torch.nn.utils.parameters_to_vector
    origin = flat(params).detach().clone()
    archived_end = np.load(SOURCE/"block-3/U_actor_accepted_04.npy",allow_pickle=False)
    assert np.array_equal(origin.numpy(),archived_end)
    groups_source = p.read(SOURCE/"block-3/INPUT_CONTRACT.json")["tasks"]
    assert tuple(groups_source) == TASKS
    records, observed = [], []
    for i,row in enumerate(after["rows"][:4]):
        guard()
        assert row["task"] == TASKS[2] and row["arm"]=="U" and row["seed"] is not None
        data = p.checked(dict(path=str(SOURCE/f"block-3/episode_{i:02d}.npz"),sha256=row["raw_sha256"]))
        probe = panel.read_episode(logic,parent,data,row["task"],groups_source[row["task"]]["job"],
                                   record_slot=study.SLOT,policy_seed=row["seed"])
        assert all(row[k] == item for k,item in probe.items())
        observed.append(probe)
        records.append(panel.restore_record(logic,logic.load(data)))
    assert all(row["safe"] for row in observed)
    groups = panel.E.common_batch(learner,parent,value,records,observed)
    saved = torch.from_numpy(np.load(SOURCE/"block-3/U_advantages_01.npy",allow_pickle=False))
    lengths = [group[-1].numel() for group in groups]
    assert torch.allclose(torch.cat([group[-1] for group in groups]),saved,atol=1e-12,rtol=1e-12)
    groups = [(*group[:-1],var) for group,var in zip(groups,saved.split(lengths),strict=True)]
    assert learner.M.digest([group[-1] for group in groups]) == after["traces"]["U"]["advantages_sha256"]
    floor = original.projection.ppo_objective(learner,actor,groups)
    assert floor == after["traces"]["U"]["actor"][-1]["final"]["ppo"]

    _, base, _, _, _ = original.experiment.load_start(logic)
    assert learner.M.L.fixed_hash(base) == learner.M.L.fixed_hash(actor)
    labels = (seed2(logic,base,original),original.branch_label(logic,base,"seed3"))
    directions = torch.stack([label[6] for label in labels])
    fail_commands = torch.stack([label[4] for label in labels])
    target_commands = torch.stack([label[5] for label in labels])
    selected = [{key:label[0][key][label[3]:label[3]+1] for key in ("f","logits")} for label in labels]

    def diff_commands():
        return torch.stack([(learner.M.location(actor,features)[0]+.05*label[2][label[3]]).clamp(-1,1)
                            for features,label in zip(selected,labels,strict=True)])

    def actual_commands(q):
        return torch.stack([original.projection.single_row_commands(logic,q,label[1],label[2])[label[3]].double()
                            for label in labels])

    def scores(commands):
        return ((commands-fail_commands)*directions).sum(dim=1)

    initial = actual_commands(parent)
    raw = actual_commands(actor)
    initial_scores, raw_scores = scores(initial), scores(raw)
    target_scores = torch.maximum(initial_scores,raw_scores)
    memory_delta = initial_scores-raw_scores
    radius = auth["radius"]
    roundoff = directions.abs().sum(dim=1).numpy()*np.finfo(np.float32).eps

    def measure():
        current = actual_commands(actor)
        return dict(commands=current.tolist(),score=scores(current).tolist(),
                    mseloss=float((current-target_commands).square().mean()),
                    ppo=original.projection.ppo_objective(learner,actor,groups),
                    norm=float((flat(params).detach()-origin).norm()),policy_sha256=actor.phash())

    raw_measure = measure()
    iterations = []
    d_vector = None
    if bool((memory_delta>0).any()):
        for proposal in range(7):
            guard()
            m = measure()
            iterations.append(m)
            if (np.array(m["score"])>=target_scores.numpy()).all() and m["ppo"]>=floor and 0<m["norm"]<=radius:
                d_vector = flat(params).detach().clone()
                break
            if proposal == 6:
                break
            offset = (flat(params).detach()-origin).numpy()
            s = scores(diff_commands())
            jac = np.stack([flat(torch.autograd.grad(value,params,retain_graph=i+1<len(labels))).detach().numpy()
                            for i,value in enumerate(s)])
            g = original.ppo_gradient(learner,actor,groups,params).numpy()
            shortfall = target_scores.numpy()-np.array(m["score"])
            inward = np.where(shortfall>0,roundoff,0.)
            rhs = np.r_[g @ offset + floor-m["ppo"] + 64*np.finfo(np.float64).eps,
                        jac @ offset + shortfall+inward]
            delta, note = study.closest_point(np.vstack((g,jac)),rhs,radius,working_set_polish=True)
            m["linearized"] = note
            if delta is None:
                break
            original.copy_vector(torch,params,origin+torch.from_numpy(delta))
    outputs, control_trials = {}, []
    reason = "NO_OLD_MEMORY_MARGIN_DECLINE" if not iterations else "NO_QUALIFIED_DIRECTIONAL_CANDIDATE"
    if d_vector is not None:
        directional = measure()
        dose = directional["norm"]
        original.copy_vector(torch,params,origin)
        g_p = original.ppo_gradient(learner,actor,groups,params)
        g_r = -flat(torch.autograd.grad((diff_commands()-target_commands).square().mean(),params)).detach()
        reason = "DEGENERATE_CONTROL_DIRECTION"
        if float(g_p.norm())>0 and float(g_r.norm())>0:
            g, m = g_p/g_p.norm(), g_r/g_r.norm()
            dot = float(m @ g)
            perp = m-dot*g
            unit_h = perp/perp.norm() if float(perp.norm()) > 1e-12 else None
            def control(beta):
                guard()
                direction = g if unit_h is None else (max(0.,1-beta*beta)**.5)*unit_h+beta*g
                original.copy_vector(torch,params,origin+dose*direction)
                measured = measure()
                control_trials.append(dict(beta=beta,**measured))
                return measured

            low, high = min(1.,max(0.,dot)),1.
            positive = control(low)
            if positive["ppo"] < floor and unit_h is not None and control(high)["ppo"] >= floor:
                for _ in range(24):
                    middle = (low+high)/2
                    if control(middle)["ppo"]>=floor:
                        high = middle
                    else:
                        low = middle
                positive = control(high)
            reason = "MATCHED_CONTROL_FAILED_EXACT_GATE"
            if (positive["ppo"] >= floor and positive["mseloss"] < raw_measure["mseloss"]
                and abs(positive["norm"]-dose)<=1e-11 and positive["commands"]!=raw_measure["commands"]
                and directional["commands"]!=raw_measure["commands"]
                and positive["commands"]!=directional["commands"]):
                assert positive["policy_sha256"]!=directional["policy_sha256"]
                for arm,vec,m in (("P",flat(params).detach().clone(),positive),("D",d_vector,directional)):
                    file = run/f"{arm}.npy"
                    if audit:
                        assert np.array_equal(vec.numpy(),np.load(file,allow_pickle=False))
                    else:
                        with file.open("xb") as stream:
                            np.save(stream,vec.numpy(),allow_pickle=False)
                    outputs[arm] = dict(m,vector_sha256=sync.file_sha(file))
                reason = "QUALIFIED"
    return dict(state=reason,gate_pass=(reason=="QUALIFIED"),baseline_new_safe=True,baseline_old_lost=["dev_task6_21"],
                input_policy=parent.phash(),baseline_policy=after["checkpoints"]["U"]["policy_sha256"],
                initial_commands=initial.tolist(),initial_scores=initial_scores.tolist(),
                labels={name:dict(receipt_sha256=label[-1],failed=label[4].tolist(),rescued=label[5].tolist(),
                                 intervention_index=label[3]) for name,label in zip(LABELS,labels,strict=True)},
                raw=raw_measure,target_score=target_scores.tolist(),directional_trials=iterations,
                control_trials=control_trials,candidates=outputs,duration_contract=dict(native=0,physics=0,commands=0),
                native_physics_steps=0,optimizer_steps=0,elapsed_seconds=time.monotonic()-started,
                isolation_sampled_seconds=isolation)


def native_panel(auth, run, audit, started, isolation):
    panel, logic, _, factory = study.modules()
    import outcome_margin as original

    p, learner, torch = panel.P, logic.L, logic.L.torch
    offline_doc, offline_run = paths(OFFLINE)
    q = p.read(offline_run/"main_result.json")
    assert q["gate_pass"] and p.read(offline_doc/"BACKUP_READBACK_RECEIPT.json")["state"]==RECEIPT_STATE
    audit_label = auth.get("qualification_audit_label",OFFLINE)
    audit_doc, audit_run = paths(audit_label)
    assert p.read(audit_run/"PROGRESS.json")["state"]=="INDEPENDENT_AUDIT_PASS"
    assert p.read(audit_doc/"BACKUP_READBACK_RECEIPT.json")["state"]==RECEIPT_STATE
    audited = p.read(audit_run/"audit_result.json")
    timing = {"elapsed_seconds","isolation_sampled_seconds"}
    assert {k:v for k,v in q.items() if k not in timing}=={k:v for k,v in audited.items() if k not in timing}
    deadline = min(auth["stop_epoch"],time.time()+auth["audit_limit_s" if audit else "main_limit_s"]-(time.monotonic()-started))
    def guard():
        guarded(deadline)

    contract = p.read(SOURCE/"block-3/INPUT_CONTRACT.json")
    jobs = contract["tasks"]
    assert tuple(jobs)==TASKS
    for row in jobs.values():
        p.checked(dict(path=row["job"]["exact_snapshot"],sha256=row["reset_snapshot_sha256"]))
    panel.OUT = logic.C.OUT = logic.C.DOC = run
    runtime = factory.install(logic)
    if audit:
        assert p.read(run/"INPUT_CONTRACT.json")==contract
        assert p.read(run/"RUNTIME_CONTRACT.json")==runtime
    else:
        p.save(run/"INPUT_CONTRACT.json",contract)
        p.save(run/"RUNTIME_CONTRACT.json",runtime)
    actors={}
    for arm in ARMS:
        _, actor, _ = load_source(learner,p,"block-3")
        file = p.checked(dict(path=str(offline_run/f"{arm}.npy"),sha256=q["candidates"][arm]["vector_sha256"]))
        original.copy_vector(torch,learner.M.L.variables(actor),torch.from_numpy(np.load(file,allow_pickle=False)))
        assert actor.phash() == q["candidates"][arm]["policy_sha256"]
        actor.requires_grad_(False)
        actors[arm]=actor
    rows=[]
    if not audit:
        logic.Native.start(study.CPU-8,deadline)
    try:
        for task in TASKS:
            guard()
            job=jobs[task]["job"]
            if not audit:
                assert panel.collect(logic,actors[ARMS[0]],task,job,0,deadline,cancel=True,
                                     check_resources=guard,record_slot=study.SLOT)=="ZERO_STEP_PASS"
            for arm in ARMS:
                i=len(rows)
                if not audit:
                    panel.collect(logic,actors[arm],task,job,i,deadline,check_resources=guard,record_slot=study.SLOT)
                row=panel.read_episode(logic,actors[arm],run/f"episode_{i:02d}.npz",task,job,record_slot=study.SLOT)
                rows.append(dict(row,arm=arm,policy_sha256=actors[arm].phash()))
                if not audit:
                    p.save(run/f"completed_{i:02d}.json",rows[-1])
    finally:
        if not audit:
            assert logic.Native.close()==os.getpid()
    physics=sum(row["physics"] for row in rows)
    commands=len(rows)+len(TASKS)+2
    assert len(rows)==auth["max_native"] and physics<=auth["max_physics"] and commands<=auth["max_commands"]
    outcomes={}
    for arm in ARMS:
        found=[row for row in rows if row["arm"]==arm]
        outcomes[arm]=dict(old_lost=[row["task"] for row in found[:2] if not row["safe"]],new_safe=found[2]["safe"])
    directional,positive=outcomes["D"],outcomes["P"]
    passed=(not directional["old_lost"] and directional["new_safe"]
            and len(positive["old_lost"])>len(directional["old_lost"]))
    guard()
    return dict(state="DEVELOPMENT_MECHANISM_GATE_PASS" if passed else "DEVELOPMENT_MECHANISM_GATE_NOT_PASSED",
                gate_pass=passed,outcomes=outcomes,rows=rows,native_physics_steps=physics,optimizer_steps=0,
                duration_contract=dict(native=len(rows),physics=physics,commands=commands),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


def register(label, root):
    doc, _ = paths(label)
    file=doc/"AUTHORIZATION.json"
    if file.exists():
        return sync.read(file)
    now=time.time()
    native=label==NATIVE
    inputs=dict(root["fixed_inputs_sha256"])
    inputs[str((DOC/"AUTHORIZATION.json").relative_to(ROOT))]=sync.file_sha(DOC/"AUTHORIZATION.json")
    if native:
        qdoc, qrun=paths(OFFLINE)
        audit_label=root.get("qualification_audit_label",OFFLINE)
        adoc,arun=paths(audit_label)
        for path in [qdoc/"BACKUP_READBACK_RECEIPT.json",qrun/"main_result.json",*(qrun/f"{arm}.npy" for arm in ARMS),
                     adoc/"BACKUP_READBACK_RECEIPT.json",arun/"audit_result.json",arun/"PROGRESS.json"]:
            inputs[str(path.relative_to(ROOT))]=sync.file_sha(path)
    a=dict(state="REGISTERED_T818_PHASE",unit=f"stage-t818-recovery-memory-{label}.service",preflight=False,seeds=[],
           radius=root["radius"], max_native=6 if native else 0,max_physics=162730 if native else 0,
           max_commands=11 if native else 0,max_optimizer_steps=0,run_bytes_max=(6 if native else 2)*2**20,
           max_file_bytes=768*1024,main_limit_s=210 if native else 90,audit_limit_s=120 if native else 90,
           transport_limit_s=180,result_files=dict(main="main_result.json",audit="audit_result.json"),
           start_epoch=now,scout_wait_stop_epoch=now+350,stop_epoch=now+(800 if native else 650),
           outer_stop=now+(1020 if native else 870),inputs_sha256=inputs)
    assert a["outer_stop"]<root["all_stop"]
    if native:
        a["qualification_audit_label"]=audit_label
    doc.mkdir(exist_ok=True)
    with file.open("x") as stream:
        json.dump(a,stream,indent=2,allow_nan=False)
        stream.write("\n")
    return a


def execute(label, root):
    doc, run=paths(label)
    a=register(label,root)
    intent=doc/"LAUNCH_INTENT.json"
    if not intent.exists():
        assert not run.exists()
        driver.git_publish([doc/"AUTHORIZATION.json"],f"Register T818 {label}",a["scout_wait_stop_epoch"])
        assert driver.activity(a["unit"],a["outer_stop"])["MainPID"]=="0"
        remaining=int(a["stop_epoch"]-time.time())
        assert remaining>a["main_limit_s"]+a["audit_limit_s"]+100
        with intent.open("x") as f:
            json.dump(dict(unit=a["unit"],epoch=time.time()),f)
        driver.call(["systemd-run","--user",f"--unit={a['unit']}","-p",f"WorkingDirectory={ROOT}",
                     "-p","MemoryMax=8G","-p","MemorySwapMax=0","-p","CPUQuota=100%",
                     "-p","AllowedCPUs=14","-p","Nice=19","-p",f"RuntimeMaxSec={remaining}",
                     "/usr/bin/env",*driver.ENV,"taskset","-c","14",sys.executable,str(ENTRY),
                     "--label",label,"--supervise"],a["outer_stop"],limit=15)
    passed=driver.closeout(label,root,a)
    return sync.read(run/"main_result.json") if passed else dict(state="INCOMPLETE",gate_pass=False)


def run_driver():
    assert os.sched_getaffinity(0)=={14}
    driver.paths=paths
    root=sync.read(DOC/"AUTHORIZATION.json")
    with (OUTPUT/"driver.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        offline=execute(OFFLINE,root)
        result=dict(qualification=offline["state"],qualification_gate=offline["gate_pass"])
        if offline["gate_pass"]:
            panel=execute(NATIVE,root)
            result.update(closed_loop=panel["state"],gate_pass=panel["gate_pass"],
                          adaptive_outcomes=panel.get("outcomes"),counts=panel.get("duration_contract"))
        sync.save(DOC/"RESULTS.json",result)
        driver.git_publish([DOC/"RESULTS.json"],"Publish the T818 matched recovery-memory outcome",root["all_stop"])


def recover_audit_driver():
    assert os.sched_getaffinity(0)=={14}
    driver.paths=paths
    old_doc,old_run=paths(OFFLINE)
    root=sync.read(DOC/"AUTHORIZATION.json")
    doc,run=paths(RECOVERY)
    with (OUTPUT/"driver.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior=sync.read(old_doc/"AUTHORIZATION.json")
        progress=sync.read(old_run/"PROGRESS.json")
        assert progress["error"]=="AUDIT_TIME_LIMIT"
        assert progress["roles"]["main"]["returncode"]==0
        assert progress["roles"]["audit"]["resource_pauses"]
        assert sync.read(old_run/"main_result.json")["gate_pass"]
        assert sync.read(old_doc/"BACKUP_READBACK_RECEIPT.json")["state"]==RECEIPT_STATE
        now=time.time()
        assert prior["stop_epoch"]-now>140
        inputs=dict(prior["inputs_sha256"])
        for path in (ENTRY,old_doc/"AUTHORIZATION.json",old_doc/"BACKUP_READBACK_RECEIPT.json",
                     old_run/"main_result.json",old_run/"P.npy",old_run/"D.npy"):
            inputs[str(path.relative_to(ROOT))]=sync.file_sha(path)
        auth=dict(prior,unit="stage-t818-recovery-memory-audit-recovery.service",
                  state="REGISTERED_AUDIT_ONLY_WITH_ORIGINAL_CUTOFF",start_epoch=now,
                  scout_wait_stop_epoch=min(now+70,prior["stop_epoch"]-125),
                  main_limit_s=0,inputs_sha256=inputs)
        assert not doc.exists() and not run.exists()
        doc.mkdir()
        sync.save(doc/"AUTHORIZATION.json",auth)
        driver.git_publish([doc/"AUTHORIZATION.json"],"Lock the T818 audit-only recovery",auth["scout_wait_stop_epoch"])
        remaining=int(auth["stop_epoch"]-time.time())
        assert remaining>135
        sync.save(doc/"LAUNCH_INTENT.json",dict(unit=auth["unit"],epoch=time.time()))
        driver.call(["systemd-run","--user",f"--unit={auth['unit']}","-p",f"WorkingDirectory={ROOT}",
                     "-p","MemoryMax=8G","-p","MemorySwapMax=0","-p","CPUQuota=100%",
                     "-p","AllowedCPUs=14","-p","Nice=19",f"--property=RuntimeMaxSec={remaining}",
                     "/usr/bin/env",*driver.ENV,"taskset","-c","14",sys.executable,str(ENTRY),
                     "--label",RECOVERY,"--supervise"],auth["outer_stop"],limit=15)
        audited=driver.closeout(RECOVERY,root,auth)
        result=dict(qualification="QUALIFIED" if audited else "INCOMPLETE",qualification_gate=audited)
        if audited:
            root["qualification_audit_label"]=RECOVERY
            root["fixed_inputs_sha256"].update({str(ENTRY.relative_to(ROOT)):sync.file_sha(ENTRY)})
            final=execute(NATIVE,root)
            result.update(closed_loop=final["state"],gate_pass=final["gate_pass"],
                          adaptive_outcomes=final.get("outcomes"),counts=final.get("duration_contract"))
        sync.save(DOC/"RESULTS.json",result)
        driver.git_publish([DOC/"RESULTS.json"],"Publish the recovery-memory comparison after the cold audit retry",root["all_stop"])


def supervise_audit_only(auth, run, label):
    with (OUTPUT/"dinner_model.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.mkdir()
        progress=dict(state="ADMISSION",roles={},supervisor_pid=os.getpid(),native_physics_steps=0,optimizer_steps=0)
        try:
            assert os.sched_getaffinity(0)=={14}
            for path,sha in auth["inputs_sha256"].items():
                assert sync.file_sha(ROOT/path)==sha,path
            assert time.time()+125<auth["stop_epoch"]
            supervisor.save("PROGRESS.json",progress)
            progress["scout_seconds"]=supervisor.scout()
            audited=supervisor.run_once("audit",progress,auth["stop_epoch"],auth["audit_limit_s"],"audit_result.json")
            if label==RECOVERY:
                main=sync.read(paths(OFFLINE)[1]/"main_result.json")
                timing={"elapsed_seconds","isolation_sampled_seconds"}
                assert {k:v for k,v in audited.items() if k not in timing}=={k:v for k,v in main.items() if k not in timing}
                assert audited["gate_pass"]
            else:
                assert len(audited["rows"])==5
            assert audited["elapsed_seconds"]<=auth["audit_limit_s"]
            progress.update(state="INDEPENDENT_AUDIT_PASS",scientific_state=audited["state"])
        except BaseException as exc:
            progress.update(state="INCOMPLETE",error=str(exc))
            raise
        finally:
            progress["exit_epoch"]=time.time()
            supervisor.save("PROGRESS.json",progress)


def recover_native_driver():
    assert os.sched_getaffinity(0)=={14}
    driver.paths=paths
    root=sync.read(DOC/"AUTHORIZATION.json")
    old_doc,old_run=paths(NATIVE)
    doc,run=paths(NATIVE_RECOVERY)
    with (OUTPUT/"driver.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=sync.read(old_doc/"AUTHORIZATION.json")
        assert sync.read(old_run/"PROGRESS.json")["error"]=="MAIN_EXIT_1"
        stderr=(old_run/"main.stderr").read_text()
        assert "FileNotFoundError" in stderr and str(old_run/"INPUT_CONTRACT.json") in stderr
        assert not list(old_run.glob("episode_*")) and not list(old_run.glob("completed_*"))
        assert sync.read(old_doc/"BACKUP_READBACK_RECEIPT.json")["state"]==RECEIPT_STATE
        now=time.time()
        assert previous["stop_epoch"]-now>450
        inputs=dict(previous["inputs_sha256"])
        for path in (ENTRY,old_doc/"AUTHORIZATION.json",old_doc/"BACKUP_READBACK_RECEIPT.json",old_run/"main.stderr"):
            inputs[str(path.relative_to(ROOT))]=sync.file_sha(path)
        auth=dict(previous,unit="stage-t818-recovery-memory-closed-loop-entry-recovery.service",
                  state="REGISTERED_NATIVE_ENTRY_RECOVERY_ZERO_CONSUMED",start_epoch=now,
                  scout_wait_stop_epoch=min(now+150,previous["stop_epoch"]-440),inputs_sha256=inputs)
        assert not doc.exists() and not run.exists()
        doc.mkdir()
        sync.save(doc/"AUTHORIZATION.json",auth)
        final=execute(NATIVE_RECOVERY,root)
        result=dict(qualification="QUALIFIED",qualification_gate=True,closed_loop=final["state"],
                    gate_pass=final["gate_pass"],adaptive_outcomes=final.get("outcomes"),
                    counts=final.get("duration_contract"),closed_loop_label=NATIVE_RECOVERY)
        sync.save(DOC/"RESULTS.json",result)
        driver.git_publish([DOC/"RESULTS.json"],"Publish the T818 matched comparison after zero-consumption entry repair",root["all_stop"])


def partial_audit(auth, started, isolation):
    panel,logic,_,_=study.modules()
    import outcome_margin as original
    p,learner=panel.P,logic.L
    torch=learner.torch
    def forbid(*_args,**_kwargs):
        raise RuntimeError("Only causal reads of the five complete traces are allowed")
    logic.Native.start=logic.Native.collect=torch.optim.Adam.step=torch.Tensor.backward=forbid
    _,source=paths(NATIVE_RECOVERY)
    qrun=paths(OFFLINE)[1]
    q=p.read(qrun/"main_result.json")
    jobs=p.read(source/"INPUT_CONTRACT.json")["tasks"]
    actors={}
    for arm in ARMS:
        _,actor,_=load_source(learner,p,"block-3")
        file=p.checked(dict(path=str(qrun/f"{arm}.npy"),sha256=q["candidates"][arm]["vector_sha256"]))
        original.copy_vector(torch,learner.M.L.variables(actor),torch.from_numpy(np.load(file,allow_pickle=False)))
        assert actor.phash()==q["candidates"][arm]["policy_sha256"]
        actors[arm]=actor
    rows=[]
    for i in range(5):
        guarded(auth["stop_epoch"])
        task,arm=TASKS[i//2],ARMS[i%2]
        path=source/f"episode_{i:02d}.npz"
        row=panel.read_episode(logic,actors[arm],path,task,jobs[task]["job"],record_slot=study.SLOT)
        observed=dict(row,arm=arm,policy_sha256=actors[arm].phash())
        assert observed==p.read(source/f"completed_{i:02d}.json")
        rows.append(observed)
    assert not (source/"episode_05.npz").exists()
    missing=dict(arm="D",task=TASKS[-1],state="CENSORED_AFTER_ZERO_COMPLETE_RECORD")
    return dict(state="FIVE_COMPLETED_TRACES_CAUSALLY_VERIFIED",rows=rows,missing=missing,
                completed_physics=sum(row["physics"] for row in rows),native_physics_steps=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


def partial_audit_driver():
    driver.paths=paths
    root=sync.read(DOC/"AUTHORIZATION.json")
    source_doc,source=paths(NATIVE_RECOVERY)
    doc,run=paths(PARTIAL_AUDIT)
    with (OUTPUT/"driver.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=sync.read(source_doc/"AUTHORIZATION.json")
        assert sync.read(source/"PROGRESS.json")["error"]=="MAIN_TIME_LIMIT"
        assert sync.read(source_doc/"BACKUP_READBACK_RECEIPT.json")["state"]==RECEIPT_STATE
        assert len(list(source.glob("episode_*.npz")))==len(list(source.glob("completed_*.json")))==5
        assert not doc.exists() and not run.exists()
        now=time.time()
        stop=min(previous["outer_stop"]-75,root["all_stop"]-120)
        assert stop-now>140
        inputs=dict(previous["inputs_sha256"])
        for path in (ENTRY,source_doc/"BACKUP_READBACK_RECEIPT.json",source/"PROGRESS.json",
                     source/"INPUT_CONTRACT.json",*sorted(source.glob("episode_*.npz")),
                     *sorted(source.glob("completed_*.json"))):
            inputs[str(path.relative_to(ROOT))]=sync.file_sha(path)
        auth=dict(previous,unit="stage-t818-recovery-memory-partial-audit.service",
                  state="REGISTERED_COLD_AUDIT_OF_COMPLETE_TRAJECTORIES_ONLY",start_epoch=now,stop_epoch=stop,
                  scout_wait_stop_epoch=min(now+110,stop-125),main_limit_s=0,audit_limit_s=90,
                  max_native=0,max_physics=0,max_commands=0,run_bytes_max=512*1024,inputs_sha256=inputs)
        doc.mkdir()
        sync.save(doc/"AUTHORIZATION.json",auth)
        driver.git_publish([doc/"AUTHORIZATION.json"],"Lock the five T818 completed-record cold audit",auth["scout_wait_stop_epoch"])
        remaining=int(stop-time.time())
        assert remaining>135
        sync.save(doc/"LAUNCH_INTENT.json",dict(unit=auth["unit"],epoch=time.time()))
        driver.call(["systemd-run","--user",f"--unit={auth['unit']}","-p",f"WorkingDirectory={ROOT}",
                     "-p","MemoryMax=8G","-p","MemorySwapMax=0","-p","CPUQuota=100%",
                     "-p","AllowedCPUs=14","-p","Nice=19",f"--property=RuntimeMaxSec={remaining}",
                     "/usr/bin/env",*driver.ENV,"taskset","-c","14",sys.executable,str(ENTRY),
                     "--label",PARTIAL_AUDIT,"--supervise"],auth["outer_stop"],limit=15)
        passed=driver.closeout(PARTIAL_AUDIT,root,auth)
        result=sync.read(DOC/"RESULTS.json")
        result.update(partial_closed_loop_audit=passed)
        if passed:
            audited=sync.read(run/"audit_result.json")
            result.update(completed_native=5,completed_physics=audited["completed_physics"],
                          missing=audited["missing"],complete_rows=audited["rows"])
        sync.save(DOC/"RESULTS.json",result)
        driver.git_publish([DOC/"RESULTS.json"],"Publish T818 audited exposed failures and censoring",root["all_stop"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label",choices=(OFFLINE,NATIVE,RECOVERY,NATIVE_RECOVERY,PARTIAL_AUDIT))
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--drive",action="store_true")
    mode.add_argument("--recover-audit",action="store_true")
    mode.add_argument("--recover-native-entry",action="store_true")
    mode.add_argument("--audit-partial",action="store_true")
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    if args.drive:
        run_driver()
    elif args.recover_audit:
        recover_audit_driver()
    elif args.recover_native_entry:
        recover_native_driver()
    elif args.audit_partial:
        partial_audit_driver()
    else:
        doc,run=paths(args.label)
        auth=sync.read(doc/"AUTHORIZATION.json")
        if args.supervise:
            supervisor.DOC,supervisor.RUN,supervisor.ENTRY=doc,run,ENTRY
            supervisor.ENTRY_ARGS=("--label",args.label)
            supervisor.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
            supervisor.PAUSE_ON_OVERLAP=True
            if args.label in (RECOVERY,PARTIAL_AUDIT):
                supervise_audit_only(auth,run,args.label)
            else:
                supervisor.main()
        else:
            isolation=supervisor.wait_for_clear_cores(auth["stop_epoch"])
            started=time.monotonic()
            if args.label==PARTIAL_AUDIT:
                assert args.audit
                result=partial_audit(auth,started,isolation)
            else:
                solve=qualification if args.label in (OFFLINE,RECOVERY) else native_panel
                evidence=paths(OFFLINE)[1] if args.label==RECOVERY else run
                result=solve(auth,evidence,args.audit,started,isolation)
            with (run/("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
                json.dump(result,f,indent=2,allow_nan=False,default=study.primitive)
                f.write("\n")
