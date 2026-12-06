"""Test one development-training reset with the archived before/after Actors."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import supervise_model_validation as supervisor
import three_arm_driver as driver
import three_arm_overnight as study
from three_arm_backup import RECEIPT_STATE,sync
from three_arm_kl_repair import guarded
from t818_recovery_memory import load_source


ROOT=study.ROOT
DOC=ROOT/"stage/docs/day_20261206/t819_training_coverage"
RUN=ROOT/"stage/runs/t817_direction_control/t819_training_coverage"
ENTRY=Path(__file__).resolve()
TRAINING=ROOT/"stage/runs/t817_direction_control/seed2_training_fork_runtime_repair"
TASK="dev_task6_20"
MODELS=("block-2","block-3")
LABEL="qualification"
UNIT="stage-t819-training-coverage-qualification.service"


def paths(label):
    assert label == LABEL
    return DOC/label,RUN/label


def solve(audit):
    doc, run=paths(LABEL)
    auth=sync.read(doc/"AUTHORIZATION.json")
    isolation=supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started=time.monotonic()
    panel,logic,_,factory=study.modules()
    p,learner=panel.P,logic.L
    def forbid(*_args,**_kwargs):
        raise RuntimeError("The training coverage comparison uses frozen Actors")
    learner.torch.Tensor.backward=learner.torch.optim.Adam.step=learner.torch.autograd.grad=forbid
    deadline=min(auth["stop_epoch"],time.time()+auth["audit_limit_s" if audit else "main_limit_s"]-(time.monotonic()-started))
    def guard():
        guarded(deadline)
    actors={}
    for label in MODELS:
        _,actor,_=load_source(learner,p,label)
        actor.requires_grad_(False)
        actors[label]=actor
    source=p.read(TRAINING/"INPUT_CONTRACT.json")
    assert tuple(source["tasks"])==(TASK,)
    job=source["tasks"][TASK]["job"]
    assert job["id"]==TASK and job["case"]["step_cap"]==23334
    assert sync.file_sha(Path(job["exact_snapshot"]))==auth["snapshot_sha256"]
    panel.OUT=logic.C.OUT=logic.C.DOC=run
    runtime=factory.install(logic)
    if audit:
        assert p.read(run/"INPUT_CONTRACT.json")==source
        assert p.read(run/"RUNTIME_CONTRACT.json")==runtime
    else:
        p.save(run/"INPUT_CONTRACT.json",source)
        p.save(run/"RUNTIME_CONTRACT.json",runtime)
        logic.Native.start(study.CPU-8,deadline)
    rows=[]
    try:
        if not audit:
            assert panel.collect(logic,actors[MODELS[0]],TASK,job,0,deadline,cancel=True,
                                 check_resources=guard,record_slot=study.SLOT)=="ZERO_STEP_PASS"
        for i,label in enumerate(MODELS):
            guard()
            actor=actors[label]
            if not audit:
                panel.collect(logic,actor,TASK,job,i,deadline,check_resources=guard,record_slot=study.SLOT)
            row=panel.read_episode(logic,actor,run/f"episode_{i:02d}.npz",TASK,job,record_slot=study.SLOT)
            rows.append(dict(row,model=label,policy_sha256=actor.phash()))
            if not audit:
                p.save(run/f"completed_{i:02d}.json",rows[-1])
    finally:
        if not audit:
            assert logic.Native.close()==os.getpid()
    physics=sum(row["physics"] for row in rows)
    commands=len(rows)+3
    assert len(rows)==auth["max_native"] and physics<=auth["max_physics"] and commands<=auth["max_commands"]
    guard()
    return dict(state="TRAINING_COVERAGE_PAIR_COMPLETE",rows=rows,
                current_success_history_qualified=rows[0]["safe"],
                training_side_old_loss=rows[0]["safe"] and not rows[1]["safe"],
                native_physics_steps=physics,duration_contract=dict(native=len(rows),physics=physics,commands=commands),
                optimizer_steps=0,elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


def drive():
    doc, run=paths(LABEL)
    driver.paths=paths
    root=sync.read(DOC/"AUTHORIZATION.json")
    a=sync.read(doc/"AUTHORIZATION.json")
    linked=ROOT/"stage/docs/day_20261206/t818_recovery_memory"
    assert sync.read(linked/"RESULTS.json")["partial_closed_loop_audit"]
    assert sync.read(linked/"partial-closed-loop-audit/BACKUP_READBACK_RECEIPT.json")["state"]==RECEIPT_STATE
    with (RUN/"driver.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (doc/"LAUNCH_INTENT.json").exists() and not run.exists()
        driver.git_publish([doc/"AUTHORIZATION.json"],"Publish the locked T819 training-only qualification",a["scout_wait_stop_epoch"])
        remaining=int(a["stop_epoch"]-time.time())
        assert remaining>a["main_limit_s"]+a["audit_limit_s"]+130
        sync.save(doc/"LAUNCH_INTENT.json",dict(unit=UNIT,epoch=time.time()))
        driver.call(["systemd-run","--user",f"--unit={UNIT}","-p",f"WorkingDirectory={ROOT}",
                     "-p","MemoryMax=8G","-p","MemorySwapMax=0","-p","CPUQuota=100%",
                     "-p","AllowedCPUs=14","-p","Nice=19",f"--property=RuntimeMaxSec={remaining}",
                     "/usr/bin/env",*driver.ENV,"taskset","-c","14",sys.executable,str(ENTRY),"--supervise"],
                    a["outer_stop"],limit=15)
        ok=driver.closeout(LABEL,root,a)
        result=sync.read(run/"main_result.json") if ok else dict(state="INCOMPLETE")
        sync.save(DOC/"RESULTS.json",result)
        driver.git_publish([DOC/"RESULTS.json"],"Publish T819 training-coverage qualification outcome",root["all_stop"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--drive",action="store_true")
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    doc,run=paths(LABEL)
    if args.drive:
        drive()
    elif args.supervise:
        auth=sync.read(doc/"AUTHORIZATION.json")
        supervisor.DOC,supervisor.RUN,supervisor.ENTRY=doc,run,ENTRY
        supervisor.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP=True
        supervisor.main()
    else:
        result=solve(args.audit)
        with (run/("audit_result.json" if args.audit else "main_result.json")).open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False,default=study.primitive)
            f.write("\n")
