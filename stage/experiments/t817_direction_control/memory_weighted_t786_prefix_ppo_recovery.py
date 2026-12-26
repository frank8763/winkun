"""Resume the missing prefix arm while reusing all completed reset-arm evidence."""

import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_t786_prefix_ppo as prior


cycle = prior.cycle
DOC = prior.DOC.with_name(prior.DOC.name+"_recovery")
RUN = prior.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()
UNIT = "stage-t786-prefix-ppo-pilot-recovery"
check_row = prior.extended.check_row
old_open = prior.open_session


def register():
    cycle.quiet()
    assert not RUN.exists() and not (DOC/"AUTHORIZATION.json").exists()
    exited=cycle.verified_close(prior.DOC)
    assert exited["qualification_state"]=="PILOT_INCOMPLETE"
    assert "TypeError: list indices" in (prior.RUN/"main.stderr").read_text()
    auth=cycle.read(prior.DOC/"AUTHORIZATION.json")
    train,evaluate=prior.schedule()
    assert (auth["train"],auth["evaluate"])==(train,evaluate)
    partial=cycle.read(prior.RUN/"main"/train[0][0]["id"]/"ACCOUNT.json")
    assert partial["physics"]==1 and partial["completed_holds"]==0
    assert len(list((prior.RUN/"main").glob("*/ATTEMPT.json")))==1
    reset=prior.RUN/"audit"
    assert "assert job[\"stage_field_xy\"]" in (prior.RUN/"audit.stderr").read_text()
    done=[job for batch in train for job in batch]+[job for job in evaluate if job["key"] in prior.SLOTS]
    assert len(done)==16 and len(list(reset.glob("*/ACCOUNT.json")))==16
    for i in (1,2):
        assert cycle.read(reset/f"batch_{i}.json")["actor_updates"]==4
    failed_reset=reset/"eval_central_held"
    assert (failed_reset/"ATTEMPT.json").exists() and not (failed_reset/"physics.npz").exists()
    already=partial["physics"]+sum(cycle.read(reset/job["id"]/"ACCOUNT.json")["physics"] for job in done)
    assert already+20*prior.CAP<=auth["max_physics"]

    inputs={cycle.ROOT/row["path"] for row in cycle.read(prior.DOC/"RESTORE_INDEX.json")["members"]}
    inputs.update((*cycle.verified_index(prior.DOC,inputs),ENTRY,DOC/"PROTOCOL.md",
                   prior.pair.volume.ENTRY,cycle.READBACK))
    for name,digest in auth["inputs_sha256"].items():
        assert not any(word in name for word in cycle.FORBIDDEN)
        path=cycle.ROOT/name
        assert cycle.file_sha(path)==digest,name
        inputs.add(path)
    names=sorted(str(path.relative_to(cycle.ROOT)) for path in inputs)
    assert not any(word in name for word in cycle.FORBIDDEN for name in names)
    auth["inputs_sha256"]={name:cycle.file_sha(cycle.ROOT/name) for name in names}
    now=time.time()
    auth.update(unit=UNIT+".service",start_epoch=now,stop_epoch=now+770,
                scout_wait_stop_epoch=now+120,previous_physics_steps=already,
                previous_partial_physics_steps=1,max_native_attempts_including_partial=38)
    cycle.write(DOC/"AUTHORIZATION.json",auth)
    cycle.service.launch(UNIT,"14-15",775,(ENTRY,"supervise"),DOC/"LAUNCH.json")


def adapted_row(row,*args):
    return check_row(np.asarray(row,dtype=np.float64),*args)


def open_session(key,root,session_type,worker,guard,audit,folder):
    if key in prior.SLOTS:
        return old_open(key,root,session_type,worker,guard,audit,folder)
    job,=prior.core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"]=root["reset"]["pose_xy_yaw"]
    lower,upper=(tuple(root["field_xy_m"][key]) for key in ("lower","upper"))
    job["stage_field_xy"]=[list(lower),list(upper)]
    construction=prior.three_posts.zero.construction
    opener=prior.central.zero.east.open_training_session if key=="central" else construction.open_training_session
    # The native reset assertion lives in the shared field module imported by
    # the construction wrapper.  Patching only the wrapper constants leaves
    # the historical [-9,-7] contract active and reproduces the original
    # held-root administrative failure.
    field = construction.baseline.field
    with patch.multiple(construction,LOWER=lower,UPPER=upper), patch.multiple(
        field, LOWER=lower, UPPER=upper
    ):
        return opener(session_type,worker,job,root,guard,lambda:None,audit,evidence_folder=folder)[0]


def collect_missing_reset(auth,logic,worker,session_type,obj,guard):
    learner=logic.L
    actor=obj[0]
    torch=learner.torch
    source=prior.RUN/"audit"/"batch_2.pt"
    assert cycle.file_sha(source)==cycle.read(source.with_suffix(".json"))["model_file_sha256"]
    snapshot=torch.load(source,map_location="cpu",weights_only=True)
    learner.set_adapters(actor,snapshot["adapters"])
    assert actor.phash()==snapshot["policy"]
    for job in auth["evaluate"]:
        key=job["key"]
        if key not in prior.HELD:
            continue
        guard()
        folder=RUN/"audit"/job["id"]
        folder.mkdir()
        record=prior.source(auth,key,True)
        root,reset=record[:2]
        cycle.write(folder/"ATTEMPT.json",dict(job,policy=actor.phash(),reset=reset))
        session=open_session(key,root,session_type,worker,guard,True,folder)
        try:
            prior.collect(auth,"audit",job,actor,torch,session,worker,folder,record,guard)
        finally:
            session.close()


def audit_reset(auth,role,logic,guard):
    learner=logic.L
    torch=learner.torch
    obj,fixed=prior.make(learner,logic,auth)
    actor=obj[0]
    original=prior.RUN/"audit"
    records={key:prior.source(auth,key,role=="audit") for key in (*prior.SLOTS,*prior.HELD)}

    def check(job):
        base=RUN/"audit" if job["key"] in prior.HELD else original
        return prior.verify(auth,role,job,actor,torch,base/job["id"],guard,records[job["key"]])

    rows,batches=[],[]
    for index,batch in enumerate(prior.arm_jobs(auth,"audit"),1):
        results,groups=map(list,zip(*(check(job) for job in batch),strict=True))
        rows.extend(results)
        scores=[row["outcome"] for row in results]
        meta=prior.update(obj,learner,groups,scores,fixed,guard)
        path=original/f"batch_{index}.pt"
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert learner.M.digest(state)==meta["state_sha256"]
        meta["model_file_sha256"]=cycle.file_sha(path)
        assert meta==cycle.read(path.with_suffix(".json"))
        batches.append(meta)
    table=[check(job)[0] for job in auth["evaluate"]]
    return dict(arm="reset",train=rows,batches=batches,evaluation=table,final_policy=actor.phash())


def solve(auth,role):
    from g_seed0_pressure import modules

    progress=cycle.read(RUN/"PROGRESS.json")
    cpu=auth["role_cpus"][role]
    assert os.getppid()==progress["supervisor_pid"] and os.sched_getaffinity(0)=={cpu}
    _,logic,_,_=modules()
    os.sched_setaffinity(0,{cpu})
    arm=RUN/role
    arm.mkdir()
    deadline=progress["roles_deadline_epoch"]
    guard=cycle.runner.front.make_guard(deadline-8)
    with prior.no_backward_guard(logic.L.torch):
        logic,_,session_type,worker=prior.native.setup(arm,deadline)
    os.sched_setaffinity(0,{cpu})
    obj,fixed=prior.make(logic.L,logic,auth)
    result=None
    try:
        if role=="main":
            with patch.object(prior,"RUN",RUN):
                result=prior.run_arm(auth,role,logic,worker,session_type,obj,fixed,guard)
        else:
            collect_missing_reset(auth,logic,worker,session_type,obj,guard)
    finally:
        assert logic.Native.close()==os.getpid()
    cycle.write(arm/"RESULT.pending.json",dict(result=result))
    (arm/"RESULT.pending.json").rename(arm/"RESULT.json")
    os.sched_setaffinity(0,{cpu})
    guard=cycle.worker_guard(RUN,auth,role)
    arms=[]
    for owner in prior.ROLES:
        expected=RUN/owner/"RESULT.json"
        while not expected.exists():
            guard()
            time.sleep(.2)
        if owner=="main":
            with patch.object(prior,"RUN",RUN):
                rebuilt=prior.audit_arm(auth,role,owner,logic,guard)
            assert rebuilt==cycle.read(expected)["result"]
        else:
            rebuilt=audit_reset(auth,role,logic,guard)
        arms.append(rebuilt)
    rows=[job for arm in arms for kind in ("train","evaluation") for job in arm[kind]]
    physical=sum(row["physics"] for row in rows)+auth["previous_partial_physics_steps"]
    updates={kind:sum(batch.get(kind,0) for a in arms for batch in a["batches"])
             for kind in ("actor_updates","value_updates")}
    assert len(rows)<=auth["max_native"] and physical<=auth["max_physics"]
    assert len(rows)+2<=auth["max_native_attempts_including_partial"]
    assert all(updates[key]<=auth["max_"+key] for key in updates)
    assert os.sched_getaffinity(0)=={cpu}
    return dict(state="T786_PREFIX_PPO_PILOT_RECOVERY_AUDITED",arms=arms,native_attempts=len(rows),
                native_physics_steps=physical,**updates,offline_reconstruction_per_role=updates,
                initial_partial_attempts=2,initial_partial_physics=auth["previous_partial_physics_steps"],
                eight_hold_qualification_pairs_added=0,**prior.judgment(arms))


def findings(result,status):
    if result is None:
        with patch.object(prior,"RUN",RUN):
            return prior.findings(result,status)
    text=prior.findings(result,status)
    return text+"普通臂两批训练和八条验收均沿用原件，另补两条尚未采集的保留根验收。合计含两个工程中断，其中一个耗 1 步，另一个在零步中断。完整回合均只执行一次。\n"


if __name__=="__main__":
    mode,=sys.argv[1:]
    engine=prior.native.south.endpoints.pair
    with patch.object(cycle,"READBACK",prior.pair.volume.ENTRY),patch.multiple(engine,DOC=DOC,RUN=RUN),patch.object(
        prior.extended,"check_row",adapted_row
    ),patch.object(prior,"open_session",open_session):
        if mode=="register":
            register()
        elif mode=="close":
            cycle.close(DOC,RUN,ENTRY,findings)
        elif mode=="recover_backup":
            cycle.archive(DOC,RUN,ENTRY,recovery=True)
        else:
            cycle.run_worker(DOC,RUN,ENTRY,mode,solve,supervise=engine.supervise)
