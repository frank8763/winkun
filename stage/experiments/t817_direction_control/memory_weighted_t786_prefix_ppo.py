"""Once-only paired T786 PPO pilot with byte-audited rollouts and updates."""

from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import memory_weighted_stochastic_suffix_8hold as frozen
import memory_weighted_stochastic_suffix_8hold_audit_recovery as frozen_audit
import memory_weighted_central_short_nnw_box_wall_post_endpoints as central
import memory_weighted_north_shallow_three_posts_endpoints as three_posts


native, pair, cycle, core = frozen.native, frozen.pair, frozen.cycle, frozen.core
extended = frozen.extended
DOC = cycle.DOC / "t786_prefix_ppo_pilot"
RUN = cycle.RUN / DOC.name
ENTRY = Path(__file__).resolve()
UNIT = "stage-t786-prefix-ppo-pilot"
CAP, HOLD, FORK = frozen.CAP, frozen.HOLD, frozen.FORK
ROLES = {"main": "prefix", "audit": "reset"}
SLOTS = {"north": "main", "south": "audit"}
HELD = {"central": central, "three_posts": three_posts}
SIGMA = frozen.SIGMA
SEED = 2026121020
LATEST = 2
TAPE = frozen.TAPE_FIELDS


def schedule():
    train = [
        [dict(id=f"train_{batch+1}_{key}_{draw+1}", key=key, seed=SEED+batch*4+2*index+draw+1)
         for index,key in enumerate(SLOTS) for draw in range(2)]
        for batch in range(LATEST)]
    evaluation = []
    for key,role in SLOTS.items():
        evaluation.extend((
            dict(id=f"eval_{key}_reset",key=key,seed=None,prefix=0),
            dict(id=f"eval_{key}_prefix",key=key,seed=None,prefix=FORK),
            *(dict(id=f"eval_{key}_noise_{i+1}",key=key,seed=seed,prefix=FORK)
              for i,seed in enumerate(frozen.SEEDS[role])),
        ))
    evaluation.extend(dict(id=f"eval_{key}_held",key=key,seed=None,prefix=0) for key in HELD)
    return train,evaluation


def register():
    cycle.quiet()
    assert not (DOC/"AUTHORIZATION.json").exists() and not RUN.exists()
    prior = cycle.verified_close(frozen_audit.DOC)
    assert prior["qualification_state"] == "STOCHASTIC_DIAGNOSTIC_INDEPENDENTLY_VERIFIED"
    cycle.verified_close(frozen.DOC)
    sources = {ENTRY,DOC/"PROTOCOL.md",DOC/"PREFLIGHT.md",pair.volume.ENTRY,cycle.READBACK}
    audit_result = frozen_audit.RUN/"main_result.json"
    sources.update((audit_result,*cycle.verified_index(frozen_audit.DOC,[audit_result])))
    source_auth = frozen.DOC/"AUTHORIZATION.json"
    sources.update((source_auth,*cycle.verified_index(frozen.DOC,[source_auth])))
    config = cycle.read(source_auth)
    for name,digest in config["inputs_sha256"].items():
        assert not any(word in name for word in cycle.FORBIDDEN)
        path = cycle.ROOT/name
        assert cycle.file_sha(path)==digest,name
        sources.add(path)
    for key,ep in HELD.items():
        zero = ep.zero
        assert cycle.verified_close(zero.DOC)["qualification_state"]=="ZERO_STEP_PASS"
        assert cycle.verified_close(ep.DOC)["qualification_state"]=="ENDPOINT_GATE_NOT_MET"
        snapshot = zero.RUN/"main_factory"/"ZERO_STEP.json"
        old = ep.RUN/"main_result.json"
        assert all(row["outcome"]=="arrival" for row in cycle.read(old)["arms"])
        for doc,paths in ((zero.DOC,[snapshot,zero.ROOT_FILE]),(ep.DOC,[old])):
            sources.update((*paths,*cycle.verified_index(doc,paths)))
        assert cycle.read(zero.ROOT_FILE)["cap"]==CAP
    for module in tuple(sys.modules.values()):
        file = getattr(module,"__file__",None)
        if file and file.endswith(".py"):
            path=Path(file).resolve()
            if path.is_relative_to(cycle.ROOT):
                sources.add(path)
    names=sorted(str(path.relative_to(cycle.ROOT)) for path in sources)
    assert not any(word in name for word in cycle.FORBIDDEN for name in names)
    pins={name:cycle.file_sha(cycle.ROOT/name) for name in names}
    train,evaluate=schedule()
    now=time.time()
    auth={key:config[key] for key in ("policies","sources","height_domain")}
    auth.update(state="REGISTERED",unit=UNIT+".service",inputs_sha256=pins,train=train,evaluate=evaluate,
                role_cpus={"main":14,"audit":15},scout_wait_stop_epoch=now+120,role_limit_s=620,
                start_epoch=now,stop_epoch=now+770,run_bytes_max=192*2**20,max_file_bytes=8*2**20,
                max_native=36,max_physics=36*CAP,max_actor_updates=16,max_value_updates=64,
                transport_admission_limit_s=40,transport_limit_s=150)
    cycle.write(DOC/"AUTHORIZATION.json",auth)
    cycle.service.launch(UNIT,"14-15",775,(ENTRY,"supervise"),DOC/"LAUNCH.json")


@contextmanager
def no_backward_guard(torch):
    # The frozen loader pins a checkpoint and protects the old diagnostic path.
    with patch.object(torch.Tensor,"backward",torch.Tensor.backward), patch.object(
        torch.autograd,"grad",torch.autograd.grad), patch.object(torch.optim.Adam,"step",torch.optim.Adam.step
    ):
        yield


def make(learner,logic,auth):
    torch=learner.torch
    with no_backward_guard(torch):
        _,actor,fixed=core.load_models(logic,auth)
    for layer in (actor.drive_adapter,actor.steer_adapter):
        layer.requires_grad_(True)
    params=[p for p in actor.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==11906 and actor.p["raw_sigma"]==SIGMA.tolist()
    value=learner.M.Value(SEED)
    return (actor,value,torch.optim.Adam(params,lr=3e-5,foreach=False,fused=False),
            torch.optim.Adam(value.parameters(),lr=3e-4,foreach=False,fused=False)),fixed


def source(auth,key,audit):
    if key in SLOTS:
        root,reset,records,_,_=pair.sources(auth,key,audit)
        return root,reset,records[pair.DONORS[key]],pair.load_npz(native.END_RUN/SLOTS[key]/"FORK_STATE.npz"),None
    zero=HELD[key].zero
    snap=cycle.read(zero.RUN/"main_factory"/"ZERO_STEP.json")
    return cycle.read(zero.ROOT_FILE),snap["reset"],None,None,snap


def open_session(key,root,session_type,worker,guard,audit,folder):
    if key in SLOTS:
        return native.open_root(key,root,session_type,worker,guard,lambda:None,audit,folder)
    job,=core.jobs(dict(roots=[root]))
    job["fullfield_start_pose"]=root["reset"]["pose_xy_yaw"]
    lower,upper=(tuple(root["field_xy_m"][field]) for field in ("lower","upper"))
    job["stage_field_xy"]=[lower,upper]
    construction=three_posts.zero.construction
    with patch.multiple(construction,LOWER=lower,UPPER=upper):
        if key=="central":
            opened=central.zero.east.open_training_session(
                session_type,worker,job,root,guard,lambda:None,audit,evidence_folder=folder)
        else:
            opened=construction.open_training_session(
                session_type,worker,job,root,guard,lambda:None,audit,evidence_folder=folder)
    return opened[0]


def domain(auth,role,root):
    spec=cycle.read(cycle.ROOT/auth["height_domain"][role])
    field=native.field(root)
    return np.asarray(spec["reference_joint_positions"]),spec["domain"],(field["lower"],field["upper"])


def collect(auth,role,job,actor,torch,session,worker,folder,record,guard):
    root,reset,archive,proof,snap=record
    assert core.inspect_reset(session)==reset and session.cap==CAP
    env=session.env
    assert env.model.opt.timestep==.002 and env.frame_skip==1 and not env._collision()
    home,height,space=domain(auth,role,root)
    audit=role=="audit"
    columns=[int(env.model.jnt_qposadr[env.model.joint(f"fr3_joint{i}").id]) for i in range(1,8)]
    assert columns==extended.POSTURE[7:] and not extended.domain_violations(env.data.qpos,columns,home,height,audit)
    if snap is not None:
        assert core.same(session.initial,np.asarray(snap["integral"],dtype=np.float64))
        assert core.same(session.packet(),np.asarray(snap["packet"],dtype=np.float32))
        assert [np.asarray(a).tolist() for a in session.w.get(env)]==snap["execution_history"]

    count=job["prefix"]
    seed=job["seed"]
    hidden=None
    actor.reset_noise()
    actor.rng=np.random.default_rng(seed) if seed is not None else None
    packets,actions,starts,poses,flags=[],[],[],[],[]
    last=None
    original_charge=session.physics
    integration=worker["owner"].E.N.K.R.integration

    def charge():
        nonlocal last
        original_charge()
        step=session.steps
        assert 0<step==env.step_count<=CAP and abs(env.data.time-step*.002)<1e-8
        pose=env.data.qpos[extended.POSTURE]
        mark=(bool(session.info.get("collision")),bool(session.info.get("reach_goal")),
              bool(session.trunc),bool(env._collision()))
        poses.append(pose)
        flags.append(mark)
        last=extended.check_row([step,env.data.time,*pose,*mark],home,height,space,audit)
        if extended.inadmissible(last):
            raise extended.AdministrativeStop("First invalid step")

    session.physics=charge
    try:
        with torch.no_grad():
            while not session.done():
                guard()
                k=len(packets)
                packet=session.packet().copy()
                if count and k<=count:
                    assert session.steps==k*HOLD and core.same(packet,archive["states"][k])
                actor.sample=k>=count and seed is not None
                proposed,_,hidden,_=actor.step(torch.from_numpy(packet[None]),hidden)
                action=archive["actions"][k].copy() if k<count else proposed[0].numpy().copy()
                if count and k==count:
                    actual=dict(integration=integration(env).copy(),packet=packet,previous=session.previous.copy(),
                                hidden=hidden.numpy().copy(),clock_s=np.asarray(env.data.time),
                                **dict(zip(frozen.HISTORY,session.w.get(env),strict=True)))
                    assert all(core.same(value,proof[key]) for key,value in actual.items())
                    frozen.save_arrays(folder/"fork.npz",actual)
                packets.append(packet); actions.append(action); starts.append(session.steps)
                session.step(forced=action)
                if k<count:
                    assert core.same(session.digests[-1],archive["hold_hash"][k]) and not session.done()
        logs=session.arrays(actor_fields=False)
        frozen.save_arrays(folder/"episode.npz",dict(logs,scene=np.asarray(session.scene),goal=session.goal.copy()))
    except extended.AdministrativeStop:
        assert last is not None and extended.inadmissible(last)
    finally:
        session.physics=original_charge
        tape={name:np.asarray([row[name] for row in actor.tape]) for name in TAPE}
        frozen.save_arrays(folder/"commands.npz",
            dict(packets=np.asarray(packets),actions=np.asarray(actions),starts=np.asarray(starts),
                 digests=np.asarray(session.digests),**tape))
        frozen.save_arrays(folder/"physics.npz",dict(poses=np.asarray(poses).T.copy(),flags=np.asarray(flags,dtype=np.uint8)))
        cycle.write(folder/"ACCOUNT.json",dict(physics=session.steps,last_step=last,completed_holds=len(session.rows)))


def verify(auth,role,job,actor,torch,folder,guard,record):
    root,reset,archive,proof,_=record
    count,seed=job["prefix"],job["seed"]
    attempt=cycle.read(folder/"ATTEMPT.json")
    assert attempt==dict(job,policy=actor.phash(),reset=reset)
    account=cycle.read(folder/"ACCOUNT.json")
    trace=pair.load_npz(folder/"commands.npz")
    packets,actions,starts=(trace[key] for key in ("packets","actions","starts"))
    assert packets.shape==(len(actions),120) and actions.shape[1:]==(2,)
    assert len(trace["digests"])==account["completed_holds"]
    assert core.sha(packets[0].tobytes())==reset["initial120_sha256"]
    assert core.same(packets[1:,117:119],actions[:-1])
    np.testing.assert_array_equal(starts,np.arange(len(actions))*HOLD)
    np.testing.assert_array_equal(trace["stochastic"],(np.arange(len(actions))>=count)&(seed is not None))
    if count:
        saved=pair.load_npz(folder/"fork.npz")
        assert all(core.same(saved[key],proof[key]) for key in saved)
        assert native.archive_hold_digest(archive,count-1,saved["integration"])==archive["hold_hash"][count-1].tobytes().hex()
        assert core.same(archive["states"][:count+1],packets[:count+1])
        assert core.same(archive["actions"][:count],actions[:count])
        assert core.same(archive["hold_hash"][:count],trace["digests"][:count])
    assert not trace["innovations"][:count].any()
    if seed is not None:
        expected=np.random.default_rng(seed).normal(size=(len(actions)-count,2))
        np.testing.assert_array_equal(trace["innovations"][count:],expected)
    else:
        assert not trace["innovations"].any()

    hidden=None
    features,logits=[],[]
    actor.reset_noise()
    actor.rng=np.random.default_rng(seed) if seed is not None else None
    with torch.no_grad():
        for i,packet in enumerate(packets):
            guard()
            x=torch.from_numpy(packet[None])
            actor.sample=i>=count and seed is not None
            proposed,_,hidden,_=actor.step(x,hidden)
            if i>=count:
                assert core.same(proposed[0].numpy(),actions[i])
                features.append(torch.cat((hidden[0],actor.normalized(x)),dim=-1)[0])
                logits.append(actor.head(hidden[0])[0])
            if count and i==count:
                assert core.same(hidden.numpy(),saved["hidden"])
    for key in TAPE:
        assert core.same(trace[key],np.asarray([row[key] for row in actor.tape])),key
    raw,loc=trace["raw_actions"][count:],trace["locations"][count:]
    assert np.isfinite(raw).all() and np.isfinite(trace["logp"]).all()
    np.testing.assert_array_equal(raw,loc+SIGMA*trace["innovations"][count:])
    np.testing.assert_array_equal(raw.clip(-1,1).astype(np.float32),actions[count:])

    phys=pair.load_npz(folder/"physics.npz")
    poses,flags=phys["poses"].T,phys["flags"]
    assert len(poses)==len(flags)==account["physics"]<=CAP and np.isfinite(poses).all()
    assert 1<=len(poses)-starts[-1]<=HOLD and not flags[:-1].any()
    home,height,space=domain(auth,role,root)
    for index,(pose,mark) in enumerate(zip(poses,flags,strict=True),1):
        if index%128==0:
            guard()
        event=extended.check_row([index,index*.002,*pose,*mark],home,height,space,role=="audit")
        if index<len(poses):
            assert not extended.inadmissible(event)
    assert event==account["last_step"]
    full=folder/"episode.npz"
    assert full.exists()!=extended.inadmissible(event)
    if full.exists():
        episode=pair.load_npz(full)
        assert core.same(episode["states"],packets) and core.same(episode["actions"],actions)
        assert core.sha(episode["initial_native_integration"].tobytes())==reset["integration_sha256"]
        assert episode["scene"].item()==reset["scene_sha256"] and episode["goal"].tolist()==reset["goal_xy"]
        np.testing.assert_array_equal(episode["native_counts"].cumsum()[:-1],starts[1:])
        assert int(episode["native_counts"].sum())==len(poses) and np.isfinite(episode["environment_rewards"]).all()
        assert not episode["end_flags"][:-1].any() and episode["end_flags"][-1].tolist()==flags[-1,:3].tolist()
        assert flags[-1,:3].sum()==1
        outcome=("collision","arrival","timeout")[int(np.flatnonzero(flags[-1,:3])[0])]
    elif event["boundary_sides"]:
        outcome="boundary"
    elif event["domain"]:
        outcome="posture_domain_exit"
    else:
        outcome="missing"
    result=dict(job,outcome=outcome,physics=len(poses),autonomous_holds=len(raw),
                driving_full_scale=int((np.abs(actions[count:,0])==1).sum()),
                closest_m=round(float(np.linalg.norm(poses[:,:2]-root["goal"],axis=1).min()),8),
                policy=attempt["policy"],telemetry_sha256=cycle.file_sha(folder/"physics.npz"))
    group=dict(f=torch.stack(features),logits=torch.stack(logits),raw=torch.from_numpy(raw),loc=torch.from_numpy(loc))
    return result,group


def snapshot(obj):
    actor,value,ao,vo=obj
    return dict(adapters={key:value.detach().clone() for key,value in actor.state_dict().items()
                          if key.startswith(("drive_adapter.","steer_adapter."))},
                value=value.state_dict(),actor_opt=ao.state_dict(),value_opt=vo.state_dict(),policy=actor.phash())


def update(obj,learner,groups,outcomes,fixed,guard,path=None):
    actor,value,ao,vo=obj
    torch=learner.torch
    assert len(groups)==len(outcomes)==4
    before=actor.phash()
    params=[p for p in actor.parameters() if p.requires_grad]
    with torch.no_grad():
        for group,outcome in zip(groups,outcomes,strict=True):
            group["old"]=learner.density(group["loc"],group["raw"])
            target=float(outcome=="arrival")-float(outcome=="collision")
            group["target"]=torch.full_like(group["old"],target)
            group["advantage"]=group["target"]-value(group["f"])
    max_ratio_error=0.
    losses=[]

    def event(which,index,stage):
        if path is not None:
            with path.open("a") as log:
                log.write(f"{which} {index} {stage}\n")

    for index in range(4):
        guard()
        ao.zero_grad(set_to_none=True)
        terms=[]
        for group in groups:
            new=learner.density(learner.M.location(actor,group),group["raw"])
            ratio=(new-group["old"]).exp()
            if index==0:
                err=float((ratio.detach()-1).abs().max())
                max_ratio_error=max(err,max_ratio_error)
                assert err<1e-10
            adv=group["advantage"]
            terms.append(torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum()/512)
        loss=-torch.stack(terms).mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        event("actor",index,"before")
        ao.step()
        event("actor",index,"after")
        losses.append([float(loss.detach()),float(grad)])
    for index in range(16):
        guard()
        vo.zero_grad(set_to_none=True)
        loss=torch.stack([(value(g["f"])-g["target"]).square().mean() for g in groups]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
        event("value",index,"before")
        vo.step()
        event("value",index,"after")
    assert learner.M.L.fixed_hash(actor)==fixed
    assert all(torch.isfinite(p).all() for p in [*params,*value.parameters()])
    return dict(before=before,after=actor.phash(),state_sha256=learner.M.digest(snapshot(obj)),
                initial_ratio_max_error=max_ratio_error,actor_losses_and_gradient_norms=losses,
                actor_updates=4,value_updates=16)


def arm_jobs(auth,owner):
    prefix=FORK if ROLES[owner]=="prefix" else 0
    return [[dict(job,prefix=prefix) for job in batch] for batch in auth["train"]]


def run_arm(auth,role,logic,worker,session_type,obj,fixed,guard):
    arm=RUN/role
    actor=obj[0]
    learner=logic.L
    torch=learner.torch
    records={key:source(auth,key,role=="audit") for key in (*SLOTS,*HELD)}

    def episode(job):
        guard()
        key=job["key"]
        record=records[key]
        root,reset=record[:2]
        target=arm/job["id"]
        target.mkdir()
        cycle.write(target/"ATTEMPT.json",dict(job,policy=actor.phash(),reset=reset))
        session=open_session(key,root,session_type,worker,guard,role=="audit",target)
        try:
            assert os.sched_getaffinity(0)=={auth["role_cpus"][role]}
            collect(auth,role,job,actor,torch,session,worker,target,record,guard)
        finally:
            session.close()
        return verify(auth,role,job,actor,torch,target,guard,record)

    telemetry,batches=[],[]
    for index,batch in enumerate(arm_jobs(auth,role),1):
        results,groups=map(list,zip(*(episode(job) for job in batch),strict=True))
        telemetry.extend(results)
        outcomes=[row["outcome"] for row in results]
        if set(outcomes)-{"arrival","collision","timeout"}:
            batches.append(dict(state="ADMINISTRATIVE_BATCH_STOP",outcomes=outcomes))
            break
        meta=update(obj,learner,groups,outcomes,fixed,guard,arm/f"batch_{index}_updates.log")
        target=arm/f"batch_{index}.pt"
        with target.open("xb") as stream:
            torch.save(snapshot(obj),stream)
        meta["model_file_sha256"]=cycle.file_sha(target)
        cycle.write(arm/f"batch_{index}.json",meta)
        batches.append(meta)
    evaluation=[episode(job)[0] for job in auth["evaluate"]]
    return dict(arm=ROLES[role],train=telemetry,batches=batches,evaluation=evaluation,final_policy=actor.phash())


def audit_arm(auth,role,owner,logic,guard):
    base=RUN/owner
    learner=logic.L
    obj,fixed=make(learner,logic,auth)
    torch=learner.torch
    actor=obj[0]
    records={key:source(auth,key,role=="audit") for key in (*SLOTS,*HELD)}

    def check(job):
        return verify(auth,role,job,actor,torch,base/job["id"],guard,records[job["key"]])

    telemetry,batches=[],[]
    for index,batch in enumerate(arm_jobs(auth,owner),1):
        results,groups=map(list,zip(*(check(job) for job in batch),strict=True))
        telemetry.extend(results)
        outcomes=[row["outcome"] for row in results]
        if set(outcomes)-{"arrival","collision","timeout"}:
            batches.append(dict(state="ADMINISTRATIVE_BATCH_STOP",outcomes=outcomes))
            break
        meta=update(obj,learner,groups,outcomes,fixed,guard)
        target=base/f"batch_{index}.pt"
        with target.open("rb") as stream:
            assert learner.M.digest(torch.load(stream,map_location="cpu",weights_only=True))==meta["state_sha256"]
        meta["model_file_sha256"]=cycle.file_sha(target)
        assert meta==cycle.read(base/f"batch_{index}.json")
        batches.append(meta)
    evaluation=[check(job)[0] for job in auth["evaluate"]]
    return dict(arm=ROLES[owner],train=telemetry,batches=batches,evaluation=evaluation,final_policy=actor.phash())


def solve(auth,role):
    from g_seed0_pressure import modules

    progress=cycle.read(RUN/"PROGRESS.json")
    cpu=auth["role_cpus"][role]
    assert os.getppid()==progress["supervisor_pid"] and os.sched_getaffinity(0)=={cpu}
    assert schedule()==(auth["train"],auth["evaluate"])
    arm=RUN/role
    arm.mkdir()
    deadline=progress["roles_deadline_epoch"]
    guard=cycle.runner.front.make_guard(deadline-8)
    _,logic,_,_=modules()
    with no_backward_guard(logic.L.torch):
        logic,_,session_type,worker=native.setup(arm,deadline)
    os.sched_setaffinity(0,{cpu})
    obj,fixed=make(logic.L,logic,auth)
    try:
        assert os.sched_getaffinity(0)=={cpu}
        result=run_arm(auth,role,logic,worker,session_type,obj,fixed,guard)
    finally:
        assert logic.Native.close()==os.getpid()
    os.sched_setaffinity(0,{cpu})
    cycle.write(arm/"RESULT.pending.json",result)
    (arm/"RESULT.pending.json").rename(arm/"RESULT.json")
    guard=cycle.worker_guard(RUN,auth,role)
    arms=[]
    for owner in ROLES:
        expected=RUN/owner/"RESULT.json"
        while not expected.exists():
            guard()
            time.sleep(.2)
        arm_result=audit_arm(auth,role,owner,logic,guard)
        assert arm_result==cycle.read(expected)
        arms.append(arm_result)
    rows=[job for arm_result in arms for kind in ("train","evaluation") for job in arm_result[kind]]
    physical=sum(row["physics"] for row in rows)
    updates={kind:sum(batch.get(kind,0) for a in arms for batch in a["batches"])
             for kind in ("actor_updates","value_updates")}
    assert len(rows)<=auth["max_native"] and physical<=auth["max_physics"]
    assert all(updates[key]<=auth["max_"+key] for key in updates)
    assert os.sched_getaffinity(0)=={cpu}
    return dict(state="T786_PREFIX_PPO_PILOT_AUDITED",arms=arms,native_attempts=len(rows),
                native_physics_steps=physical,**updates,offline_reconstruction_per_role=updates,
                eight_hold_qualification_pairs_added=0,**judgment(arms))


def judgment(arms):
    prefix,reset=({r["id"]:r["outcome"] for r in arm["evaluation"]} for arm in arms)
    complete=all(len(arm["train"])==8 and len(arm["evaluation"])==10 and
                 all("actor_updates" in batch for batch in arm["batches"]) for arm in arms)
    complete=complete and all(value in ("arrival","collision","timeout") for table in (prefix,reset)
                              for value in table.values())
    wins=[key for key in SLOTS if prefix[f"eval_{key}_prefix"]=="arrival" and reset[f"eval_{key}_prefix"]!="arrival"]
    retained=all(prefix[key]=="arrival" for key in ["eval_south_reset",*(f"eval_{key}_held" for key in HELD)])
    noise=[sum(out=="arrival" for key,out in table.items() if "_noise_" in key) for table in (prefix,reset)]
    return dict(full_panel=complete,unique_deterministic_prefix_gains=wins,retention_pass=retained,
                stochastic_arrivals=noise,pilot_pass=complete and bool(wins) and retained and noise[0]>=max(1,noise[1]))


def findings(result,status):
    title="# T786 八持有续行与普通重置 PPO 小试\n\n"
    if result is None:
        attempts={}
        for path in RUN.glob("*/*/ATTEMPT.json"):
            folder=path.parent
            account=folder/"ACCOUNT.json"
            attempts[str(folder.relative_to(RUN))]=cycle.read(account) if account.exists() else None
        status.update(qualification_state="PILOT_INCOMPLETE",attempts=attempts)
        return title+"配对独审尚未完成，保留实际尝试、原件和更新日志。 [执行](EXECUTION.json)\n"
    status.update(qualification_state="PILOT_PASS" if result["pilot_pass"] else "PILOT_GATE_NOT_MET",
                  native_attempts=result["native_attempts"],native_physics_steps=result["native_physics_steps"],
                  optimizer_steps=result["actor_updates"]+result["value_updates"])
    a,b=result["arms"]
    labels=dict(arrival="安全到达",collision="碰撞",timeout="超时",boundary="越界",posture_domain_exit="姿态超域",missing="缺测")
    lines=["| 验收项 | 八持有 PPO | 普通重置 PPO |","|---|---|---|"]
    for left,right in zip(a["evaluation"],b["evaluation"],strict=True):
        assert left["id"]==right["id"]
        lines.append(f"| {left['id']} | {labels[left['outcome']]} | {labels[right['outcome']]} |")
    lines.extend(("",f"合计 {result['native_attempts']} 回合、{result['native_physics_steps']:,} 物理步、"
                  f"{result['actor_updates']} 次实际 Actor 与 {result['value_updates']} 次实际 Value 更新。"
                  f"配对小试总门 {'通过' if result['pilot_pass'] else '未通过'}。"
                  "两进程分别重算动作、密度、终局和全部更新。 [执行](EXECUTION.json)"))
    return title+"\n".join(lines)+"\n"


if __name__=="__main__":
    mode,=sys.argv[1:]
    engine=native.south.endpoints.pair
    with patch.object(cycle,"READBACK",pair.volume.ENTRY),patch.multiple(engine,DOC=DOC,RUN=RUN):
        if mode=="register":
            register()
        elif mode=="close":
            cycle.close(DOC,RUN,ENTRY,findings)
        elif mode=="recover_backup":
            cycle.archive(DOC,RUN,ENTRY,recovery=True)
        else:
            cycle.run_worker(DOC,RUN,ENTRY,mode,solve,supervise=engine.supervise)
