"""T887 single-factor clearance-reward PPO comparison on long development roots and the T502 panel."""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import dynamic_t502_window as window
import memory_weighted_fork as core
import memory_weighted_north_south_prefix_native as families

ref, fixed, leases = window.reference, window.fixed, window.leases
ENTRY = Path(__file__).resolve()
DOC = fixed.DOC
PROTOCOL = DOC / "T887_CLEARANCE_REWARD_PROTOCOL.md"
DESIGN = DOC / "T887_CLEARANCE_REWARD_DESIGN.json"
RESULT = DOC / "T887_CLEARANCE_REWARD_RESULTS.json"
BASE = core.BASE_RUN
START = core.ADAPTED
PILOT = BASE / "safety_ppo_pinned_worker_recovery"
PREFIX = "t887_clearance_reward_"
ARMS = ("baseline","clearance")
TRAIN = [f"{PREFIX}{arm}_b{batch}" for batch in (1,2) for arm in ARMS]
EVAL = [f"{PREFIX}eval_{i:02d}" for i in range(8)]
DYNAMIC = [f"{PREFIX}dynamic_{i:02d}" for i in range(6)]
BUDGET = 20000
read, write = fixed.read, fixed.base.write
equal = window.compare_exact


def folder(name):
    assert name in TRAIN + EVAL + DYNAMIC
    return BASE / name


def pin(path):
    return str(path.relative_to(fixed.ROOT))


def dump(path, data):
    with path.open("x") as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


def visibility(states):
    return (states[:,:48].min(1).astype(float)*6 >= .8) & (states[:,22:26].min(1).astype(float)*6 >= 1.5)


def prepare():
    assert not DESIGN.exists() and not any(folder(n).exists() for n in TRAIN+EVAL+DYNAMIC)
    prior_auth = fixed.authorization("dynamic_t502_window_06")
    pilot_auth = core.DOC/"safety_ppo_pinned_worker_recovery/AUTHORIZATION.json"
    deps = [ENTRY,PROTOCOL,START,prior_auth,pilot_auth,window.PANEL,window.RESULTS,ref.STATIC,
            PILOT/"RESULT.json",PILOT/"LOCAL_READBACK.json",Path(leases.__file__),Path(families.__file__)]
    pins = dict(read(prior_auth)["inputs"])
    for name,digest in read(pilot_auth)["inputs_sha256"].items():
        if name.endswith(".py"):
            pins[name]=digest
    roots = {}
    for key, family, task in (("north","endpoint_qualification","train_endpoint_north_turn"),
                              ("open","reverse_qualification","train_reverse_north")):
        src=BASE/family
        rootfile=core.DOC/family/"ROOTS.json"
        deps.extend((rootfile,src/"RESET_CHECKS.json",src/"audit_result.json"))
        root=next(r for r in read(rootfile)["roots"] if r["id"]==task)
        reset=next(r.copy() for r in read(src/"RESET_CHECKS.json")["resets"] if r["root"]==task)
        del reset["root"]
        raw=src/f"{task}_1.npz"
        expected=next(r for r in read(src/"audit_result.json")["rows"] if r["root"]==task)["endpoints"][1]
        assert fixed.sha(raw)==expected["file_sha256"]
        deps.append(raw)
        roots[key]=dict(root=root,reset=reset)
        if key=="north":
            with np.load(raw) as z:
                pose=z["poses"][140].tolist()
                assert z["native_counts"][:140].sum()==14000 and min(z["states"][140,:48])*6<.45
            wall=dict(root,id="train_wall_end_normal_reset",start=pose[:2],start_yaw_rad=pose[2])
            roots["wall"]=dict(root=wall,reset=None,expected_scene=reset["scene_sha256"])
    south=read(pilot_auth)["sources"]["south"]
    for k in ("root_file","reset_file"):
        deps.append(fixed.ROOT/south[k])
    roots["south"]=dict(root=read(fixed.ROOT/south["root_file"]),reset=read(fixed.ROOT/south["reset_file"])["reset"])
    # Use two previously audited longest-route starts as development-only
    # training roots. They are explicitly reported as exposed development
    # roots, while the fixed 24-task panel remains the evaluation panel.
    prior = read(DOC / "STATIC_SAMPLING_T786_DESIGN.json")
    for key, task in (("long_left", "t502_field_sector4_offset3"),
                      ("long_right", "t502_field_sector7_offset3")):
        card = prior["cards"][task]
        pose = card["job"]["fullfield_start_pose"]
        shift = -0.35 if key == "long_left" else 0.35
        start = [pose[0] + shift, pose[1]]
        goal = card["job"]["fullfield_goal_xy"]
        yaw = float(np.arctan2(goal[1] - start[1], goal[0] - start[0]))
        root = dict(id=f"t887_{key}", start=start, goal=goal,
                    yaw=yaw, start_yaw_rad=yaw, cap=card["job"]["case"]["step_cap"],
                    seed=card["job"]["seed"], circle_shift_x_m=card["job"]["circle_shift_x_m"],
                    field_xy_m={"lower": [-7.5, -7.5], "upper": [7.5, 7.5]})
        roots[key] = dict(root=root, reset=None, expected_scene=card["reset"]["scene_sha256"])
        deps.extend((DOC / "STATIC_SAMPLING_T786_DESIGN.json",))
    roster = {r["id"]:r for r in window.original_rows()}
    dynamic=read(window.RESULTS)
    assert dynamic["audited"]==24
    baseline={r["id"]:r["T786"] for r in read(ref.STATIC)["ordered_results"] if r["id"] in roster}
    cards={}
    for key,r in sorted(roster.items()):
        orig=baseline[key]
        raw=fixed.ROOT/orig["source"]
        assert fixed.sha(raw)==orig["sha256"]
        deps.append(raw)
        w=[]
        with np.load(raw) as z:
            states=z["states"]; poses=z["poses"];goal=z["goal"]
            counts=z["counts"] if "counts" in z else z["native_counts"]
            for k in range(0,len(states)-25,25):
                speed=(np.linalg.norm(poses[k,:2]-goal)-np.linalg.norm(poses[k+25,:2]-goal))/5
                if np.all(counts[k:k+25]==100) and visibility(states[k:k+25]).all() and speed<.074:
                    w.append(k)
        cards[key]=dict(job=r["job"],reset=r["job"]["initial_contract"],baseline=orig,
                        dynamic=next(v["new"] for v in dynamic["rows"] if v["id"]==key)["outcome"], windows=w)
    ids=list(cards)
    for v in roots.values():
        assert not any(np.allclose(v["root"]["start"],r["job"]["fullfield_start_pose"][:2],atol=1e-8) for r in roster.values())
    blocks={}
    for batch in (1,2):
        for arm,keys in (("baseline",["north","south","north","south"]),("clearance",["long_left","long_right","north","south"])):
            name=f"{PREFIX}{arm}_b{batch}"
            blocks[name]=[dict(arm=arm,batch=batch,task=key,seed=2026121300+batch*4+i,limit=BUDGET)
                          for i,key in enumerate(keys)]
    evaluation=[dict(arm=a,batch=2,task=t,seed=None,limit=roster[t]["step_cap"]) for t in ids for a in ARMS]
    for i,name in enumerate(EVAL):
        blocks[name]=evaluation[i*6:i*6+6]
    for i,name in enumerate(DYNAMIC):
        blocks[name]=[dict(arm="clearance",batch=2,task=t,seed=None,limit=roster[t]["step_cap"]) for t in ids[i*4:i*4+4]]
    pins.update({pin(p):fixed.sha(p) for p in deps})
    leases.verify_inputs(dict(inputs=pins))
    dump(DESIGN,dict(roots=roots,cards=cards,blocks=blocks,inputs=pins,initial=read(window.PANEL)["model"]))
    print("locked", len(pins),"dependencies,",sum(len(r["windows"]) for r in cards.values()),"baseline windows")


def source_model(name,job):
    b=job["batch"]-(name in TRAIN)
    return START if b==0 else folder(f"{PREFIX}{job['arm']}_b{b}")/"trained.pt"


def plan(name):
    design=read(DESIGN); cfg=read(fixed.authorization(name))
    jobs=design["blocks"][name]
    rows=[dict(id=f"{name}_{i}_{j['task']}",job={},original_global_reset=None,step_cap=j["limit"],spec=j)
          for i,j in enumerate(jobs)]
    assert cfg["max_physics"]==sum(j["limit"] for j in jobs)
    return cfg,rows,{8+i:[i] for i in range(len(jobs))}


def register(name):
    assert not folder(name).exists() and not fixed.authorization(name).exists()
    design=read(DESIGN); jobs=design["blocks"][name]
    pins=dict(design["inputs"])
    order=TRAIN+EVAL+DYNAMIC; idx=order.index(name)
    deps=[DESIGN,*(source_model(name,j) for j in jobs)]
    if idx:
        prev=folder(order[idx-1]);assert read(prev/"PROGRESS.json")["state"]=="COMPLETE"
        window.small.checked_members(prev/"LOCAL_READBACK.json");deps.extend((prev/"AUDIT.json",prev/"LOCAL_READBACK.json"))
    if name in DYNAMIC:
        gate=static_gate()
        assert gate["gained"] and gate["complete"]
    pins.update({pin(p):fixed.sha(p) for p in deps})
    cfg=dict(name=name,unit=window.unit(name),row_ids=[f"{name}_{i}_{j['task']}" for i,j in enumerate(jobs)],
             assignment={8+i:[i] for i in range(len(jobs))},max_physics=sum(j["limit"] for j in jobs),
             max_native=(16*len(jobs) if name in TRAIN else len(jobs)),max_reset_checks=len(jobs),
             wall_seconds=660,max_cpu_pause_seconds=120,own_bytes=90*2**20,inputs=pins)
    leases.verify_inputs(cfg)
    dump(fixed.authorization(name),cfg)


def model(L,path,full=False):
    obj=L.make() if full else (L.make_actor(),)
    state=L.torch.load(path,map_location="cpu",weights_only=True)
    L.set_adapters(obj[0],state["adapters"])
    assert obj[0].phash()==state["policy_hash"]
    if full and path!=START:
        for v,k in zip(obj[1:],("value","actor_opt","value_opt"),strict=True):
            v.load_state_dict(state[k])
    return obj


def set_stream(actor,seed):
    actor.reset_noise()
    actor.sample=seed is not None
    actor.rng=np.random.default_rng(seed) if seed is not None else None


def open_session(design,task,state,guard,directory):
    Type=state["owner"].F.FieldSession
    if task in design["roots"]:
        definition=design["roots"][task];root=definition["root"]
        if task=="south":
            s=families.open_root("south",root,Type,state,guard,core.forbid,False,directory)
        else:
            job,=core.jobs(dict(roots=[root]))
            if task=="wall":
                job["fullfield_start_pose"]=[*root["start"],root["start_yaw_rad"]]
            if task.startswith("long_"):
                job["circle_shift_x_m"] = root["circle_shift_x_m"]
            s=core.open_session(Type,state,job,guard,core.forbid)
        expected=definition["reset"]
    else:
        card=design["cards"][task];job=card["job"]
        state["module"].ACTIVE=dict(state["original"],circle_shift_x_m=job["circle_shift_x_m"])
        s=state["owner"].Session(job,state["native"],state["create"],state["wrapper"],guard,core.forbid,None)
        expected=card["reset"]
    try:
        identity=core.inspect_reset(s)
        if expected:
            assert all(identity[k]==v for k,v in expected.items())
        else:
            assert identity["scene_sha256"]==definition["expected_scene"] and identity["goal_xy"]==root["goal"]
            np.testing.assert_allclose(identity["actual_execution_pose"],[*root["start"],root["start_yaw_rad"]],rtol=0,atol=1e-12)
            assert s.env.step_count==0 and np.max(np.abs(s.env.data.qvel))<1e-10
        assert not s.env._collision() and s.env.frame_skip==1 and s.env.model.opt.timestep==.002
        return s,identity
    except BaseException:
        s.close()
        raise


def wall_contacts(env):
    found=set()
    for c in env.data.contact:
        g1,g2=int(c.geom1),int(c.geom2)
        robot1,robot2=(env.model.geom_bodyid[g] in env.robot_body_ids for g in (g1,g2))
        if robot1==robot2 or c.dist>.002:continue
        geom=g2 if robot1 else g1
        name=env.model.geom(geom).name or ""
        if name.startswith("real_rect_obs_"):
            size=env.model.geom_size[geom,:2]
            axis=int(size.argmax())
            local=env.data.geom_xmat[geom].reshape(3,3).T@(c.pos-env.data.geom_xpos[geom])
            if size[axis]>=2*size[1-axis] and abs(abs(local[axis])-size[axis])<=.5:
                found.add(name)
    return sorted(found)


def collect(s,actor,L,seed,budget,guard,ledger,phys,dynamic,field):
    import mujoco
    set_stream(actor,seed)
    h=None
    env=s.env
    post=ref.MovingCylinder(env,dynamic,mujoco) if dynamic else None
    packets=[]; actions=[]; counts=[]; locs=[]; raws=[]; poses=[]; observed=[]
    flags=(False,False,False,False); xy=np.asarray(s.env._pose()[:3])
    while s.steps<budget and not any(flags):
        guard()
        packet=s.packet().copy()
        if post:
            ranges,hits=ref.exposure(post)
            equal(ranges,packet[:48]);observed.append(hits)
        with L.torch.no_grad():
            a,_,h,_=actor.step(L.torch.from_numpy(packet[None]),h)
        action=a[0].numpy().copy()
        tape=actor.tape[-1]
        poses.append(xy);packets.append(packet);actions.append(action)
        raws.append(tape["raw_actions"]);locs.append(tape["locations"])
        n=0
        while n<100 and s.steps<budget and not any(flags):
            guard(physical=True)
            if post:post.place(s.steps+1)
            s.obs,_,s.term,s.trunc,s.info=s.native.step_checked(env,action)
            ledger.write(b"\x01")
            s.steps+=1;n+=1
            xy=np.asarray(env._pose()[:3]);assert s.steps==env.step_count
            boundary=bool(np.any(xy[:2]<field[0]) or np.any(xy[:2]>field[1]))
            flags=(bool(s.info["collision"]),bool(s.info["reach_goal"]),bool(s.trunc),boundary)
            if post:
                post.check_readback(env.data,s.steps)
                center=env.data.geom_xpos[post.geom,:2]
            else:
                center=(0.,0.)
            phys.write(np.asarray([*xy,*flags,*center],dtype="<f8").tobytes())
        counts.append(n);s.previous=action;s.pn=n
    assert not flags[0] or ref.contacts(env,mujoco)
    return dict(states=np.asarray(packets),actions=np.asarray(actions),counts=np.asarray(counts),
                poses=np.asarray(poses),last_pose=xy,next_packet=s.packet(),raw=np.asarray(raws),location=np.asarray(locs),
                goal=s.goal,initial=s.initial,scene=np.array(s.scene),flags=np.array(flags),walls=np.array(wall_contacts(env),dtype='U64'),
                contacts=np.array(ref.contacts(env,mujoco),dtype='U64'),hits=np.asarray(observed),
                final=s.native_integration() if hasattr(s,"native_integration") else ref_integration(s),
                seed=np.int64(-1 if seed is None else seed))


def ref_integration(s):
    from t665_native import Base
    return Base.E.N.K.R.integration(s.env).copy()


def worker(name,slot,cpu,end):
    design=read(DESIGN);i=slot-8; job=design["blocks"][name][i];task=job["task"];run=folder(name)
    work=run/f"roll_{i}";work.mkdir()
    dynamic=None
    if name in DYNAMIC:
        dynamic=next(r["motion"] for b in window.BLOCKS for r in window.configuration(b)[1] if r["id"]==task)
    with ExitStack() as stack:
        lease=leases.Lease(run/f"LEASE_{slot}.u8");stack.callback(lease.close)
        def guard(physical=False):
            lease.check(run)
            if time.time()>end:raise TimeoutError("native deadline")
        guard();C,L,N,aff=leases.bind(stack,cpu)
        obj=model(L,source_model(name,job)); actor=obj[0]
        C.OUT=work;C.DOC=run
        fixed.base.frozen_native_setup.install(None)
        # This collector also owns the batch optimizer after sampling ends.
        with patch.object(L.torch.Tensor,"backward",L.torch.Tensor.backward),patch.object(L.torch.optim.Adam,"step",L.torch.optim.Adam.step):
            N.start(cpu-8,end)
        stack.callback(N.close)
        if dynamic: stack.enter_context(patch.object(ref,"motion_xy",window.motion_xy))
        directory=work/"preflight";directory.mkdir()
        s,identity=open_session(design,task,N.worker,guard,directory)
        try:
            if dynamic:
                import mujoco
                post=ref.MovingCylinder(s.env,dynamic,mujoco)
                window.phase_checks(post); equal(ref.exposure(post)[0],s.packet()[:48])
        finally:s.close()
        write(run/f"READY_{slot}.json",dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid()),
              steps=0,resets={i:identity},affinity=aff))
        while not (run/"GO.json").exists():guard();time.sleep(.05)
        write(run/f"ATTEMPT_{i:02d}.json",dict(id=f"{name}_{i}_{task}",policy=actor.phash(),spec=job))
        total=0;eps=[]
        with (run/f"STEPS_{i:02d}.u8").open("xb",buffering=0) as ledger:
            for idx in range(16 if name in TRAIN else 1):
                ep=work/f"ep_{idx:02d}";ep.mkdir();write(ep/"ATTEMPT.json",dict(task=task,episode=idx))
                s,fresh=open_session(design,task,N.worker,guard,ep)
                try:
                    assert fresh==identity
                    seed=job["seed"]+1000*idx if name in TRAIN else None
                    field=design["roots"][task]["root"].get("field_xy_m",dict(lower=[-7,-7],upper=[7,7])) if name in TRAIN else dict(lower=[-7.5]*2,upper=[7.5]*2)
                    with (ep/"physics.f64").open("xb") as f:
                        z=collect(s,actor,L,seed,job["limit"]-total,guard,ledger,f,dynamic,(field["lower"],field["upper"]))
                    with (ep/"trace.npz").open("xb") as stream:np.savez_compressed(stream,**z)
                    total+=s.steps
                    eps.append(dict(steps=s.steps,trace=fixed.sha(ep/"trace.npz"),physics=fixed.sha(ep/"physics.f64")))
                finally:s.close()
                if name not in TRAIN or total==job["limit"]:break
        assert total==job["limit"] if name in TRAIN else any(z["flags"])
        write(run/f"DONE_{i:02d}.json",dict(episodes=eps,steps=total))
        if name in TRAIN and i==0:
            while len(list(run.glob("DONE_*.json")))<4:guard();time.sleep(.05)
            optimize(name,L,design,run,guard,False)


def reward_targets(L,obj,z,features,flags,arm):
    torch=L.torch
    positions=np.vstack((z["poses"],z["last_pose"]))
    distances=np.linalg.norm(positions[:,:2]-z["goal"],axis=1)
    rewards=.03*(distances[:-1]-distances[1:])
    if arm == "clearance":
        # One fixed potential term. It rewards increasing lidar clearance
        # inside a 0.60 m band without changing the terminal collision cost.
        packets=np.vstack((z["states"],z["next_packet"]))
        clearance=packets[:,:48].min(axis=1).astype(np.float64)*6.0
        potential=-np.square(np.maximum(0.0,0.60-clearance))
        rewards += 0.15*(potential[1:]-potential[:-1])
    rewards[-1]+=1 if flags[1] and not(flags[0] or flags[3]) else -int(flags[0] or flags[3])
    with torch.no_grad():
        values=obj[1](features["f"]).numpy()
    disc=.995**(z["counts"]/100)
    last=0.
    if not flags.any():
        state=np.vstack((z["states"],z["next_packet"]))
        bootstrap=L.M.features(obj[0],dict(states=state,actions=np.vstack((z["actions"],[0.,0.]))),"bootstrap",None)
        with torch.no_grad():last=float(obj[1](bootstrap["f"][-1]))
    delta=rewards+disc*np.r_[values[1:],last]-values
    adv=np.zeros_like(values); following=0.
    for n in reversed(range(len(delta))):
        following=adv[n]=delta[n]+disc[n]*(.95**(z["counts"][n]/100))*following
    return torch.from_numpy(adv),torch.from_numpy(adv+values)


def optimize(name,L,design,run,guard,audit):
    jobs=design["blocks"][name];torch=L.torch
    obj=model(L,source_model(name,jobs[0]),True);q,v,ao,vo=obj
    initial_hash=q.phash();backbone=L.M.L.fixed_hash(q);groups=[]
    for i,job in enumerate(jobs):
        for f in sorted((run/f"roll_{i}").glob("ep_*/trace.npz")):
            guard()
            with np.load(f) as archive:z=dict(archive)
            g=L.M.features(q,z,job["task"],None)
            with torch.no_grad():
                raw=torch.from_numpy(z["raw"]);loc=torch.from_numpy(z["location"])
                assert torch.allclose(L.M.location(q,g),loc,atol=1e-12,rtol=0)
                g["raw"]=raw;g["old"]=L.density(loc,raw)
                g["adv"],g["target"]=reward_targets(L,obj,z,g,z["flags"],job["arm"])
            groups.append(g)
    combined={k:torch.cat([g[k] for g in groups]) for k in ("f","logits","raw","old","adv","target")}
    advantages=combined["adv"]; advantages=(advantages-advantages.mean())/(advantages.std(unbiased=False)+1e-8)
    for j in range(4):
        guard();ao.zero_grad(set_to_none=True)
        ratio=(L.density(L.M.location(q,combined),combined["raw"])-combined["old"]).exp()
        if j==0:assert float((ratio.detach()-1).abs().max())<1e-9
        loss=-torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(L.M.L.variables(q),1.,error_if_nonfinite=True);ao.step()
    for j in range(16):
        guard();vo.zero_grad(set_to_none=True);loss=(v(combined["f"])-combined["target"]).square().mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(v.parameters(),1.,error_if_nonfinite=True);vo.step()
    saved=L.checkpoint(obj);digest=L.M.digest(saved)
    assert q.phash()!=initial_hash and L.M.L.fixed_hash(q)==backbone
    if audit:
        other=torch.load(run/"trained.pt",weights_only=True,map_location="cpu")
        assert L.M.digest(other)==digest
    else:
        with (run/"trained.pt").open("xb") as out:torch.save(saved,out)
    return dict(initial=initial_hash,final=q.phash(),checkpoint=fixed.sha(run/"trained.pt"),state=digest,actor_updates=4,value_updates=16)


def review_episode(L,actor,job,ep,account,identity,name,design,seed,guard):
    assert fixed.sha(ep/"trace.npz")==account["trace"] and fixed.sha(ep/"physics.f64")==account["physics"]
    with np.load(ep/"trace.npz") as archive:z=dict(archive)
    data=np.fromfile(ep/"physics.f64",dtype="<f8").reshape(-1,9)
    n=len(data);steps=z["counts"];ticks=np.r_[0,steps.cumsum()[:-1]]
    assert len(steps) and steps.min()>0 and steps.max()<=100 and np.all(steps[:-1]==100)
    assert n==steps.sum()==account["steps"] and np.isfinite(data).all()
    assert fixed.reset_values(z["states"][0],z["initial"],z["scene"].item(),z["goal"])=={
        k:identity[k] for k in ("scene_sha256","integration_sha256","initial120_sha256","goal_xy")}
    equal(z["poses"][0],np.asarray(identity["actual_execution_pose"]))
    pose=np.vstack([z["poses"][0],data[:,:3]])
    equal(z["poses"],pose[ticks]);equal(z["last_pose"],pose[-1])
    flags=z["flags"];assert np.array_equal(data[-1,3:7],flags) and not data[:-1,3:7].any()
    goal=z["goal"];d=np.linalg.norm(pose[:,:2]-goal,axis=1)
    assert not flags[1] or d[-1]<=.20
    assert flags[0]==bool(z["contacts"].size) and not bool(set(z["walls"])-set(z["contacts"]))
    field=design["roots"][job["task"]]["root"].get("field_xy_m",dict(lower=[-7,-7],upper=[7,7])) if name in TRAIN else dict(lower=[-7.5]*2,upper=[7.5]*2)
    assert bool(np.any(pose[:,:2]<field["lower"]) or np.any(pose[:,:2]>field["upper"]))==bool(flags[3])
    if flags[2]:
        cap=design["roots"][job["task"]]["root"]["cap"] if name in TRAIN else job["limit"]
        assert n==cap
    assert int(z["seed"])==(-1 if seed is None else seed)
    set_stream(actor,seed);h=None;torch=L.torch
    equal(z["states"][1:,117:119],z["actions"][:-1])
    equal(z["next_packet"][117:119],z["actions"][-1]);assert not z["states"][0,117:119].any()
    with torch.no_grad():
        for j,p in enumerate(z["states"]):
            if j%16==0:guard()
            a,_,h,_=actor.step(torch.from_numpy(p[None]),h)
            equal(a[0].numpy(),z["actions"][j]);equal(actor.tape[-1]["locations"],z["location"][j])
            equal(actor.tape[-1]["raw_actions"],z["raw"][j])
    event="boundary" if flags[3] else "collision" if flags[0] else "arrival" if flags[1] else "timeout" if flags[2] else "truncated"
    metrics=[]
    if name not in TRAIN and name not in DYNAMIC:
        clear=visibility(z["states"])
        for k in design["cards"][job["task"]]["windows"]:
            stop=(k+25)*100
            if stop>n:
                metrics.append(dict(k=k,status="early_"+event))
            elif not clear[k:k+25].all():
                metrics.append(dict(k=k,status="visibility_changed"))
            else:
                delta=-np.diff(d[k*100:stop+1:500])
                metrics.append(dict(k=k,status="comparable",m_s=float(delta.mean()),sustained=bool((delta>0).all() and delta.mean()>=.074)))
    moving_hits=0
    if name in DYNAMIC:
        motion=next(r["motion"] for b in window.BLOCKS for r in window.configuration(b)[1] if r["id"]==job["task"])
        np.testing.assert_allclose(data[:,7:9],window.positions(motion,np.arange(1,n+1)),rtol=0,atol=1e-12)
        j,beam=np.nonzero(z["hits"]);p=pose[ticks[j]];ang=p[:,2]+np.linspace(-.75*np.pi,.75*np.pi,48,dtype=np.float32)[beam]
        origins=p[:,:2]+.48*np.column_stack((np.cos(p[:,2]),np.sin(p[:,2])))
        endpoints=origins+6*z["states"][j,beam,None]*np.column_stack((np.cos(ang),np.sin(ang)))
        centers=np.vstack([motion["origin_xy"],data[:,7:9]])[ticks[j]]
        np.testing.assert_allclose(np.linalg.norm(endpoints-centers,axis=1),motion["radius_m"],atol=5e-6,rtol=0)
        moving_hits=int(z["hits"].any(axis=1).sum())
    return dict(task=job["task"],arm=job["arm"],seed=seed,steps=n,outcome=event,final_m=float(d[-1]),wall_ends=z["walls"].tolist(),
                contacts=z["contacts"].tolist(),windows=metrics,moving_hit_packets=moving_hits,policy=actor.phash())


def audit(name,cpu):
    run=folder(name);design=read(DESIGN);jobs=design["blocks"][name];rows=[]
    with ExitStack() as stack:
        lease=leases.Lease(run/"LEASE_audit.u8");stack.callback(lease.close)
        guard=lambda:lease.check(run)
        _,L,_,_=leases.bind(stack,cpu)
        for i,job in enumerate(jobs):
            actor,=model(L,source_model(name,job))
            done=read(run/f"DONE_{i:02d}.json")
            ready=read(run/f"READY_{8+i}.json");identity=ready["resets"][str(i)]
            total=0
            for idx,account in enumerate(done["episodes"]):
                ep=run/f"roll_{i}/ep_{idx:02d}"
                seed=job["seed"]+1000*idx if name in TRAIN else None
                result=review_episode(L,actor,job,ep,account,identity,name,design,seed,guard)
                total+=result["steps"];rows.append(result)
                if result["outcome"]=="truncated":assert total==job["limit"] and name in TRAIN
            assert (run/f"STEPS_{i:02d}.u8").read_bytes()==b"\1"*total
            assert total==done["steps"] and (total==job["limit"] if name in TRAIN else total<=job["limit"])
        update=optimize(name,L,design,run,guard,True) if name in TRAIN else None
    write(run/"AUDIT.json",dict(state="AUDIT_PASS",rows=rows,physics=sum(r["steps"] for r in rows),
                               audit_physics=0,update=update))


def static_gate():
    cards=read(DESIGN)["cards"]
    arms={a:{} for a in ARMS}
    for name in EVAL:
        f=folder(name)/"AUDIT.json"
        if f.exists():
            a=read(f);assert a["state"]=="AUDIT_PASS"
            for r in a["rows"]:
                assert r["task"] not in arms[r["arm"]];arms[r["arm"]][r["task"]]=r
    complete=all(set(table)==set(cards) for table in arms.values())
    gained=[k for k,r in arms["focused"].items() if r["outcome"]=="arrival" and cards[k]["baseline"]["outcome"]!="arrival"]
    return dict(complete=complete,gained=gained,arms=arms)


def execute(name):
    assert name in TRAIN+EVAL+DYNAMIC
    if folder(name).exists():
        assert read(folder(name)/"PROGRESS.json")["state"]=="COMPLETE"
        if not (folder(name)/"LOCAL_READBACK.json").exists():ref.report.closeout(name)
        return
    jobs=read(DESIGN)["blocks"][name]
    assert len(leases.resource_sample()[0])>=len(jobs)+1,"Stage physical cores"
    if not fixed.authorization(name).exists():register(name)
    r=subprocess.run(["systemd-run","--user","--wait","--collect","--unit="+window.unit(name),
        "--working-directory="+str(fixed.ROOT),"--property=AllowedCPUs=8-15","--property=Nice=10",
        "--property=RuntimeMaxSec=675","--property=KillMode=control-group","--setenv=CUDA_VISIBLE_DEVICES=",
        "--setenv=OMP_NUM_THREADS=1","--setenv=OPENBLAS_NUM_THREADS=1","--setenv=MKL_NUM_THREADS=1",
        sys.executable,"-B",str(ENTRY),"supervise",name])
    if (folder(name)/"PROGRESS.json").exists():ref.report.closeout(name)
    assert r.returncode==0 and read(folder(name)/"PROGRESS.json")["state"]=="COMPLETE",name


def main():
    mode,*args=sys.argv[1:]
    fixed.folder=folder;fixed.load_plan=plan;fixed.FILE_BYTES=8*2**20;leases.ENTRY=ENTRY
    fixed.consumed_attempts=lambda:{read(p)["id"] for n in TRAIN+EVAL+DYNAMIC for p in folder(n).glob("ATTEMPT_*.json")}
    signal.signal(signal.SIGTERM,fixed.stop)
    if mode=="prepare":prepare()
    elif mode=="execute":
        for name in TRAIN+EVAL:execute(name)
        gate=static_gate();assert gate["complete"]
        if gate["gained"]:
            for name in DYNAMIC:execute(name)
        write(RESULT,dict(static=gate,dynamic=[r for n in DYNAMIC if (folder(n)/"AUDIT.json").exists()
                                              for r in read(folder(n)/"AUDIT.json")["rows"]]))
    elif mode=="supervise":sys.exit(leases.supervise(args[0]))
    elif mode=="worker":worker(args[0],int(args[1]),int(args[2]),float(args[3]))
    elif mode=="audit":audit(args[0],int(args[1]))
    else:raise ValueError(mode)


if __name__=="__main__":
    main()
