"""Frozen Stage policy on the MIT small two-agent suite. No third-party code execution."""
import ast, math, sys, os, time, json, hashlib
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
import t895_open_side as side
from t888_dwell_report import checked

core,base,fixed,leases,read=side.core,side.base,side.fixed,side.leases,side.read
ENTRY=Path(__file__).resolve()
DESIGN=base.DOC/"T899_MIT_DESIGN.json"
PROTOCOL=base.DOC/"T899_MIT_PROTOCOL.md"
SOURCES=base.DOC/"T899_MIT_SOURCES"
NAMES=[f"t899_mit_panel_{i:02}" for i in range(8)]
SUMMARY=fixed.RUNS/"t898_summary"
OBS=base.BASE/"training_geometry_inventory/main_result.json"
POST="real_circle_obs_8"
ORIG_WRITE=fixed.base.write
def folder(name):
    assert name in NAMES
    return base.BASE/name


def decode():
    path=SOURCES/"test_cases.py.txt"
    assert fixed.sha(path)=="6e371c9a4379154e919625472e2e6a2b8d0b8ead244728cacf9f40aa4266b339"
    def number(x):
        if isinstance(x,ast.List):
            return [number(y) for y in x.elts]
        if isinstance(x,ast.BinOp) and isinstance(x.op,ast.Div):
            return number(x.left)/number(x.right)
        if isinstance(x,ast.UnaryOp) and isinstance(x.op,ast.USub):
            return -number(x.operand)
        assert isinstance(x,ast.Constant) and isinstance(x.value,(float,int))
        return x.value
    calls=sorted((x for x in ast.walk(ast.parse(path.read_text())) if isinstance(x,ast.Call)
          and isinstance(x.func,ast.Attribute) and x.func.attr=="array" and 637<=x.lineno<=719),key=lambda x:x.lineno)
    result=np.array([number(x.args[0]) for x in calls])
    assert result.shape==(8,2,6)
    return result


def prepare():
    assert not DESIGN.exists() and not any(folder(n).exists() or fixed.authorization(n).exists() for n in NAMES)
    base.window.small.checked_members(SUMMARY/"LOCAL_READBACK.json")
    result=read(SUMMARY/"RECONCILED.json")
    parent=read(side.DESIGN)
    assert result["stable"] and result["policy"]==parent["policy"] and result["selected"]=="T895"
    files=[side.ENTRY,side.DESIGN,side.PLAN,PROTOCOL,ENTRY,OBS,SUMMARY/"LOCAL_READBACK.json",
           SUMMARY/"RECONCILED.json",*sorted(SOURCES.glob("*.txt"))]
    pre=base.BASE/"t899_mit_reset_recovery"/"RESULT.json"
    if sys.argv[1]=="prepare":
        proof=read(pre)
        assert proof["steps"]==0 and len(proof["checks"])==48
        assert proof["source"]==fixed.sha(ENTRY) and proof["protocol"]==fixed.sha(PROTOCOL)
        files.extend([pre,ENTRY.with_name("t899_zero_recovery.py"),ENTRY.with_name("t899_zero.py"),
                      base.BASE/"t899_mit_reset"/"STOP_RECORD.json"])
    pins=side.pins_for(parent,side.OUT,files)
    cards={};jobs=[]
    for mode in "ABC":
        for i,pair in enumerate(decode()):
            origin,goal,other,dest=pair[:,:4].reshape(4,2).copy()
            if mode!="A":
                scale=12/np.linalg.norm(goal-origin)
                origin,goal,other,dest=(v*scale for v in (origin,goal,other,dest))
            direction=(goal-origin)/np.linalg.norm(goal-origin)
            if mode=="C":
                mid=(dest+other)/2+.5*np.array([-direction[1],direction[0]])
                half=(dest-other)/4
                other,dest=mid-half,mid+half
            assert np.abs([origin,goal]).max()<7 and np.abs([other,dest]).max()<7.5
            dist=float(np.linalg.norm(goal-origin))
            cap=math.ceil(dist/.075/.002)
            pose=[*origin,math.atan2(*direction[::-1])]
            for speed in ("source","scaled"):
                key=f"{mode}{i}_{speed}"
                velocity=float(pair[1,4])*(1 if speed=="source" else .12/float(pair[0,4]))
                motion=dict(moving_geom=POST,radius_m=float(pair[1,5]),origin_xy=other.tolist(),dest=dest.tolist(),speed=velocity)
                assert np.linalg.norm(origin-other)>motion["radius_m"]+.7
                cards[key]=dict(pose=pose,goal=goal.tolist(),motion=motion,limit=cap,original=pair.tolist(),windows=[])
                jobs.append(dict(task=key,arm="T895",seed=None,limit=cap,environment="dynamic"))
    assert len(jobs)==48 and sum(j["limit"] for j in jobs)<=3240000
    blocks={name:jobs[6*i:6*i+6] for i,name in enumerate(NAMES)}
    assert parent["identity"]["calibration"]==core.fit()
    base.dump(DESIGN,dict(inputs=pins,blocks=blocks,order=NAMES,policy=parent["policy"],identity=parent["identity"],
              roots={},cards=cards,source=base.pin(side.DESIGN)))
    print("locked",len(pins),sum(j["limit"] for j in jobs),sorted(leases.resource_sample()[0]),flush=True)


def layout(model,card):
    from t761_geometry import refit_world
    import mujoco as mj
    motion=card["motion"]
    names=sorted(read(OBS)["obstacles"])
    assert len(names)==21 and POST in names
    ids={model.geom(n).id for n in names}
    adr=int(model.body_bvhadr[0])
    leaves={int(model.bvh_nodeid[j]):j for j in range(adr,adr+int(model.body_bvhnum[0])) if (model.bvh_child[j]==-1).all()}
    assert ids<=leaves.keys()
    for i,name in enumerate(names):
        g=model.geom(name).id
        assert model.geom_bodyid[g]==0
        if name==POST:
            assert model.geom_type[g]==mj.mjtGeom.mjGEOM_CYLINDER
            model.geom_pos[g]=[*motion["origin_xy"],.25]
            model.geom_size[g,:2]=[motion["radius_m"],.25]
        else:
            model.geom_pos[g]=[30+10*i,40.,.25]
            model.bvh_aabb[leaves[g],:3]=model.geom_pos[g]
    refit_world(model,[model.geom(POST).id])
    for g in ids:
        assert np.array_equal(model.bvh_aabb[leaves[g],:3],model.geom_pos[g])


def opened(design,task,state,guard,directory):
    import mujoco as mj
    from reset_contract import check_history
    card=design["cards"][task]
    pose=np.array(card["pose"]);goal=np.array(card["goal"])
    factory=read(side.DESIGN)["cards"]["t502_field_sector0_offset1"]["job"]
    factory.pop("initial_contract")
    state["module"].ACTIVE=dict(state["original"],circle_shift_x_m=factory["circle_shift_x_m"])
    s=state["owner"].Session(factory,state["native"],state["create"],state["wrapper"],guard,base.core.forbid,None)
    try:
        env=s.env
        assert not s.steps and not env.step_count and not env.data.time and not env.data.qvel.any()
        layout(env.model,card)
        env.data.qpos[:2]=pose[:2]
        env.data.qpos[3:7]=[math.cos(pose[2]/2),0.,0.,math.sin(pose[2]/2)]
        env.max_steps=s.cap=card["limit"]
        env.goal_xy=s.goal=goal.copy()
        mj.mj_forward(env.model,env.data)
        env.history.clear()
        env._observation(update_history=False)
        s.obs=s.w.alternate(env,goal,s.w.get(env))
        check_history(*s.w.get(env),pose,goal)
        assert not env._collision() and env.frame_skip==1 and env.model.opt.timestep==.002
        s.initial=base.ref_integration(s)
        s.scene=state["owner"].F.E.N.K.C.model_hash(env)
        identity=base.core.inspect_reset(s)
        assert not identity["native_steps"] and identity["goal_xy"]==card["goal"]
        np.testing.assert_allclose(identity["actual_execution_pose"],pose,rtol=0,atol=1.e-12)
        return s,identity
    except BaseException:
        s.close()
        raise


def xy(row,step):
    a,b=np.array(row["origin_xy"]),np.array(row["dest"])
    return a+(b-a)*min(1.,.002*step*row["speed"]/np.linalg.norm(b-a))


def positions(row,steps):
    u=np.array(row["origin_xy"])
    v=np.array(row["dest"])-u
    return u+np.outer(np.minimum(steps*row["speed"]/500.,math.hypot(*v)),v/math.hypot(*v))


def checks(post):
    assert post.row["speed"]>0
    # Probes on temporary MjData. Pose and obstacle restored by the original fixture.
    return base.ref.phase_checks(post)


def paired(run):
    rows=read(DESIGN)["blocks"][run.name]
    proof=read(base.BASE/"t899_mit_reset_recovery"/"RESULT.json")["checks"]
    for i in range(0,6,2):
        assert rows[i]["task"].replace("_source","_scaled")==rows[i+1]["task"]
        a,b=[read(run/f"READY_{8+j}.json")["resets"][str(j)] for j in (i,i+1)]
        assert a==b==proof[rows[i]["task"]]==proof[rows[i+1]["task"]] and a["native_steps"]==0


def checked_write(path,data):
    if path.name=="GO.json":
        paired(path.parent)
    ORIG_WRITE(path,data)


def main():
    if sys.argv[1]=="prepare":
        return prepare()
    frozen=read(side.DESIGN)
    d=read(DESIGN)
    assert (d["identity"],d["policy"])==(frozen["identity"],frozen["policy"])
    def model(L,p,full=False):
        with patch.object(core,"ENTRY",side.ENTRY):
            return side.model(L,p,full)
    def config(b):
        return None,[dict(id=k,motion=v["motion"]) for k,v in d["cards"].items()]
    if sys.argv[1]=="audit":
        paired(folder(sys.argv[2]))
    core.ENTRY,core.DESIGN,core.PROTOCOL,core.NAMES,core.model=ENTRY,DESIGN,PROTOCOL,NAMES,model
    with ExitStack() as stack:
        for obj,k,v in [(leases,"checked_mask",side.recovery.mask_snapshot),(base,"open_session",opened),
          (fixed.base,"write",checked_write),(base.window,"BLOCKS",["mit"]),(base.window,"configuration",config),
          (base.window,"motion_xy",xy),(base.window,"positions",positions),(base.window,"phase_checks",checks)]:
            stack.enter_context(patch.object(obj,k,v))
        core.main()


if __name__=="__main__":
    main()
