"""Paired confirmation panels. No explicit inputs to the policy beyond its existing packet."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
import t895_open_side as side

base,fixed,read,core,leases=side.base,side.fixed,side.read,side.core,side.leases
previous=side.recovery.t
PROTOCOL=base.DOC/"T897_T898_CONFIRMATION_PROTOCOL.md"
PLUS_REPORT=fixed.RUNS/"t898_plus_report"
MINUS_REPORT=fixed.RUNS/"t897_minus_report"


def audited(folder):
    base.window.small.checked_members(folder/"LOCAL_READBACK.json")
    result=read(folder/"CHECKED_RESULTS.json")
    assert result["missing"]==0 and result["measured"]==48
    return result


def selected():
    first=audited(side.OUT)
    source,report,version=side.parent,side.REPORT,"T893"
    refs=[side.OUT]
    if first["passed"]:
        source,report,version=side,side.OUT,"T895"
    if not (first["passed"] and first["wall_targets"] and first["reaches_23"]):
        import t896_recovery as second
        final=audited(second.OUT)
        assert final["parent"]==version and read(second.DESIGN)["source_policy"]==read(source.DESIGN)["policy"]
        refs.append(second.OUT)
        if final["passed"]:
            source,report,version=second,second.OUT,"T896"
    assert audited(report)["policy"]==read(source.DESIGN)["policy"]
    return source,report,version,refs


def experiment(entry,positive):
    source,report,version,refs=selected()
    tag="t898_plus" if positive else "t897_minus"
    names=[f"{tag}_panel_{i:02d}" for i in range(8)]
    def folder(name):
        assert name in names
        return base.BASE/name
    return SimpleNamespace(ENTRY=Path(entry).resolve(),SOURCE=source,PARENT_DESIGN=source.DESIGN,
        VERSION=version,PROTOCOL=PROTOCOL,REPORT=report,NAMES=names,folder=folder,ARM=tag,
        DESIGN=base.DOC/(tag.upper()+"_DESIGN.json"),OUT=PLUS_REPORT if positive else MINUS_REPORT,
        DOC=base.DOC/(tag.upper()+"_RESULTS.md"),ANGLE=.30 if positive else -.30,
        SIGN=-1 if positive else 1,refs=refs,fit=core.fit)


def rotate(pose,goal,angle):
    phi=np.deg2rad(angle)
    c,s=np.cos(phi),np.sin(phi)
    xy=(np.asarray(pose[:2])-goal)@np.array([[c,s],[-s,c]])+goal
    yaw=pose[2]+phi
    return [float(xy[0]),float(xy[1]),float(np.arctan2(np.sin(yaw),np.cos(yaw)))]


def prepare(e):
    assert not e.DESIGN.exists()
    assert not any(e.folder(n).exists() or fixed.authorization(n).exists() for n in e.NAMES)
    parent=read(e.PARENT_DESIGN)
    files=[Path(__file__).resolve(),e.ENTRY,PROTOCOL,side.PLAN,side.ENTRY,side.recovery.ENTRY,
           previous.ENTRY,previous.DESIGN,e.PARENT_DESIGN,e.SOURCE.ENTRY,Path(__file__).with_name("t895_report.py")]
    refs=list(e.refs)
    if e.ANGLE>0:
        prior=audited(MINUS_REPORT)
        assert prior["policy"]==parent["policy"]
        refs.append(MINUS_REPORT)
    for ref in refs:
        result=audited(ref)
        files.extend([ref/"LOCAL_READBACK.json",ref/"CHECKED_RESULTS.json"])
        for r in result["records"]:
            index=fixed.ROOT/r["index"]
            assert fixed.sha(index)==r["index_sha256"]
            side.checked(index.parent)
            files.append(index)
    pins=side.pins_for(parent,e.REPORT,files)
    blocks={n:[dict(j,arm=e.ARM) for j in parent["blocks"][parent["order"][i]]] for i,n in enumerate(e.NAMES)}
    jobs=sum(blocks.values(),[])
    assert len(jobs)==len(set((j["environment"],j["task"]) for j in jobs))==48
    assert sum(j["limit"] for j in jobs)==2921200
    excluded=[v["job"]["fullfield_start_pose"][:2] for d in (parent,read(previous.DESIGN)) for v in d["cards"].values()]
    excluded.extend(r["root"]["start"][:2] for r in read(core.trial.DESIGN)["roots"].values())
    cards={}
    for k,v in parent["cards"].items():
        orig=v["job"]
        goal=orig["fullfield_goal_xy"]
        pose=rotate(orig["fullfield_start_pose"],goal,e.ANGLE)
        assert max(map(abs,pose[:2]))<7 and min(np.linalg.norm(np.array(excluded)-pose[:2],axis=1))>.001
        assert abs(np.linalg.norm(np.array(pose[:2])-goal)-orig["case"]["distance_m"])<1e-10
        reset=dict(scene_sha256=v["reset"]["scene_sha256"],goal_xy=goal,native_steps=0)
        job=dict(orig,fullfield_start_pose=pose,initial_contract=reset)
        cards[k]=dict(job=job,reset=reset,windows=[],original_pose=orig["fullfield_start_pose"],
                      old_packet=v["reset"]["initial120_sha256"],old_integration=v["reset"]["integration_sha256"])
    assert len({tuple(c["job"]["fullfield_start_pose"]) for c in cards.values()})==24
    assert e.fit()==parent["identity"]["calibration"]
    base.dump(e.DESIGN,dict(inputs=pins,cards=cards,roots={},blocks=blocks,order=e.NAMES,
          identity=parent["identity"],policy=parent["policy"],source_policy=parent["policy"],
          source=base.pin(e.PARENT_DESIGN),rotation_deg=e.ANGLE,sine_sign=e.SIGN))
    print("locked",len(pins),"parent",e.VERSION,parent["policy"],"free",sorted(leases.resource_sample()[0]),flush=True)


def main(entry,positive):
    e=experiment(entry,positive)
    mode=sys.argv[1]
    if mode=="prepare":
        return prepare(e)
    design=read(e.DESIGN)
    parent=read(e.PARENT_DESIGN)
    assert design["policy"]==parent["policy"] and design["identity"]==parent["identity"]
    assert design["source"]==base.pin(e.PARENT_DESIGN)
    assert design["rotation_deg"]==e.ANGLE and design["sine_sign"]==e.SIGN
    if mode=="report":
        import t895_report as summary
        label="T898" if positive else "T897"
        text="初态旋转 +0.30°，移动柱起始速度反向，位姿和运动相位的影响不可分离。" if positive else "初态旋转 −0.30°，移动柱运动与原条件相同。"
        return summary.finalize(e,e.OUT,e.DOC,label+" 相邻起点复验",text+"冻结 "+e.VERSION+" 策略。",e.VERSION,"new",
             new_start=True,extra=(Path(__file__).resolve(),side.PLAN))
    core.ENTRY,core.DESIGN,core.PROTOCOL=e.ENTRY,e.DESIGN,PROTOCOL
    def model(learner,path,full=False):
        with patch.object(core,"ENTRY",e.SOURCE.ENTRY):
            return e.SOURCE.model(learner,path,full)
    core.NAMES,core.model=e.NAMES,model
    if mode=="audit":
        previous.verify_pairs(e.folder(sys.argv[2]),design)
    with ExitStack() as stack:
        stack.enter_context(patch.object(leases,"checked_mask",side.recovery.mask_snapshot))
        stack.enter_context(patch.object(previous,"DESIGN",e.DESIGN))
        stack.enter_context(patch.object(previous,"moved",lambda pose,goal:rotate(pose,goal,e.ANGLE)))
        if e.SIGN<0:
            stack.enter_context(patch.object(base.window,"configuration",previous.opposite))
        stack.enter_context(patch.object(base,"open_session",previous.open_session))
        stack.enter_context(patch.object(fixed.base,"write",previous.checked_write))
        core.main()
