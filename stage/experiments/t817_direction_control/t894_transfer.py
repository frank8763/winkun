"""One frozen transfer panel. Paired fresh starts and reversed post motion."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
import t893_clearance as clearance

temporal,lidar,core=clearance.temporal,clearance.lidar,clearance.core
base,fixed,leases,read=temporal.base,temporal.fixed,temporal.leases,temporal.read
ENTRY=Path(__file__).resolve()
PROTOCOL=base.DOC/"T894_TRANSFER_PROTOCOL.md"
DESIGN=base.DOC/"T894_TRANSFER_DESIGN.json"
PRECEDING=fixed.RUNS/"t893_clearance_report"
NAMES=[f"t894_transfer_panel_{i:02d}" for i in range(8)]
ARM="transfer"
fit=temporal.fit
original_config=base.window.configuration
original_open=base.open_session
original_write=fixed.base.write


def select():
    global SOURCE,REPORT,PARENT_DESIGN
    before=read(PRECEDING/"CHECKED_RESULTS.json")
    assert before["status"]=="CLEARANCE893_AUDITED" and before["measured"]==48 and before["missing"]==0
    SOURCE=clearance if before["passed"] else lidar
    REPORT=PRECEDING if before["passed"] else temporal.REPORT
    PARENT_DESIGN=SOURCE.DESIGN


def folder(name):
    assert name in NAMES
    return base.BASE/name


def moved(pose,goal):
    angle=np.deg2rad(.5)
    c,s=np.cos(angle),np.sin(angle)
    xy=(np.asarray(pose[:2])-goal)@np.array([[c,s],[-s,c]])+goal
    yaw=pose[2]+angle
    return [float(xy[0]),float(xy[1]),float(np.arctan2(np.sin(yaw),np.cos(yaw)))]


def prepare():
    from t888_dwell_report import checked
    assert not DESIGN.exists() and not any(folder(n).exists() or fixed.authorization(n).exists() for n in NAMES)
    parent=read(PARENT_DESIGN)
    pins=dict(parent["inputs"])
    for source in (temporal.REPORT,clearance.PRECEDING,PRECEDING):
        receipt=source/"LOCAL_READBACK.json"
        base.window.small.checked_members(receipt)
        preceding=read(source/"CHECKED_RESULTS.json")
        assert preceding["missing"]==0 and preceding["measured"]==48
        for rec in preceding["records"]:
            index=fixed.ROOT/rec["index"]
            checked(index.parent)
            assert fixed.sha(index)==rec["index_sha256"]
            pins[rec["index"]]=rec["index_sha256"]
        for p in (receipt,source/"CHECKED_RESULTS.json"):
            pins[base.pin(p)]=fixed.sha(p)
    assert read(REPORT/"CHECKED_RESULTS.json")["policy"]==parent["policy"]
    for p in (ENTRY,PROTOCOL,temporal.PLAN,temporal.ENTRY,PARENT_DESIGN,lidar.ENTRY,clearance.ENTRY,clearance.DESIGN):
        pins[base.pin(p)]=fixed.sha(p)
    leases.verify_inputs(dict(inputs=pins))
    blocks={n:[dict(j,arm=ARM) for j in parent["blocks"][parent["order"][i]]] for i,n in enumerate(NAMES)}
    jobs=sum(blocks.values(),[])
    assert len(jobs)==len(set((j["environment"],j["task"]) for j in jobs))==48
    assert sum(j["limit"] for j in jobs)==2921200
    cards={}
    excluded=[v["job"]["fullfield_start_pose"][:2] for v in parent["cards"].values()]
    excluded.extend(r["root"]["start"][:2] for r in read(core.trial.DESIGN)["roots"].values())
    for k,v in parent["cards"].items():
        original=v["job"]
        goal=original["fullfield_goal_xy"]
        pose=moved(original["fullfield_start_pose"],goal)
        assert max(map(abs,pose[:2]))<7 and min(np.linalg.norm(np.array(excluded)-pose[:2],axis=1))>.001
        assert abs(np.linalg.norm(np.array(pose[:2])-goal)-original["case"]["distance_m"])<1e-10
        reset=dict(scene_sha256=v["reset"]["scene_sha256"],goal_xy=goal,native_steps=0)
        job=dict(original,fullfield_start_pose=pose,initial_contract=reset)
        cards[k]=dict(job=job,reset=reset,windows=[],original_pose=original["fullfield_start_pose"],
                      old_packet=v["reset"]["initial120_sha256"],old_integration=v["reset"]["integration_sha256"])
    assert len({tuple(c["job"]["fullfield_start_pose"]) for c in cards.values()})==24
    identity=parent["identity"]
    assert fit()==identity["calibration"]
    base.dump(DESIGN,dict(inputs=pins,cards=cards,roots={},blocks=blocks,order=NAMES,
                          identity=identity,policy=parent["policy"],source_policy=parent["policy"],
                          source=base.pin(PARENT_DESIGN),rotation_deg=.5,sine_sign=-1))
    print("locked",len(pins),"parent",PARENT_DESIGN.name,"free Stage cores",sorted(leases.resource_sample()[0]),flush=True)


def opposite(name):
    panel,rows=original_config(name)
    changed=[]
    for row in rows:
        motion=dict(row["motion"])
        for k in ("unit_motion_xy","small_direction_xy"):
            motion[k]=[-val for val in motion[k]]
        changed.append(dict(row,motion=motion))
    return panel,changed


def open_session(design,task,state,guard,directory):
    card=design["cards"][task]
    job=card["job"].copy()
    assert job.pop("initial_contract")==card["reset"]
    modified=dict(design,cards={task:dict(card,job=job)})
    session,identity=original_open(modified,task,state,guard,directory)
    try:
        assert np.max(np.abs(session.env.data.qvel))<1e-10 and not session.env.step_count
        assert identity["initial120_sha256"]!=card["old_packet"]
        assert identity["integration_sha256"]!=card["old_integration"]
        expected=moved(card["original_pose"],job["fullfield_goal_xy"])
        np.testing.assert_allclose(identity["actual_execution_pose"],expected,rtol=0,atol=1.e-12)
    except BaseException:
        session.close()
        raise
    return session,identity


def verify_pairs(run,design):
    jobs=design["blocks"][run.name]
    for i in range(0,6,2):
        assert jobs[i]["task"]==jobs[i+1]["task"] and [j["environment"] for j in jobs[i:i+2]]==["static","dynamic"]
        a,b=(read(run/f"READY_{8+j}.json")["resets"][str(j)] for j in (i,i+1))
        assert a==b and a["native_steps"]==0
        card=design["cards"][jobs[i]["task"]]
        assert all(a[k]==v for k,v in card["reset"].items())
        assert a["initial120_sha256"]!=card["old_packet"] and a["integration_sha256"]!=card["old_integration"]
        np.testing.assert_allclose(a["actual_execution_pose"],card["job"]["fullfield_start_pose"],atol=1e-12,rtol=0)


def checked_write(path,value):
    if path.name=="GO.json":
        verify_pairs(path.parent,read(DESIGN))
    return original_write(path,value)


def model(learner,path,full=False):
    # The experiment harness changes, but the exact validated policy identity does not.
    with patch.object(core,"ENTRY",SOURCE.ENTRY):
        return SOURCE.model(learner,path,full)


def main():
    select()
    if sys.argv[1]=="prepare":
        return prepare()
    design=read(DESIGN)
    assert design["source"]==base.pin(PARENT_DESIGN) and design["policy"]==read(PARENT_DESIGN)["policy"]
    assert design["identity"]==read(PARENT_DESIGN)["identity"]
    core.ENTRY,core.DESIGN,core.PROTOCOL=ENTRY,DESIGN,PROTOCOL
    core.NAMES,core.model=NAMES,model
    if sys.argv[1]=="audit":
        verify_pairs(folder(sys.argv[2]),design)
    with patch.object(base.window,"configuration",opposite),patch.object(base,"open_session",open_session),patch.object(fixed.base,"write",checked_write):
        core.main()


if __name__=="__main__":
    main()
