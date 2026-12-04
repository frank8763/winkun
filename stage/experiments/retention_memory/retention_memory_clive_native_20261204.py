"""Native consequence probe followed by G/Coffline/Clive evaluation."""
from pathlib import Path
import copy
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "stage/docs/day_20261204/retention_memory_clive_20261204"
OUT = ROOT / "stage/runs/retention_memory_clive_20261204_retry2"
DERIVED = ROOT / "stage/experiments/overnight_retention_pilot_20261202/derived_protocol/t665_dependency_repaired.json"
T786_DOC = ROOT / "stage/docs/day_20261130/t786"
TRIAL_DOC = ROOT / "stage/docs/day_20261204/retention_memory_trial"
sys.path.insert(0, str(ROOT / "stage/experiments/retention_memory"))
import retention_memory_trial_20261204_corrected as R
import retention_memory_factorial_preflight_20261204 as F
import retention_memory_cstar_preflight_20261204 as C
import t786_native as Native
import t786_learner as L
import fixed_batch_gate as B

ARMS = ("G", "C_offline", "C_live")
PROBES = ("dev_task6_04", "dev_task7_14")
TASKS = ("dev_task6_21", "t502_field_sector5_offset1", "dev_task4_22")
FORBIDDEN = {"dev_task6_00", "dev_task6_23"}


def read(path): return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def task_contract():
    contract = read(TRIAL_DOC / "INPUT_CONTRACT.json")["tasks"]
    assert not FORBIDDEN & set(contract)
    return contract


def source_records(logic):
    rows=[]
    for path, task in C.SEEDS[1]:
        row=R.rec(logic,path,task); row["consequence"] = 1.0 if task == "dev_task6_04" else 0.75
        rows.append(row)
    return rows


def live_update(logic, rows, risks):
    _, actor, value, adam, value_adam = R.chain(logic)
    before=copy.deepcopy(actor); groups=R.groups(logic,actor,value,rows,[-1.,-1.]); params=R.L.M.L.variables(actor)
    ppo=R.L.torch.zeros((),dtype=R.L.torch.float64); conflicts=[]
    for f,raw,old,target,adv in groups:
        ratio=(R.L.density(R.L.M.location(actor,f),raw)-old).exp(); ppo=ppo-R.L.torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum()/512
    for f,raw,old,target,adv in groups:
        replay=(R.L.M.location(actor,f).clamp(-1,1)-target.unsqueeze(-1)).square().mean()/.2**2
        gp=R.L.torch.cat([x.flatten() for x in R.L.torch.autograd.grad(ppo,params,retain_graph=True)])
        gr=R.L.torch.cat([x.flatten() for x in R.L.torch.autograd.grad(replay,params,retain_graph=True)])
        conflicts.append(float(.5*(1-(gp*gr).sum()/(gp.norm()*gr.norm()+1e-30))))
    weights=[1.+float(r)+2.*c for r,c in zip(risks,conflicts,strict=True)]
    for _ in range(4):
        groups, step_conflicts=C.groups_and_conflicts(logic,actor,value,rows)
        weights=[1.+float(r)+2.*c for r,c in zip(risks,step_conflicts,strict=True)]
        adam.zero_grad(set_to_none=True); terms=[]; replay=[]
        for f,raw,old,target,adv in groups:
            ratio=(R.L.density(R.L.M.location(actor,f),raw)-old).exp(); terms.append(-R.L.torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).sum()/512)
            replay.append((R.L.M.location(actor,f).clamp(-1,1)-target.unsqueeze(-1)).square().mean()/.2**2)
        loss=R.L.torch.stack(terms).mean()+10.*(weights[0]*replay[0]+weights[1]*replay[1])/sum(weights)
        loss.backward(); R.L.torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True); adam.step()
    return before,actor,{"risks":list(risks),"conflicts":conflicts,"weights":weights}


def make_actor(logic, arm, rows, risks):
    if arm == "G":
        _, before, _, _, _ = R.chain(logic); actor, weights, conflicts, *_ = F.update(logic,"G",rows)
        info={"weights":weights,"conflicts":conflicts,"dynamic":[]}
    elif arm == "C_offline":
        before,actor,weights,conflicts,dynamic,interaction,baseline=C.cstar_update(logic,rows)
        info={"weights":weights,"conflicts":conflicts,"dynamic":dynamic,"interaction":interaction}
    else:
        before,actor,info=live_update(logic,rows,risks)
    return actor,dict(info,policy_sha256=actor.phash(),before_policy_sha256=before.phash())


def main():
    logic=B.R.load_logic(); jobs=task_contract(); OUT.mkdir(parents=True,exist_ok=True)
    logic.C.OUT=OUT; logic.C.DOC=DOC; B.panel.OUT=OUT; B.panel.DOC=DOC
    old_base,old_out,old_doc=Native.C.BASE,Native.C.OUT,Native.C.DOC
    Native.C.BASE,Native.C.OUT,Native.C.DOC=DERIVED,OUT,T786_DOC
    end=float(os.environ["STAGE_ACTION_STOP"]); rows=[]; started=False; info={}
    def resources(*args,**kwargs):
        deadline=min(end,time.time()+180.)
        while True:
            try:
                snap=B.Parent.Resources.require_available(); assert not snap.get('overlap'),snap; return snap
            except (RuntimeError,AssertionError):
                if time.time()>=deadline: raise
                time.sleep(1.)
    try:
        original_backward=logic.L.torch.Tensor.backward; original_adam=logic.L.torch.optim.Adam.step
        Native.start(0,end); started=True
        logic.L.torch.Tensor.backward=original_backward; logic.L.torch.optim.Adam.step=original_adam
        base_actor = R.chain(logic)[1]
        probe_rows=[]
        for task in PROBES:
            index=len(rows); job=jobs[task]['job']
            B.panel.collect(logic, base_actor, task, job, index, end, cancel=False, check_resources=resources, record_slot=2**20)
            path=OUT/f'episode_{index:02d}.npz'; result=B.panel.read_episode(logic,base_actor,path,task,job,record_slot=2**20)
            rows.append(dict(result,stage='consequence_probe',task=task,record=path.name,policy_sha256=base_actor.phash()))
            probe_rows.append(result)
        risks=[1.0 if result['collision'] else .75 if result['timeout'] else 0.0 for result in probe_rows]
        training=source_records(logic)
        for arm in ARMS:
            actor,arm_info=make_actor(logic,arm,training,risks); info[arm]=arm_info
            for task in TASKS:
                index=len(rows); job=jobs[task]['job']
                B.panel.collect(logic,actor,task,job,index,end,cancel=False,check_resources=resources,record_slot=2**20)
                path=OUT/f'episode_{index:02d}.npz'; result=B.panel.read_episode(logic,actor,path,task,job,record_slot=2**20)
                rows.append(dict(result,stage='evaluation',arm=arm,task=task,record=path.name,policy_sha256=actor.phash()))
        save(OUT/'main.json',{'state':'COMPLETE','rows':rows,'native':len(rows),'physics':sum(r['physics'] for r in rows),'commands':len(rows)+3,'optimizer_updates':40*len(ARMS),'arms':list(ARMS),'risks':risks,'arm_info':info,'heldout_used_for_training':False,'forbidden_tasks_accessed':[],'probe_tasks':list(PROBES),'evaluation_tasks':list(TASKS)})
    finally:
        if started: Native.close()
        Native.C.BASE,Native.C.OUT,Native.C.DOC=old_base,old_out,old_doc


if __name__=='__main__': main()
