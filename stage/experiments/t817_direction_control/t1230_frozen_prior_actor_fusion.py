"""T1230 frozen prior-Actor parameter fusion preflight. No labels, physics or updates."""
import json, os
from pathlib import Path
import numpy as np
import torch
import t965_policy as net
from t1178_control import R, D, ROOT, start, finish, launch, seal, sha, rel, put
TASK="T1230"
OUT=R/"t1230_frozen_prior_actor_fusion"
MANIFEST=D/"T1230_FROZEN_FUSION_INPUT_MANIFEST.json"
PROTOCOL=D/"T1230_FROZEN_PRIOR_ACTOR_FUSION_PROTOCOL.md"
RESULT=OUT/"RESULT.json"
STATE_RESULT=R/"t979_policy"/"fit"/"RESULT.json"
A_SHA="851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9"
B_SHA="8189a4f4868599931e1ef6ec83d1c00f1ce9cebf968a0ad43fb4cadace0d649c"
ALPHA=0.5
def digest_state(s): return net.digest(s)
def load_sources():
    x=json.loads(STATE_RESULT.read_text())["models"]; a=x["ordinary_remaining"]["state"]; b=x["paired_remaining"]["state"]
    assert net.digest(a)==A_SHA and net.digest(b)==B_SHA
    assert list(a)==list(b) and all(np.asarray(a[k]).shape==np.asarray(b[k]).shape for k in a)
    c={k:(np.asarray(a[k],dtype=np.float64)*ALPHA+np.asarray(b[k],dtype=np.float64)*(1-ALPHA)).tolist() for k in a}
    return a,b,c
def source_rows():
    m=json.loads(MANIFEST.read_text()); rows=[]
    for rec in m["files"]:
        p=ROOT/rec["path"]; assert sha(p)==rec["sha256"]
        for line in p.read_text().splitlines():
            x=json.loads(line); rows.append((rec["path"],np.asarray(x["frame"]["packet"],dtype=np.float64)))
    assert rows and all(v.shape==(120,) and np.isfinite(v).all() for _,v in rows)
    return rows
def run_science():
    a,b,c=load_sources(); rows=source_rows(); ma=net.make(torch,a).eval(); mb=net.make(torch,b).eval(); mc=net.make(torch,c).eval()
    assert digest_state(net.export(mc))==digest_state(c)
    max_abs=max_da=max_db=0.0; total=support=traj=0; grouped={}
    for path,p in rows: grouped.setdefault(path,[]).append(p)
    for path,seq in grouped.items():
        traj+=1; ha=hb=hc=None
        for p in seq:
            z=torch.tensor(p[None,:],dtype=torch.float64)
            with torch.no_grad(): ya,ha=ma(z,ha); yb,hb=mb(z,hb); yc,hc=mc(z,hc)
            aa=np.tanh(ya[0].numpy()); ab=np.tanh(yb[0].numpy()); ac=np.tanh(yc[0].numpy())
            assert np.isfinite(ac).all() and np.max(np.abs(ac))<=1.0+1e-12
            max_abs=max(max_abs,float(np.max(np.abs(ac)))); max_da=max(max_da,float(np.max(np.abs(ac-aa)))); max_db=max(max_db,float(np.max(np.abs(ac-ab))))
            total+=1; support+=int(np.max(np.abs(ac))<=1.0+1e-12)
    t159=ROOT/"stage/current/outputs/stage_t159/consolidated_actor.pt"; ck=torch.load(t159,map_location="cpu",weights_only=False)
    compat=sorted(ck["actor"].keys())==sorted(a.keys())
    return dict(source_models=["ordinary_remaining","paired_remaining"],source_hashes=[A_SHA,B_SHA],alpha=ALPHA,input_files=len(grouped),input_rows=total,labels_read=False,future_truth_inputs=False,state_keys=len(a),fused_state_sha=digest_state(c),reload_exact=True,trajectories=traj,action_support_rows=support,action_support_fraction=float(support/total),max_abs_action=float(max_abs),max_linf_to_ordinary=float(max_da),max_linf_to_paired=float(max_db),t159_loadable_contract=bool(compat),t159_excluded_reason="state keys differ from current GRU24 contract",t221_loadable=False,t221_excluded_reason="no direct binary checkpoint in retained directory; recipe not replayed",actor_updates=0,critic_updates=0,optimizer_steps=0,native_physics_steps=0,training_authorized=False)
def main_role(role):
    out=start(role); sc=run_science()
    if role=="CHECK":
        main=json.loads((out/"MAIN.json").read_text())["scientific"]; assert json.dumps(main,sort_keys=True,allow_nan=False)==json.dumps(sc,sort_keys=True,allow_nan=False)
    finish(out,role,"PASS",scientific=sc,independent_equal=(role=="CHECK"))
if __name__=="__main__":
    role=os.environ.get("STAGE_ROLE")
    if role in ("MAIN","CHECK"): main_role(role)
    else:
        prior=sha(R.parent.parent/"docs/RESEARCH_STATUS.md"); routes=[("MAIN","t1230_frozen_prior_actor_fusion.py"),("CHECK","t1230_frozen_prior_actor_fusion.py")]
        launch(TASK,"t1230_frozen_prior_actor_fusion",PROTOCOL,prior,lambda: ({},[],{}),routes,dict(MiB=64,kind="frozen-parameter-fusion-preflight"))
        main=json.loads((OUT/"MAIN.json").read_text()); result=dict(task=TASK,status="COMPLETE_FROZEN_COMPATIBILITY_ONLY",registration=sha(OUT/"REGISTRATION.json"),scientific=main["scientific"],actor_updates=0,critic_updates=0,optimizer_steps=0,native_physics_steps=0,labels_read=False,training_authorized=False,hard_gate_effect="NO_CHANGE",limitations=["no risk labels","no closed loop","no Actor update"])
        put(RESULT,result); seal(OUT,"T1230 frozen prior Actor fusion preflight completed. It is a compatibility result only.\n","### T1230 冻结旧 Actor 融合预检完成\n"+json.dumps(result["scientific"],ensure_ascii=False,sort_keys=True)+"\n\n",sha(OUT/"REGISTRATION.json"),sha(RESULT))
