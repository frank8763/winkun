"""T1211 archive-only gate audit. Never reads raw trajectories or failed T1210 entry points."""
from __future__ import annotations
import hashlib, json, os, time, re, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/day_20261206/global_static_fixed_panel'
RUN=ROOT/'stage/runs/t817_direction_control'
OUT=RUN/'t1211_archive_gate_audit'
STATUS=ROOT/'stage/docs/RESEARCH_STATUS.md'
PROTO=DOC/'T1211_ARCHIVE_GATE_AUDIT_PROTOCOL.md'
# This allowlist deliberately excludes all decisions/ticks/model files.
FAILS={
 'T1210': RUN/'t1210_observability/FAILURE_1797826510844207885.json',
 'T1210A': RUN/'t1210a_observability/FAILURE_1797826847180633564.json',
 'T1210B': RUN/'t1210b_missing_evidence/FAILURE_1797827200693505793.json',
 'T1210C': RUN/'t1210c_archive/FAILURE_1797827637226240645.json',
}
RUN_DOCS={
 'T1210': [DOC/'T1210_OBSERVABILITY_CONTRACT.md',RUN/'t1210_observability/REGISTRATION.json',RUN/'t1210_observability/CHECK.json'],
 'T1210A': [DOC/'T1210A_ARCHIVE_ONLY.md',RUN/'t1210a_observability/REGISTRATION.json'],
 'T1210B': [DOC/'T1210B_MISSING_EVIDENCE.md',RUN/'t1210b_missing_evidence/REGISTRATION.json',RUN/'t1210b_missing_evidence/COLD_VIEW.json',RUN/'t1210b_missing_evidence/MAIN_VIEW.json',RUN/'t1210b_missing_evidence/CHECK.json',RUN/'t1210b_missing_evidence/COLD_VIEW.npy',RUN/'t1210b_missing_evidence/MAIN_VIEW.npy'],
 'T1210C': [DOC/'T1210C_ARCHIVE_RECONCILIATION.md',DOC/'T1210C_REMAINING_ROLES.md',RUN/'t1210c_archive/REGISTRATION.json'],
}
HIST=[RUN/x/'RESULT.json' for x in ['t1169_frozen_transfer','t1170_steer_boundary','t1196_remainder_event','t1199_tail_yaw']]

def sha(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p:Path):return json.loads(p.read_bytes())
def rel(p:Path):return str(p.relative_to(ROOT))
def meta():
    return {'pid':os.getpid(),'ticks':int(Path('/proc',str(os.getpid()),'stat').read_text().rsplit(')',1)[1].split()[19]),'cpu':sorted(os.sched_getaffinity(0)),'wall_ns':time.time_ns()}
def allowlist():
    out=[]
    for paths in RUN_DOCS.values():out.extend(paths)
    out.extend(FAILS.values());out.extend(HIST)
    out.extend([DOC/'T1210_FAILURE_INDEX.md',PROTO,STATUS])
    return sorted(set(out))
def failure_findings():
    expected={'T1210':'TypeError','T1210A':'TypeError','T1210B':'NameError','T1210C':'TypeError'}
    rows={}
    for name,p in FAILS.items():
        x=load(p);trace=x.get('trace','')
        rows[name]={
          'file':rel(p),'sha256':sha(p),'phase':x.get('phase'),'error_expected':expected[name],
          'error_present':expected[name] in trace,'trace_tail':trace[-220:].replace('\n',' '),
          'actor_gate':x.get('actor_gate'),'native_trajectories':x.get('native_trajectories'),
          'live_policy_queries':x.get('live_policy_queries'),'optimizer_steps':x.get('optimizer_steps'),
          'actor_updates':x.get('actor_updates'),'risk_head_fit':x.get('risk_head_fit'),
          'q_hat_fit':x.get('q_hat_fit'),'closed_loop_benefit':x.get('closed_loop_benefit'),
          'remote':x.get('remote')}
    return rows

def view_findings():
    p=RUN/'t1210b_missing_evidence'; c=load(p/'COLD_VIEW.json'); m=load(p/'MAIN_VIEW.json'); check=load(p/'CHECK.json')
    assert c['status']==m['status']=='ARCHIVE_ONLY' and not c['labels_read'] and not m['labels_read']
    assert c['actor_gate']==m['actor_gate']=='NO-GO'
    assert all(c[k]==m[k]==0 for k in ('native_trajectories','live_policy_queries','optimizer_steps','actor_updates','holdout_rows'))
    ca=np.load(p/'COLD_VIEW.npy',allow_pickle=False); ma=np.load(p/'MAIN_VIEW.npy',allow_pickle=False)
    assert ca.shape==ma.shape and np.array_equal(ca,ma)
    ch=sha(p/'COLD_VIEW.npy'); mh=sha(p/'MAIN_VIEW.npy')
    assert c['arrays'][rel(p/'COLD_VIEW.npy')]==ch and m['arrays'][rel(p/'MAIN_VIEW.npy')]==mh
    snap=check['snapshot']; assert snap[rel(p/'COLD_VIEW.json')]==sha(p/'COLD_VIEW.json')
    assert snap[rel(p/'MAIN_VIEW.json')]==sha(p/'MAIN_VIEW.json')
    assert snap[rel(p/'COLD_VIEW.npy')]==ch and snap[rel(p/'MAIN_VIEW.npy')]==mh
    assert check['status']=='SEALED' and not check['labels_read'] and check['actor_gate']=='NO-GO'
    cd,md=c['data'],m['data']
    assert cd['counts']==md['counts']=={'fit':2214,'grid':2052}
    assert len(cd['order'])==len(md['order'])==1220
    assert len(cd['forecast'])==len(md['forecast'])==572
    assert len(cd['blocks'])==len(md['blocks'])==143
    assert len(cd['meta'])==len(md['meta'])==4266
    assert check['comparison'].get('matrix_max', 0.0)==0.0
    return {'cold_view_sha256':sha(p/'COLD_VIEW.json'),'main_view_sha256':sha(p/'MAIN_VIEW.json'),
      'cold_npy_sha256':ch,'main_npy_sha256':mh,'npy_shape':list(ca.shape),'npy_equal':True,
      'check_sha256':sha(p/'CHECK.json'),'check_status':check['status'],'labels_read':False,
      'counts':cd['counts'],'order_rows':len(cd['order']),'forecast_rows':len(cd['forecast']),
      'block_groups':len(cd['blocks']),'meta_rows':len(cd['meta']),'comparison':check['comparison']}

def historical_findings():
    out={}
    for p in HIST:
        x=load(p);out[p.parent.name]={
          'sha256':sha(p),'actor_gate':x.get('actor_gate'),'training_authorized':x.get('training_authorized',x.get('actor_training_allowed',False)),
          'closed_loop_benefit':x.get('closed_loop_benefit'),'new_layouts':x.get('new_layouts'),
          'holdout_rows':x.get('holdout_rows'),'optimizer_steps':x.get('optimizer_steps'),'actor_updates':x.get('actor_updates'),
          'q_hat_fit':x.get('q_hat_fit'),'risk_head_fit':x.get('risk_head_fit'),
          'status':x.get('status'),'summary':x.get('summary',{}),
        }
    return out

def build(role):
    assert os.sched_getaffinity(0)=={14}, os.sched_getaffinity(0)
    assert not any('t1210_control.py' in p for p in sys.argv)
    # static allowlist, no raw data paths
    files=allowlist(); assert all(p.is_file() for p in files)
    hashes={rel(p):sha(p) for p in files if p!=STATUS}
    failures=failure_findings(); views=view_findings(); hist=historical_findings()
    assert all(r['actor_gate']=='NO-GO' for r in failures.values())
    assert all(r['actor_gate']=='NO-GO' and r['native_trajectories']==0 and r['live_policy_queries']==0 and r['optimizer_steps']==0 and r['actor_updates']==0 for r in failures.values())
    assert all(v['actor_gate']=='NO-GO' for v in hist.values())
    return {
      'scope':'sealed_archive_only','role':role,'allowlist_count':len(files),'allowlist_sha256':hashes,
      'failure_records':failures,'t1210b_view':views,'historical_gates':hist,
      'engineering_conclusion':{'t1210_science_results_present':False,'t1210b_view_sealed':True,'t1210b_labels_read':False,'blind_test':False,'holdout_test':False,'replay_or_prediction':False,'training_authorized':False,'actor_gate':'NO-GO'},
      'protocol_deviation':'T1210 preparation read supervised artifacts before machine registration. This audit cannot reverse that deviation.',
    }

def main():
    role=os.environ.get('T1211_ROLE','')
    assert role in ('COLD_AUDIT','MAIN_AUDIT')
    OUT.mkdir(parents=True,exist_ok=True)
    result=build(role)
    payload={'role':role,**meta(),'actor_gate':'NO-GO','native_trajectories':0,'live_policy_queries':0,'optimizer_steps':0,'actor_updates':0,'q_hat_fit':False,'risk_head_fit':False,'closed_loop_benefit':'NOT_MEASURED','training_authorized':False,'findings':result}
    path=OUT/(role+'.json')
    assert not path.exists()
    path.write_text(json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    assert sha(path)==hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__':main()
