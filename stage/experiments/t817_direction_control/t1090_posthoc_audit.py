import json,hashlib,math,os,sys
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parent; R=E.parents[1]/'runs'/'t817_direction_control'; D=E.parents[1]/'docs'/'day_20261206'/'global_static_fixed_panel'; RUN=R/'t1090_continuation'; OLD=R/'t1087_updates'
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def retired(pid,ticks):
 p=Path('/proc')/str(pid)
 if not p.exists(): return True
 try:return Path(f'/proc/{pid}/stat').read_text().split()[21]!=str(ticks)
 except FileNotFoundError:return True
def maxdiff(x,y):
 if isinstance(x,dict): return max([maxdiff(x[k],y[k]) for k in x] or [0.])
 if isinstance(x,list): return max([maxdiff(a,b) for a,b in zip(x,y)] or [0.])
 if isinstance(x,(str,int,bool)) or x is None:return 0. if x==y else 1.
 return abs(float(x)-float(y))
def main():
 a=read(RUN/'solve/RESULT.json');b=read(RUN/'solveqr/RESULT.json');ra=read(RUN/'revisit/RESULT.json');rb=read(RUN/'revisitqr/RESULT.json');fr=read(RUN/'FROZEN.json')
 auth=read(D/'T1090_CONTINUATION_AUTHORIZATION.json')
 checks={}
 checks['solve_qr_maxdiff']=maxdiff(a,b)
 checks['revisit_qr_maxdiff']=maxdiff(ra,rb)
 checks['frozen_sha']=sha(RUN/'FROZEN.json')
 checks['frozen_matches_freeze']=checks['frozen_sha']==read(RUN/'freeze/RESULT.json')['sha']
 checks['freeze_retired']=retired(read(RUN/'freeze/START.json')['pid'],read(RUN/'freeze/START.json')['ticks'])
 checks['revisit_retired']=all(retired(read(RUN/x/'START.json')['pid'],read(RUN/x/'START.json')['ticks']) for x in ('revisit','revisitqr'))
 checks['prefix_original_ledgers']=all(sha(OLD/x/'ISOLATION.jsonl')==read(OLD/x/'SAMPLING.json')['ledger_sha256'] for x in ('prefix','prefixqr'))
 checks['prefix_complete']=all(read(OLD/x/'SAMPLING.json')['overlap_samples']==0 and read(OLD/x/'END.json')['state']=='PASS' for x in ('prefix','prefixqr'))
 checks['audit_structure']=all(set(v['methods'])=={'Range','Pose','Cruise','Predict'} for group in (a['data'],ra['T1071']['data'],ra['T1073']['data']) for v in group['cuts'].values())
 checks['no_physics_actor_optimizer']=(auth['physics'],auth['actor_updates'],auth['optimizer_steps'])==(0,0,0)
 checks['gates']=[]
 for name,group in [('dev',a['data']),('T1071',ra['T1071']['data']),('T1073',ra['T1073']['data'])]:
  for j,v in group['cuts'].items():
   checks['gates'].append({'group':name,'cut':j,'valid':v['valid'],'predict_remaining':v['methods']['Predict']['remaining'],'predict_bound':v['methods']['Predict']['safety']['Bound'],'predict_ties':v['methods']['Predict']['ties']})
 checks['state']='POSTHOC_READONLY_PASS' if checks['solve_qr_maxdiff']<1e-8 and checks['revisit_qr_maxdiff']<1e-8 and all(v for k,v in checks.items() if isinstance(v,bool)) else 'POSTHOC_READONLY_FAIL'
 out=R/'t1090_posthoc_audit.json';out.write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'state':checks['state'],'solve_qr_maxdiff':checks['solve_qr_maxdiff'],'revisit_qr_maxdiff':checks['revisit_qr_maxdiff'],'frozen_matches_freeze':checks['frozen_matches_freeze'],'prefix_complete':checks['prefix_complete'],'no_physics_actor_optimizer':checks['no_physics_actor_optimizer'],'gates':len(checks['gates'])},ensure_ascii=False))
if __name__=='__main__':main()
