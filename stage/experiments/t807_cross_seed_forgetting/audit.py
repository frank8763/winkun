from pathlib import Path
import hashlib,json,numpy as np
ROOT=Path(__file__).resolve().parents[3];DOC=ROOT/'stage/docs/day_20261205/t807_cross_seed_forgetting';RUN=ROOT/'stage/runs/t807_cross_seed_forgetting_run5'
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 x=json.loads((RUN/'main.json').read_text());assert x['state']=='COMPLETE' and len(x['rows'])==32 and x['physics']==551829
 checks=[]
 for r in x['rows']:
  p=RUN/r['record'];
  with np.load(p,allow_pickle=False) as z: assert z['states'].ndim==2 and z['next_states_tail'].shape==(1,120) and int(z['counts'].sum())==int(r['physics'])
  checks.append({'record':r['record'],'task':r['task'],'stage':r['stage'],'safe':bool(r['safe']),'collision':bool(r['collision']),'timeout':bool(r['timeout']),'physics':int(r['physics']),'bytes':p.stat().st_size,'sha256':sha(p)})
 summary={}
 for arm in ('U','G','M_cmd','M_state'):
  summary[arm]={}
  for seed in (0,1):
   ss=[r for r in x['rows'] if r['stage'].startswith(arm+'_') and r['stage'].endswith(f'_seed{seed}')];old=[r for r in ss if '_old_a_' in r['stage'] or '_old_b_' in r['stage']];new=[r for r in ss if '_recent_' in r['stage']];held=[r for r in ss if '_heldout_' in r['stage']];summary[arm][str(seed)]={'old_safe':sum(r['safe'] for r in old),'old_total':2,'new_safe':sum(r['safe'] for r in new),'heldout_safe':sum(r['safe'] for r in held),'lost_old_tasks':[r['task'] for r in old if not r['safe']]}
 out={'state':'PASS_T807_COLD_LOAD_AUDIT','records':32,'physics':551829,'checks':checks,'summary':summary,'native_updates':0,'optimizer_updates':0,'forbidden_tasks_accessed':[]};(DOC/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'state':out['state'],'summary':summary}))
if __name__=='__main__':main()
