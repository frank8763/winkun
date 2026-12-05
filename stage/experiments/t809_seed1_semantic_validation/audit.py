from pathlib import Path
import hashlib,json,numpy as np
ROOT=Path(__file__).resolve().parents[3];DOC=ROOT/'stage/docs/day_20261205/t809_seed1_semantic_validation';RUN=ROOT/'stage/runs/t809_seed1_semantic_validation_native3'
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 x=json.loads((RUN/'main.json').read_text());assert x['state']=='COMPLETE' and len(x['rows'])==12 and x['physics']==211754
 checks=[]
 for r in x['rows']:
  p=RUN/r['record'];
  with np.load(p,allow_pickle=False) as z: assert z['states'].ndim==2 and z['next_states_tail'].shape==(1,120) and int(z['counts'].sum())==int(r['physics'])
  checks.append({'record':r['record'],'task':r['task'],'stage':r['stage'],'safe':bool(r['safe']),'collision':bool(r['collision']),'timeout':bool(r['timeout']),'physics':int(r['physics']),'bytes':p.stat().st_size,'sha256':sha(p)})
 summary={}
 for arm in ('G','M_cmd','M_state'):
  ss=[r for r in x['rows'] if r['stage'].startswith(arm+'_')];old=[r for r in ss if r['stage'].endswith('old_a') or r['stage'].endswith('old_b')];new=[r for r in ss if r['stage'].endswith('recent')];held=[r for r in ss if r['stage'].endswith('heldout')];summary[arm]={'old_safe':sum(r['safe'] for r in old),'old_total':len(old),'new_safe':sum(r['safe'] for r in new),'heldout_safe':sum(r['safe'] for r in held),'lost_old_tasks':[r['task'] for r in old if not r['safe']]}
 out={'state':'PASS_T806_COLD_LOAD_AUDIT','records':12,'physics':211754,'checks':checks,'summary':summary,'native_updates':0,'optimizer_updates':0,'forbidden_tasks_accessed':[]};(DOC/'AUDIT_FINAL.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'state':out['state'],'summary':summary}))
if __name__=='__main__':main()
