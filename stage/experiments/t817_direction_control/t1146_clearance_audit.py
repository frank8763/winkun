"""Independent CPU reconstruction of T1146. Primary result is read only after reconstruction."""
import gzip,json,math
from collections import Counter
from t1146_io import RUNS,O,REG,PROTOCOL,STATUS,PRIOR,read,write,sha,identity,locked,Guard
MAN=RUNS/'t1098_readout/preflight/manifest.jsonl';CASE=RUNS/'t1145_hazard/CASES.json';SPLIT=RUNS/'t1097_returns/split_manifest.json'
def sg(v):return 1 if v>1e-12 else -1 if v<-1e-12 else 0
def reconstruct(g):
 fam=set(read(SPLIT)['TRAIN']);rows={};n=0
 with MAN.open() as f:
  for line in f:
   n+=1;a=json.loads(line)
   if a['split']=='TRAIN' and a['decision_index']==5:
    assert a['layout_family_id'] in fam and a['label']['observed_steps']<=300;rows[a['episode_id']]=a
 assert n==4437 and len(rows)==648
 vals={}
 for eid,a in sorted(rows.items()):
  g.check();p=next(k for k in a['source'] if k.endswith('ticks.jsonl.gz'));raw=[]
  with gzip.open(p,'rt') as f:
   for line in f:
    z=json.loads(line)
    if 500<z['step']<=800:raw.append(z['gap'])
  if a['label']['full']:
   assert len(raw)==300;vals[eid]={h:{q:min((z[0] if q=='F' else z[1] if q=='R' else min(z)) for z in raw[:h]) for q in ('F','R','M')} for h in (100,200,300)}
  else: vals[eid]=None
 d=read(CASE);eps=d['episodes'];epairs={k:v for k,v in d['pairs'].items() if v[3]};assert len(d['pairs'])==2592 and len(epairs)==28
 allp=[]
 for key in sorted(d['pairs']):
  b,ab=key.split(':');e1=f'{b}-B{ab[0]}';e2=f'{b}-B{ab[1]}'
  if vals[e1] is None or vals[e2] is None:continue
  same=eps[e1][0]==eps[e2][0]
  for h in (100,200,300):
   for q in ('F','R','M'):
    diff=vals[e1][h][q]-vals[e2][h][q];allp.append((key,h,q,sg(diff),same))
 pairs=[]
 for key in sorted(epairs):
  b,ab=key.split(':');e1=f'{b}-B{ab[0]}';e2=f'{b}-B{ab[1]}';safe,coll=(e1,e2) if eps[e1][0]=='timeout' else (e2,e1);r={'pair':key}
  for h in (100,200,300):
   for q in ('F','R','M'):
    de=vals[safe][300][q]-vals[coll][300][q];pd=vals[safe][h][q]-vals[coll][h][q];es=abs(vals[safe][h][q]-vals[safe][300][q]);ec=abs(vals[coll][h][q]-vals[coll][300][q]);r[f'{q}_h{h}']={'delta_m':de,'pred_diff_m':pd,'pred_sign':sg(pd),'delta_sign':sg(de),'safe_mm':1000*vals[safe][h][q],'collision_mm':1000*vals[coll][h][q],'safe_error_mm':1000*es,'collision_error_mm':1000*ec,'strict_half_cert':de>0 and es<de/2 and ec<de/2}
  pairs.append(r)
 assert len(pairs)==28 and len(allp)==1440*9
 out={}
 for q in ('F','R','M'):
  for h in (100,200,300):
   z=[r[f'{q}_h{h}'] for r in pairs];c=Counter('positive' if x['pred_sign']>0 else 'negative' if x['pred_sign']<0 else 'tie' for x in z);ds=[x['delta_m'] for x in z];es=[max(x['safe_error_mm'],x['collision_error_mm']) for x in z]
   out[f'{q}_h{h}']=dict(n=28,correct_direction=c['positive'],reverse=c['negative'],tie=c['tie'],delta_positive=sum(v>0 for v in ds),delta_nonpositive=sum(v<=0 for v in ds),delta_min_mm=1000*min(ds),delta_max_mm=1000*max(ds),max_truncation_error_mm=max(es),strict_half_certified=sum(x['strict_half_cert'] for x in z),required=28,passed=(c['positive']==28 and all(v>0 for v in ds)))
 control={}
 for h in (100,200,300):
  for q in ('F','R','M'):
   z=[x for x in allp if x[1]==h and x[2]==q and x[4]];control[f'{q}_h{h}']=dict(n=len(z),positive=sum(x[3]>0 for x in z),negative=sum(x[3]<0 for x in z),tie=sum(x[3]==0 for x in z))
 out['eligible_pair_count']=1440;out['total_pair_count']=2592;out['controls_same_terminal']=control;out['overall_pass']=False
 return out

def main():
 with locked():
  g=Guard();summary=reconstruct(g);assert sha(STATUS)==PRIOR
  primary=read(O/'RESULT.json');assert primary['summary']==summary and primary['source_manifest']==sha(MAN) and primary['source_cases']==sha(CASE)
  write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',summary=summary,primary_sha=sha(O/'RESULT.json'),independent_rows=28,**dict(actor_gate='NO-GO',actor_updates=0,optimizer_steps=0,physics=0,policy_queries=0,new_layouts=0,risk_head_fit=False,q_hat_fit=False,training_authorized=False,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED'),resources=g.stats(),**identity()))
if __name__=='__main__':main()
