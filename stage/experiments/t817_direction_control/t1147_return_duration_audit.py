"""Independent reconstruction of T1147. Primary result read only after local computation."""
import gzip,json,math
from collections import Counter
from t1147_io import RUNS,O,REG,PROTOCOL,STATUS,PRIOR,BASE,read,write,sha,identity,locked,Guard
MAN=RUNS/'t1098_readout/preflight/manifest.jsonl';CASE=RUNS/'t1145_hazard/CASES.json';SPLIT=RUNS/'t1097_returns/split_manifest.json';NAMES=['progress','heading_motion','distance','step','success','collision','proximity','smoothness','near_goal_speed','stalled']
def calc(g):
 fam=set(read(SPLIT)['TRAIN']);rows={};n=0
 with MAN.open() as f:
  for line in f:
   n+=1;a=json.loads(line)
   if a['split']=='TRAIN' and a['decision_index']==5:assert a['layout_family_id'] in fam;rows[a['episode_id']]=a
 assert n==4437 and len(rows)==648
 tr={}
 for eid,a in sorted(rows.items()):
  g.check();p=next(k for k in a['source'] if k.endswith('ticks.jsonl.gz'));q=[];status=[]
  with gzip.open(p,'rt') as f:
   for line in f:
    z=json.loads(line)
    if z['step']>500:q.append(z['terms']);status.append(z['status'])
  assert len(q)==a['label']['end_step']-500 and status[-1]==a['label']['end'];assert abs(math.fsum(sum(v) for v in q)-a['label']['rtg'])<1e-8;tr[eid]=q
 d=read(CASE);eps=d['episodes'];keys=sorted(k for k,v in d['pairs'].items() if v[3]);assert len(keys)==28
 out=[]
 for key in keys:
  b,ab=key.split(':');a=f'{b}-B{ab[0]}';c=f'{b}-B{ab[1]}';safe,coll=(a,c) if eps[a][0]=='timeout' else (c,a);S=tr[safe];C=tr[coll];Nc=len(C);A=[sum(v[j] for v in S) for j in range(10)];B=[sum(v[j] for v in C) for j in range(10)];common=[sum(v[j] for v in S[:Nc])-sum(v[j] for v in C[:Nc]) for j in range(10)];tail=[sum(v[j] for v in S[Nc:]) for j in range(10)];dg=sum(A)-sum(B);assert max(abs(A[j]-B[j]-common[j]-tail[j]) for j in range(10))<1e-10;out.append(dict(pair=key,safe_steps=len(S),collision_steps=Nc,return_delta=dg,return_order='safe' if dg>1e-10 else 'collision' if dg<-1e-10 else 'tie',total_by_term=dict(zip(NAMES,A)),common_delta_by_term=dict(zip(NAMES,common)),safe_tail_by_term=dict(zip(NAMES,tail))))
 return out
def main():
 with locked():
  g=Guard();rows=calc(g);assert len(rows)==28;summary=dict(n=28,return_order=dict(Counter(q['return_order'] for q in rows)),mean_duration_delta_steps=sum(q['safe_steps']-q['collision_steps'] for q in rows)/28,terminal_steps=dict(Counter(str(q['collision_steps']) for q in rows)),max_decomposition_residual=max(abs(sum(q['common_delta_by_term'].values())+sum(q['safe_tail_by_term'].values())-q['return_delta']) for q in rows))
  primary=read(O/'RESULT.json');assert primary['summary']['return_order']==summary['return_order'];assert primary['summary']['terminal_steps']==summary['terminal_steps'];assert abs(primary['summary']['mean_duration_delta_steps']-summary['mean_duration_delta_steps'])<1e-12;assert primary['summary']['max_decomposition_residual']==summary['max_decomposition_residual'];write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',summary=primary['summary'],primary_sha=sha(O/'RESULT.json'),rows=28,**BASE,resources=g.stats(),**identity()))
if __name__=='__main__':main()
