"""T1147 CPU-only return and duration decomposition over fixed terminal pairs."""
import gzip,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
from t1147_io import RUNS,O,REG,PROTOCOL,STATUS,PRIOR,BASE,read,write,sha,identity,locked,Guard
MAN=RUNS/'t1098_readout/preflight/manifest.jsonl';CASE=RUNS/'t1145_hazard/CASES.json';SPLIT=RUNS/'t1097_returns/split_manifest.json';NAMES=['progress','heading_motion','distance','step','success','collision','proximity','smoothness','near_goal_speed','stalled']
def manifest():
 out={};n=0;families=set(read(SPLIT)['TRAIN'])
 with MAN.open() as f:
  for line in f:
   n+=1;a=json.loads(line)
   if a['split']=='TRAIN' and a['decision_index']==5:
    assert a['layout_family_id'] in families and a['label']['observed_steps']<=300;out[a['episode_id']]=a
 assert n==4437 and len(out)==648;return out
def pairset():
 d=read(CASE);eps=d['episodes'];p={k:v for k,v in d['pairs'].items() if v[3]};assert len(d['pairs'])==2592 and len(p)==28
 for k in p:
  b,ab=k.split(':');assert eps[f'{b}-B{ab[0]}'][0]!=eps[f'{b}-B{ab[1]}'][0]
 return eps,sorted(p)
def trajectory(a):
 path=next(k for k in a['source'] if k.endswith('ticks.jsonl.gz'));terms=[];times=[];statuses=[]
 with gzip.open(path,'rt') as f:
  for line in f:
   z=json.loads(line)
   if z['step']<=500:continue
   q=z['terms'];assert len(q)==10 and all(math.isfinite(v) for v in q);terms.append(q);times.append(z['time']);statuses.append(z['status'])
 assert terms and len(terms)==a['label']['end_step']-500;assert statuses[-1]==a['label']['end'];assert abs(math.fsum(sum(q) for q in terms)-a['label']['rtg'])<1e-8
 return terms,times,statuses,path
def main_calculate(g):
 rows=manifest();eps,keys=pairset();tr={}
 for i,(eid,a) in enumerate(sorted(rows.items())):
  g.check();tr[eid]=trajectory(a)
 out=[]
 for key in keys:
  b,ab=key.split(':');e1=f'{b}-B{ab[0]}';e2=f'{b}-B{ab[1]}';safe,coll=(e1,e2) if eps[e1][0]=='timeout' else (e2,e1);ts,times_s,ss,path_s=tr[safe];tc,times_c,sc,path_c=tr[coll];Ns,Nc=len(ts),len(tc);assert Ns>=Nc and Ns-Nc in (0,1)
  S=[math.fsum(q[j] for q in ts) for j in range(10)];C=[math.fsum(q[j] for q in tc) for j in range(10)];SC=[math.fsum(q[j] for q in ts[:Nc])-math.fsum(q[j] for q in tc[:Nc]) for j in range(10)];TAIL=[math.fsum(q[j] for q in ts[Nc:]) for j in range(10)]
  assert all(abs(S[j]-C[j]-SC[j]-TAIL[j])<1e-10 for j in range(10));dg=sum(S)-sum(C);out.append(dict(pair=key,start=b,safe_arm=int(safe[-1]),collision_arm=int(coll[-1]),safe_terminal=eps[safe][0],collision_terminal=eps[coll][0],safe_steps=Ns,collision_steps=Nc,duration_delta_steps=Ns-Nc,duration_delta_s=(Ns-Nc)*.002,safe_return=sum(S),collision_return=sum(C),return_delta=dg,return_order='safe' if dg>1e-10 else 'collision' if dg<-1e-10 else 'tie',total_by_term=dict(zip(NAMES,S)),collision_by_term=dict(zip(NAMES,C)),common_delta_by_term=dict(zip(NAMES,SC)),safe_tail_by_term=dict(zip(NAMES,TAIL)),sources=[path_s,path_c]))
 assert len(out)==28;return out

def summarize(rows):
 c=Counter(r['return_order'] for r in rows);by=defaultdict(list)
 for r in rows:by[r['start']].append(r);by[str(r['collision_steps'])].append(r)
 means={}
 for field in ['total_by_term','common_delta_by_term','safe_tail_by_term']:
  means[field]={n:sum(r[field][n] for r in rows)/len(rows) for n in NAMES}
 return dict(n=28,return_order=dict(c),mean_duration_delta_steps=sum(r['duration_delta_steps'] for r in rows)/28,terminal_steps=Counter(str(r['collision_steps']) for r in rows),by_start={k:dict(n=len(v),collision_preferred=sum(r['return_order']=='collision' for r in v),safe_preferred=sum(r['return_order']=='safe' for r in v),tie=sum(r['return_order']=='tie' for r in v),mean_delta=sum(r['return_delta'] for r in v)/len(v)) for k,v in by.items() if k.startswith('T1097') and '-' in k},by_collision_step={k:dict(n=len(v),collision_preferred=sum(r['return_order']=='collision' for r in v),safe_preferred=sum(r['return_order']=='safe' for r in v),mean_delta=sum(r['return_delta'] for r in v)/len(v)) for k,v in by.items() if k in ('899','900')},means=means,total_decomposition_identity=max(abs(sum(r['return_delta'] for r in rows)),0.0))
def register():
 with locked():
  g=Guard();assert sha(STATUS)==PRIOR and not O.exists();write(O/'REGISTRATION.json',dict(protocol=sha(PROTOCOL),manifest=sha(MAN),cases=sha(CASE),split=sha(SPLIT),windows=648,endpoint_pairs=28,terms=NAMES,limits=dict(seconds=210,bytes=16*2**20,trajectories=56,steps=22400),prior_status=PRIOR,**BASE,**identity()));print('registered',sha(O/'REGISTRATION.json'))
def main():
 with locked():
  g=Guard();r=read(REG);assert r['prior_status']==PRIOR and sha(STATUS)==PRIOR and sha(PROTOCOL)==r['protocol'];rows=main_calculate(g);summ=summarize(rows);write(O/'RESULT.json',dict(status='COMPLETE',decision='NO-GO',registration=sha(REG),source_manifest=sha(MAN),source_cases=sha(CASE),terms=NAMES,pairs=rows,summary=summ,**BASE,resources=g.stats(),**identity()));print(json.dumps(summ,ensure_ascii=False,indent=2))
if __name__=='__main__':{'register':register,'main':main}[sys.argv[1]]()
