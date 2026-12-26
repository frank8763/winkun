"""T1146 CPU reconstruction of continuous clearance and analytic ranking margin."""
import gzip,json,math,os,itertools,hashlib
from collections import Counter
from pathlib import Path
from t1146_io import ROOT,RUNS,DOC,O,REG,PROTOCOL,STATUS,BASE,PRIOR,read,write,sha,rel,identity,locked,Guard
MAN=RUNS/'t1098_readout/preflight/manifest.jsonl';CASE=RUNS/'t1145_hazard/CASES.json';SPLIT=RUNS/'t1097_returns/split_manifest.json'
def manifest():
 out={};n=0;families=set(read(SPLIT)['TRAIN'])
 with MAN.open() as f:
  for line in f:
   n+=1;a=json.loads(line)
   if a['split']=='TRAIN' and a['decision_index']==5:
    assert a['layout_family_id'] in families and a['label']['observed_steps']<=300;out[a['episode_id']]=a
 assert n==4437 and len(out)==648;return out
def load_cases():
 d=read(CASE);eps=d['episodes'];pairs={k:v for k,v in d['pairs'].items() if v[3]}
 assert len(d['pairs'])==2592 and len(pairs)==28
 for k in pairs:
  b,ab=k.split(':');assert eps[f'{b}-B{ab[0]}'][0]!=eps[f'{b}-B{ab[1]}'][0]
 return d,eps,pairs
def gaps(a):
 p=next(k for k in a['source'] if k.endswith('ticks.jsonl.gz'));v=[]
 with gzip.open(p,'rt') as f:
  for line in f:
   z=json.loads(line)
   if 500<z['step']<=800:
    g=z['gap'];assert len(g)==2 and all(math.isfinite(q) and q>=0 for q in g);v.append(g)
 assert len(v)==300
 return {h:{'F':min(z[0] for z in v[:h]),'R':min(z[1] for z in v[:h]),'M':min(min(z) for z in v[:h])} for h in (100,200,300)},p
def sg(v):return 1 if v>1e-12 else -1 if v<-1e-12 else 0
def calculate(g):
 rows=manifest();d,eps,epairs=load_cases();vals={};sources=[]
 for eid,a in sorted(rows.items()):
  g.check();
  if a['label']['full']: vals[eid],p=gaps(a);sources.append(p)
  else: vals[eid]=None
 allp=[]
 for key in sorted(d['pairs']):
  b,ab=key.split(':');e1=f'{b}-B{ab[0]}';e2=f'{b}-B{ab[1]}';same=eps[e1][0]==eps[e2][0]
  if vals[e1] is None or vals[e2] is None: continue
  for h in (100,200,300):
   for q in ('F','R','M'):
    diff=vals[e1][h][q]-vals[e2][h][q];allp.append(dict(pair=key,h=h,quantity=q,diff_m=diff,sign=sg(diff),same_terminal=same))
 stats=[]
 for key in sorted(epairs):
  b,ab=key.split(':');e1=f'{b}-B{ab[0]}';e2=f'{b}-B{ab[1]}';safe,coll=(e1,e2) if eps[e1][0]=='timeout' else (e2,e1)
  r=dict(pair=key,start=b,safe_arm=int(safe[-1]),collision_arm=int(coll[-1]),safe_terminal=eps[safe][0],collision_terminal=eps[coll][0])
  for h in (100,200,300):
   for q in ('F','R','M'):
    delta=vals[safe][300][q]-vals[coll][300][q];pred=vals[safe][h][q]-vals[coll][h][q];es=abs(vals[safe][h][q]-vals[safe][300][q]);ec=abs(vals[coll][h][q]-vals[coll][300][q])
    r[f'{q}_h{h}']=dict(delta_m=delta,pred_diff_m=pred,pred_sign=sg(pred),delta_sign=sg(delta),safe_mm=1000*vals[safe][h][q],collision_mm=1000*vals[coll][h][q],safe_error_mm=1000*es,collision_error_mm=1000*ec,strict_half_cert=(delta>0 and es<delta/2 and ec<delta/2))
  stats.append(r)
 assert len(stats)==28 and len(allp)==1440*9
 return d,eps,stats,allp,sources
def summary(stats,allp):
 out={}
 for q in ('F','R','M'):
  for h in (100,200,300):
   z=[r[f'{q}_h{h}'] for r in stats];c=Counter('positive' if x['pred_sign']>0 else 'negative' if x['pred_sign']<0 else 'tie' for x in z);ds=[x['delta_m'] for x in z];es=[max(x['safe_error_mm'],x['collision_error_mm']) for x in z]
   out[f'{q}_h{h}']=dict(n=28,correct_direction=c['positive'],reverse=c['negative'],tie=c['tie'],delta_positive=sum(v>0 for v in ds),delta_nonpositive=sum(v<=0 for v in ds),delta_min_mm=1000*min(ds),delta_max_mm=1000*max(ds),max_truncation_error_mm=max(es),strict_half_certified=sum(x['strict_half_cert'] for x in z),required=28,passed=(c['positive']==28 and all(v>0 for v in ds)))
 control={}
 for h in (100,200,300):
  for q in ('F','R','M'):
   z=[x for x in allp if x['h']==h and x['quantity']==q and x['same_terminal']];control[f'{q}_h{h}']=dict(n=len(z),positive=sum(x['sign']>0 for x in z),negative=sum(x['sign']<0 for x in z),tie=sum(x['sign']==0 for x in z))
 out['eligible_pair_count']=len(set(x['pair'] for x in allp));out['total_pair_count']=2592;out['controls_same_terminal']=control;out['overall_pass']=all(out[f'{q}_h{h}']['passed'] for q in ('F','R','M') for h in (100,200,300));return out
def register():
 with locked():
  g=Guard();assert sha(STATUS)==PRIOR and not O.exists();assert sha(PROTOCOL)==sha(PROTOCOL)
  d=read(SPLIT);assert len(d['TRAIN'])==32 and sha(MAN)=='6e99e5b334f1b583d973c13f4ff5ebfbd0650f5d33825da55941c1a489f2f07a'
  write(O/'REGISTRATION.json',dict(protocol=sha(PROTOCOL),manifest=sha(MAN),cases=sha(CASE),split=sha(SPLIT),train_families=32,windows=648,complete_windows=360,pairs=2592,complete_pairs=1440,endpoint_pairs=28,prefixes=[100,200,300],quantities=['F','R','M'],limits=dict(seconds=210,bytes=24*2**20),prior_status=PRIOR,**BASE,**identity()))
  print('registered',sha(O/'REGISTRATION.json'))
def main():
 with locked():
  g=Guard();r=read(REG);assert r['prior_status']==PRIOR and sha(STATUS)==PRIOR and sha(PROTOCOL)==r['protocol'];d,e,stats,allp,sources=calculate(g);summ=summary(stats,allp)
  write(O/'RESULT.json',dict(status='COMPLETE',decision='NO-GO',registration=sha(REG),source_manifest=sha(MAN),source_cases=sha(CASE),trace_sources=sorted(set(sources)),summary=summ,pairs=stats,all_pair_controls=allp,**BASE,resources=g.stats(),**identity()))
  print(json.dumps(summ,ensure_ascii=False,indent=2))
if __name__=='__main__':
 import sys;{'register':register,'main':main}[sys.argv[1]]()
