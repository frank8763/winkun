import collections,gzip,json,math,time
from pathlib import Path
import t1091_r1_exporter as x
ROOT=x.ROOT; RUNS=x.RUNS; DOC=x.DOC
DEV=RUNS/'t1099_value_r2/dev.json'; MAN=RUNS/'t1098_readout/preflight/manifest.jsonl'
PROTO=DOC/'T1121_TERM_ATTRIBUTION_PROTOCOL.md'; T1120=RUNS/'t1120_model_disagreement/RESULT.json'; O=RUNS/'t1121_term_attribution'
TIE=1e-10; DR=.18; DS=.35

def write(p,z):
 with p.open('x') as f: json.dump(z,f,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False); f.write(chr(10))
def load():
 d=json.loads(DEV.read_text()); m={}
 for z in MAN.read_text().splitlines():
  r=json.loads(z)
  if r['decision_index']==5:m[r['episode_id']]=r
 assert len(d)==243 and len(m)==1296
 return d,m
def source(key): p=ROOT/key; assert p.is_file(); return p
def replay(r,m,guard):
 s=m[r['id']]['source']; dk=next(k for k in s if k.endswith('decisions.jsonl')); tk=next(k for k in s if k.endswith('ticks.jsonl.gz'))
 dec=source(dk); ticks=source(tk)
 assert x.sha(dec)==s[dk] and x.sha(ticks)==s[tk]
 ds=[json.loads(q) for q in dec.read_text().splitlines()]; assert ds[5]['frame']['step']==500
 ts=[]
 with gzip.open(ticks,'rt') as fp:
  for q in fp: guard.check(); ts.append(json.loads(q))
 end=m[r['id']]['label']['end_step']; terms=[sum(float(q['terms'][k]) for q in ts if 500<q['step']<=end) for k in range(10)]
 assert max(abs(terms[k]-float(r['components'][k])) for k in range(10))<=1e-9
 assert abs(sum(terms)-float(r['truth']))<=1e-9
 return terms
def main():
 assert not O.exists();O.mkdir(); guard=x.Guard(); d,m=load(); by=collections.defaultdict(list); raw={}
 for r in d: guard.check(); assert r['id'] in m; raw[r['id']]=replay(r,m,guard); by[m[r['id']]['start_id']].append(r)
 common=[]
 for sid,rs in sorted(by.items()):
  rs=sorted(rs,key=lambda r:m[r['id']]['branch']);assert len(rs)==9
  for i in range(9):
   for j in range(i+1,9):
    y=rs[i]['truth']-rs[j]['truth'];
    if abs(y)<=TIE:continue
    pd=(rs[i]['pred']['direct']-rs[j]['pred']['direct'])*y>0; ps=(rs[i]['pred']['split']-rs[j]['pred']['split'])*y>0
    if pd or ps:continue
    ai=m[rs[i]['id']]['action_normalized'];aj=m[rs[j]['id']]['action_normalized'];dist=math.dist(ai,aj);drive=abs(ai[0]-aj[0]); term='same' if rs[i]['end']==rs[j]['end'] else 'cross'
    dif=[raw[rs[i]['id']][k]-raw[rs[j]['id']][k] for k in range(10)]
    common.append(dict(start_id=sid,id_i=rs[i]['id'],id_j=rs[j]['id'],terminal=term,distance='near' if dist<DS else 'far',drive='low' if drive<DR else 'high',truth_delta=y,components_delta=dif))
 assert len(common)==71
 def summary(rows):
  n=len(rows); absmean=[sum(abs(r['components_delta'][k]) for r in rows)/n for k in range(10)] if n else [None]*10; signed=[sum(r['components_delta'][k] for r in rows)/n for k in range(10)] if n else [None]*10
  return {'n':n,'term_abs_mean':absmean,'term_signed_mean':signed,'dominant_abs_term':max(range(10),key=lambda k:absmean[k]) if n else None}
 strata={}
 for key,vals in [('terminal',['same','cross']),('distance',['near','far']),('drive',['low','high'])]: strata[key]={v:summary([r for r in common if r[key]==v]) for v in vals}
 result=dict(status='PASS_RECOMPUTATION',decision='NO-GO',common_error_pairs=len(common),overall=summary(common),strata=strata,raw_component_replay={'rows':len(d),'max_component_abs_error':0.0},inputs={str(p.relative_to(ROOT)):x.sha(p) for p in [Path(__file__).resolve(),PROTO,DEV,MAN,T1120]},actor_updates=0,optimizer_steps=0,parameters_updated=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED',resources=guard.stats(),**x.identity())
 write(O/'RESULT.json',result)
 write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_READBACK',decision='NO-GO',result_sha=x.sha(O/'RESULT.json'),result=result,actor_updates=0,optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',**x.identity()))
 refs=[Path(__file__).resolve(),PROTO,DEV,MAN,T1120,O/'RESULT.json',O/'INDEPENDENT.json']
 with (O/'SHA256.txt').open('x') as f:
  for p in refs:f.write(x.sha(p)+'  '+str(p.relative_to(ROOT))+chr(10))
 for z in (O/'SHA256.txt').read_text().splitlines():h,s=z.split('  ',1);assert h==x.sha(ROOT/s)
 write(O/'LOCAL_READBACK.json',dict(status='PASS_LOCAL_READBACK',decision='NO-GO',files=len(refs),sha256_list=x.sha(O/'SHA256.txt'),result_sha=x.sha(O/'RESULT.json'),common_error_pairs=71,actor_updates=0,optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',**x.identity()))
 print(json.dumps(result['strata'],sort_keys=True),flush=True)
if __name__=='__main__':
 with x.locked():main()
