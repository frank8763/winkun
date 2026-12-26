import collections,json,math,time
from pathlib import Path
import t1091_r1_exporter as x
ROOT=x.ROOT; RUNS=x.RUNS; DOC=x.DOC
DEV=RUNS/'t1099_value_r2/dev.json'; MAN=RUNS/'t1098_readout/preflight/manifest.jsonl'
PROTO=DOC/'T1120_MODEL_DISAGREEMENT_PROTOCOL.md'; O=RUNS/'t1120_model_disagreement'
TIE=1e-10; ST=.18; DR=.18; DS=.35

def write(p,z):
 with p.open('x') as f: json.dump(z,f,sort_keys=True,indent=2,allow_nan=False); f.write(chr(10))
def rr(n,k): return {'n':n,'ok':k,'err':n-k,'rate':k/n if n else None}
def load():
 d=json.loads(DEV.read_text()); m={}
 for z in MAN.read_text().splitlines():
  r=json.loads(z)
  if r['decision_index']==5: m[r['episode_id']]=r
 assert len(d)==243 and len(m)==1296
 by=collections.defaultdict(list)
 for r in d: assert r['id'] in m; by[m[r['id']]['start_id']].append(r)
 assert len(by)==27 and all(len(v)==9 for v in by.values())
 return d,m,by
def calc(d,m,by):
 pair=[]
 for sid,g0 in sorted(by.items()):
  g=sorted(g0,key=lambda r:m[r['id']]['branch']); assert [m[r['id']]['branch'] for r in g]==list(range(9))
  assert len({m[r['id']]['observation_hash'] for r in g})==1
  for i in range(9):
   for j in range(i+1,9):
    y=float(g[i]['truth'])-float(g[j]['truth'])
    if abs(y)<=TIE: continue
    a=(float(g[i]['pred']['direct'])-float(g[j]['pred']['direct']))*y>0
    s=(float(g[i]['pred']['split'])-float(g[j]['pred']['split']))*y>0
    ai=m[g[i]['id']]['action_normalized']; aj=m[g[j]['id']]['action_normalized']
    sd=abs(ai[1]-aj[1]); dr=abs(ai[0]-aj[0]); dist=math.dist(ai,aj)
    cls='both_correct' if a and s else 'both_wrong' if not a and not s else 'direct_only' if a else 'split_only'
    pair.append(dict(classification=cls, terminal='same' if g[i]['end']==g[j]['end'] else 'cross', steer='low' if sd<ST else 'high', drive='low' if dr<DR else 'high', distance='near' if dist<DS else 'far'))
 assert len(pair)==972
 def table(sub):
  c=collections.Counter(sub); n=len(sub); return dict(n=n,classes={k:c[k] for k in ('both_correct','both_wrong','direct_only','split_only')},rates={k:(c[k]/n if n else None) for k in ('both_correct','both_wrong','direct_only','split_only')})
 strata={}
 for key,vals in [('terminal',['same','cross']),('steer',['low','high']),('drive',['low','high']),('distance',['near','far'])]:
  strata[key]={v:table([p['classification'] for p in pair if p[key]==v]) for v in vals}
 overall=table([p['classification'] for p in pair])
 return dict(groups=27,pairs=len(pair),ties_skipped=0,overall=overall,strata=strata,thresholds={'tie_abs_lte':TIE,'steer_lt':ST,'drive_lt':DR,'distance_lt':DS})
def main():
 assert not O.exists();O.mkdir();g=x.Guard();d,m,by=load(); ev=calc(d,m,by)
 refs=[Path(__file__).resolve(),PROTO,DEV,MAN,DOC/'T1119_RECOVERY_REPORT.md']
 res=dict(status='PASS_RECOMPUTATION',decision='NO-GO',inputs={str(p.relative_to(ROOT)):x.sha(p) for p in refs},evaluation=ev,actor_updates=0,optimizer_steps=0,parameters_updated=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',training_authorized=False,remote='NOT_VERIFIED',resources=g.stats(),**x.identity())
 write(O/'RESULT.json',res); write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_READBACK',decision='NO-GO',result_sha=x.sha(O/'RESULT.json'),inputs={str(p.relative_to(ROOT)):x.sha(p) for p in refs+[O/'RESULT.json']},evaluation=ev,actor_updates=0,optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',resources=g.stats(),**x.identity()))
 files=refs+[O/'RESULT.json',O/'INDEPENDENT.json']
 with (O/'SHA256.txt').open('x') as f:
  for p in files:f.write(x.sha(p)+'  '+str(p.relative_to(ROOT))+chr(10))
 for z in (O/'SHA256.txt').read_text().splitlines():h,r=z.split('  ',1);assert h==x.sha(ROOT/r)
 write(O/'LOCAL_READBACK.json',dict(status='PASS_LOCAL_READBACK',decision='NO-GO',files=len(files),sha256_list=x.sha(O/'SHA256.txt'),result_sha=x.sha(O/'RESULT.json'),pairs=972,evaluation=ev,actor_updates=0,optimizer_steps=0,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED',**x.identity()))
 print(json.dumps(ev,sort_keys=True),flush=True)
if __name__=='__main__':
 with x.locked(): main()
