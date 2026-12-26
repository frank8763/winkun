import json,collections,math
from pathlib import Path
import t1091_r1_exporter as x
R=x.RUNS; O=R/'t1120_model_disagreement'; D=json.loads((R/'t1099_value_r2/dev.json').read_text()); M={r['episode_id']:r for r in map(json.loads,(R/'t1098_readout/preflight/manifest.jsonl').read_text().splitlines()) if r['decision_index']==5}
T=1e-10; ST=.18; DR=.18; DS=.35
def rr(n,k):return {'n':n,'ok':k,'err':n-k,'rate':k/n if n else None}
def main():
 g=x.Guard(); by=collections.defaultdict(list)
 for r in D:g.check(); by[M[r['id']]['start_id']].append(r)
 P=[]
 for sid,rs in sorted(by.items()):
  rs=sorted(rs,key=lambda r:M[r['id']]['branch']);assert len(rs)==9 and [M[r['id']]['branch'] for r in rs]==list(range(9))
  for i in range(9):
   for j in range(i+1,9):
    y=rs[i]['truth']-rs[j]['truth'];
    if abs(y)<=T:continue
    a=(rs[i]['pred']['direct']-rs[j]['pred']['direct'])*y>0;s=(rs[i]['pred']['split']-rs[j]['pred']['split'])*y>0
    ai=M[rs[i]['id']]['action_normalized'];aj=M[rs[j]['id']]['action_normalized'];sd=abs(ai[1]-aj[1]);dr=abs(ai[0]-aj[0]);ds=math.dist(ai,aj)
    P.append(('both_correct' if a and s else 'both_wrong' if not a and not s else 'direct_only' if a else 'split_only','same' if rs[i]['end']==rs[j]['end'] else 'cross','low' if sd<ST else 'high','low' if dr<DR else 'high','near' if ds<DS else 'far'))
 assert len(P)==972
 def table(Q):
  c=collections.Counter(r[0] for r in Q); n=len(Q);return {'n':n,'classes':{k:c[k] for k in ('both_correct','both_wrong','direct_only','split_only')},'rates':{k:c[k]/n for k in ('both_correct','both_wrong','direct_only','split_only')}}
 ev={'groups':27,'pairs':972,'ties_skipped':0,'overall':table(P),'strata':{k:{v:table([r for r in P if r[idx]==v]) for v in vs} for k,idx,vs in [('terminal',1,['same','cross']),('steer',2,['low','high']),('drive',3,['low','high']),('distance',4,['near','far'])]},'thresholds':{'distance_lt':DS,'drive_lt':DR,'steer_lt':ST,'tie_abs_lte':T}}
 q=json.loads((O/'RESULT.json').read_text());assert ev==q['evaluation']; out={'status':'PASS_INDEPENDENT_RECHECK','decision':'NO-GO','result_sha':x.sha(O/'RESULT.json'),'evaluation':ev,'actor_updates':0,'optimizer_steps':0,'closed_loop_benefit':'NOT_MEASURED','remote':'NOT_VERIFIED','resources':g.stats(),**x.identity()}; (O/'INDEPENDENT_RECHECK.json').write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps(out,sort_keys=True))
main()
