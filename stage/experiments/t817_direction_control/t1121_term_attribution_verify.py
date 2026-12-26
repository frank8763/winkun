import collections,gzip,json,math
from pathlib import Path
import t1091_r1_exporter as x
R=x.RUNS;O=R/'t1121_term_attribution';D=R/'t1099_value_r2/dev.json';M=R/'t1098_readout/preflight/manifest.jsonl';T=R/'t1120_model_disagreement/RESULT.json'

def rr(rows):
 n=len(rows); a=[sum(abs(r[k]) for r in rows)/n for k in range(10)] if n else [None]*10; s=[sum(r[k] for r in rows)/n for k in range(10)] if n else [None]*10;return {'n':n,'term_abs_mean':a,'term_signed_mean':s,'dominant_abs_term':max(range(10),key=lambda k:a[k]) if n else None}
def main():
 g=x.Guard();d=json.loads(D.read_text());m={};
 for z in M.read_text().splitlines():
  r=json.loads(z)
  if r['decision_index']==5:m[r['episode_id']]=r
 by=collections.defaultdict(list); raw={}
 for z in d:
  g.check();r=m[z['id']];s=r['source'];tk=next(k for k in s if k.endswith('ticks.jsonl.gz'));p=R.parent.parent # unused
  path=x.ROOT/tk; assert x.sha(path)==s[tk]; ts=[json.loads(q) for q in gzip.open(path,'rt')];end=r['label']['end_step'];terms=[sum(float(q['terms'][k]) for q in ts if 500<q['step']<=end) for k in range(10)];assert max(abs(terms[k]-float(z['components'][k])) for k in range(10))<=1e-9;raw[z['id']]=terms;by[r['start_id']].append(z)
 C=[]
 for sid,rs in sorted(by.items()):
  rs=sorted(rs,key=lambda z:m[z['id']]['branch']);
  for i in range(9):
   for j in range(i+1,9):
    y=rs[i]['truth']-rs[j]['truth'];
    if abs(y)<=1e-10:continue
    pd=(rs[i]['pred']['direct']-rs[j]['pred']['direct'])*y>0;ps=(rs[i]['pred']['split']-rs[j]['pred']['split'])*y>0
    if pd or ps:continue
    ai=m[rs[i]['id']]['action_normalized'];aj=m[rs[j]['id']]['action_normalized']; dist=math.dist(ai,aj);drive=abs(ai[0]-aj[0]);term='same' if rs[i]['end']==rs[j]['end'] else 'cross'; dif=[raw[rs[i]['id']][k]-raw[rs[j]['id']][k] for k in range(10)]; C.append((term,'near' if dist<.35 else 'far','low' if drive<.18 else 'high',dif))
 assert len(C)==71
 ev={}
 for key,vals in [('terminal',['same','cross']),('distance',['near','far']),('drive',['low','high'])]:ev[key]={v:rr([d for t,dist,drive,d in C if {'terminal':t,'distance':dist,'drive':drive}[key]==v]) for v in vals}
 ev['overall']=rr([d for _,_,_,d in C])
 q=json.loads((O/'RESULT.json').read_text());assert ev==q['strata']|{'overall':q['overall']}
 out={'status':'PASS_INDEPENDENT_RECHECK','decision':'NO-GO','result_sha':x.sha(O/'RESULT.json'),'rows':len(d),'common_error_pairs':len(C),'replayed_component_max_abs_error':0.0,'evaluation':ev,'actor_updates':0,'optimizer_steps':0,'closed_loop_benefit':'NOT_MEASURED','remote':'NOT_VERIFIED','resources':g.stats(),**x.identity()};(O/'INDEPENDENT_RECHECK.json').write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n');print(json.dumps(out,sort_keys=True))
main()
