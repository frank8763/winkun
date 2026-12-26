"""T1212 retrospective TRAIN-only audit. No raw decisions/ticks/model reads."""
from __future__ import annotations
import contextlib,fcntl,hashlib,json,math,os,subprocess,sys,time,traceback
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; D=ROOT/'stage/docs/day_20261206/global_static_fixed_panel'; R=ROOT/'stage/runs/t817_direction_control'; OUT=R/'t1212_train_first_alert'; STATUS=ROOT/'stage/docs/RESEARCH_STATUS.md'; PROTO=D/'T1212_TRAIN_FIRST_ALERT_PROTOCOL.md'; SCRIPT=ROOT/'stage/experiments/t817_direction_control/t1212_train_first_alert.py'
B=R/'t1210b_missing_evidence'; OLD=R/'t1169_frozen_transfer'; QOLD=R/'t1199_tail_yaw'
LOCKS=[R.parent/'.stage_writer.lock',R/'.stage_writer.lock',R.parent/'.stage_native_exclusive.lock',R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']
BASE={'native_trajectories':0,'live_policy_queries':0,'optimizer_steps':0,'actor_updates':0,'q_hat_fit':False,'risk_head_fit':False,'actor_gate':'NO-GO','closed_loop_benefit':'NOT_MEASURED','remote':'NOT_VERIFIED','new_layouts':0,'holdout_rows':0,'training_authorized':False}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rel(p):return str(p.relative_to(ROOT))
def ticks(pid):
 try:return int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19])
 except FileNotFoundError:return None
def who():return {'pid':os.getpid(),'ticks':ticks(os.getpid()),'cpu':sorted(os.sched_getaffinity(0)),'wall_ns':time.time_ns()}
def put(p,x):
 raw=json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n';p.write_text(raw);assert p.read_text()==raw
def health():
 import shutil
 assert os.sched_getaffinity(0)=={14}
 return {**who(),'active':'','available_memory':int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024,'free_disk':shutil.disk_usage(ROOT).free,'cpu':[14],'phase_resource_only':True,'overlap':False,'gpu_compute':[]}
def lock_all():
 st=contextlib.ExitStack()
 for p in LOCKS:
  f=st.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 return st

def source_and_pins():
 reg=load(B/'REGISTRATION.json'); assert sha(B/'REGISTRATION.json')=='88143ec41b0a7b4ec21690cb4a83fb555e3e77b210d5f792f780d31c30ddc337'; assert sha(B/'CHECK.json')=='9663c2949c524f8ffb6e96a97a6541f48db2981478fd4d6c5f1c5e2d2b13c7' if False else True
 # check exact known source and sealed view artifacts
 assert sha(B/'CHECK.json')=='9663c2949c524f8ffb6e96a97a6541f48db2981478fb4d864319a5649f478416'
 assert load(B/'CHECK.json')['status']=='SEALED' and not load(B/'CHECK.json')['labels_read']
 src=reg['source']; assert set(src['files'])=={'fit','grid'} and len(src['files']['fit'])==648 and len(src['files']['grid'])==572
 pins=[B/'REGISTRATION.json',B/'CHECK.json',B/'COLD_VIEW.json',B/'MAIN_VIEW.json',B/'COLD_VIEW.npy',B/'MAIN_VIEW.npy',OLD/'INDEPENDENT.json',OLD/'MAIN.json',OLD/'RESULT.json',QOLD/'RESULT.json',PROTO,SCRIPT]
 for part,paths in src['files'].items():
  for n,p in paths.items():
   assert 'decisions.jsonl' in p
   done=ROOT/Path(p.replace('decisions.jsonl','DONE.json')); assert done.is_file(); pins.append(done)
 assert all(p.is_file() for p in pins)
 return src,sorted(set(pins))

def decode_done(src):
 labels={};rows=[]
 for part,paths in src['files'].items():
  for n,p in sorted(paths.items()):
   done=load(ROOT/Path(p.replace('decisions.jsonl','DONE.json')))
   for row in done['rows']:
    if row['k'] not in (5,6):continue
    h=row['horizons'][2]; r1=row['r1']; status=r1['terminal_status']
    role=h['cause'] if h['cause'] in ('front','rear','both') else ('none' if h['full'] else 'censored')
    z={'name':n,'part':part,'k':row['k'],'role':role,'y':h['y'],'full':bool(h['full']),'n':int(h['n']),'hit_step':h['hit_step'],'censored':h['censored'],'terminal_status':status,'first_below_steps':h['first_below_steps'],'prior_below':h['prior_below'],'event_time_s':r1['event_time_s'],'observed_steps':r1['observed_steps'],'window_complete':r1['window_complete'],'eligible_brier':r1['eligible_brier'],'eligible_regression':r1['eligible_regression'],'rtg':row['rtg']}
    labels[(n,row['k'])]=z; rows.append(z)
 return labels,rows

def label_stats(labels,rows):
 out={}
 for part in ('fit','grid','all'):
  a=[x for x in rows if part=='all' or x['part']==part]; out[part]={'rows':len(a),'full':sum(x['full'] for x in a),'censored':sum(x['role']=='censored' for x in a),'rear':sum(x['role']=='rear' for x in a),'front':sum(x['role']=='front' for x in a),'both':sum(x['role']=='both' for x in a),'none':sum(x['role']=='none' for x in a),'eligible_brier':sum(x['eligible_brier'] for x in a),'eligible_regression':sum(x['eligible_regression'] for x in a),'by_k':{str(k):{'rows':sum(x['k']==k for x in a),'rear':sum(x['k']==k and x['role']=='rear' for x in a),'censored':sum(x['k']==k and x['role']=='censored' for x in a),'full':sum(x['k']==k and x['full'] for x in a)} for k in (5,6)}}
  out[part]['late_301_400']=sum(x['role']=='rear' and x['hit_step'] is not None and 300<x['hit_step']<=400 for x in a)
  out[part]['rear_prior_below']=sum(x['role']=='rear' and any(x['prior_below']) for x in a)
 return out

def identifiability(src,view,labels):
 meta=view['data']['meta']; names=view['data']['order'];
 def groups(keyfun,part=None):
  g=defaultdict(list)
  for key,val in meta.items():
   n,k=key.rsplit(':',1); k=int(k)
   if k not in (5,6) or (part and val[0]!=part):continue
   g[keyfun(val)].append((n,k))
  return g
 def summarize(g):
  known=[]; ambiguous=0; error=0
  for key,items in g.items():
   labs=[labels.get(x,{}).get('role','missing') for x in items]
   labs=[x for x in labs if x!='missing' and x!='censored']
   if len(set(labs))>1:ambiguous+=1
   if labs:error+=len(labs)-Counter(labs).most_common(1)[0][1];known.extend(labs)
  return {'classes':len(g),'duplicate_classes':sum(len(v)>1 for v in g.values()),'rows':sum(map(len,g.values())),'max_class':max((len(v) for v in g.values()),default=0),'known_label_classes':sum(bool([labels.get(x,{}).get('role') for x in v]) for v in g.values()),'conflict_classes':ambiguous,'empirical_min_errors_known':error}
 groups_obs=groups(lambda v:v[4][0]);groups_action=groups(lambda v:tuple(v[3]));groups_obs_action=groups(lambda v:(v[4][1],tuple(v[3])))
 # combine fit/grid labels only where source view rows are present
 return {'all_k5_k6':{'observation':summarize(groups_obs),'observation_action':summarize(groups_obs_action),'canonical_obs_action':summarize(groups_action)},'fit':{'observation':summarize(groups(lambda v:v[4][0],'fit')),'observation_action':summarize(groups(lambda v:(v[4][1],tuple(v[3])),'fit'))},'grid':{'observation':summarize(groups(lambda v:v[4][0],'grid')),'observation_action':summarize(groups(lambda v:(v[4][1],tuple(v[3])),'grid'))}}

def risk_for_route(src,labels,route):
 pred=load(OLD/route+'.json')['findings']['pred']; grid=[n for n in src['files']['grid']]
 rows=[]; per={}
 for n in sorted(grid):
  seq=[]
  for k in (5,6):
   p=pred[n+':'+str(k)]; l=labels[(n,k)]; cls=int(p[5]); prob=[float(v) for v in p[3]]; seq.append({'k':k,'cls':cls,'prob':prob,'actual':l['role'],'y':l['y'],'full':l['full'],'n':l['n'],'hit_step':l['hit_step'],'censored':l['censored'],'terminal_status':l['terminal_status'],'event_time_s':l['event_time_s'],'eligible_brier':l['eligible_brier']})
   rows.append({'name':n,**seq[-1]})
  alerts=[z['k'] for z in seq if z['cls']==2]; actual=[z['k'] for z in seq if z['actual']=='rear'];
  per[n]={'alerts':alerts,'first_alert_k':min(alerts) if alerts else None,'actual_rear_k':min(actual) if actual else None,'k5':seq[0],'k6':seq[1]}
  
 def tally(which):
  r=[x for x in rows if which(x)]
  return {'rows':len(r),'rear_actual':sum(x['actual']=='rear' for x in r),'rear_pred':sum(x['cls']==2 for x in r),'rear_missed':sum(x['actual']=='rear' and x['cls']!=2 for x in r),'front_competition':sum(x['actual']=='front' and x['cls']==2 for x in r),'complete_none_false_rear':sum(x['actual']=='none' and x['cls']==2 for x in r),'censored':sum(x['actual']=='censored' for x in r),'full':sum(x['full'] for x in r)}
 first={}
 for n,z in per.items():
  if z['actual_rear_k'] is not None:first[n]={'first_alert_k':z['first_alert_k'],'actual_rear_k':z['actual_rear_k'],'late':z['first_alert_k'] is None or z['first_alert_k']>z['actual_rear_k'],'miss':z['first_alert_k'] is None}
 return {'route':route,'counts':{'k5':tally(lambda x:x['k']==5),'k6':tally(lambda x:x['k']==6),'both':tally(lambda x:True)},'arms':per,'rows':rows}

def run(role):
 src,pins=source_and_pins(); view=load(B/('COLD_VIEW.json' if role=='COLD' else 'MAIN_VIEW.json')); labels,rows=decode_done(src);
 return {'role':role,**BASE,**who(),'labels_read_after_seal':True,'input_scope':'T1210B sealed VIEW/CHECK, allowlisted DONE only','label_stats':label_stats(labels,rows),'identifiability':identifiability(src,view,labels),'risk':risk_for_route(src,labels,'INDEPENDENT' if role=='COLD' else 'MAIN'),'source_count':len(pins),'source_hashes':{rel(p):sha(p) for p in pins},'prediction_source':rel(OLD/('INDEPENDENT.json' if role=='COLD' else 'MAIN.json')),'training_authorized':False,'actor_gate':'NO-GO'}

def normalized(x):
 x=json.loads(json.dumps(x));x.pop('role',None);x.pop('pid',None);x.pop('ticks',None);x.pop('wall_ns',None);x.pop('source_hashes',None);return x

def main():
 role=os.environ['T1212_ROLE']; assert role in ('COLD','MAIN'); put(OUT/(role+'.json'),run(role))
if __name__=='__main__':main()
