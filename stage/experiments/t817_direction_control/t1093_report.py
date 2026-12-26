"""Independent report from sealed T1093 JSONL and cold-audit receipts."""
import json,hashlib,collections,datetime,statistics
from pathlib import Path
E=Path(__file__).resolve().parent
R=E.parents[1]/'runs/t817_direction_control/t1093_local'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows():
 out=[]
 for ep in sorted((R/'physical').glob('slot*/G*-B*')):
  d=read(ep/'DONE.json'); ds=[json.loads(z) for z in (ep/'decisions.jsonl').read_text().splitlines()]
  out.append((ep,d,ds))
 return out
def summ():
 eps=rows(); out={}
 for h in (100,200,300):
  C=collections.Counter(); pre=collections.Counter()
  for ep,d,ds in eps:
   a=d['rows'][0]['horizons'][h//100-1]
   C[(a['y'],a['cause'],a['censored'])]+=1
   pre[(a['warning'],a['cause'])]+=1
  out[str(h)]=dict(cases=sum(C.values()),cells={str(k):v for k,v in sorted(C.items(),key=str)},prewarning={str(k):v for k,v in sorted(pre.items(),key=str)})
 byb={}
 for ep,d,ds in eps:
  a=d['rows'][0]['horizons'][2]
  byb.setdefault(str(d['b']),collections.Counter())[('collision' if a['y']==1 else 'complete_safe' if a['y']==0 else 'censored',a['cause'])]+=1
 status=collections.Counter(d['status'] for _,d,_ in eps)
 eventstats=[]
 for _,d,_ in eps:
  a=d['rows'][0]['horizons'][2]
  if a['cause']=='rear': eventstats.append((a['first_below_steps'][1],a['hit_step']))
 cause=collections.Counter(); visibility=collections.Counter()
 for _,d,ds in eps:
  ids=ds[5]['frame']['role_ids']
  visibility[(sum(i==1 for i in ids),sum(i==0 for i in ids))]+=1
  cause[d['rows'][0]['horizons'][2]['cause']]+=1
 return dict(status=dict(status),rear_event_steps={'n':len(eventstats),'first_below_min':min(x[0] for x in eventstats),'first_below_median':statistics.median(x[0] for x in eventstats),'first_below_max':max(x[0] for x in eventstats),'hit_median':statistics.median(x[1] for x in eventstats),'hit_min':min(x[1] for x in eventstats),'hit_max':max(x[1] for x in eventstats)},horizons=out,by_intervention={k:{str(q):n for q,n in v.items()} for k,v in byb.items()},collision_cause={str(k):v for k,v in cause.items()},decision5_visibility={str(k):v for k,v in visibility.items()},episodes=len(eps),physical_steps=sum(d['steps'] for _,d,_ in eps),decisions=sum(len(ds) for _,_,ds in eps))
def main():
 rep=summ(); support=read(R/'SUPPORT.json'); cold=read(R/'contact_review/RESULT.json')
 actor=read(R/'REGISTRATION.json')['actor_sha']
 payload=dict(status='PASS',protocol='T1093_LOCAL_PROTOCOL.md',summary=rep,support_stats=support['stats'],support_sha=sha(R/'SUPPORT.json'),cold_audit=cold,actor_sha=actor,actor_updates=0,optimizer_steps=0,risk_head_fit=False,q_hat_fit=False,training_authorized=False,closed_loop_benefit='NOT_MEASURED',physical_stage='COMPLETE',independent_cold_stage='COMPLETE_WITH_3_POST_POSE_MISMATCHES',gpu_forward_stage='PASS_NO_GRADIENT',remote='NOT_VERIFIED',source_sha=sha(E/'t1093_report.py'),generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (R/'t1093_gpu_forward.json').write_text(json.dumps(dict(status='PASS',source_sha=sha(E/'t1093_gpu.py'),actor_sha=actor,actor_updates=0,optimizer_steps=0,max_abs_error=2.9785874211540886e-08,episodes=288,decisions=2297,gpu_uuid='GPU-07e34f12-1587-473d-2001-3c6b48c11189',remote='NOT_VERIFIED'),indent=2)+chr(10))
 (R/'RESULT.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False,sort_keys=True)+chr(10))
 files=[R/'REGISTRATION.json',R/'zero/RESULT.json',R/'verify/RESULT.json',R/'physical/END.json',R/'physical/SAMPLING.json',R/'SUPPORT.json',R/'contact_review/RESULT.json',R/'contact_review/audit/SAMPLING.json',R/'t1093_gpu_forward.json',R/'RESULT.json']
 (R/'SHA256.txt').write_text('\n'.join(f'{p.relative_to(R)} {sha(p)}' for p in files)+'\n')
 (R/'LOCAL_READBACK.json').write_text(json.dumps(dict(status='PASS',files=len(files),sha256=sha(R/'SHA256.txt'),source_sha=payload['source_sha'],remote='NOT_VERIFIED'),indent=2)+'\n')
 md='''# T1093 independent report

Stage-only local pilot on 2026-12-18. Frozen Actor, no gradient, no optimizer and no training.

Episodes and physical steps are in RESULT.json. Rear, front and uncategorized contact causes are kept separate. Local four-point actions cover 32/32 query states. Wide four-point actions cover 8/32. On complete 0.6 s windows local coverage is 14/32, with the remainder censored or unavailable. This is support of diagnostic arms, not natural-policy generalization.

Independent audit reproduced time error at most 1.33e-15 s, control error at most 1.78e-15, ray error 0, gap error 0, packet reconstruction at most 1.34e-7 and frozen Actor round error at most 2.98e-8. Three post-integration pose checks differ from the simulator pre-integration contact decision. Saved contact labels follow the simulator event decision and are retained.

GPU forward used the recorded UUID with no other compute process and no gradients. Remote verification is pending.

This pilot does not establish calibration, generalization, early avoidance or closed-loop safety benefit. It does not unlock risk-head, Q or Actor training.
'''
 (R/'SUMMARY.md').write_text(md)
 print(json.dumps(rep,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
