#!/usr/bin/env python3
"""T1160 main route. Fresh exact arithmetic for A-union semantics."""
from fractions import Fraction as F
import json,time
Q=F
WINDOWS=[('W1_0_100',Q(0),Q(1,5)),('W2_100_200',Q(1,5),Q(2,5)),('W3_0_500',Q(0),Q(1)),('W4_100_600',Q(1,5),Q(6,5))]
D={
 'A_main':{'group':'A','r':(Q(946,1000),Q(1014,1000)),'c':Q(525,1000),'T':(Q(133,100),Q(153,100)),'slowv':(Q(164,1000),Q(220,1000)),'tau':Q(153,100)},
 'A_edge':{'group':'A','r':(Q(946,1000),Q(1014,1000)),'c':Q(525,1000),'T':(Q(1792,1000),Q(1807,1000)),'slowv':(Q(164,1000),Q(220,1000)),'tau':Q(1807,1000)},
 'B':{'group':'B','r':(Q(117,100),Q(125,100)),'c':Q(27,100),'T':(Q(152,100),Q(171,100)),'slowoff':Q(24,100),'tau':Q(171,100)} }

def corners(branch,fast):
 d=D[branch]; r0,r1=d['r']; t0,t1=d['T']; out=[]
 if fast:
  for r in (r0,r1):
   for t in (t0,t1): out.append({'r':r,'v':(r-d['c'])/t,'T':t,'branch':branch,'kind':'fast'})
 elif d['group']=='A':
  for r in (r0,r1):
   for v in d['slowv']: out.append({'r':r,'v':v,'T':None,'branch':branch,'kind':'slow'})
 else:
  for r in (r0,r1):
   for t in (t0+d['slowoff'],t1+d['slowoff']): out.append({'r':r,'v':(r-d['c'])/t,'T':t,'branch':branch,'kind':'slow'})
 return out

def weights(a,b,tau):
 aa=(b-tau)/(b-a); bb=(tau-a)/(b-a); return aa,bb,abs(aa)+abs(bb)
def y(p,t): return p['r']-p['v']*t
def fmt(x):return str(x)
def pair_diff(f,s,t): return (f['r']-s['r'])-(f['v']-s['v'])*t

def interval(points,t):
 vals=[y(p,t) for p in points]; return min(vals),max(vals),min(points,key=lambda p:y(p,t)),max(points,key=lambda p:y(p,t))
def pair_record(f,s,a,b,threshold):
 da=pair_diff(f,s,a); db=pair_diff(f,s,b); eq=abs(da)==abs(db) and da*db<=0
 wit=abs(da)/2 if eq else None
 return {'fast':{k:fmt(v) for k,v in f.items()},'slow':{k:fmt(v) for k,v in s.items()},'endpoint_diff':[fmt(da),fmt(db)],'equal_opposite':eq,'witness_epsilon_m':fmt(wit) if wit is not None else None,'target_threshold_m':fmt(threshold),'reaches_threshold':bool(wit is not None and wit==threshold),'threshold_gap_m':fmt(wit-threshold) if wit is not None else None}

def main():
 res={'task':'T1160_A_UNION_AUDIT','route':'main','status':'MAIN_COMPLETE','physics':0,'real_rows':0,'policy_queries':0,'optimizer_steps':0,'actor_updates':0,'gpu_used':False,'branch_grids':[],'union_grids':[],'critical_witnesses':[],'started_at_ns':time.time_ns()}
 # branch-specific grids
 for branch in ['A_main','A_edge','B']:
  fast=corners(branch,True); slow=corners(branch,False); tau=D[branch]['tau']; fl,fh,flp,fhp=interval(fast,tau); sl,sh,slp,shp=interval(slow,tau)
  for w,a,b in WINDOWS:
   aa,bb,W=weights(a,b,tau); gap=max(Q(0),sl-fh,fl-sh); th=gap/(2*W)
   rec={'mode':'branch','branch':branch,'window':w,'tau':fmt(tau),'fast_interval':[fmt(fl),fmt(fh)],'slow_interval':[fmt(sl),fmt(sh)],'gap':fmt(gap),'weights':[fmt(aa),fmt(bb)],'W':fmt(W),'threshold':fmt(th),'critical_pair':pair_record(fhp,slp,a,b,th)}
   res['branch_grids'].append(rec)
 # A union formal tau is the latest endpoint 1.807
 fast_union=corners('A_main',True)+corners('A_edge',True); slow_union=corners('A_main',False)
 tauu=D['A_edge']['tau']; fl,fh,flp,fhp=interval(fast_union,tauu); sl,sh,slp,shp=interval(slow_union,tauu)
 for w,a,b in WINDOWS:
  aa,bb,W=weights(a,b,tauu); gap=max(Q(0),sl-fh,fl-sh); th=gap/(2*W)
  res['union_grids'].append({'mode':'A_union','window':w,'tau':fmt(tauu),'fast_interval':[fmt(fl),fmt(fh)],'slow_interval':[fmt(sl),fmt(sh)],'gap':fmt(gap),'weights':[fmt(aa),fmt(bb)],'W':fmt(W),'threshold':fmt(th),'critical_pair':pair_record(fhp,slp,a,b,th)})
 # all branch critical pairs and union critical pairs are individually visible
 res['critical_witnesses']=[x for x in res['branch_grids']+res['union_grids']]
 res['branch_critical_exact']=all(x['critical_pair']['reaches_threshold'] for x in res['branch_grids'])
 res['union_critical_exact']=all(x['critical_pair']['reaches_threshold'] for x in res['union_grids'])
 res['finished_at_ns']=time.time_ns()
 out='stage/runs/t817_direction_control/t1160_union_audit/MAIN_RESULT.json'; open(out,'w').write(json.dumps(res,indent=2,sort_keys=True)+'\n'); print(json.dumps({'status':res['status'],'branch_grid_count':len(res['branch_grids']),'union_grid_count':len(res['union_grids']),'branch_critical_exact':res['branch_critical_exact'],'union_critical_exact':res['union_critical_exact']},indent=2))
if __name__=='__main__':main()
