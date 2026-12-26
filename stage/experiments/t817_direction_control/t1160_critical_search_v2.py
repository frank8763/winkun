#!/usr/bin/env python3
"""T1160 V2 exact witness search. Correctly uses gap=2*W*epsilon."""
from fractions import Fraction as F
import json,time
Q=F
WINS=[('W1_0_100',Q(0),Q(1,5)),('W2_100_200',Q(1,5),Q(2,5)),('W3_0_500',Q(0),Q(1)),('W4_100_600',Q(1,5),Q(6,5))]
AR=(Q(946,1000),Q(1014,1000)); AC=Q(525,1000); AV=(Q(164,1000),Q(220,1000))
BR=(Q(117,100),Q(125,100)); BC=Q(27,100); BT=(Q(152,100),Q(171,100)); BO=Q(24,100)
AT={'A_main':(Q(133,100),Q(153,100)),'A_edge':(Q(1792,1000),Q(1807,1000))}
def inr(x,r):return r[0]<=x<=r[1]
def diff(rf,vf,rs,vs,t):return (rf-rs)-(vf-vs)*t
def weights(a,b,tau):
 aa=(b-tau)/(b-a); bb=(tau-a)/(b-a); return aa,bb,abs(aa)+abs(bb)
def pairrec(rf,vf,rs,vs,a,b,th):
 da=diff(rf,vf,rs,vs,a); db=diff(rf,vf,rs,vs,b); eq=abs(da)==abs(db) and da*db<=0; eps=abs(da)/2 if eq else None
 return {'fast':[str(rf),str(vf)],'slow':[str(rs),str(vs)],'endpoint_diff':[str(da),str(db)],'equal_opposite':eq,'witness_epsilon_m':str(eps) if eps is not None else None,'threshold_m':str(th),'reaches_threshold':bool(eps is not None and eps==th)}
def find_A(th,tau,a,b,branches):
 m=(a+b)/2; W=weights(a,b,tau)[2]; gap=2*W*th; delta=gap/(tau-m); cand=[]
 for br in branches:
  for vs in AV:
   vf=vs+delta
   for T in AT[br]:
    rf=AC+vf*T; rs=rf-delta*m
    if inr(rf,AR) and inr(rs,AR): cand.append((rf,vf,rs,vs,br,T,'solve_r'))
   for rf in AR:
    T=(rf-AC)/vf
    if inr(T,AT[br]):
     rs=rf-delta*m
     if inr(rs,AR): cand.append((rf,vf,rs,vs,br,T,'solve_T'))
 if cand:
  rf,vf,rs,vs,br,T,method=cand[0]; return {'found':True,'delta_v':str(delta),'branch':br,'method':method,'T':str(T),'pair':pairrec(rf,vf,rs,vs,a,b,th)}
 return {'found':False,'delta_v':str(delta),'branches_tested':list(branches)}
def find_B(th,tau,a,b):
 m=(a+b)/2; W=weights(a,b,tau)[2]; gap=2*W*th; delta=gap/(tau-m); cand=[]
 for tf in BT:
  for ts in (BT[0]+BO,BT[1]+BO):
   den=1/tf-1/ts
   if den==0:continue
   rs=(delta-((delta*m-BC)/tf)-BC/ts)/den; rf=rs+delta*m
   vs=(rs-BC)/ts; vf=(rf-BC)/tf
   if inr(rf,BR) and inr(rs,BR) and vf-vs==delta: cand.append((rf,vf,rs,vs,tf,ts))
 if cand:
  rf,vf,rs,vs,tf,ts=cand[0]; return {'found':True,'delta_v':str(delta),'Tf':str(tf),'Ts':str(ts),'pair':pairrec(rf,vf,rs,vs,a,b,th)}
 return {'found':False,'delta_v':str(delta)}
def main():
 prev=json.load(open('stage/runs/t817_direction_control/t1160_union_audit/MAIN_RESULT.json')); out={'task':'T1160_A_UNION_AUDIT','status':'CRITICAL_SEARCH_V2_COMPLETE','scope':'exact_threshold_witness_search','physics':0,'actor_updates':0,'branch_search':[],'union_search':[],'started_at_ns':time.time_ns()}
 for x in prev['branch_grids']:
  _,a,b=next(z for z in WINS if z[0]==x['window']); tau=Q(x['tau']); th=Q(x['threshold']); q=find_A(th,tau,a,b,[x['branch']]) if x['branch'].startswith('A') else find_B(th,tau,a,b)
  out['branch_search'].append({'branch':x['branch'],'window':x['window'],'threshold':x['threshold'],'search':q})
 for x in prev['union_grids']:
  _,a,b=next(z for z in WINS if z[0]==x['window']); tau=Q(x['tau']); th=Q(x['threshold']); q=find_A(th,tau,a,b,['A_main','A_edge'])
  out['union_search'].append({'mode':'A_union','window':x['window'],'threshold':x['threshold'],'search':q})
 out['branch_exact_count']=sum(y['search'].get('found',False) and y['search']['pair'].get('reaches_threshold',False) for y in out['branch_search']); out['branch_total']=len(out['branch_search']); out['union_exact_count']=sum(y['search'].get('found',False) and y['search']['pair'].get('reaches_threshold',False) for y in out['union_search']); out['union_total']=len(out['union_search']); out['finished_at_ns']=time.time_ns()
 p='stage/runs/t817_direction_control/t1160_union_audit/CRITICAL_SEARCH_V2.json'; open(p,'w').write(json.dumps(out,indent=2,sort_keys=True)+'\n'); print(json.dumps({'status':out['status'],'branch_exact_count':out['branch_exact_count'],'branch_total':out['branch_total'],'union_exact_count':out['union_exact_count'],'union_total':out['union_total']},indent=2))
if __name__=='__main__':main()
