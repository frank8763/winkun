#!/usr/bin/env python3
"""Fresh exact search for legal threshold-attaining equal-opposite witnesses."""
from fractions import Fraction as F
import json,time
Q=F
WINS=[('W1_0_100',Q(0),Q(1,5)),('W2_100_200',Q(1,5),Q(2,5)),('W3_0_500',Q(0),Q(1)),('W4_100_600',Q(1,5),Q(6,5))]
AR=(Q(946,1000),Q(1014,1000)); AC=Q(525,1000); AV=(Q(164,1000),Q(220,1000))
BR=(Q(117,100),Q(125,100)); BC=Q(27,100); BT=(Q(152,100),Q(171,100)); BO=Q(24,100)
AT={'A_main':(Q(133,100),Q(153,100)),'A_edge':(Q(1792,1000),Q(1807,1000))}

def inr(x,r):return r[0]<=x<=r[1]
def diff(rf,vf,rs,vs,t):return (rf-rs)-(vf-vs)*t
def check_pair(pair,a,b,tau,th):
 rf,vf,rs,vs=pair; da=diff(rf,vf,rs,vs,a); db=diff(rf,vf,rs,vs,b); eq=abs(da)==abs(db) and da*db<=0; eps=abs(da)/2 if eq else None
 return {'fast':[str(rf),str(vf)],'slow':[str(rs),str(vs)],'endpoint_diff':[str(da),str(db)],'equal_opposite':eq,'witness_epsilon_m':str(eps) if eps is not None else None,'threshold_m':str(th),'reaches_threshold':bool(eps is not None and eps==th)}
def find_A(th,tau,m,branches):
 # Equal-opposite at midpoint implies rs=rf-delta*m and vf-vs=delta.
 gap=2*th*((tau-m) if tau>m else Q(1))
 delta=gap/(tau-m)
 candidates=[]
 for branch in branches:
  for vs in AV:
   vf=vs+delta
   for T in AT[branch]:
    rf=AC+vf*T; rs=rf-delta*m
    if inr(rf,AR) and inr(rs,AR): candidates.append((rf,vf,rs,vs,branch,T,'solve_r'))
   for rf in AR:
    T=(rf-AC)/vf
    if inr(T,AT[branch]):
     rs=rf-delta*m
     if inr(rs,AR): candidates.append((rf,vf,rs,vs,branch,T,'solve_T'))
 # choose deterministic first exact candidate
 if candidates:
  rf,vf,rs,vs,branch,T,method=candidates[0]; return {'found':True,'delta_v':str(delta),'branch':branch,'method':method,'T':str(T),'pair':check_pair((rf,vf,rs,vs),Q(0),Q(1),tau,th)}
 return {'found':False,'delta_v':str(delta),'branches_tested':list(branches)}
def find_B(th,tau,m):
 delta=(2*th*(tau-m))/(tau-m) # simplify but keeps contract visible
 delta=2*th # for B same formula gap=2W*th and target tau-m -> if W != (tau-m)? fixed below
 # need exact required delta = gap/(tau-m), with gap=2*W*th where W=(2*tau-a-b)/(b-a), per window handled outside
 return None

def search_B(th,tau,a,b):
 aa=(b-tau)/(b-a); bb=(tau-a)/(b-a); W=abs(aa)+abs(bb); gap=2*W*th; m=(a+b)/2; delta=gap/(tau-m)
 cand=[]
 for tf in BT:
  for ts in (BT[0]+BO,BT[1]+BO):
   den=1/tf-1/ts
   if den==0:continue
   rs=(delta-((delta*m-BC)/tf)-BC/ts)/den
   rf=rs+delta*m
   vs=(rs-BC)/ts; vf=(rf-BC)/tf
   if inr(rf,BR) and inr(rs,BR) and vf-vs==delta:
    cand.append((rf,vf,rs,vs,tf,ts))
 if cand:
  rf,vf,rs,vs,tf,ts=cand[0]; return {'found':True,'delta_v':str(delta),'Tf':str(tf),'Ts':str(ts),'pair':check_pair((rf,vf,rs,vs),a,b,tau,th)}
 return {'found':False,'delta_v':str(delta)}
def main():
 prev=json.load(open('stage/runs/t817_direction_control/t1160_union_audit/MAIN_RESULT.json'))
 res={'task':'T1160_A_UNION_AUDIT','status':'CRITICAL_SEARCH_COMPLETE','scope':'exact_threshold_witness_search','physics':0,'actor_updates':0,'branch_search':[],'union_search':[],'started_at_ns':time.time_ns()}
 # Branch-specific A and B rows from prior one-time main output. Search exact witnesses anew.
 for x in prev['branch_grids']:
  w=next(z for z in WINS if z[0]==x['window']); _,a,b=w; tau=Q(x['tau']); th=Q(x['threshold']); m=(a+b)/2
  if x['branch'].startswith('A'): q=find_A(th,tau,m,[x['branch']])
  else: q=search_B(th,tau,a,b)
  res['branch_search'].append({'branch':x['branch'],'window':x['window'],'threshold':x['threshold'],'search':q})
 for x in prev['union_grids']:
  w=next(z for z in WINS if z[0]==x['window']); _,a,b=w; tau=Q(x['tau']); th=Q(x['threshold']); m=(a+b)/2
  q=find_A(th,tau,m,['A_main','A_edge'])
  res['union_search'].append({'mode':'A_union','window':x['window'],'threshold':x['threshold'],'search':q})
 res['branch_exact_count']=sum(y['search'].get('found',False) and y['search']['pair'].get('reaches_threshold',False) for y in res['branch_search'])
 res['branch_total']=len(res['branch_search']); res['union_exact_count']=sum(y['search'].get('found',False) and y['search']['pair'].get('reaches_threshold',False) for y in res['union_search']); res['union_total']=len(res['union_search'])
 res['finished_at_ns']=time.time_ns(); out='stage/runs/t817_direction_control/t1160_union_audit/CRITICAL_SEARCH.json'; open(out,'w').write(json.dumps(res,indent=2,sort_keys=True)+'\n'); print(json.dumps({'status':res['status'],'branch_exact_count':res['branch_exact_count'],'branch_total':res['branch_total'],'union_exact_count':res['union_exact_count'],'union_total':res['union_total']},indent=2))
if __name__=='__main__':main()
