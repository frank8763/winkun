#!/usr/bin/env python3
"""T1159 independent endpoint-space convex-hull route.
No imports from t1159_main or T1158 artifacts beyond frozen constants copied in contract.
"""
from fractions import Fraction as F
import json, time, math
Q=F
WINDOWS=[('W1_0_100',Q(0),Q(1,5)),('W2_100_200',Q(1,5),Q(2,5)),('W3_0_500',Q(0),Q(1)),('W4_100_600',Q(1,5),Q(6,5))]
B={
 'A_main':('A',Q(946,1000),Q(1014,1000),Q(525,1000),(Q(133,100),Q(153,100)),(Q(164,1000),Q(220,1000))),
 'A_edge':('A',Q(946,1000),Q(1014,1000),Q(525,1000),(Q(1792,1000),Q(1807,1000)),(Q(164,1000),Q(220,1000))),
 'B':('B',Q(117,100),Q(125,100),Q(27,100),(Q(152,100),Q(171,100)),None),
}
def cross(o,a,b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
def hull(points):
 pts=sorted(set(points))
 if len(pts)<=1:return pts
 lo=[]
 for p in pts:
  while len(lo)>=2 and cross(lo[-2],lo[-1],p)<=0:lo.pop()
  lo.append(p)
 hi=[]
 for p in reversed(pts):
  while len(hi)>=2 and cross(hi[-2],hi[-1],p)<=0:hi.pop()
  hi.append(p)
 return lo[:-1]+hi[:-1]
def contains_zero(poly):
 if len(poly)<3:return any(x==0 and y==0 for x,y in poly)
 signs=[]
 for i,p in enumerate(poly):
  c=cross(p,poly[(i+1)%len(poly)],(Q(0),Q(0)))
  if c: signs.append(c>0)
 return not signs or all(s==signs[0] for s in signs)
def seg_candidates(p,q):
 dx=q[0]-p[0]; dy=q[1]-p[1]
 ts=[Q(0),Q(1)]
 for den,num in [(dx,-p[0]),(dy,-p[1]),(dx-dy,-p[0]+p[1]),(dx+dy,-p[0]-p[1])]:
  if den:
   t=num/den
   if 0<=t<=1: ts.append(t)
 return [(p[0]+t*dx,p[1]+t*dy) for t in ts]
def linf_dist(poly):
 if contains_zero(poly): return Q(0)
 vals=[]
 for i,p in enumerate(poly):
  q=poly[(i+1)%len(poly)]
  vals += [max(abs(x),abs(y)) for x,y in seg_candidates(p,q)]
 return min(vals)
def corners(branch,fast):
 group,r0,r1,c,(t0,t1),slow=B[branch]; out=[]
 if fast:
  for r in (r0,r1):
   for t in (t0,t1): out.append((r,(r-c)/t))
 elif group=='A':
  for r in (r0,r1):
   for v in slow: out.append((r,v))
 else:
  for r in (r0,r1):
   for t in (t0+Q(24,100),t1+Q(24,100)): out.append((r,(r-c)/t))
 return out
def weights(a,b,tau):
 aa=(b-tau)/(b-a); bb=(tau-a)/(b-a)
 return aa,bb,abs(aa)+abs(bb)
def main():
 result={'task':'T1159_PROTOCOL_COMPLETION','route':'independent_convex_hull','status':'INDEPENDENT_COMPLETE','source_only':True,'physics':0,'real_rows':0,'policy_queries':0,'optimizer_steps':0,'actor_updates':0,'gpu_used':False,'grids':[],'started_at_ns':time.time_ns()}
 taus={'A_main':Q(153,100),'A_edge':Q(1807,1000),'B':Q(171,100)}
 for branch in ['A_main','A_edge','B']:
  fast=corners(branch,True); slow=corners(branch,False)
  for w,a,b in WINDOWS:
   diffs=[]
   for rf,vf in fast:
    for rs,vs in slow:
     diffs.append(((rf-rs)-(vf-vs)*a,(rf-rs)-(vf-vs)*b))
   poly=hull(diffs); dist=linf_dist(poly); aa,bb,W=weights(a,b,taus[branch])
   result['grids'].append({'branch':branch,'window':w,'vector_count':len(diffs),'hull_vertex_count':len(poly),'hull_vertices_m':[[str(x),str(y)] for x,y in poly],'linf_distance_m':str(dist),'epsilon_threshold_m':str(dist/2),'extrapolation_weights':[str(aa),str(bb)],'abs_weight_sum':str(W),'convex_hull_contains_origin':dist==0,'all_fraction_exact':True})
 result['finished_at_ns']=time.time_ns()
 out='stage/runs/t817_direction_control/t1159_protocol_completion/INDEPENDENT_RESULT.json'
 open(out,'w').write(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print(json.dumps({'status':result['status'],'grid_count':len(result['grids']),'all_16_vectors':all(x['vector_count']==16 for x in result['grids']),'zero_distance_grids':sum(x['linf_distance_m']=='0' for x in result['grids'])},indent=2))
if __name__=='__main__':main()
