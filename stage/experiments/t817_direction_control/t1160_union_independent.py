#!/usr/bin/env python3
"""T1160 independent exact endpoint convex-hull recomputation, including A union."""
from fractions import Fraction as F
import json,time
Q=F
WINS=[('W1_0_100',Q(0),Q(1,5)),('W2_100_200',Q(1,5),Q(2,5)),('W3_0_500',Q(0),Q(1)),('W4_100_600',Q(1,5),Q(6,5))]
D={'A_main':('A',Q(946,1000),Q(1014,1000),Q(525,1000),(Q(133,100),Q(153,100)),None),'A_edge':('A',Q(946,1000),Q(1014,1000),Q(525,1000),(Q(1792,1000),Q(1807,1000)),None),'B':('B',Q(117,100),Q(125,100),Q(27,100),(Q(152,100),Q(171,100)),Q(24,100))}
def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
def hull(ps):
 p=sorted(set(ps)); lo=[]
 for q in p:
  while len(lo)>=2 and cross(lo[-2],lo[-1],q)<=0:lo.pop()
  lo.append(q)
 hi=[]
 for q in reversed(p):
  while len(hi)>=2 and cross(hi[-2],hi[-1],q)<=0:hi.pop()
  hi.append(q)
 return lo[:-1]+hi[:-1] if len(p)>1 else p
def zero_in(poly):
 if len(poly)<3:return any(x==0 and y==0 for x,y in poly)
 s=[]
 for i,p in enumerate(poly):
  c=cross(p,poly[(i+1)%len(poly)],(Q(0),Q(0)))
  if c:s.append(c>0)
 return not s or all(v==s[0] for v in s)
def candseg(p,q):
 dx=q[0]-p[0]; dy=q[1]-p[1]; ts=[Q(0),Q(1)]
 for den,num in ((dx,-p[0]),(dy,-p[1]),(dx-dy,-p[0]+p[1]),(dx+dy,-p[0]-p[1])):
  if den:
   t=num/den
   if 0<=t<=1:ts.append(t)
 return [(p[0]+t*dx,p[1]+t*dy) for t in ts]
def dist(poly):
 if zero_in(poly):return Q(0)
 vals=[]
 for i,p in enumerate(poly):
  q=poly[(i+1)%len(poly)]
  vals += [max(abs(x),abs(y)) for x,y in candseg(p,q)]
 return min(vals)
def corners(br,fast):
 g,r0,r1,c,(t0,t1),off=D[br]; out=[]
 if fast:
  for r in (r0,r1):
   for t in (t0,t1):out.append((r,(r-c)/t))
 elif g=='A':
  for r in (r0,r1):
   for v in (Q(164,1000),Q(220,1000)):out.append((r,v))
 else:
  for r in (r0,r1):
   for t in (t0+off,t1+off):out.append((r,(r-c)/t))
 return out
def vectors(fast,slow,a,b):return [((rf-rs)-(vf-vs)*a,(rf-rs)-(vf-vs)*b) for rf,vf in fast for rs,vs in slow]
def main():
 prev=json.load(open('stage/runs/t817_direction_control/t1160_union_audit/MAIN_RESULT.json')); out={'task':'T1160_A_UNION_AUDIT','route':'independent_union_convex_hull','status':'INDEPENDENT_COMPLETE','physics':0,'actor_updates':0,'grids':[],'started_at_ns':time.time_ns()}
 tau={'A_main':Q(153,100),'A_edge':Q(1807,1000),'B':Q(171,100)}
 for x in prev['branch_grids']:
  _,a,b=next(z for z in WINS if z[0]==x['window']); br=x['branch']; vs=vectors(corners(br,True),corners(br,False),a,b); poly=hull(vs); out['grids'].append({'mode':'branch','branch':br,'window':x['window'],'vector_count':len(vs),'hull_vertex_count':len(poly),'linf_distance_m':str(dist(poly)),'epsilon_threshold_m':str(dist(poly)/2),'hull_vertices':[[str(x),str(y)] for x,y in poly]})
 fu=corners('A_main',True)+corners('A_edge',True); su=corners('A_main',False)
 for x in prev['union_grids']:
  _,a,b=next(z for z in WINS if z[0]==x['window']); vs=vectors(fu,su,a,b); poly=hull(vs); out['grids'].append({'mode':'A_union','window':x['window'],'vector_count':len(vs),'hull_vertex_count':len(poly),'linf_distance_m':str(dist(poly)),'epsilon_threshold_m':str(dist(poly)/2),'hull_vertices':[[str(x),str(y)] for x,y in poly]})
 out['finished_at_ns']=time.time_ns(); p='stage/runs/t817_direction_control/t1160_union_audit/INDEPENDENT_RESULT.json'; open(p,'w').write(json.dumps(out,indent=2,sort_keys=True)+'\n'); print(json.dumps({'status':out['status'],'grid_count':len(out['grids']),'branch_vectors_ok':all(x['vector_count']==16 for x in out['grids'] if x['mode']=='branch'),'union_vectors_ok':all(x['vector_count']==32 for x in out['grids'] if x['mode']=='A_union')},indent=2))
if __name__=='__main__':main()
