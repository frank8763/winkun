"""T1151 frozen-data direct multi-step vehicle residual readout. No physics, learner or policy."""
import os,sys,json,gzip,math,fcntl
from collections import Counter,defaultdict
import numpy as np
from t1155_io import x,R,E,S,L,O,REG,check,run
from t1093_gpu import UUID,smi

THETA=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
UNIT=np.stack([np.cos(THETA),np.sin(THETA)],axis=1)
def rot(a):
 c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
def angle(q):
 w,a,b,c=q[3:7];return math.atan2(2*(a*c+w*b),1-2*(b*b+c*c))
def nominal(u,v):
 a=np.abs(u);b=np.abs(v)
 body=np.hypot(np.maximum(a-.43,0),np.maximum(b-.27,0))
 tire=np.hypot(np.maximum(np.abs(a-.30)-.12,0),np.maximum(b-.305,0))
 return np.minimum(body,tire)-.22

def people(hist):
 """Six-frame circular chord reconstruction, with both x<.15 and x>=.15 roles."""
 az=np.zeros(6);shift=np.zeros((6,2));points={0:[],1:[]}
 for i in reversed(range(5)):
  az[i]=az[i+1]-.1*(hist[i,50]+hist[i+1,50])
  shift[i]=shift[i+1]-.1*(rot(az[i])@hist[i,48:50]+rot(az[i+1])@hist[i+1,48:50])
 for j,p in enumerate(hist):
  d=p[:48]*6
  for side in (-1,1):
   ids=np.flatnonzero((side*THETA>0)&(d>0)&(d<1.5))
   if len(ids)<2:continue
   aa=d[ids[0]]*UNIT[ids[0]];bb=d[ids[-1]]*UNIT[ids[-1]]
   u=bb-aa;le=np.linalg.norm(u)
   if not 1e-6<le<=.44001:continue
   mid=(aa+bb)/2;nn=np.array([-u[1],u[0]])/le
   z=mid+np.sign(mid@nn)*math.sqrt(max(0.,.22**2-.25*le**2))*nn+[.48,0.]
   z=rot(az[j])@z+shift[j]; role=0 if z[0]<.15 else 1
   points[role].append((j,z))
 out=[]
 for role in (0,1):
  by={j:z for j,z in points[role]}
  if len(by)<2 or len(by)!=len(points[role]):out.append(None);continue
  t=(np.array(sorted(by))-5)*.2;Z=np.array([by[j] for j in sorted(by)])
  dt=t-t.mean();den=float(dt@dt)
  if den<=0:out.append(None);continue
  slope=dt@Z/den;inter=Z.mean(0)-t.mean()*slope
  out.append(np.r_[inter,slope])
 return out

def feat(hist,action):
 """H is history only. A appends current action interactions."""
 u=hist[-1,53];v=hist[-1,54];w=2*hist[-1,55];d=hist[-1,117];s=hist[-1,118]
 h=np.r_[hist[:,53],hist[:,54],2*hist[:,55],s,s*u,s*d*d,v*u,w*u,hist[:,118].mean()]
 # arrange the first 12 explicitly as [v,w] history requested by protocol
 h=np.r_[np.column_stack([hist[:,54],2*hist[:,55]]).ravel(),s,s*u,s*d*d,v*u,w*u,hist[:,118].mean()]
 a,b=action
 return h,np.r_[h,a,b,b,u*b,a*a*b,a*a*s,a*a*v,a*a*w]
def basis(f,j,d):
 phi=np.maximum(0.,1.-np.abs(j/100.-np.arange(1,4)))
 return np.concatenate([f*z for z in phi])
def fit_numpy(windows,families):
 ds={'H':18,'A':26};G={m:np.zeros((d*3,d*3)) for m,d in ds.items()};Y={m:np.zeros((d*3,2)) for m,d in ds.items()}
 per={fam:{m:np.zeros_like(G[m]) for m in ds} for fam in families};pery={fam:{m:np.zeros_like(Y[m]) for m in ds} for fam in families}
 ss={fam:{m:np.zeros(d) for m,d in ds.items()} for fam in families};nn={fam:0 for fam in families};total=0
 for z in windows:
  fam=z['family'];fhs,fas=z['fh'],z['fa'];m=z['m'];nn[fam]+=1;ss[fam]['H']+=fhs*fhs;ss[fam]['A']+=fas*fas;total+=1
  Xh=np.vstack([basis(fhs,j,18) for j in range(1,m+1)]);Xa=np.vstack([basis(fas,j,24) for j in range(1,m+1)])
  yh=z['target']
  G['H']+=Xh.T@Xh;Y['H']+=Xh.T@yh;per[fam]['H']+=Xh.T@Xh;pery[fam]['H']+=Xh.T@yh
  G['A']+=Xa.T@Xa;Y['A']+=Xa.T@yh;per[fam]['A']+=Xa.T@Xa;pery[fam]['A']+=Xa.T@yh
 rms={};coef={}
 for fam in families:
  coef[fam]={};rms[fam]={}
  for m,d in ds.items():
   # family-excluded feature RMS over decision rows
   ntrain=total-nn[fam];r=np.sqrt(np.maximum(1e-16,(sum((ss[q][m] for q in families),np.zeros(d))-ss[fam][m])/ntrain));r=np.maximum(r,1e-8);rms[fam][m]=r
   D=np.repeat(1/r,3);M=(G[m]-per[fam][m])*D[:,None]*D[None,:];V=(Y[m]-pery[fam][m])*D[:,None]
   coef[fam][m]=M,V,r
 return coef,rms,total

def load_all(g,reg):
 cards={k:v for k,v in x.read(S/'REGISTRATION.json')['cards'].items() if v['split']=='TRAIN'}
 vis=x.read(R/'t1149_tail'/'VISIBLE.json');prior=x.read(L/'CASES.json')
 windows=[];routes={};ticks=frames=clock=0
 for key,path in sorted(reg['paths'].items()):
  check(g);c=cards[key[:-3]];root=x.ROOT/path
  ds=[json.loads(v) for v in (root/'decisions.jsonl').read_text().splitlines()];frames+=len(ds)
  q=[];status='timeout'
  with gzip.open(root/'ticks.jsonl.gz','rt') as f:
   for j,line in enumerate(f,1):
    z=json.loads(line);assert j==z['step']<=900
    clock=max(clock,abs(z['time']-.002*j));q.append(z['qpos'])
    if z['status']!='running':status=('front' if z['contact']==['real_circle_obs_0'] else 'rear' if z['contact']==['real_circle_obs_1'] else 'timeout')
  n=len(q);ticks+=n;Q=np.asarray(q,float);routes[key]=dict(q=Q,n=n,status=status,c=c)
  for k in range(5,len(ds)):
   t=100*k
   m=min(300,n-t-(1 if status in ('front','rear') else 0))
   if m<=0:continue
   p=np.asarray([ds[i]['frame']['packet'][:120] for i in range(k-5,k+1)],float)
   act=np.asarray(ds[k]['command']['a'],float);fh,fa=feat(p,act);pr=people(p)
   q0=Q[t-1];th=angle(q0);R0=rot(th);idx=np.arange(t-1,t-1+m);delta=(Q[idx,:2]-q0[:2])@R0.T
   yaw=np.array([math.atan2(math.sin(angle(z)-th),math.cos(angle(z)-th)) for z in Q[idx]])
   ego=np.array([p[-1,53],p[-1,54],2*p[-1,55]])
   j=np.arange(1,m+1);target=np.column_stack([1000*(delta[:,1]-ego[1]*j*.002),1000*(yaw-ego[2]*j*.002)])
   windows.append(dict(key=key,family=key.split('-V')[0],t=t,m=m,fh=fh,fa=fa,target=target,people=pr,ego=ego,status=status,n=n))
 assert frames==5454 and ticks==530869 and len(windows)==2214 and clock<=1e-10
 return windows,routes,frames,ticks,clock,prior,vis

def pred_res(z,method,j,coef):
 if method=='B':return np.zeros(2)
 f=z['fh'] if method=='H' else z['fa']
 M,V,r=coef[z['family']][method];D=np.repeat(1/r,3);return (basis(f,j,len(f))*D)@np.linalg.solve(M+np.eye(M.shape[0]),V)
def predictions(z,method,coef):
 return np.array([pred_res(z,method,j,coef) for j in range(1,z['m']+1)])

def score_window(z,method,coef,role):
 if z['people'][role] is None:return None
 p0=z['people'][role][:2];pv=z['people'][role][2:];ego=z['ego'];m=z['m'];j=np.arange(1,m+1);rr=predictions(z,method,coef)
 dt=.002*j;u=p0[0]+pv[0]*dt;v=p0[1]+pv[1]*dt
 carx=ego[0]*dt;cary=ego[1]*dt+rr[:,0]/1000;theta=ego[2]*dt+rr[:,1]/1000
 co=np.cos(theta);si=np.sin(theta);dx=u-carx;dy=v-cary
 gap=nominal(co*dx+si*dy,co*dy-si*dx)
 return gap,rr

def summarize(windows,routes,coef,prior,vis):
 rows={};metrics=defaultdict(lambda:defaultdict(list));missing=Counter();labels=Counter();fp=defaultdict(lambda:Counter());tail=[];rear=[]
 for z in windows:
  key=z['key']+':'+str(z['t']//100);label=prior[key]['label'];labels[label]+=1;row=dict(label=label,n=z['m'],family=z['family'],key=key)
  for method in ('B','H','A'):
   rr=predictions(z,method,coef);row[method]=dict(pred=rr[[min(h,z['m'])-1].tolist().index(min(h,z['m'])) if False else 0] if False else rr[-1].tolist(),hit=[])
   for h in (100,200,300):
    if z['m']>=h:
     metrics[method][h].append(np.abs(rr[h-1]-z['target'][h-1]))
   for role,name in [(0,'rear'),(1,'front')]:
    s=score_window(z,method,coef,role)
    if s is None:missing[(method,name)]+=1;row[method]['hit'].append(0);continue
    gap,_=s;row[method]['hit'].append(int(np.flatnonzero(gap<=0)[0]+1) if np.any(gap<=0) else 0)
    if label=='full' and np.any(gap<=0):fp[method][name]+=1
   if label=='rear':rear.append((z,row,method))
  if label=='rear' and z['m']>=299:tail.append((z,row))
  rows[key]=row
 # pair direction at k=5 within each route family
 pair={}
 for fam in sorted({z['family'] for z in windows}):
  zz=[z for z in windows if z['family']==fam and z['t']==500]
  for z in zz:
   pass
 out={'labels':dict(labels),'missing':dict(missing),'metrics':{m:{str(h):[float(np.mean(np.vstack(a)[:,0])),float(np.mean(np.vstack(a)[:,1])),len(a)] for h,a in hs.items()} for m,hs in metrics.items()},
      'false_positive':{m:dict(v) for m,v in fp.items()},'tail':sorted([z['key']+':'+str(z['t']//100) for z,r in tail]),
      'rear_count':len([z for z in windows if prior[z['key']+':'+str(z['t']//100)]['label']=='rear'])}
 return rows,out

def main(g,stack):
 assert set(O.iterdir())=={REG}
 x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**x.BASE,actor_gate='NO-GO'))
 reg=x.read(REG);windows,routes,frames,ticks,clock,prior,vis=load_all(g,reg)
 families=sorted({z['family'] for z in windows});coef,rms,total=fit_numpy(windows,families)
 # GPU is reserved for the 64 bounded closed-form solves. No gradients or optimizer.
 for p in (R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock'):
  f=stack.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 os.environ['CUDA_VISIBLE_DEVICES']=UUID
 import torch
 for fam in families:
  for method in ('H','A'):
   M,V,r=coef[fam][method];tm=torch.as_tensor(M+np.eye(M.shape[0]),device='cuda',dtype=torch.float64);tv=torch.as_tensor(V,device='cuda',dtype=torch.float64);sol=torch.linalg.solve(tm,tv)
   assert torch.isfinite(sol).all().item();coef[fam][method]=(M,V,r)
 g.check(True)
 rows,summary=summarize(windows,routes,coef,prior,vis)
 x.write(O/'MODELS.json',{f:{m:dict(gram=coef[f][m][0].tolist(),rhs=coef[f][m][1].tolist(),rms=np.asarray(coef[f][m][2]).tolist()) for m in ('H','A')} for f in families})
 x.write(O/'CASES.json',rows);x.write(O/'RESULT.json',dict(status='COMPLETE',reg=x.sha(REG),start=x.sha(O/'START.json'),models=x.sha(O/'MODELS.json'),cases=x.sha(O/'CASES.json'),summary=summary,frames=frames,steps=ticks,windows=len(windows),clock_error=clock,solves=64,resources=g.stats(),gpu_uuid=UUID,**x.BASE,actor_gate='NO-GO',physics=0,policy_queries=0,new_layouts=0))
 print(summary)
if __name__=='__main__':run(main)
