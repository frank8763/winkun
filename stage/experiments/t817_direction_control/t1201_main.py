"""CUDA-free independent matrix route for the same observable contract. Labels are never opened."""
from t1201_io import *
import math, numpy as np

def estimate(hist,act):
    ang=np.linspace(-.75*math.pi,.75*math.pi,48,dtype=np.float32)
    bags=[[],[]]
    for i,obs in enumerate(hist):
        aa=np.asarray(obs[:48],float); rr=6.0*aa
        for side in (-1,1):
            idx=np.flatnonzero((rr>0)&(rr<1.5)&(side*ang>0))
            if idx.size<2: continue
            p=np.c_[rr[idx[0]]*np.cos(ang[idx[0]]),rr[idx[0]]*np.sin(ang[idx[0]])]
            q=np.c_[rr[idx[-1]]*np.cos(ang[idx[-1]]),rr[idx[-1]]*np.sin(ang[idx[-1]])]
            delta=q-p; ell=float(np.linalg.norm(delta))
            if not 1.e-6<ell<=.44001: continue
            mid=(p+q)/2.; normal=np.array([-delta[1],delta[0]])/ell
            d=math.sqrt(max(0.,.22**2-(ell/2)**2))
            cands=[mid+normal*d+np.array([.48,0.]),mid-normal*d+np.array([.48,0.])]
            z=max(cands,key=lambda z:float(np.linalg.norm(z)))
            bags[int(float(z[0])<.15)].append(((i-5)*.2,float(z[0]),abs(float(z[1])),float(side)))
    vals=[]
    for b in bags:
        if len(b)<2: vals.extend([0.,.8,0.,.21,0.,0.]); continue
        ar=np.asarray(b,float); t=ar[:,0]
        # normal equations, with the same deterministic formula as CPU.
        sx=float(np.sum(t)); sy=float(np.sum(ar[:,1])); stt=float(np.sum(t*t)); sty=float(np.sum(t*ar[:,1]))
        sz=float(np.sum(ar[:,2])); szt=float(np.sum(t*ar[:,2])); n=float(len(t)); den=n*stt-sx*sx
        bx=(n*sty-sx*sy)/den; ix=(sy-bx*sx)/n
        by=(n*szt-sx*sz)/den; iy=(sz-by*sx)/n
        vals.extend([ix,iy,bx,-by,float(ar[-1,3]),n/6.])
    drive=.25*(1+float(act[0]))**2; steer=float(act[1])
    for j in range(0,12,6):
        vals[j]=float(vals[j]+.6*vals[j+2]-.20*drive)
        vals[j+1]=float(vals[j+1]-.6*vals[j+3]+.02*abs(steer))
    return vals

def run():
    out=start('MAIN'); synthetic(); lo,hi,split,cloud=schema()
    rows=read_inputs(split,lo,hi)
    action_pts=np.asarray([(x,y) for _,_,x,y in cloud],float)
    findings={}
    for r in rows:
        m=estimate(r['history'],r['action']); q=np.asarray(r['action'],float)
        d=float(np.min(np.linalg.norm(action_pts-q,axis=1)))
        findings[r['key']]=dict(metric=m+[d],support=d,source=r['source'])
    output(out,'MAIN',findings,dict(parameters=0,optimizer_steps=0,labels_decoded=0,route='matrix'))
if __name__=='__main__': run()
