"""Produce two physically aligned, analytic synthetic streams, with no external input port."""
import numpy as np
from t1157_io import x,O,run,check,get,write,digest,arrays,BASE
def rays(g,stack):
    assert [p.name for p in O.iterdir()]==['REGISTRATION.json']
    write('INPUT_START',dict(reg=digest('REGISTRATION'),**x.identity(),**BASE))
    spec=get('REGISTRATION')['spec']
    theta=np.linspace(-.75*np.pi,.75*np.pi,48,dtype=np.float32).astype(float)
    beam=np.stack([np.cos(theta),np.sin(theta)],1)
    hist=np.zeros((36,6,120),'f4');hist[:,:,:48]=1
    world=np.zeros((36,2,300,2));caps=np.zeros(36,dtype=int);at0=np.zeros((36,2))
    j=np.arange(1,301);past=np.arange(-500,1,100)
    for k,(_,front,rear,future,cap,blind) in enumerate(spec):
        check(g)
        for b,m in enumerate([1,-1]):
            i=2*k+b;hist[i,:,54]=m*.25;caps[i]=cap
            for r,(h,q,px) in enumerate([(front,-1,300),(rear,1,-200)]):
                d=(2*h-1)/4-q/2 if h else 120.25
                closing=.5 if h else -.04
                yy=m*q*(525+d-closing*past)
                at0[i,r]=abs(yy[-1])-525
                for t,y in enumerate(yy):
                    if blind==r+1 and t<5:continue
                    ctr=np.array([px-480,y]);along=beam@ctr
                    disc=along**2-ctr@ctr+220**2
                    ok=(disc>=0)&(along>0)
                    roots=along[ok]-np.sqrt(disc[ok])
                    assert len(roots)>=2 and (roots>0).all() and (roots<1500).all()
                    hist[i,t,:48][ok]=np.minimum(hist[i,t,:48][ok],roots/6000.)
                rate=(2*h-1)/(2*(2*future-1)) if r==1 and h else closing
                world[i,r,:,0]=px*.001
                world[i,r,:,1]=(m*.5*j+m*q*(525+d-rate*j))*.001
    h=arrays('OBS',history=hist,clock=np.tile(past,(36,1)))
    label=arrays('FUTURE',world=world,cap=caps,initial_mm=at0)
    desc=dict(producer='T1157',schema='synthetic-crossing-v1',partition='SYNTHETIC_ONLY',
              clock_us=2000,observation='OBS.npz',sha256=h)
    write('INPUTS',dict(reg=digest('REGISTRATION'),start=digest('INPUT_START'),obs=desc,future=label,
          resources=g.stats(),**BASE,**x.identity()))
    print('streams',h,label)
if __name__=='__main__':run(rays)
