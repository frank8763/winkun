"""Deterministic, nonphysical fixtures. No Stage trajectory reader."""
import numpy as np
from t1156_io import x,run,O,get,arrays,write,check,BASE
def fixtures(g,stack):
    assert {p.name for p in O.iterdir()}=={'REGISTRATION.json'}
    reg=get('REGISTRATION')
    write('INPUT_START',dict(reg=x.sha(O/'REGISTRATION.json'),**x.identity(),**BASE))
    rng=np.random.default_rng(reg['seed'])
    # Distractor channels deliberately have incompatible values and units.
    h=rng.uniform(-.9,.9,(32,6,120));h[:,:,:48]=1.
    h[:,:,53]=rng.uniform(.04,.4,(32,6));h[:,:,54]=rng.uniform(-.04,.04,(32,6))
    h[:,:,55]=rng.uniform(-.1,.1,(32,6));h[:,:,117]=rng.uniform(.09,.75,(32,6))
    h[:,:,118]=rng.uniform(-.8,.8,(32,6))
    for i in range(32):
        for k in range(6):
            if i!=3 and (i!=1 or k==5):h[i,k,[0,2]]=(1.03-.034*k+.001*i)/6
            if i not in (2,3):h[i,k,[30,32]]=(.91-.027*k+.002*i)/6
            if i==4 and k==2:h[i,k,:48]=h[i,k,:48][::-1].copy()
    act=rng.uniform([.08,-.96],[.76,.96],size=(288,2))
    fam=np.repeat(np.arange(32),9)
    # Identical actions at two arms exercise predicted ties without obscuring true ties.
    act[8]=act[7]
    inp=arrays('PACKETS',dict(history=h,actions=act,family=fam,arm=np.tile(np.arange(9),32)))
    lengths=[1,99,100,101,199,200,201,299,300,301]
    n=np.array([lengths[i%10] for i in range(288)])
    who=np.arange(288)%3 # 0 timeout, 1 front, 2 rear
    prior=np.column_stack([np.arange(288)%13==0,np.arange(288)%17==0])
    gap=np.full((288,300,2),.071);gap[:,0,:]=.05
    pose=np.zeros((288,301,3));truth=np.zeros((288,300,2));t=np.arange(301)/500
    for i,(a,b) in enumerate(act):
        check(g)
        u,v,z=h[fam[i],-1,53:56];s=h[fam[i],-1,118]
        yaw=(-1)**i*(np.pi-.002) if i<36 else rng.uniform(-np.pi,np.pi)
        xy=rng.uniform(-3,3,2)
        # The closed-form world curve is a fixture, not a simulated rollout.
        yerr=(.015*b+.003*s)*t*t+.006*a*a*b*t**3
        turn=(.19*b-.04*s)*t*t+.017*a*a*s*t
        dx=u*t+.015*a*t*t;dy=v*t+yerr
        pose[i,:,0]=xy[0]+np.cos(yaw)*dx-np.sin(yaw)*dy
        pose[i,:,1]=xy[1]+np.sin(yaw)*dx+np.cos(yaw)*dy
        pose[i,:,2]=(yaw+2*z*t+turn+np.pi)%(2*np.pi)-np.pi
        truth[i]=np.stack([yerr[1:],turn[1:]],1)*1000
        if i%4==0:gap[i,98:,0]=.049
        if i%5==0:gap[i,196:,1]=.049
        if who[i] and n[i]<=300:gap[i,n[i]-1,who[i]-1]=0.
    assert np.any(np.abs(np.diff(pose[:,:,2],axis=1))>6)
    # Toxic padding after the final legal motion target must not enter a fit.
    for i in range(288):
        last=min(n[i]-int(who[i]>0),300)
        pose[i,last+1:]=[777.,-333.,2.];truth[i,last:]=0.
    lab=arrays('LABELS',dict(pose=pose,oracle=truth,raw_n=n,who=who,prior=prior,gap=gap))
    write('INPUTS',dict(reg=x.sha(O/'REGISTRATION.json'),start=x.sha(O/'INPUT_START.json'),
        packets=inp,labels=lab,rows=288,resources=g.stats(),**x.identity(),**BASE))
    print('SYNTHETIC',inp,lab)
if __name__=='__main__':run(fixtures)
