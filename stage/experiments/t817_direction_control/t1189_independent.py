"""Independent complex-plane calculation with direct wheel-center projections."""
from t1189_boundary import *
import gzip,cmath,math
def crosscheck(x):
    err=float(np.max(np.abs(x)))
    assert err<=1e-9,err
    return err
def xy(z):return z[:,0]+1j*z[:,1]
def path(q):
    a,b,c,d=q[:,3:7].T
    heading=np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d))
    initial=cmath.rect(1.,-float(heading[0]))
    z=(xy(q)-xy(q)[0])*initial
    axis=np.exp(1j*(heading-heading[0]))
    move=np.diff(z);local=move/axis[:-1]
    alpha=np.angle(axis[1:]/axis[:-1])
    turn=np.diff(q[:,[8,10,11,12]],axis=0)
    assert abs(turn).max()<math.pi
    travel=.12*np.angle(np.exp(1j*turn))
    wheels=[]
    for offset,col in zip([.3+.27j,.3-.27j,-.3+.27j,-.3-.27j],[7,9,None,None]):
        v=local+1j*offset*alpha
        if col is not None:v=v*np.exp(-1j*q[:-1,col])
        wheels.append(v.real)
    u=np.stack(wheels,1)
    return initial,z,axis,move,local,alpha,travel,travel-u,u
def check_and_measure(real,pred):
    init,z,a,d,l,aw,ar,aslip,au=real
    _,p,b,f,m,bw,br,bslip,bu=pred
    loc=l-m;world=(d-f)/a[:-1];pose=f/a[:-1]-m
    w=ar-br;s=aslip-bslip;u=au-bu
    dx=(w[:,2]+w[:,3])/2;ds=-(s[:,2]+s[:,3])/2
    dyaw=(w[:,3]-w[:,2])/.54;syaw=(s[:,2]-s[:,3])/.54
    checks=[crosscheck(loc-world-pose),crosscheck(u-w+s),crosscheck(dx+ds-loc.real),
            crosscheck(dyaw+syaw-aw+bw),crosscheck(np.cumsum(aw-bw)-np.angle(a[1:]/b[1:]))]
    def means(t):
        return np.stack([t[:,ij].mean(1) for ij in ([0,2],[1,3],[0,1],[2,3])],1)
    table=np.column_stack([loc.real,loc.imag,world.real,world.imag,pose.real,pose.imag,aw-bw,aw-bw,
        w,s,u,means(w),means(s),means(u),dx,ds,dyaw,syaw,(d-f).real,(d-f).imag,u[:,:2]-u[:,2:]])
    assert table.shape==(len(d),40)
    return table,checks
def attribution(real,pred,t,ga,gp,true_gain):
    inv,z,a,d,l,*_=real
    _,p,b,f,m,*_=pred
    va=ga-z[-1];vp=gp-p[-1]
    u=(va+vp)/(abs(va)+abs(vp))
    v=np.column_stack([a[:-1]*t[:,32],a[:-1]*t[:,33],1j*a[:-1]*t[:,1],(a[:-1]-b[:-1])*m])
    crosscheck(v.sum(1)-(d-f))
    terms=-80*(v*u.conjugate()).real
    parts=[math.fsum(values) for slit in [terms[:50],terms[50:]] for values in slit.T]
    parts.extend([80*(abs(gp)-abs(ga)+((ga-gp)*u.conjugate()).real),80*(abs(ga)-abs(va))-true_gain])
    assert abs(sum(parts)-(80*(abs(gp)-abs(vp))-true_gain))<1e-9
    return parts
def run():
    out=start('INDEPENDENT');assert not (out/'MAIN_START.json').exists()
    pp,meta,ns,members,original,prior,cards,files=inputs(out,'INDEPENDENT')
    bank={'5':{},'6':{}};pieces={};lines=decoded=0;worst=np.zeros(5)
    for i,n in enumerate(ns):
        if i%64==0:health()
        data=[]
        with gzip.open(files[n]) as fp:
            for j,line in enumerate(fp,1):
                if not 500<=j<=700:continue
                x=json.loads(line);assert x['step']==j
                data.append(x)
        lines+=j;decoded+=len(data)
        assert j-500==original['arms'][n]['T'] and j>600
        q=np.array([row['qpos'][:13] for row in data])
        for k,offset in [('5',0),('6',100)]:
            sel=q[offset:offset+101]
            actual=path(sel);forecast=path(pp[k][i,:len(sel)])
            t,err=check_and_measure(actual,forecast)
            worst=np.maximum(worst,err);bank[k][n]=t
            if k=='5':
                card=cards[n.split('-B')[0]]
                ga=(complex(*card['goal'])-complex(*q[0,:2]))*actual[0]
                gp=complex(*meta[k][n]['goal'])
                gain=math.fsum(d['terms'][0] for d in data[1:101])
                pieces[n]=attribution(actual,forecast,t,ga,gp,gain)
    assert lines==482808 and decoded==114297
    results={};qs={};mx=0.
    for k in bank:
        results[k]={}
        for kind,unit in members.items():
            rows={}
            for name,keys in unit.items():
                m=min(len(bank[k][n]) for n in keys)
                coef={1:[1],2:[-1,1],4:[1,-1,-1,1]}[len(keys)]
                v=sum(c*bank[k][n][:m] for c,n in zip(coef,keys))
                def split(l,r):
                    if r<=l:return []
                    part=np.sum(v[l:r],axis=0)
                    part[7]=math.fsum(v[:r,6])
                    return part.tolist()
                a=min(50,m)
                rows[name]=[m,split(0,a),split(a,m),split(0,m)]
                old=prior[k][kind][name]
                assert old[0]==m
                mx=max(mx,crosscheck(np.array(rows[name][3])[[36,37,7]]-old[1][:3]))
                if k=='5' and kind=='pairs':
                    v0=original['pairs'][name]['version'][1]
                    terms=[b-a for a,b in zip(pieces[keys[0]],pieces[keys[1]])]
                    assert abs(sum(terms)-v0[2])<=1e-9 and abs(sum(v0[2:5])-v0[1]+v0[0])<=1e-9
                    qs[name]=[v0[:5],terms]
            results[k][kind]=rows
    finish(out,'INDEPENDENT','CPU_COMPLEX_AUDIT',read_main=False,physics=0,policy_queries=0,
           findings=dict(lines=lines,decoded=decoded,records=results,arms_Q=pieces,pair_Q=qs,
                         identity_max=worst.tolist(),endpoint_max=mx))
if __name__=='__main__':run()
