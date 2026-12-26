"""Independent complex-plane fifth-beat audit. All time limits are observation masks."""
from t1191_inputs import *
from t1189_independent import path
import gzip,cmath,math

def dot(u,v):return float((u.conjugate()*v).real)
def audit(a,b):
    err=np.max(abs(np.asarray(a)-np.asarray(b)))
    assert err<=1e-9,(err,a,b)
    return float(err)

def measure(q,p,goal,pred,reward,ends):
    home,z,axis,d,v,turn,w,s,_=path(q)
    frame,y,other,f,u,arc,t,h,_=path(p[:len(q)])
    assert max(abs(d))<.02 and max(abs(f))<.02
    g=(complex(*goal)-complex(*q[0,:2]))*home
    gp=(pred-complex(*p[0,:2]))*frame
    r=g-z;b=gp-y
    secant=(r+b)/(abs(r)+abs(b))
    # Rear left and right roll, then left and right negative slip.
    wheel=np.column_stack((t[:,2:]-w[:,2:],s[:,2:]-h[:,2:]))
    angular=wheel*np.array([-1,1,-1,1])/.54
    err=audit(angular.sum(1),arc-turn)
    err=max(err,audit(.5*wheel.sum(1),(u-v).real))
    memory=np.vstack((np.zeros(4),np.cumsum(angular,axis=0)))[:-1]
    heading=memory.sum(1)
    err=max(err,audit(heading,np.angle(other[:-1]/axis[:-1])))
    # Analytic integral of the derivative of exp(i angle), applied to the mean local step.
    coeff=1j*axis[:-1]*np.exp(.5j*heading)*np.sinc(heading/(2*np.pi))*(u+v)*.5
    yaw=memory*coeff[:,None]
    mid=.5*(axis[:-1]+other[:-1])
    piece=np.column_stack((.5*wheel*mid[:,None],1j*mid*(u-v).imag,yaw))
    err=max(err,audit(yaw.sum(1),.5*(other[:-1]-axis[:-1])*(u+v)),audit(piece.sum(1),f-d))
    vals=[]
    for a,k in ends:
        if k<=a:vals.append([]);continue
        ep=secant[k]
        terms=[80*math.fsum((c*ep.conjugate()).real) for c in piece[a:k].T]
        real=math.fsum(reward[a:k])
        est=math.fsum(80*(abs(b[i])-abs(b[i+1])) for i in range(a,k))
        terms.extend((80*dot(ep-secant[a],y[a]-z[a]),80*dot(secant[a]-ep,gp-g),80*(abs(r[a])-abs(r[k]))-real))
        err=max(err,audit(math.fsum(terms),est-real))
        vals.append(terms+[est,real])
    return vals,err

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    ns,bank,info,files,cards,score,hist,geo,old=read(out,'INDEPENDENT')
    partner={}
    for k,pair in hist['pairs'].items():
        i,j=pair['arms'];partner[i]=j;partner[j]=i
    lines=0;decoded=0;worst=0.;arms={}
    for i,n in enumerate(ns):
        if i%64==0:health()
        with gzip.open(files[n]) as fh:
            seq=[]
            for step,line in enumerate(fh,1):
                if step<600:continue
                row=json.loads(line)
                assert row['step']==step
                seq.append(row)
        lines+=step;decoded+=len(seq)
        z=seq[-1]
        tag={'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[z['contact'][0]] if z['contact'] else 'none'
        a=hist['arms'][n];ref=a['version'][1]
        T=step-600;L=info[n]['stop']-100
        assert T==geo[n]['steps']==a['T']-100 and 0<T<=300 and 0<L<=300
        assert tag==a['event'] and ref['L']==L+100 and z['status']!='running'
        assert len(seq)==T+1 and all(x['status']=='running' for x in seq[:-1])
        c=min(T,hist['arms'][partner[n]]['T']-100)
        intervals=[(0,min(T,100)),(100,T),(0,c),(c,T)]+[(j,min(T,j+50)) for j in range(0,300,50)]
        real=np.array([x['qpos'][:13] for x in seq])
        gains=[x['terms'][0] for x in seq[1:]]
        truth=math.fsum(gains)
        collision=math.fsum(x['terms'][5] for x in seq[1:])
        assert collision==(-12. if tag!='none' else 0.)
        raw=bank[i];a0,b0,c0,d0=raw[0,3:7]
        yaw=math.atan2(2*(a0*d0+b0*c0),1-2*(c0*c0+d0*d0))
        pred=complex(*raw[0,:2])+cmath.rect(1.,yaw)*complex(*info[n]['goal'])
        goal=cards[n.split('-B')[0]]['goal']
        vals,err=measure(real,raw[100:],goal,pred,gains,intervals)
        worst=max(worst,err)
        for j,x in enumerate(vals[:2]):
            ref87=geo[n]['motion'][0][j]
            assert bool(x)==bool(ref87)
            if x:
                equivalent=[x[12],x[12]-x[13],sum(x[:4]),x[4],sum(x[5:9]),*x[9:12]]
                worst=max(worst,audit(equivalent,ref87[:8]))
        distance=[abs(pred-complex(*y)) for y in raw[:,:2]]
        steps=[80*(a-b) for a,b in zip(distance,distance[1:])]
        H=math.fsum(steps[:100]);P=math.fsum(steps[100:100+L]);K0=math.fsum(steps[100:100+T])
        D=math.fsum(steps[100+min(T,L):100+max(T,L)])*(1 if L>=T else -1)
        worst=max(worst,audit([H,P,K0],ref['gains'][:3]),audit([H,H+P,truth,D],
            [info[n]['first'],info[n]['progress'],a['actual'][1],P-K0]))
        for subset in (vals[:2],vals[2:4],vals[4:]):
            worst=max(worst,audit([math.fsum(x[k] for x in subset if x) for k in (12,13)],[K0,truth]))
        arms[n]=dict(steps=[T,L,c],event=tag,parts=vals,
            totals=[H,a['actual'][0],truth,K0,P,D,collision,info[n]['collision']])
    assert lines==482808 and decoded==140180
    pairs={}
    for k,u in hist['pairs'].items():
        low,high=u['arms'];x,y=arms[low],arms[high]
        h,h0,c,k0,p,d,hit,warning=[b-a for a,b in zip(x['totals'],y['totals'])]
        r=score[k];v=r[1]
        assert r[0]==[low,high] and x['steps'][2]==y['steps'][2]
        H=h-h0;K=k0-c;Cerr=p-c;O=(v[7]-v[6])-(v[0]-v[3])
        outv=[v[0],v[7],H,Cerr,O,K,d,c,hit,warning,v[8]]
        orig=u['version'][1]
        worst=max(worst,audit(outv[:5],old[k][0]),audit(outv[:8],orig[:6]+orig[8:]),
                  audit([hit,warning,H+Cerr+O,K+d],[r[4][5],r[2][5],v[7]-v[0],Cerr]))
        pairs[k]=dict(arms=[low,high],values=outv)
    mix={}
    for k,p in hist['inter'].items():
        z=[b-a for a,b in zip(pairs[k+':01']['values'],pairs[k+':23']['values'])]
        worst=max(worst,audit(z[:8],p[1][:6]+p[1][8:]))
        mix[k]=z
    finish(out,'INDEPENDENT','COMPLEX_RETURN_AUDIT',read_main=False,
        findings=dict(arms=arms,pairs=pairs,inter=mix,log_rows=lines,decoded=decoded,closure=worst))
if __name__=='__main__':run()
