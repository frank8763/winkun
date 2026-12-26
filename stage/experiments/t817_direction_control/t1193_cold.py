"""CPU scalar Hermite basis and complex lateral components."""
from t1193_sources import *
import cmath,math
def evaluate(x):
    last=x[3:6];delta=x[6:8];drive,steer=x[-2:]
    w=5*((1+drive)/2)**2;c=steer*math.radians(25)
    if c:
        R0=.6/math.tan(abs(c))
        inside=math.atan2(.6,R0-.27);outside=math.atan2(.6,R0+.27)
        l,r=(inside,outside) if c>0 else (-outside,-inside)
        gap=math.copysign(2*w*.27/R0,c)
    else:l=r=gap=0.
    target=[max(-.5235987756,min(.5235987756,z)) for z in [l,r]]
    axle=[max(-20.,min(20.,z)) for z in [w-gap,w+gap]]
    end=[.06*sum(axle),0.,.12*(axle[1]-axle[0])/.54]
    wheel=[[],[]]
    for j in range(1,101):
        t=(j-.5)/100
        def cubic(a,d,b):return a*(1-3*t*t+2*t**3)+d*t*(1-t)**2+b*t*t*(3-2*t)
        u,v,yaw=[cubic(last[i],last[i]-x[i],end[i]) for i in range(3)]
        for s,off in enumerate((.3+.27j,.3-.27j)):
            phi=cubic(delta[s],.2*x[8+s],target[s])
            speed=complex(u,v)+1j*yaw*off
            axis=cmath.rect(1.,phi);lateral=(speed/axis).imag
            term=(1j*axis*lateral).real
            assert abs(term-((-1j*axis)*(-lateral)).real)<1e-14
            wheel[s].append(term*.001)
    parts=[math.fsum(v) for v in wheel]
    halves=[math.fsum(x for v in wheel for x in v[j:j+50]) for j in (0,50)]
    return parts+halves+[math.fsum(parts)]+target+axle
def run():
    out=start('COLD5')
    a=[.21,.04,-.14,.23,.05,-.13,.12,.15,.06,-.02,.39,.43]
    b=[.21,-.04,.14,.23,-.05,.13,-.15,-.12,.02,-.06,.39,-.43]
    c=[.3,0.,0.]*2+[0.]*4+[.3,0.]
    d=[0.]*10+[-1.,0.]
    e=[.1,.1,.1]*2+[.1,.1,0.,0.,0.,0.]
    f=[.1,-.1,-.1]*2+[-.1,-.1,0.,0.,0.,0.]
    m,n,s,z,t,u=map(evaluate,[a,b,c,d,e,f])
    assert max(abs(x-y) for x,y in zip(m[:2],n[1::-1]))<1e-12
    assert max(abs(x-y) for x,y in zip(t[:2],u[1::-1]))<1e-12
    assert s[4]==z[4]==0.
    refs,values=windows(out,'COLD5')
    save(out,'COLD5',refs,[evaluate(x) for x in values],'CPU_complex')
if __name__=='__main__':run()
