from t1201r1_io import *
from t1176_cold_continued import measure,gap
import math

def gradient():
    d,s=.2,-.3
    u=(1+d)**2/4
    z=u*(1+s)-s*s
    p=1/(1+math.exp(z))
    margin=1-z+.02+math.log1p(math.exp(z))
    dz=-1-20*max(margin,0)*p-5*p*(1-p)+(1-p)
    return [dz*(1+d)/2*(1+s),dz*(u-2*s)]

def run():
    out=start('INDEPENDENT')
    fixtures();grad=gradient()
    seq,cloud,_=streams(out,'INDEPENDENT')
    pts=cloud.tolist()
    rows={}
    for name,ids,h,a in seq:
        motion=measure(h)
        g=[1000*gap(complex(x+.6*vx-.598*h[-1,53],y+.6*vy)) for x,y,vx,vy in motion]
        dist=min(math.dist(a,p) for p in pts)
        rows[name]=[ids,a,h[-1,[53,54,55,113,114,115,116,117,118]].tolist(),motion,g,dist]
    output(out,'INDEPENDENT',rows,grad)
if __name__=='__main__':run()
