"""T1297 continuation. Two pending support forms. Never rebuild the lost CPU table."""
from t1297_motion import endpoints, support, gpu, AZ, save, resource
import numpy as np,cmath,math
KEYS={'A':('D6:T1109-F0011-W0-V0','t1124_two/physical/slot4/T1109-F0011-W0-V0-B1',5,44,4409),
      'B':('N6:T1109-F0006-W1-V0-B4','t1110_natural/physical/slot14/T1109-F0006-W1-V0-B4',7,22,2957)}
def pending(out,role,src):
    cold=role=='SUPPORT'
    files,arms,z=endpoints('FORECAST' if cold else 'MAIN_FORECAST')
    resource(out)
    assert all(m==17-src['tasks'][n][0] for n,(o,m) in arms.items())
    forms={};arr={}
    if not cold:
        table,centres=gpu(np.stack([q[:,:7] for q in z],1))
        assert table.shape==(6774,2,48,5) and np.isfinite(table).all()
        assert (table[:,:,:,3]<=table[:,:,:,4]+1e-12).all()
    for k,(pair,tail,beat,j,o) in KEYS.items():
        n=src['pairs'][pair][1] if cold else '6|stage/runs/t817_direction_control/'+tail
        assert n.endswith('/'+tail) and arms[n]==[o,11]
        i=o+beat-2
        if cold:
            pts=[]
            for q in z:
                x,y,h,u,v=map(float,q[i,:5])
                p=(complex(u-x,v-y)*cmath.exp(-1j*h)-.48)*cmath.exp(-1j*AZ[j])
                pts.append([p.real,p.imag])
            f=support(np.array(pts),True)
        else:
            f=support(centres[i,:,0,j],False)
            assert abs(f['form'][0]-table[i,0,j,0])<1e-9
        forms[k]=dict(name=n,index=i,beat=beat,beam=j,**f)
    resource(out)
    if not cold:arr=save(out,role+'_CONE',table)
    return dict(data=dict(arms=arms,support=forms),arrays=arr,inputs=files,labels_read=False,
                dense_rows=0 if cold else 6774,endpoint_rows=6774)
def world_gap(z,i,j):
    # World-space point-to-segment distance, no reading of the primary table.
    points=[tuple(map(float,w[i,:7])) for w in z]
    drift=max(math.dist(points[0][:2],w[:2]) for w in points[1:])
    g=[[],[]]
    for x,y,h,x0,y0,x1,y1 in points:
        ox,oy=x+.48*math.cos(h),y+.48*math.sin(h)
        c,s=math.cos(h+AZ[j]),math.sin(h+AZ[j])
        for a,(u,v) in enumerate(((x0,y0),(x1,y1))):
            t=min(6.,max(0.,(u-ox)*c+(v-oy)*s))
            g[a].append(math.dist((u,v),(ox+t*c,oy+t*s))-.22)
    return [w+[w[0]-drift,max(w)] for w in g]
