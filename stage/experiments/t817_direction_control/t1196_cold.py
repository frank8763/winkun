"""Independent CPU. Rotate into each step's scanner frame and integrate the seven terms."""
from t1196_sources import *
def phase(q):
    w,x,y,z=q[3:7]
    return cmath.rect(1,math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))
def run():
    out=start('COLD5')
    ns,blocks,meta,obs,q,e,ref=inputs(out,'COLD5')
    rays=np.exp(-1j*np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float))
    for i,n in enumerate(ns):
        if i%48==0:health()
        m=meta[n];r=obs[n];s=q[i]
        rot=phase(s[0]);origin=complex(*s[0,:2]);goal=complex(*r['goal'])
        people=[(complex(x,y),complex(v,w)) for x,y,v,w in r['people']]
        offset=pos=0j
        prev=np.array(r['previous'],dtype='f4')
        parts=[[] for _ in range(4)]
        for j in range(1,m['L']+1):
            offset+=phase(s[j-1])*e[i,j-1]
            new=(complex(*s[j,:2])-origin-offset)*rot.conjugate()
            assert abs(new-pos)<.02 and abs(goal-new)>.35
            pos=new;body=rot*phase(s[j]).conjugate()
            nearest=6.
            for center,velocity in people:
                sensor=(center+velocity*(j/500)-pos)*body-.48
                if abs(sensor)>.501:continue
                projections=sensor*rays
                valid=(projections.real>0)&(np.abs(projections.imag)<=.22)
                point=projections[valid]
                t=point.real-np.sqrt(.22**2-point.imag**2)
                nearest=min(nearest,min(t[t>0],default=6.))
            b=(j-1)//100
            u=np.asarray(r['actions'][b],dtype='f4')
            smooth=float(np.square(u-prev).sum());prev=u
            stopped=((1+float(u[0]))*.5)**2<.04 and j!=m['step']
            parts[b].append([-.005*abs(goal-new),-.005,0.,-.25*max(0.,1-nearest/.28)**2,
                -.005*smooth,0.,-.02 if stopped else 0.])
        assert abs(80*(abs(goal)-abs(goal-pos))-m['P'])<=1e-9
        seg=[[math.fsum(x[k] for x in batch) for k in range(7)] for batch in parts]
        full=[math.fsum(v) for v in zip(*seg)]
        P,_,A,R0,_,B1=ref[n]['terms']
        B2=-12. if m['step'] else 0.
        R1=math.fsum(full)
        scores=[math.fsum([P,A,a,b]) for b in (B1,B2) for a in (R0,R1)]
        assert abs(scores[0]-ref[n]['scores'][3])<=1e-9
        m.update(segment=seg,parts=full,terms=[P,A,R0,R1,B1,B2],scores=scores)
    def sub(a,b):return [float(y-x) for x,y in zip(a,b,strict=True)]
    pairs={};inter={}
    for k,arms in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            x,y=[meta[arms[t]] for t in (i,j)]
            pairs[k+':'+str(i)+str(j)]=sub(x['terms']+x['scores']+x['parts'],y['terms']+y['scores']+y['parts'])
        inter[k]=sub(pairs[k+':01'],pairs[k+':23'])
    save(out,'COLD5',meta,pairs,inter,'CPU complex, scalar clock, float32 control differences')
if __name__=='__main__':run()
