"""Independently factor out yaw and reconstruct both tilted cylinder axes."""
from t1205_r2_inputs import *
def euler(q,model):
    w,x,y,z=q[:,:,3:7].transpose(2,0,1)
    heading=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(2*(w*y-x*z))
    a,b=np.cos(roll),np.sin(roll)
    c,d=np.cos(pitch),np.sin(pitch)
    rel=q[:,:,:2]-q[:,:1,:2]
    out=[np.cos(heading[:,:1])*rel[:,:,1]-np.sin(heading[:,:1])*rel[:,:,0],
         np.unwrap(heading,axis=1)-heading[:,:1]]
    for j,side in enumerate((1,-1)):
        # Ry(pitch) Rx(roll) for the hub, then for the inclined axis.
        hx=-.30*c+d*(side*.27*b-.12*a)
        hy=side*.27*a+.12*b
        g,h,_,_=model['geom_quat'][29+2*j]
        angle=2*np.arctan2(h,g)
        spin=q[:,:,11+j]
        tx=np.cos(angle)*np.sin(spin);ty=-np.sin(angle);tz=np.cos(angle)*np.cos(spin)
        nx=c*tx+d*(b*ty+a*tz);ny=a*ty-b*tz;nz=c*(b*ty+a*tz)-d*tx
        out.extend([hx,hy,np.arctan2(nx,-ny),np.arctan2(nz,np.hypot(nx,ny))])
    return np.stack(out,axis=2)*1000

def run():
    role=os.environ['STAGE_ROLE'];out=start(role)
    cold,main=[load(out/(name+'.json')) for name in ('COLD_BASE','MAIN_BASE')]
    assert cold['wall_ns']<load(out/'MAIN_BASE_START.json')['wall_ns']
    assert all(not r['read_other'] and not r['labels_read'] for r in (cold,main))
    assert cold['rows']==main['rows'] and len(cold['rows'])==648 and cold['columns']==main['columns']==cols
    pins={k:v for r in [cold,main] for k,v in r['arrays'].items()};verify(pins)
    assert len(pins)==6
    if role=='CHECK_BASE':
        errors={}
        for tag,shape in [('pose',(648,301,13)),('channels',(648,301,10)),('features',(648,73))]:
            x,y=[arr(out,t,tag) for t in ('COLD_BASE','MAIN_BASE')]
            assert x.shape==y.shape==shape and x.dtype==y.dtype==np.float64
            errors[tag]=float(abs(x-y).max())
            assert errors[tag]<=1e-9,(tag,errors[tag])
        finish(out,role,'SEALED',snapshot=pins,errors=errors,labels_read=False)
    elif role=='INDEPENDENT':
        assert load(out/'CHECK_BASE.json')['snapshot']==pins
        diffs={}
        for t in ('COLD_BASE','MAIN_BASE'):
            q=arr(out,t,'pose');ref=euler(q,load(MODEL))
            err=abs(ref-arr(out,t,'channels')).max((0,1))
            assert err.max()<=1e-9 and np.max(abs(ref[:,0,:2]))<1e-9
            diffs[t]=err.tolist()
        finish(out,role,'RECONSTRUCTED',max_by_column=diffs,labels_read=False)
    else:
        assert role=='RESULT'
        check=load(out/'CHECK_BASE.json');audit=load(out/'INDEPENDENT.json')
        assert check['snapshot']==pins and audit['status']=='RECONSTRUCTED'
        counts={s:cold[s]+main[s] for s in ['physics','policy_queries','init_forward','observable_updates','wheel_updates']}
        assert list(counts.values())==[1166400,11664,1296,7776,1296]
        finish(out,role,'BASELINE_SEALED',**counts,arms=648,features=73,columns=cols,
              max_abs=check['errors'],third_max=max(max(v) for v in audit['max_by_column'].values()),
              history_count=cold['histories'],labels_read=False,training_authorized=False,
              trace_hashes=pins,geometry_scored=False)
if __name__=='__main__':run()
