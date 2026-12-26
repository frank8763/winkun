"""Generated synthetic packets only. Count all forward passes explicitly."""
from t1184_wheel import *
from t1184_cold import rolling as one
from t1184_main import rolling as two
from types import SimpleNamespace
from t1184_cold import predict as cold,update as scalar
from t1184_main import predict as main,update as vector
from t1165_compare import match
import io
def run():
    out=start('PREFLIGHT');m,lim=vehicle();w=weights()
    stat=dict(numeric=0,exact=0,max_error=0.)
    wheel_contract(m)
    for update in [scalar,vector]:
        d=SimpleNamespace(qpos=np.zeros(20),qvel=np.zeros(19),ctrl=np.zeros(11),qacc_warmstart=np.arange(19),time=0.)
        d.qpos[[3,6]]=math.sqrt(.5);d.qvel[[5,6,8]]=[5.,-11.,0.]
        row=np.zeros(120);row[CHANNELS]=[.25,-.125,2.,.4,-.6,-3.,3.]
        changes=update(d,row)
        assert changes[1]==[0,0,1,0,0,1,1]
        audit.same(d.qvel[[0,1,5,6,8]],[.125,.25,5.,-11.,9.])
        audit.same(d.qpos[[7,9]],[.2,-.3])
    for fn in (one,two):
        q=np.zeros(20);q[3]=1.;v=np.zeros(19);v[0]=.24
        assert np.allclose(fn(q,v),[.24]*4,atol=1e-12,rtol=0)
        v[5]=1.;q[7]=math.pi/2
        u=np.array(fn(q,v));assert np.allclose(u,[.30,.51,-.03,.51],atol=1e-12,rtol=0)
        v[W]=[2.,3.,4.,5.]
        assert np.array_equal(u,fn(q,v)) and np.all(abs(.12*v[W]-u-(-u))>.1)
    for k in [5,6]:
        seq=[]
        for i in range(k-5,k+1):
            row=np.zeros(120)
            row[:48]=1.;row[48]=row[51]=.18;row[50]=1.
            row[112]=1-i/9
            if i:
                row[117:119]=[.25,.02*i]
                row[CHANNELS]=[.07,.002,.01,.02,-.01,.03,-.04]
            seq.append(row.astype('f4').astype(float).tolist())
        a=[.42,-.2];a=np.array(a,dtype='f4').tolist()
        body=[b'IGNORE\n']*(k-5)
        for i,r in enumerate(seq,k-5):
            body.append((json.dumps(dict(k=i,frame=dict(packet=r,qpos='POISON'),command=dict(a=a),
               observation_hash=audit.hash_obj(seq),action_hash=audit.hash_obj(a)))+'\n').encode())
        f=io.BytesIO(b''.join(body)+b'FUTURE\n')
        h,u,_=packets(f,k);assert f.readline()==b'FUTURE\n'
        p,y=cold(h,u,w,m,lim);q,z=main(h,u,w,m,lim)
        assert p.shape==q.shape==(901-100*k,13) and y['people']==[] and y['steps']==900 and y['calls']==9
        assert y['actions'][0]==a and np.linalg.norm(p[0,:2]-p[-1,:2])>0.
        assert len(y['corrections'])==len(z['corrections'])==6
        match(y,z,stat);match(p.tolist(),q.tolist(),stat)
    finish(out,'PREFLIGHT','SYNTHETIC_OK',mujoco=mj.__version__,physics=3600,policy_queries=36,init_forward=4,
           corrections=24,array_tests=2,synthetic=4,train_packets=0,agreement=stat)
if __name__=='__main__':run()
