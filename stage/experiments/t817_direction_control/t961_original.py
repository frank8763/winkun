"""Liu et al. released GST random-crowd pair. Separate author-interface check only."""
import sys,fcntl,os,time,math,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import t961_interface as gst
import t935_team as smt
import t917_learn as l
from t917_learn import guard,pilot,base,fixed,leases,read,write,end,t
HERE=Path(__file__).resolve()
CHAIN=HERE.with_name('t961_chain.sh')
DOC=base.DOC
PRIOR=fixed.RUNS/'t960_xiong'
OUT=pilot.OUT=fixed.RUNS/'t961_original'
AUTH=pilot.AUTH=DOC/'T961_GST_AUTHORIZATION.json'
ROLES=['zero','verify','measure','audit','close']
def prepare():
    assert not OUT.exists() and not AUTH.exists()
    guard()
    assert read(PRIOR/'audit/RESULT.json')['state']=='AUDIT_PASS'
    for root in (PRIOR,gst.ROOT,gst.BUILD):
        t.check_receipt(root/'LOCAL_READBACK.json')
        for f in root.rglob('START.json'):
            j=read(f);ticks=j['startticks'] if root==gst.BUILD else j['ticks']
            assert fixed.base.service.startticks(j['pid'])!=ticks
    files=[fixed.RUNS/'t961_prepare_error/LOCAL_READBACK.json',HERE,CHAIN,Path(gst.__file__),Path(gst.src.__file__),Path(l.__file__),Path(smt.__file__),
        Path(smt.team.__file__),Path(pilot.__file__),Path(leases.__file__),Path(t.__file__),
        DOC/'T961_GST_PROTOCOL.md',DOC/'T961_GST_SCOPE.md',DOC/'COMPARISON_CROWD_SOURCES_20261215.md',
        PRIOR/'LOCAL_READBACK.json',PRIOR/'audit/RESULT.json',gst.BUILD/'LOCAL_READBACK.json',
        fixed.ROOT/read(gst.BUILD/'END.json')['binary'],*sorted(f for f in gst.ROOT.rglob('*') if f.is_file())]
    d=dict(inputs={base.pin(f):fixed.sha(f) for f in files},roles=ROLES,cpus=smt.topology(),cases=list(range(16)),
            seeds=list(range(1425,1441)),cap=200,maximum=3200,actor_updates=0,max_bytes=128*2**20,
            stage_steps=0,promotion=False,commit=gst.src.COMMIT,weights=gst.src.HASH)
    leases.verify_inputs(d);guard()
    assert leases.resource_sample()[0]==set(range(8,16))
    write(AUTH,d);OUT.mkdir()
    print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)

def forbid(*a,**kw):raise RuntimeError('environment stepping forbidden')

def preview(work,d,role):
    s=gst.setup(work);out={}
    with patch.object(s.env,'step',forbid):
        for i in d['cases'][::1 if role=='zero' else -1]:
            guard();out[str(i)]=gst.first(s,i)[0]
    assert len({r['state'] for r in out.values()})==16
    if role=='verify':assert end('zero')==out
    return out

def episode(work,d,role,i):
    assert role=='measure' and d['cases'][i]==i
    guard();s=gst.setup(work)
    initial,x,u,edge=gst.first(s,i)
    assert end('verify')[str(i)]==initial
    env=s.env
    records=[];states=[];actions=[];forecasts=[];times=[];labels=[]
    write(work/'ATTEMPT.json',dict(case=i,reset=initial,cap=d['cap']))
    with (work/'steps.u8').open('xb',buffering=0) as ledger:
        for k in range(d['cap']):
            guard()
            assert env.step_counter==k and env.global_time==k*.25
            records.append(x);states.append(gst.state(env));actions.append(u.copy())
            forecasts.append(edge);times.append(env.global_time)
            ob,reward,done,info=env.step(u.copy())
            ledger.write(b'1')
            labels.append(type(info['info']).__name__)
            if done:break
            x=gst.arrays(ob);u,edge=gst.action(s,x)
    assert done and labels[-1] in ('ReachGoal','Collision','Timeout')
    states.append(gst.state(env))
    data={key:np.stack([row[key] for row in records]) for key in gst.DIMS}
    f=work/'trace.npz'
    with f.open('xb') as fp:
        np.savez_compressed(fp,states=states,actions=actions,edges=forecasts,times=times,labels=labels,**data)
    return dict(case=i,seed=initial['seed'],steps=len(labels),terminal=labels[-1],sha256=fixed.sha(f),
                last_check=times[-1],end_time=env.global_time)

def audit(work,d):
    ref=end('verify');assert end('zero')==ref
    rows=end('measure')
    assert len(rows)==16
    s=gst.setup(work);count=forecast=0
    with patch.object(s.env,'step',forbid):
        for i,row in enumerate(rows):
            guard();folder=OUT/'measure'/f'slot{i}'
            assert row==end('measure/slot'+str(i))
            assert read(folder/'START.json')['cpu']==smt.CPUS[i]
            assert read(folder/'ATTEMPT.json')==dict(case=i,reset=ref[str(i)],cap=d['cap'])
            assert row['case']==i and row['seed']==1425+i and row['sha256']==fixed.sha(folder/'trace.npz')
            n=row['steps'];count+=n
            assert 0<n<=d['cap'] and (folder/'steps.u8').read_bytes()==b'1'*n
            with np.load(folder/'trace.npz',allow_pickle=False) as f:z=dict(f)
            states=z['states'];assert states.shape==(n+1,21,9) and np.isfinite(states).all()
            assert np.array_equal(z['times'],.25*np.arange(n))
            assert row['last_check']==(n-1)*.25 and row['end_time']==n*.25
            assert hashlib.sha256(states[0].tobytes()).hexdigest()==ref[str(i)]['state']
            assert row['terminal']==z['labels'][-1] and z['actions'][0].tolist()==ref[str(i)]['first']
            gst.start(s)
            for k in range(n):
                guard()
                x={key:z[key][k] for key in gst.DIMS}
                b=states[k,0];people=states[k,1:]
                assert np.array_equal(x['robot_node'].ravel(),b[[0,1,4,5,6,7,8]].astype('f4'))
                assert np.array_equal(x['temporal_edges'].ravel(),b[2:4].astype('f4'))
                assert int(x['detected_human_num'].item())==max(1,int(x['visible_masks'].sum()))
                assert np.array_equal(x['spatial_edges'][0],np.tile(x['spatial_edges'][0,:,:2],(1,6)))
                visible=x['visible_masks'][0]
                assert (x['spatial_edges'][0,~visible]==15).all()
                # The authors may respawn a pedestrian after computing an observation.
                # Score contacts on pre-command physical centres, replay policy from actual observations.
                dist=np.linalg.norm(people[:,:2]-b[:2],axis=1)-people[:,4]-b[4]
                label=('Timeout' if .25*k>=49 else 'Collision' if np.any(dist<0) else
                       'ReachGoal' if math.dist(b[:2],b[5:7])<b[4] else None)
                assert (label is not None)==(k==n-1)
                if label:assert label==row['terminal']
                u,e=gst.action(s,x)
                assert np.array_equal(u,z['actions'][k]) and np.array_equal(e,z['edges'][k])
                forecast+=int(np.any(e[:,2:]!=np.tile(e[:,:2],(1,5))))
                if np.linalg.norm(u)>b[7]:u=u/np.linalg.norm(u)*b[7]
                np.testing.assert_allclose(states[k+1,0,:2],b[:2]+.25*u,rtol=0,atol=1.e-6)
    assert count<=d['maximum'] and forecast>0
    return dict(state='AUDIT_PASS',n=16,steps=count,modified_future_inputs=forecast,missing=0,
                stats={name:sum(r['terminal']==name for r in rows) for name in ['ReachGoal','Collision','Timeout']},
                stage_steps=0,cold_steps=0,actor_updates=0,promotion=False,rows=rows)
def run(role):
    guard()
    if role=='prepare':return prepare()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert end('audit')['state']=='AUDIT_PASS'
        files=[HERE,CHAIN,AUTH,Path(gst.__file__),DOC/'T961_GST_PROTOCOL.md',gst.ROOT/'LOCAL_READBACK.json',
               *sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(p.stat().st_size for p in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json');print('READBACK',len(files));return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return preview(work,d,role)
        if role=='audit':return audit(work,d)
        assert role=='measure'
        return smt.supervise(work,d,role,HERE)
    result=l.record(work,execute)
    print(role,'PASS',result['stats'] if role=='audit' else len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':smt.worker(sys.argv[2],int(sys.argv[3]),episode)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[1])
