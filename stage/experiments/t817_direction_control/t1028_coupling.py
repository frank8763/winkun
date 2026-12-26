"""T1028. Read H archives and separate drive, differential, wheel rotation and translation."""
from pathlib import Path
import os,sys,math,fcntl,io,traceback,shutil
import numpy as np
from t1026_early import s,workers,guard,write,read,R,D,E,ROOT,base,fixed,t,IdleGPU
from t990_confirm import _unpack,_receipt,_retired,_ledger
from t988_pairs import load
HERE=Path(__file__).resolve();H=R/'t1027_intervention';OUT=R/'t1028_coupling';AUTH=D/'T1028_COUPLING_AUTHORIZATION.json'
s.pilot.OUT=OUT;s.pilot.AUTH=AUTH
V=ROOT/'stage/runtime/mk-mini/training';F=V/'e2e_phase10_lidar_v7_curriculum';B=V/'e2e_phase10_lidar_v1'
MAP=R/'memory_weighted_fork/center_gap_drive_hold_mapping_repair/MAPPING.json'
ARMS=['center','early','left_minus','left_plus','joint_minus','joint_plus']
def comp(z,g,cold):
    u,v=map(float,z['actions'][4]);steer=v*math.radians(25)
    m=5*((u+1)*.5)**2
    if cold:
        torque=m*.54/.60*math.tan(steer)
        left,right=m-torque,m+torque
    else:
        from training.e2e_phase10_lidar_v7_curriculum.stage9_runtime_fullplant_fix_v5_2 import rear_differential
        left,right=rear_differential(steer,m)
    assert max(abs(left),abs(right))<=20 and abs(m-(left+right)/2)<1e-12
    seg=g[400:501];roll=seg[-1,11:13]-seg[0,11:13]
    if cold:
        path=math.fsum(math.dist(x[:2],y[:2]) for x,y in zip(seg,seg[1:]))
        rate=math.fsum((y[j]-x[j]) for x,y in zip(seg,seg[1:]) for j in [11,12])/.4
        tv=math.fsum(abs(y[j]-x[j]) for x,y in zip(seg,seg[1:]) for j in (7,9))*.5
    else:
        path=np.linalg.norm(np.diff(seg[:,:2],axis=0),axis=1).sum()
        rate=roll.mean()/.2;tv=np.abs(np.diff(seg[:,[7,9]],axis=0)).sum()/2
    return [float(x) for x in (u,v,m,(right+left)/2,right-left,rate,roll[1]/.2-roll[0]/.2,tv,1000*(seg[-1,0]-seg[0,0]),1000*(seg[-1,1]-seg[0,1]),1000*path,1000*(g[600,0]-g[500,0]),z['actions'][5,0],z['actions'][5,1])]
def unit(work,d,role,slot):
    sys.path.insert(0,str(V.parent));cold=role=='cold'
    raw={(r['key'],r['arm']):r for r in read(H/'score/RESULT.json')['rows']};table=[]
    for j in range(slot,80,16):
        k=f'L{j:02d}';cur=[]
        for name in ARMS:
            guard();r=raw[k,name];p=ROOT/r['source'];assert p.is_relative_to(H)
            if cold:
                h=read(p/'DONE.json')
                assert fixed.sha(p/'trace.npz')==h['hashes']['trace.npz']
                with np.load(p/'trace.npz',allow_pickle=False) as src:z=dict(src)
                g=np.load(io.BytesIO(_unpack(p,h,'geometry.npy',240)),allow_pickle=False)
            else:z,_,g=load(p)
            if name=='center':pre=g[:401];x=z['states'][:5]
            assert np.array_equal(g[:401],pre) and np.array_equal(x,z['states'][:5])
            cur.append(comp(z,g,cold))
        table.append(dict(i=j,arms=cur))
    return table
def synth():
    assert read(MAP)['parameters']['max_wheel']==5.
    assert abs(float(np.load(B/'assets/phase10_original_scene_state.npz')['max_steer'][0])-math.radians(25))<1e-14
    import mujoco as mj
    m=mj.MjModel.from_binary_path(str(B/'assets/phase10_original_scene.mjb'))
    assert [m.joint(i).name for i in (1,3,5,6)]==['left_front_steer_joint','right_front_steer_joint','left_rear_wheel_joint','right_rear_wheel_joint']
    assert [int(m.jnt_qposadr[j]) for j in (1,3,5,6)]==[7,9,11,12]
    return dict(version=mj.__version__,steps=0,arm_count=6,columns=[7,9,11,12])
def register():
    assert not OUT.exists() and not AUTH.exists() and workers._resources()[0]==workers.CORES
    assert shutil.disk_usage(R).free>41*2**30
    seal=R/'t1027_evidence/LOCAL_READBACK.json';assert fixed.sha(seal)=='240c5a647dceea39f303bc9f1dc39d1ac51c53e3f11eb043aa87f0e4ef6a7c6c'
    t.check_receipt(seal)
    doc=D/'T1027_INTERVENTION_AUTHORIZATION.json'
    h=read(doc);assert _retired(h['service_pid'],h['service_ticks'])
    assert _receipt(H,doc,guard)['sha256']=='c09ebe2e48a16148759fcab648ecd76fb15a432f585378ae3c41b1be4f476efa'
    paths=[HERE,MAP,seal,doc,H/'score/RESULT.json',H/'LOCAL_READBACK.json',D/'T1028_COUPLING_PROTOCOL.md',D/'T1028_COUPLING_SOURCES.md',
           B/'assets/phase10_original_scene.mjb',B/'assets/phase10_original_scene_state.npz',B/'phase10_scene_e2e_env.py',
           *[F/(f+'.py') for f in ['phase10_strict_mujoco_env','phase10_stage1a_dense_env','stage9_runtime_fullplant_fix_v5_2','stage8_full_plant_patch']],
           *[E/(f+'.py') for f in ['t988_workers','t1026_early','t990_confirm','t988_pairs','t1006_readback']],E/'t1028_chain.sh']
    pid=int(os.environ['STAGE_SERVICE_PID'])
    d=dict(inputs={base.pin(f):fixed.sha(f) for f in paths},service_pid=pid,service_ticks=fixed.base.service.startticks(pid),synthetic=synth(),
            max_bytes=24*2**20,wall=1200,physics=0,actor_updates=0,roots=80,episodes=480)
    s.leases.verify_inputs(d);write(AUTH,d);OUT.mkdir()
def audit():
    def get(role):
        rows=sorted([r for i in range(16) for r in s.end(f'{role}/slot{i}')],key=lambda r:r['i'])
        assert [r['i'] for r in rows]==list(range(80))
        return np.array([r['arms'] for r in rows])
    a=get('extract');b=get('cold');assert a.shape==(80,6,14)
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
    gpu=IdleGPU();groups=[]
    if gpu.meta['enabled']:
        import torch
        x=torch.tensor(b,device='cuda')
    for j in range(2,6):
        guard();k=int(j>=4);v=a[:,j]-a[:,k]
        assert abs(v[:,[0,2,3]]).max()<1e-10
        if gpu.meta['enabled']:
            gpu.check()
            np.testing.assert_allclose((x[:,j]-x[:,k]).cpu().numpy(),v,rtol=0,atol=1e-10)
        groups.append(dict(pair=[ARMS[k],ARMS[j]],median=np.median(v,axis=0).tolist(),max_mean_diff=float(abs(v[:,3]).max()),
            positive=(v>1e-10).sum(0).tolist(),negative=(v< -1e-10).sum(0).tolist(),q_x=np.quantile(v[:,8],[.1,.5,.9]).tolist(),
            stable=bool(max((v[:,8]>0).mean(),(v[:,8]<0).mean())>.9 and abs(np.median(v[:,8]))>=1)))
    return dict(state='AUDIT_PASS',groups=groups,labels='drive steer raw_wheel applied_mean cmd_RminusL rear_rate rate_RminusL steer_TV x_mm y_mm path_mm next_x_mm next_drive next_steer'.split(),
        phases={r:_ledger(OUT/r,read(OUT/r/'SAMPLING.json')) for r in ('extract','cold')},gpu=gpu.meta,
        max_diff=float(np.max(abs(a-b))),physics=0,actor_updates=0)
def main(role):
    if role=='register':return register()
    d=read(AUTH);s.leases.verify_inputs(d);guard()
    if role=='close':
        a=s.end('audit');assert a['state']=='AUDIT_PASS'
        files=[AUTH,*[ROOT/k for k in d['inputs']],*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json');print(a['gpu'],a['max_diff']);return
    def run():
        if role in ('zero','verify'):return synth()
        if role=='audit':return audit()
        slots=workers.supervise(OUT/role,d,role,HERE);return dict(n=sum(map(len,slots)))
    s.l.record(OUT/role,run)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':workers.worker(sys.argv[2],int(sys.argv[3]),unit)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:main(sys.argv[1])
            except BaseException:
                if OUT.exists():write(OUT/('FAILURE_'+sys.argv[1]+'.json'),dict(error=traceback.format_exc()))
                raise
