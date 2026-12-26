"""T1132 continuation. CUDA projections on frozen logs only. Exclusive, one start per phase."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import fcntl,gzip,itertools,json,math,statistics,subprocess,sys,time,traceback
import t1091_r1_exporter as x
from t1132_pose_error_recovery import H,T,B,O,REG,BASE,rel,retired
P=O/'PREFLIGHT.json'
PLAN=O/'READOUT_PLAN.json'
SOURCE=Path(__file__).resolve()
AUD=x.HERE/'t1132_r1_independent.py'
def check(g):
    g.check()
    assert not any((s/'STOP').exists() for s in (B,O))
    assert not any(O.glob('*FAIL*')) and not any(O.glob('*ERROR*'))
def verify(g,pins):
    for k,h in pins.items():
        check(g)
        assert x.sha(x.ROOT/k)==h,k
def register(g):
    assert set(O.iterdir())=={REG,P,O/'START.json'}
    assert x.sha(P)=='db388c26385f90c9660a61684f856926bcd9349a19a744d5b07f5f96ee74f55e'
    pre=x.read(P);reg=x.read(REG)
    assert pre['status']=='PASS_INPUT_WIRING' and pre['reg']==x.sha(REG) and pre['start']==x.sha(O/'START.json')
    for d in (pre,reg,x.read(O/'START.json')):retired(d)
    verify(g,reg['pins'])
    src=[*O.iterdir(),SOURCE,AUD,x.DOC/'T1132_R1_READOUT.md',x.DOC/'T1091_MIN_REV1_PROTOCOL.md',x.DOC/'T1113_ACTOR_DECISION.md',
         x.RUNS/'t1128_factory/ASSEMBLY_CONTRACT.json',x.DOC/'T1131_CLEARANCE_REPORT.md',x.DOC/'T1130_TURN_REPORT.md']
    src.extend(x.HERE/(k+'.py') for k in ('t1098_fit','t1098_data','t1093_gpu','t1091_r1_cold','t1096_cold'))
    pins={**reg['pins'],**{rel(f):x.sha(f) for f in src}}
    old={s.split('  ',1)[1]:s[:64] for s in (T/'SHA256.txt').read_text().splitlines()}
    for k,h in pins.items():
        if k in old:assert h==old[k]
    w=x.read(T/'WHEEL_PLAN.json')
    assert w['wheels']==[[-.30,.27,.12,.035],[-.30,-.27,.12,.035]]
    assert x.read(T/'WHEEL_INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
    assert x.read(T/'INDEPENDENT.json')['status']=='PASS_RECONSTRUCTION'
    assert sum(v[1] is not None for v in pre['slots'].values())==340
    x.write(PLAN,dict(pins=pins,split='8 seen TRAIN families',episodes=192,person_slots=384,comparable=340,excluded=44,
          max_step=900,pose_cap=1536,scalar_gap_cap=2720,seconds=210,total_bytes_cap=32*2**20,static_forward=0,
          tolerance=1e-8,threshold_m=.05,resources=g.stats(),**x.identity(),**BASE))
    print(x.sha(PLAN))
def inputs(g):
    reg=x.read(REG);pre=x.read(P);cases=x.read(T/'CASES.json');cards=x.read(H/'REGISTRATION.json')['cards']
    rows={};batch=[];lines=0
    for k,path in reg['tracks'].items():
        check(g)
        name,arm=k.rsplit(':',1);case=cases[k];c=cards[name]
        assert c['split']==x.partition(c['layout'])=='TRAIN' and case['arm']==arm
        with (x.ROOT/reg['decisions'][k]).open() as f:
            for _ in range(5):next(f)
            history=[json.loads(next(f))['frame'] for _ in (5,6)]
        assert [v['step'] for v in history]==[500,600]
        want={500,600}
        for j in (0,1):
            key=k+':'+str(j);kind,t,label=pre['slots'][key];a=case['prediction'][j]
            assert a['label']==label
            rows[key]=dict(target=t,kind=kind,label=label,first=case['first'][j],alarm=a['alarm'],joint=case['prediction'][2]['label'],
                 nearest=None,layout=c['layout'],group=c['group'],arm=arm,side=name[-1],person=j,values=None)
            if t is not None:want.add(t)
        read={}
        with gzip.open(x.ROOT/path,'rb') as f:
            for n in range(1,max(want)+1):
                raw=next(f)
                if n in want:
                    z=json.loads(raw);assert z['step']==n and abs(z['time']-n*.002)<1e-10
                    read[n]=z
        lines+=max(want)
        assert all(z['qpos']==read[z['step']]['qpos'] for z in history)
        for j in (0,1):
            key=k+':'+str(j);r=rows[key];n=r['target']
            if not n:continue
            z=read[n];surface=z['surface'][j]
            if r['kind']=='event':
                snap=case['snap'][str(n)][j];r['nearest']=snap['kind']
                assert not snap['contact'] and abs(snap['distance']-surface)<1e-8 and z['gap'][j]<.05
            else:assert z['gap'][j]>=.05
            batch.append((key,history[0]['qpos'][:7],history[1]['qpos'][:7],z['qpos'][:7],n,
                         [*c['origin'][j],*c['velocity'][j],c['radius'][j]],surface))
    assert len(rows)==384 and len(batch)==340 and lines<=192*900
    return rows,batch,lines
def decompose(dev,batch):
    t=dev.t
    def pose(col):
        q=dev.tensor([v[col] for v in batch]);w,i,j,l=q[:,3:7].unbind(1)
        return t.stack((q[:,0],q[:,1],t.atan2(2*(w*l+i*j),1-2*(j*j+l*l))),dim=1)
    a=pose(1);b=pose(2);actual=pose(3)
    n=dev.tensor([v[4] for v in batch]);p=dev.tensor([v[5] for v in batch])
    dt=b-a;dt[:,2]=t.atan2(dt[:,2].sin(),dt[:,2].cos())
    est=b+dt*((n-600)/100)[:,None]
    dx,dy=(p[:,:2]+n[:,None]*.002*p[:,2:4]-est[:,:2]).unbind(1)
    ex,ey=(est[:,:2]-actual[:,:2]).unbind(1)
    def gap(u,v,x0,y0,w,h):
        aa=(u-x0).abs()-w;bb=(v-y0).abs()-h
        return t.hypot(aa.clamp_min(0),bb.clamp_min(0))+t.maximum(aa,bb).clamp_max(0)-p[:,4]
    vals={};body={}
    for rot,theta in [(0,est[:,2]),(4,actual[:,2])]:
        co,si=theta.cos(),theta.sin()
        u0=co*dx+si*dy;v0=co*dy-si*dx
        for i,j in itertools.product([0,1],repeat=2):
            u=u0+i*co*ex+j*si*ey;v=v0-i*si*ex+j*co*ey
            mask=i+2*j+rot
            body[mask]=gap(u,v,0,0,.43,.27)
            vals[mask]=t.stack([body[mask],gap(u,v,-.3,.27,.12,.035),gap(u,v,-.3,-.27,.12,.035)]).amin(0)
    phi=t.zeros((len(batch),3),device=dev.dev,dtype=t.float64)
    for perm in itertools.permutations(range(3)):
        k=0
        for j in perm:
            q=k|(1<<j);phi[:,j]+=vals[q]-vals[k];k=q
    phi/=6
    surface=dev.tensor([v[6] for v in batch])
    parts=t.cat([phi,(surface-vals[7])[:,None]],1)
    residual=(surface-vals[0]-parts.sum(1)).abs().max().item()
    assert residual<=1e-8
    data=t.cat([t.stack([vals[i] for i in range(8)],1),parts,t.stack([body[0],body[7],surface],1),actual-est],1)
    assert t.isfinite(data).all() and data.dtype==t.float64 and data.is_cuda
    return data.cpu().tolist(),residual
def profile(v):
    def stats(a):return [min(a),statistics.median(a),max(a)] if a else None
    return dict(n=len(v),series={k:stats([z[k] for z in v]) for k in ['pred','actual','surface','x','y','yaw','geom']},
         negative=[sum(z[k]<0 for z in v) for k in ('x','y','yaw','geom')],
         sufficient=[sum(z['pred']>=.05 and z['pred']+z[k]<.05 for z in v) for k in ('x','y','yaw','geom')],
         solo=[sum(z['pred']>=.05 and z['coalitions'][m]<.05 for z in v) for m in (1,2,4)],
         actual_pose_below=sum(z['actual']<.05 for z in v),baseline_below=sum(z['pred']<.05 for z in v))
def main(g,stack):
    plan=x.read(PLAN);retired(plan);verify(g,plan['pins'])
    assert not (O/'READ_START.json').exists()
    from t1093_gpu import smi
    from t1098_fit import Device
    for p in (x.RUNS.parent/'.stage_gpu.lock',x.RUNS/'.stage_gpu.lock'):
        f=stack.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not smi('compute-apps=pid') and int(smi('gpu=memory.free'))>=3072 and int(smi('gpu=temperature.gpu'))<80
    x.write(O/'READ_START.json',dict(plan=x.sha(PLAN),**x.identity(),**BASE))
    rows,batch,lines=inputs(g)
    dev=Device(g);assert dev.gpu
    stack.enter_context(dev.t.inference_mode());dev.check()
    values,error=decompose(dev,batch);dev.check()
    cases=x.read(T/'CASES.json');w=x.read(T/'WHEEL_CASES.json');maxref=0.
    for (key,*_),v in zip(batch,values,strict=True):
        r=rows[key];k=key.rsplit(':',1)[0]
        data=dict(coalitions=v[:8],pred=v[0],actual=v[7],x=v[8],y=v[9],yaw=v[10],geom=v[11],body_pred=v[12],
                  body_actual=v[13],surface=v[14],pose_error_m_m_rad=v[15:])
        r['values']=data
        if r['kind']=='event':
            maxref=max(maxref,abs(data['body_pred']-cases[k]['prediction'][r['person']]['at_event']))
            if r['person']:maxref=max(maxref,abs(data['pred']-w[k]['at_event']))
    assert maxref<=1e-8
    groups={}
    for name,r in rows.items():
        if r['values'] is None:continue
        person='rear' if r['person'] else 'front'
        tags=[person,person+'_'+r['label']]
        if r['person']:
            tags+=['rear_other' if r['label']!='FN' else ('joint_FN' if r['joint']=='FN' else 'masked_FN')]
            for a in [r['side'],r['arm'],r['side']+r['arm'],r['group']]:
                tags.append('rear/'+a)
                if r['label']=='FN':tags.append('miss/'+a)
        for tag in tags:groups.setdefault(tag,[]).append(r['values'])
    summary={k:profile(v) for k,v in groups.items()}
    fn=summary['rear_FN']
    assert fn['n']==19 and summary['joint_FN']['n']==9 and summary['rear_other']['n']==157
    gate=[k for i,k in enumerate(['x','y','yaw']) if fn['negative'][i]==fn['sufficient'][i]==19]
    check(g)
    x.write(O/'CASES.json',rows)
    x.write(O/'RESULT.json',dict(status='COMPLETE',plan=x.sha(PLAN),start=x.sha(O/'READ_START.json'),cases=x.sha(O/'CASES.json'),
        counts=x.read(P)['counts'],profiles=summary,eligible_motion_terms=gate,pose_gate='PASS' if gate else 'FAIL',
        prior_distance_error=maxref,reconstruction_error=error,tracks=192,lines=lines,slots=len(rows),comparable=len(batch),
        pose_vectors_upper=4*len(batch),subset_values=8*len(batch),static_forward=0,resources=dev.summary(),**x.identity(),**BASE))
    print(fn,gate)
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as fd, ExitStack() as stack:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        try:
            g=x.Guard();check(g)
            if sys.argv[1]=='register':register(g)
            else:
                assert sys.argv[1]=='read';main(g,stack)
        except BaseException:
            x.write(O/f'READ_ERROR_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**BASE))
            raise
