"""T998. Only an audited T997 can supply measured action pairs."""
from pathlib import Path
import os,fcntl,sys,traceback
import numpy as np
import t998_memory as m
import t997_readback as src
from t997_readback import R,D,E,fixed,base,s,t,guard,read,write,plan
OUT=R/'t998_rate'
AUTH=D/'T998_RATE_AUTHORIZATION.json'
PROTO=D/'T998_RATE_PROTOCOL.md'
SOURCES=D/'T997_RATE_SOURCES.md'
CHAIN=E/'t998_chain.sh'
FILES=[Path(__file__).resolve(),CHAIN,PROTO,SOURCES,Path(m.__file__),Path(m.old.__file__),Path(src.__file__),
       E/'t998_safety.py',E/'t998_actor_bridge.py',E/'t998_synthetic.py',E/'t987_joint_interface.py',
       E/'t965_policy.py',E/'t997_handoff.sh',D/'T998_PREFLIGHT.json']

def register():
    assert not OUT.exists() and not AUTH.exists()
    a,score,procs=src.prior()
    assert a['analysis']['support']['eligible'] and not a['missing']
    rec=src.REPORT/'LOCAL_READBACK.json'
    t.check_receipt(rec)
    assert read(src.REPORT/'DETAIL.json')['receipt']['sha256']==fixed.sha(src.OUT/'LOCAL_READBACK.json') and read(src.REPORT/'DETAIL.json')['eligible']
    assert fixed.sha(PROTO)==read(src.AUTH)['inputs'][base.pin(PROTO)]
    tests=read(D/'T998_PREFLIGHT.json')
    s.leases.verify_inputs(tests)
    assert tests['bridge']['command_gradient_unchanged'] and tests['predict']['max_abs']<1e-10
    assert tests['predict']['baseline_identity'] and tests['predict']['no_history_zero_rate']
    assert tests['predict']['rate_seconds']==.4 and tests['bridge']['gradient_norms']['commands']==0
    assert not tests['bridge']['actor_updates'] and not tests['predict']['physical']
    assert m._sha(s.state())==m.STATE
    assert fixed.sha(Path(m.old.__file__))=='99886a58206640460e0c4b2a8e40d444598fcb1e07ccd22f597d241759430312'
    inputs=dict(read(src.AUTH)['inputs'])
    for f in [*FILES,src.AUTH,s.FIT,src.OUT/'LOCAL_READBACK.json',src.OUT/'audit/RESULT.json',
              src.OUT/'score/RESULT.json',rec,src.REPORT/'DETAIL.json',E/'t998_synthetic.py']:
        inputs[base.pin(f)]=fixed.sha(f)
    inputs.update({x['path']:x['sha256'] for x in read(src.OUT/'LOCAL_READBACK.json')['members']})
    pairs=sum(1 for r in a['analysis']['table'] for name in m.AXES if r[name])
    assert pairs==192 and 192+2*pairs==a['totals']['n']
    used=sum(f.stat().st_size for root in (src.OUT,src.REPORT) for f in root.rglob('*') if f.is_file())
    assert used+32*2**20<2**30
    s.leases.verify_inputs(dict(inputs=inputs))
    d=dict(inputs=inputs,roots=192,pairs=pairs,models=list(m.MODELS),folds=6,seed=998,initial_seed=986,
           auxiliary_updates=2304,discarded=2304,solves=6,actor_updates=0,physics=0,bytes_max=32*2**20,
           resource=s.cal.resource(),source_bytes=used)
    assert not d['resource']['overlap']
    pid=int(os.environ['STAGE_SERVICE_PID'])
    d.update(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),physical_sha=src.EXPECTED)
    write(AUTH,d);OUT.mkdir()
    print('T998 REGISTERED',fixed.sha(AUTH),len(inputs),pairs,flush=True)

def dataset(cold):
    data=read(src.OUT/'score/RESULT.json')
    audit=read(src.OUT/'audit/RESULT.json')
    assert audit['analysis']==data['analysis'] and audit['analysis']['support']['eligible']
    out=[]
    for i,r in enumerate(data['analysis']['table']):
        guard()
        assert r['key']==f'L{i:02d}' and r['side']==plan.GROUPS[i%4]
        c=data['rows'][i]
        with np.load(fixed.ROOT/c['source']/'trace.npz',allow_pickle=False) as tr:x=tr['states']
        assert r['time']==plan.when(i)
        for axis in m.AXES:
            q=r[axis]
            if q is None:continue
            j=q['k'];rows=data['rows'][q['first']:q['first']+2]
            acts=[];cost=[];gap=[];safe=[]
            for k,v in enumerate(rows):
                assert v['key']==r['key'] and v['arm']==axis+'_'+'ab'[k] and v['k']==j
                if cold:
                    z,b,g=plan.load(fixed.ROOT/v['source'])
                    assert np.array_equal(z['states'][:j+1],x[:j+1])
                    acts.append(z['actions'][j].tolist())
                    safe.append(bool(b[-1,4] and not b[-1,3] and not b[-1,6] and g[:,20:23].min()>=.05))
                    val=0. if bool(b[-1,3]) else float(g[j*100:,20:23].min())
                    gap.append(min(1.,max(0.,val)))
                    cost.append(float(np.clip(1.-val/.1,0.,1.)))
                else:
                    acts.append(v['action']);cost.append(v['cost']);safe.append(v['clear'])
                    gap.append(min(1.,max(0.,v['future_min'])))
            assert safe==q['clear'] and cost==q['cost'] and acts==[v['action'] for v in rows]
            if cold:
                assert all(float(plan.load(fixed.ROOT/v['source'])[2][:501,20:23].min())==q["prefix_min"] for v in rows)
            out.append(dict(key=r['key'],side=r['side'],time=r['time'],axis=axis,x=x[:j+1],family=i//4,prefix_min=q["prefix_min"],a=acts,cost=cost,gap=gap,safe=safe))
    return out

def run(role):
    s.cal.resource()
    if role=='prepare':
        assert s.workers._resources()[0]==s.workers.CORES
        return register()
    d=read(AUTH)
    assert not (OUT/'LOCAL_READBACK.json').exists() and not list(OUT.rglob('FAIL*'))
    s.leases.verify_inputs(d)
    s.pilot.OUT=OUT;s.pilot.AUTH=AUTH
    if role=='close':
        a=s.end('audit')
        assert a['state']=='AUDIT_PASS' and fixed.sha(OUT/'estimate/RESULT.json')==a['sha']
        files=[AUTH,*FILES,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-4*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('LOCAL READBACK',len(files),'passed',a['passed'],flush=True)
        return
    def compute():
        cold=role=='audit'
        if cold:master=s.end('estimate')
        rows=dataset(cold)
        assert len(rows)==d['pairs']
        if cold:os.environ['CUDA_VISIBLE_DEVICES']=''
        gpu=src.IdleGPU()
        device='cuda' if gpu.meta['enabled'] and not cold else 'cpu'
        result=m.analyze(rows,s.state(),guard=gpu.check,device=device,cold=cold)
        assert result['coverage']['reverse_edges']==read(src.REPORT/'DETAIL.json')['reverse_ids']
        assert result['coverage']['same_edges']==read(src.REPORT/'DETAIL.json')['same_ids']
        gpu.check()
        if not cold:return dict(**result,resource=gpu.meta)
        comparison=m.compare(master,result)
        return dict(state='AUDIT_PASS',sha=fixed.sha(OUT/'estimate/RESULT.json'),metrics=master['metrics'],
            coverage=master['coverage'],safety=master['safety'],comparison=comparison,gate=master['gate'],passed=master['passed'],actor_updates=0,missing=0,
            auxiliary_updates=2304,physical=0,solves=6,resource=master['resource'])
    s.l.record(OUT/role,compute)
    print('T998',role,'complete',flush=True)

if __name__=='__main__':
    assert __debug__
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        role=sys.argv[1]
        assert role in ('prepare','estimate','audit','close')
        assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
        try:run(role)
        except BaseException:
            if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists():
                write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
            raise
