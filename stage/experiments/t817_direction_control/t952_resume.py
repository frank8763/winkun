"""Resume the unissued T952 roles after an int64 diagnostic failed JSON encoding."""
import json
import t952_trial as trial
from t952_trial import (sys,fcntl,Path,l,fixed,base,OUT,AUTH,PROTO,end as finished,read,write,
    guard,leases,cal,t,smt,prev,policy,repair,cards,jobs,ORDER,DIGEST,FIT,ExitStack,patch,time,
    sensor,pred,tracks,p,old,collect,learn,analyze,np,PANEL)
HERE=Path(__file__).resolve()
SPEC=base.DOC/'T952_WRITE_RECOVERY.md'
LOCK=base.DOC/'T952_WRITE_RECOVERY_AUTHORIZATION.json'
REC=OUT/'fit_recovered'
PART=OUT/'fit/RESULT.json'
def end(role):
    return finished('fit_recovered' if role=='fit' else role)
trial.end=end

def serial(v):
    if isinstance(v,np.integer):return int(v)
    if isinstance(v,np.bool_):return bool(v)
    if isinstance(v,list):return [serial(x) for x in v]
    if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
    return v

def check_prefix(update):
    data=(json.dumps(serial(update),ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    assert data.startswith(PART.read_bytes()) and PART.read_bytes().endswith(b'"commitment": ')

def prepare():
    assert not LOCK.exists() and not REC.exists() and not (OUT/'test').exists()
    assert 'int64 is not JSON serializable' in read(OUT/'fit/FAILED.json')['error']
    assert read(OUT/'fit/FAILED.json')['recorded_steps']==0
    assert len(end('train'))==48 and end('zero')==end('verify')
    for f in OUT.rglob('START.json'):
        a=read(f)
        assert fixed.base.service.startticks(a['pid'])!=a['ticks']
    d=read(AUTH)
    leases.verify_inputs(d)
    pins={base.pin(f):fixed.sha(f) for f in [SPEC,HERE,AUTH,*sorted(f for f in OUT.rglob('*') if f.is_file())]}
    write(LOCK,dict(inputs=pins,prior=fixed.sha(AUTH),train=sum(r['steps'] for r in end('train')),
                    roles=['fit_recovered','test','score','audit','close'],extra_physics=0,extra_updates=0))
    print('REGISTERED',len(pins),fixed.sha(LOCK),flush=True)

def offline(work,d,role):
    cold=role=='audit'
    assert fixed.sha(FIT)==DIGEST
    folder=OUT/'score'
    fit=read(FIT)
    with ExitStack() as stack:
        L,N=l.bind(stack,work,14)
        sys.argv[1]='audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ['mj_step','mj_step1','mj_step2']:
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        stack.enter_context(patch.object(pred,'fit',base.core.forbid))
        geo=None
        if cold:
            guard()
            N.start(6,time.time()+1790)
            stack.callback(N.close)
            key=sorted(d['cards'])[0]
            h,_=tracks(d['cards'][key])
            with patch.object(p.sc,'layout',lambda model,card:p.layout(model,h)):
                session,_=p.sc.opened(d,key,N.worker,guard,work)
            stack.callback(session.close)
            m=session.env.model
            geo=mj,m,mj.MjData(m),old.surface.geometry_pairs(session.env)
        tf=0
        if role=='fit' or cold:
            train,tf=collect(L,d,geo,'train')
            update=serial(learn(train,cold))
            check_prefix(update)
            if not cold:return update
            assert end('fit')==update
        assert read(OUT/'test/FIT_SEAL.json')==dict(warning=DIGEST,control=fixed.sha(REC/'RESULT.json'))
        rows,frames=collect(L,d,geo,'test')
        new=serial(analyze(rows,fit,folder,cold))
        pairs=[]
        for j in range(24):
            a,z,raw,_=rows[j+72]
            b,y,other,_=rows[j+96]
            assert a['key']==b['key'] and (a['arm'],b['arm'])==('T950','T952')
            n=min(len(z['actions']),len(y['actions']))
            diff=np.flatnonzero((z['actions'][:n]!=y['actions'][:n]).any(axis=1))
            first=int(diff[0]) if len(diff) else None
            if first is not None:
                assert np.array_equal(z['states'][:first+1],y['states'][:first+1])
            pairs.append(dict(key=a['key'],before=a['outcome'],after=b['outcome'],
                before_gap=a['min_gap'],after_gap=b['min_gap'],same=np.array_equal(raw,other),first_change=first))
        ref,live=new['groups']['T950'],new['groups']['T952']
        lost=[v['key'] for v in pairs if v['before']=='arrival' and v['after']!='arrival']
        gained=[v['key'] for v in pairs if v['after']=='arrival' and v['before']!='arrival']
        gate=bool(not lost and gained and live['collision']<ref['collision'] and
                  live['retained_gap']>=ref['retained_gap'] and live['stopped']<=ref['stopped'] and
                  live['early_s']<ref['early_s'] and not live['timeout']+live['boundary'])
        result=dict(new=new,action_gate=gate,pairs=pairs,lost=lost,gained=gained)
        if not cold:
            return result
        assert result==end('score')
        for i,cpu in enumerate(smt.CPUS):
            assert read(OUT/'test'/f'slot{i}'/'START.json')['cpu']==cpu
        total=update['training_steps']+sum(v['steps'] for v in new['items'])
        assert total<=d['maximum'] and d['synthetic']==policy.synthetic()
        return dict(state='AUDIT_PASS',physics=total,missing=0,decisions=sum(len(z["states"]) for _,z,_,_ in train+rows),
            geometry_rechecked=frames+tf,actor_updates=1,training=update["training_steps"],gain=update["gain"],forecast_updates=0,fit_sha=fixed.sha(FIT),
            score_sha=fixed.sha(folder/'RESULT.json'),new=new['summary'],
            groups=new['groups'],forecast_gate=new['forecast_gate'],action_gate=gate,
            eligible=bool(gate and new['forecast_gate'] and read(PANEL/'audit/RESULT.json')['eligible']),
            gained=gained,lost=lost,changed=sum(o['first_change'] is not None for o in pairs))


def run(role):
    cal.resource()
    if role=='prepare':return prepare()
    d=read(AUTH)
    leases.verify_inputs(d)
    leases.verify_inputs(read(LOCK))
    guard()
    assert d['cards']==cards() and fixed.sha(FIT)==DIGEST
    assert role in read(LOCK)['roles']
    prior='train' if role=='fit_recovered' else ORDER[ORDER.index(role)-1]
    end(prior)
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
        assert a['gain']==end('fit')['gain'] and a['training']==read(LOCK)['train']
        files=[trial.HERE,PROTO,AUTH,FIT,Path(repair.__file__),trial.prior.HERE,Path(policy.__file__),HERE,SPEC,LOCK,
               *sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['eligible'])
        return
    work=OUT/role
    def execute():
        if role=='fit_recovered':return offline(work,d,'fit')
        check_prefix(end('fit'))
        if role in ('score','audit'):return offline(work,d,role)
        assert role=='test'
        write(work/'FIT_SEAL.json',dict(warning=DIGEST,control=fixed.sha(REC/'RESULT.json')))
        slots=smt.supervise(work,d,role,HERE)
        return [slots[j%16][str(j//16)] for j in range(len(jobs(d,role)))]
    result=l.record(work,execute)
    print(role,'PASS',len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        assert sys.argv[2]=='test' and fixed.sha(HERE)==read(LOCK)['inputs'][base.pin(HERE)]
        assert read(OUT/'test/FIT_SEAL.json')['control']==fixed.sha(REC/'RESULT.json')
        smt.worker(sys.argv[2],int(sys.argv[3]),prev.native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])
