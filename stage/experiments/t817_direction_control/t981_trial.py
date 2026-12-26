"""One registered offline block on completed T980 draws. No physical control."""
from pathlib import Path
import os,sys,fcntl,traceback
import numpy as np
import t981_contrast as model
import t980_verify as prior
from t980_verify import s,plan,R,D,E,read,write,t,fixed,guard,base
OUT=R/'t981_contrast';AUTH=D/'T981_CONTRAST_AUTHORIZATION.json'
def data():
    q=read(prior.OUT/'score/RESULT.json')['rows']
    pack=[];lat=[];cost=[];clear=[];mu=[]
    for i in range(48):
        rows=[q[j*48+i] for j in range(5)]
        hist=None
        for j,r in enumerate(rows):
            z,b,g=prior.load(prior.loc(j*48+i),r)
            if hist is None:hist=z['states'][:6].astype('f8')
            assert np.array_equal(hist,z['states'][:6])
            assert r['key']==f'L{i:02d}' and r['arm']==plan.ARMS[j]
            assert r['latent']==(np.array(r['mu'])+plan.perturb(dict(seed=plan.seed(i,j)))[5]).tolist()
            assert np.array_equal(np.tanh(r['latent']).astype('f4'),z['actions'][5])
        pack.append(hist);mu.append(rows[0]['mu'])
        lat.append([r['latent'] for r in rows[1:]])
        cost.append([max(r['costs']) for r in rows[1:]])
        clear.append([r['clear'] for r in rows[1:]])
    return np.array(pack),np.array(lat).reshape(48,2,2,2),np.array(cost).reshape(48,2,2),np.array(clear).reshape(48,2,2),np.array(mu)
def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:compare(x[k],y[k])
    elif isinstance(x,list) and x and isinstance(x[0],dict):
        assert len(x)==len(y)
        for u,v in zip(x,y):compare(u,v)
    elif isinstance(x,(list,float)):np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10)
    else:assert x==y
def register():
    assert not OUT.exists() and not AUTH.exists()
    assert fixed.sha(prior.AUTH)==prior.EXPECTED
    assert fixed.sha(prior.OUT/'LOCAL_READBACK.json')=='507e613cd274851273ff09d6a269acf2897a847755225b63e1ad39bbb259c1ae'
    assert fixed.sha(prior.REPORT/'LOCAL_READBACK.json')=='819b1d636c9f7c4b55d1ec87b644e7207549a177fd2232d66c61b3ad17d0b718'
    prior.process(prior.OUT,prior.EXPECTED,974101,37817822)
    t.check_receipt(prior.REPORT/'LOCAL_READBACK.json')
    assert s.end('audit')['analysis']['passed'] and not s.end('audit')['missing']
    inputs=dict(read(prior.AUTH)['inputs'])
    for f in [prior.AUTH,prior.OUT/'LOCAL_READBACK.json',prior.REPORT/'LOCAL_READBACK.json',prior.OUT/'score/RESULT.json',
              prior.OUT/'audit/RESULT.json',D/'T981_CONTRAST_PROTOCOL.md',D/'T981_CONTRAST_SOURCES.md',D/'T980_LOCAL_RESULTS.md',
              *[E/(k+'.py') for k in ['t981_contrast','t981_trial','t980_verify','actor_local_risk','paired_cost_gradient']]]:
        inputs[base.pin(f)]=fixed.sha(f)
    d=dict(inputs=inputs,roots=48,pairs=96,folds=6,solves=18,discarded=18,physics=0,actor_updates=0,bytes_max=12*2**20,resource=s.cal.resource())
    s.leases.verify_inputs(d);write(AUTH,d);OUT.mkdir()
    print('REGISTERED',fixed.sha(AUTH),len(inputs))
def run(role):
    s.cal.resource()
    if role=='prepare':return register()
    d=read(AUTH);s.leases.verify_inputs(d);t.check_receipt(prior.OUT/'LOCAL_READBACK.json')
    assert not list(OUT.rglob('FAIL*')) and not (OUT/'LOCAL_READBACK.json').exists()
    def result(name):
        root=OUT/name
        item=read(root/'START.json')
        assert fixed.base.service.startticks(item['pid'])!=item['ticks']
        assert item['auth']==fixed.sha(AUTH) and read(root/'END.json')['state']=='PASS'
        return read(root/'RESULT.json')
    if role=='close':
        a=result('audit')
        assert a['state']=='AUDIT_PASS' and a['sha']==fixed.sha(OUT/'estimate/RESULT.json')
        files=[AUTH,D/'T981_CONTRAST_PROTOCOL.md',D/'T981_CONTRAST_SOURCES.md',E/'t981_contrast.py',E/'t981_trial.py',*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<8*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json');print('READBACK',len(files),a['passed']);return
    def execute():
        cold=role=='audit'
        if cold:original=result('estimate')
        x,z,y,c,u=data()
        v=model.analyze(x,z,y,c,s.state(),guard,cold)
        np.testing.assert_allclose(u,v['mu'],rtol=0,atol=1.e-11)
        if not cold:return v
        compare(original,v)
        return dict(state='AUDIT_PASS',sha=fixed.sha(OUT/'estimate/RESULT.json'),actor_updates=0,physical=0,solves=18,discarded=18,
          missing=0,gradient_checks=96,metrics=original['metrics'],gate=original['gate'],passed=original['passed'])
    s.pilot.AUTH=AUTH;s.pilot.OUT=OUT
    s.l.record(OUT/role,execute)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        role=sys.argv[1];assert role in ['prepare','estimate','audit','close']
        try:run(role)
        except BaseException:
            if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists():write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
            raise
