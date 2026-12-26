"""Bounded offline completion using immutable T971 physics. No simulator."""
import sys,os,traceback,fcntl
from pathlib import Path
from t952_trial import base,fixed,cal,pilot,w,legacy,oldrun,t,l,leases,read,write,end,guard
import t972_learning as learn
import t972_breakdown as post
from t971_report import verify,raw,out as archive,authfile
import test_t972_finite as regression
E=Path(__file__).resolve().parent
D=base.DOC
AUTH=D/'T972_FINITE_AUTHORIZATION.json'
OUT=learn.RUN
PROTOCOL=D/'T972_FINITE_PROTOCOL.md'
SOURCES=D/'T972_FINITE_SOURCES.md'
FILES=[E/n for n in ('t972_finite.py','t972_learning.py','test_t972_finite.py','t972_chain.sh','t972_breakdown.py',
    't971_report.py','t971_learning.py','feasible_action_ranking.py')]+[authfile,PROTOCOL,SOURCES,D/'T971_RANK_RESULTS.md',
    archive/'CHECK.json',archive/'RAW_READBACK.json',archive/'LOCAL_READBACK.json',raw/'predict/FAILED.json']
for mod in (pilot,w,legacy,oldrun):mod.OUT=OUT;mod.AUTH=AUTH

def prepare(dry):
    assert not AUTH.exists() and not OUT.exists()
    assert fixed.sha(archive/'RAW_READBACK.json')=='d1b942a2d327699073ec1ac259c5271b88e4045186197d9563b3257299f46497'
    assert fixed.sha(archive/'LOCAL_READBACK.json')=='5f0c928d4a6dc7ebe3328ef521f33e059ab790f863e21c94b850b1216e0461c9'
    t.check_receipt(archive/'LOCAL_READBACK.json')
    assert verify()==read(archive/'CHECK.json')
    d=read(authfile)
    assert d['settings']==learn.CONFIG and read(raw/'audit/RESULT.json')['passed']
    inp=d['inputs'].copy()
    for f in FILES:inp[base.pin(f)]=fixed.sha(f)
    cfg=dict(inputs=inp,resource=cal.resource(),settings=learn.CONFIG,split=d['split'],source=fixed.sha(authfile),
        physics=0,actors=0,rank_updates=1024,analytic_paths=2,cold_updates=2048,bytes_max=64*2**20,
        roles=['predict','review','breakdown','close'],synthetic=regression.test())
    leases.verify_inputs(cfg)
    print('READY',len(inp),cfg['synthetic'],cfg['resource'],flush=True)
    if not dry:
        write(AUTH,cfg);OUT.mkdir();print('REGISTERED',fixed.sha(AUTH),flush=True)
def run(role):
    cal.resource()
    if role in ('dry','prepare'):return prepare(role=='dry')
    cfg=read(AUTH);leases.verify_inputs(cfg);guard()
    assert cfg['settings']==learn.CONFIG and fixed.sha(authfile)==cfg['source']
    i=cfg['roles'].index(role)
    if i:end(cfg['roles'][i-1])
    if role=='close':
        assert end('review')==end('predict') and end('breakdown')==read(OUT/'BREAKDOWN.json')
        t.check_receipt(archive/'RAW_READBACK.json')
        files=FILES+[AUTH]+sorted(p for p in OUT.rglob('*') if p.is_file())
        assert sum(f.stat().st_size for f in files)<cfg['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),end('review')['gate'],flush=True);return
    def execute():
        if role=='breakdown':
            data=read(archive/'CHECK.json')
            analysis=post.inspect_heads(data['rows'],data['hits'])
            write(OUT/'BREAKDOWN.json',analysis)
            return analysis
        assert role in ('predict','review')
        v=learn.evaluate(raw,read(authfile),read(raw/'score/RESULT.json'),role=='review',guard)
        assert v['fits']==4 and v['updates']==1024 and v['actor_updates']==0
        if role=='review':
            assert len(learn.CHECKS)==2
            write(OUT/'review/FINITE.json',learn.CHECKS)
            a=learn.CHECKS[0]
            assert a['old_mismatch']==7 and abs(a['old_max']-1.30242483e-10)<1.e-17
            assert v==end('predict')
        return v
    result=l.record(OUT/role,execute)
    print(role,'PASS',len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        role=sys.argv[1]
        try:run(role)
        except BaseException:
            if OUT.exists() and role not in ('prepare','dry'):
                write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
            raise
