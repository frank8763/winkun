"""T976. New registered training-only geometries, common locked physical harness.
Importing the physical library does not call its entry point or original registration.
"""
import sys,fcntl,random,math,traceback
from pathlib import Path
import numpy as np
import t971_rank as engine
from t971_rank import (base,cal,fixed,leases,l,read,t,write,net,smt,analysis,
    GROUPS,CAP,START,HOLD,ROLES,ACTIONS,jobs,tracks)
import t976_learning as learn
HERE=Path(__file__).resolve()
CHAIN=HERE.with_name('t976_chain.sh')
PROTO=base.DOC/'T976_FEASIBLE_PROTOCOL.md'
SOURCES=base.DOC/'T976_FEASIBLE_SOURCES.md'
AUTH=base.DOC/'T976_FEASIBLE_AUTHORIZATION.json'
PRIOR=base.DOC/'T975_EVENT_AUTHORIZATION.json'
OUT=fixed.RUNS/'t976_feasible'
def cards():
    u=random.Random(2026121516).uniform
    items={}
    for i in range(128):
        split='fit' if i<64 else 'calibrate' if i<96 else 'test'
        kind=GROUPS[0 if i%8<4 else (1 if i%8<6 else 2)]
        side=(-1)**((i//8)%2)
        parked=bool((i//16+i%2)%2)
        x,y=u(-4.3,-2.66),u(-2.2,2.1)
        dx=0. if parked else .019
        goal=[x+u(1.74,2.01),y+u(-.13,.13)]
        r=u(.184,.196);r2=u(.181,.191)
        if kind=='flank':
            # A slow passer at the flank between the axles. Slight diagonal.
            px=u(.024,.030);py=side*(r+u(.342,.344))
            vx=u(.081,.086);vy=-side*u(.0067,.0075)
            sx=u(.842,.852);sy=side*(r2+u(.296,.308));wx=.003;wy=0.
        elif kind=='cross_front':
            px=.43+r+u(.125,.155);py=side*u(.493,.565)
            vx=0.;vy=-side*u(.26,.29)
            sx=-u(.505,.535);sy=-side*u(.64,.696);wx=0.;wy=side*u(.243,.265)
        else:
            px=-u(.442,.464);py=side*u(1.156,1.207)
            vx=0.;vy=-side*u(.25,.27)
            sx=.43+r2+u(.125,.165);sy=-side*u(.47,.57);wx=0.;wy=side*u(.26,.282)
        anchor=[[x+dx+px,y+py],[x+dx+sx,y+sy],[x+u(2.49,2.7),y-side*u(1.01,1.19)]]
        for tag,sign in [('a',1.),('b',-1.)]:
            velocity=[[sign*vx,sign*vy],[wx,wy],[.015,-side*.035]]
            org=(np.asarray(anchor)-.4*np.asarray(velocity)).tolist()
            paths=[[[4.8,a,b]] for a,b in velocity]
            items[f'P{i:03d}'+tag]=dict(pose=[x,y,0.],goal=goal,org=org,paths=paths,anchor=anchor,
              radii=[r,r2,.215],layout=kind,side=side,parked=parked,limit=CAP,split=split,pair=i,tag=tag)
    return items

def register(dry):
    assert not OUT.exists() and not AUTH.exists()
    assert fixed.sha(PRIOR)=='2cededbb6eb275fb13fcaba32f259cb9ca6487d078b18e3c159619236cd2ff99'
    prev=read(PRIOR);leases.verify_inputs(prev)
    inputs=[HERE,PROTO,SOURCES,CHAIN,PRIOR,Path(engine.__file__),Path(analysis.__file__),Path(learn.__file__),
        base.DOC/'T975_EVENT_RESULTS.md',base.DOC/'T975_EVENT_SOURCES.md',base.DOC/'ACTOR_LOCAL_RISK_INTERFACE.md',
        HERE.with_name('t971_learning.py'),HERE.with_name('t973_learning.py'),HERE.with_name('t974_learning.py'),
        HERE.with_name('t975_learning.py'),HERE.with_name('t969_analysis.py'),HERE.with_name('t968_analysis.py'),
        Path(net.__file__)]
    for name,digest in [('t975_event','0f464784494791ff7f83af7060ef84411af048a7b3d899960afb37230044ff9c'),
                        ('t975_report','45cdcbe462c89923f9e548c7a83b070f2ac5323f17c831d7d1b7a72b41803ca6')]:
        receipt=fixed.RUNS/name/'LOCAL_READBACK.json'
        assert fixed.sha(receipt)==digest
        t.check_receipt(receipt);inputs.append(receipt)
    for folder,n,pid,tick in [('t971_rank',23,902477,'36572028'),('t972_finite',3,906726,'36656403'),('t973_motion',24,909830,'36714042'),('t974_segment',24,923635,'37189976'),('t975_event',24,934815,'37331757')]:
        procs=list((fixed.RUNS/folder).rglob('START.json'))
        assert len(procs)==n and fixed.base.service.startticks(pid)!=tick
        for ff in procs:
            r=read(ff);assert fixed.base.service.startticks(r['pid'])!=str(r['ticks'])
    assert prev['policy']=='605d893890acf96a939f6841fb98d4fcded5309d6bb6239620b585ad08f8e9de'
    prior=read(fixed.RUNS/'t975_event/review/RESULT.json')
    assert prior==read(fixed.RUNS/'t975_event/predict/RESULT.json') and not prior['passed'] and not prior['actor_updates']
    fresh=cards()
    assert len({tuple(c['pose']) for c in fresh.values()})==128 and len(fresh)==256
    for i in range(128):
        a,b=[fresh[f'P{i:03d}'+tag] for tag in 'ab']
        assert all(a[k]==b[k] for k in a if k not in ('org','paths','tag'))
        ha,ta=tracks(a);hb,tb=tracks(b)
        assert np.array_equal(ta[START],tb[START]) and np.array_equal(ta[:,1:],tb[:,1:])
        assert not np.array_equal(ta[0,0],tb[0,0])
        np.testing.assert_allclose(ta[:401,0],tb[400::-1,0],atol=1.e-14,rtol=0)
    extra=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
        '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR',
        '948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT','957_RETURN','958_SPEED',
        '959_PAIRED','962_SWEEP','963_RISK','965_POLICY','966_CONTROL','968_PAIR','969_SCALE','970_EARLY','971_RANK','973_MOTION','974_SEGMENT','975_EVENT']]

    d=l.y.provenance(fresh,extra);d['inputs'].update(prev['inputs'])
    for f in inputs:d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(policy=prev['policy'],roles=ROLES,actions=ACTIONS,resource=cal.resource(),cpus=smt.topology(),
       maximum=1024*CAP,cap=CAP,start=START,hold=HOLD,actor_updates=0,bytes_max=2**30,seed=2026121516,
       split=[64,32,32],readouts=2,refits_for_audit=2,settings=learn.CONFIG,checks=learn.synthetic(),gpu_uuid=analysis.UUID,preflight=analysis.reference())
    plan=jobs(d,'measure')
    assert len(plan)==len(set((k,a) for k,a,_ in plan))==1024
    assert all(analysis.BINS[i][n]==j for j,(i,n) in analysis.LOC.items())
    assert [k for k,_,_ in plan[:256]]==[k for k,_,_ in plan[768:]]==sorted(fresh)
    d['slots']=analysis.BINS
    leases.verify_inputs(d)
    print('READY',len(d['inputs']),d['min_gap'],d['resource'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        write(AUTH,d);OUT.mkdir();print('REGISTERED',fixed.sha(AUTH),flush=True)
# Redirect all harness bindings in this process only. The archived modules and
# original directories are never written. The original register() is never called.
for mod in (engine,engine.pilot,engine.w,engine.legacy,engine.oldrun):
    mod.OUT=OUT
    mod.AUTH=AUTH
engine.PROTO=PROTO
engine.SOURCES=SOURCES
engine.HERE=HERE
engine.CHAIN=CHAIN
engine.cards=cards
engine.learn=learn
engine.register=register
if __name__=='__main__':
    assert __debug__ and engine.pilot.OUT==OUT
    if sys.argv[1]=='worker':
        smt.worker(sys.argv[2],int(sys.argv[3]),engine.native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            role=sys.argv[1]
            if role in ('dry','prepare'):
                assert not AUTH.exists() and not OUT.exists()
            else:
                assert role in ROLES and OUT.is_dir()
                assert not list(OUT.rglob('FAIL*.json')) and not (OUT/'LOCAL_READBACK.json').exists()
                assert not (OUT/role).exists()
            try:engine.run(role)
            except BaseException:
                if OUT.exists() and not (OUT/('FAILURE_'+role+'.json')).exists():
                    write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise
