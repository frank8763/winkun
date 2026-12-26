"""Bounded raw-observation recurrent navigation trial. One service, four matched evaluators."""
from pathlib import Path
import sys,time,os,random,math,fcntl,hashlib
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t952_trial as ref
from t952_trial import base,cal,end,fixed,guard,l,leases,legacy,old,oldrun,p,pilot,prev,read,sensor,smt,t,w,write
import t978_policy as net
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t978_policy'
PROTO=base.DOC/'T978_POLICY_PROTOCOL.md'
SOURCES=base.DOC/'T978_POLICY_SOURCES.md'
AUTH=base.DOC/'T978_POLICY_AUTHORIZATION.json'
CHAIN=HERE.with_name('t978_chain.sh')
PRIOR=base.DOC/'T977_BREACH_AUTHORIZATION.json'
ROLES=['zero','verify','train','fit','test','score','train_geometry','train_audit','test_audit','audit','close']
TEST=('initial',*net.MODES)
CAP=8400
for mod in (pilot,w,legacy,oldrun):
    mod.OUT=OUT;mod.AUTH=AUTH
p.CAP=CAP
def tracks(c):
    with patch.object(p,'CAP',22000):return ref.tracks(c)
w.tracks=legacy.tracks=tracks

def cards():
    u=random.Random(2026121518).uniform
    result={}
    for i in range(48):
        key=f'F{i:02d}' if i<16 else f'H{i-16:02d}'
        sign=(-1)**i;near=(i//2)%2==0
        x,y=u(-3.74,-2.57),u(-1.72,1.58)
        xf=u(1.02,1.20) if near else u(1.32,1.48)
        xb=-u(.58,.68) if near else -u(.35,.51)
        vf,vb=u(.205,.265),u(.195,.26)
        tf,tb=u(4.55,5.62),u(5.11,6.48)
        org=[[x+xf,y+sign*vf*tf],[x+xb,y-sign*vb*tb],[x+u(2.38,2.66),y+sign*u(.67,.84)]]
        paths=[[[12.,u(-.009,.009),-sign*vf]],[[12.,u(-.01,.01),sign*vb]],[[14.,.01,sign*.04]]]
        result[key]=dict(pose=[x,y,0.],goal=[x+u(1.015,1.125),y+u(-.110,.110)],org=org,paths=paths,
            radii=[u(.208,.243),u(.209,.248),.216],layout='front' if near else 'rear',limit=CAP)
    return result
def jobs(d,role):
    if role=='train':
        return [(f'F{i:02d}',f'draw{j}',dict(seed=978000+16*j+i,model='initial',sha=d['preflight']['policy']))
                for j in range(4) for i in range(16)]
    assert role=='test'
    fit=end('fit')['models']
    return [(f'H{i:02d}',arm,dict(seed=None,model=arm,sha=d['preflight']['policy'] if arm=='initial' else fit[arm]['sha']))
            for arm in TEST for i in range(32)]
class Actor:
    def __init__(self,L,arm,model,card,cfg):
        if arm=='T917':
            cfg=dict(seed=None,model='initial',sha=read(AUTH)['preflight']['policy'])
        pars=None if cfg['model']=='initial' else end('fit')['models'][cfg['model']]['state']
        self.q=net.Policy(L.torch,pars,cfg['seed'],CAP//100)
        assert net.digest(net.export(self.q.net))==cfg['sha']
        self.ctrl=None;self.sat=[0,0];self.spin=0
    def command(self,k,x,pose,centers):
        assert k==len(self.q.draws)
        return self.q.step(x)
legacy.Actor=w.Actor=oldrun.Actor=Actor
legacy.jobs=jobs
def register(dry):
    import torch
    assert not OUT.exists() and not AUTH.exists()
    check=net.check(torch)
    assert fixed.sha(PRIOR)=='f35705bb0f0fff6a9cd9c2db722868803b41f7eda9c02e3fa92cd254fb91a2c6'
    prior=read(PRIOR);leases.verify_inputs(prior)
    assert check['policy']==prior['policy']
    assert fixed.base.service.startticks(957878)!='37563242'
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>=18*2**20
    assert sum(v.stat().st_size for r in ('t977_breach','t977_report') for v in (fixed.RUNS/r).rglob('*') if v.is_file())<304*2**20
    for name in ('t965_policy','t977_breach/pending','t977_report'):
        root=fixed.RUNS/name
        t.check_receipt(root/'LOCAL_READBACK.json')
        for f in [*root.rglob('START.json'),*root.rglob('start*.json'),*root.rglob('ROLE.json')]:
            v=read(f);assert fixed.base.service.startticks(v['pid'])!=v['ticks']
    fresh=cards()
    assert len(fresh)==48 and len(set(tuple(c['pose']) for c in fresh.values()))==48
    for c in fresh.values():tracks(c)
    sources=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO',
        '928_TRIAL','931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR',
        '948_LEAD','949_TRANSFER','951_CROSS','952_TRIAL','955_TRIAL','956_JOINT','957_RETURN','958_SPEED',
        '959_PAIRED','962_SWEEP','963_RISK','965_POLICY','966_CONTROL','968_PAIR','969_SCALE','970_EARLY','971_RANK','973_MOTION','974_SEGMENT','975_EVENT','976_FEASIBLE','977_BREACH']]
    d=l.y.provenance(fresh,sources);d['inputs'].update(prior['inputs'])
    for f in [HERE,CHAIN,PROTO,SOURCES,Path(net.__file__),Path(ref.__file__),PRIOR,
             base.DOC/'T965_POLICY_RESULTS.md',base.DOC/'T965_POLICY_PROTOCOL.md',HERE.with_name('t965_policy.py'),fixed.RUNS/'t965_policy/LOCAL_READBACK.json',fixed.RUNS/'t977_report/LOCAL_READBACK.json',fixed.RUNS/'t977_breach/pending/LOCAL_READBACK.json',base.DOC/'T959_PAIRED_RESULTS.md',base.DOC/'T963_RISK_RESULTS.md',base.DOC/'T964_REAR_RESULTS.md',
             fixed.RUNS/'t964_rear/LOCAL_READBACK.json',fixed.RUNS/'t964_paper/LOCAL_READBACK.json']:
        d['inputs'][base.pin(f)]=fixed.sha(f)
    d.update(roles=ROLES,preflight=check,train_draws=64,heldout=128,arms=TEST,maximum=192*CAP,cap=CAP,
        bytes_max=704*2**20,optimizer_steps=18,cold_discarded=18,resource=cal.resource(),cpus=smt.topology())
    leases.verify_inputs(d);assert len(jobs(d,'train'))==64
    print('READY',len(d['inputs']),check['policy'],d['resource'],d['min_gap'],flush=True)
    if not dry:
        assert set(range(8,16))==leases.resource_sample()[0]
        write(AUTH,d);OUT.mkdir();print('REGISTERED',fixed.sha(AUTH),flush=True)

def collect(work,d,role,cold):
    with ExitStack() as stack:
        L,N=l.bind(stack,work,14);sys.argv[1]='audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ('mj_step','mj_step1','mj_step2'):
            stack.enter_context(patch.object(mj,name,base.core.forbid))
        proof=end('verify');assert end('zero')==proof
        spec=jobs(d,role);rows=end(role);geo=None
        if cold:
            N.start(6,time.time()+1790);stack.callback(N.close)
            first=spec[0][0];h,_=tracks(d['cards'][first])
            with patch.object(p.sc,'layout',lambda model,c:p.layout(model,h)):
                session,_=p.sc.opened(d,first,N.worker,guard,work)
            stack.callback(session.close)
            m=session.env.model;geo=mj,m,mj.MjData(m),old.surface.geometry_pairs(session.env)
        for i,cpu in enumerate(smt.CPUS):
            item=read(OUT/role/f'slot{i}/START.json')
            assert item['cpu']==cpu and fixed.base.service.startticks(item['pid'])!=item['ticks']
        traces=[];labels=[];frames=0;prefix={}
        for j,(r,job) in enumerate(zip(rows,spec,strict=True)):
            guard();k,arm,cfg=job;c=d['cards'][k];ep=OUT/role/f'slot{j%16}'/str(j//16)
            n,actor,z,a=legacy.check(L,role,j,r,job,proof,d)
            assert legacy.independently(c,a)==r['exposure']
            if cold:
                h,_=tracks(c);p.layout(m,h)
                assert [float(m.geom(nm).size[0]) for nm in p.NAMES[:3]]==c['radii']
            frames+=sensor.validate(ep,r,a,geo,c,tracks,p,guard)
            initial=hashlib.sha256(z['states'][0].tobytes()).hexdigest()
            assert initial==proof[k]['packet'] and prefix.setdefault(k,initial)==initial
            if arm=='initial':assert np.array_equal(z['actions'][0],proof[k]['action'])
            mu,latent=np.array(actor.q.means),np.array(actor.q.draws)
            assert np.array_equal(np.tanh(latent).astype('f4'),z['actions'])
            if cold and cfg['seed'] is not None:
                eps=np.random.default_rng(cfg['seed']).normal(size=latent.shape)
                innovations=(latent-mu)/net.SIGMA
                increments=innovations.copy()
                increments[1:]=(innovations[1:]-net.RHO*innovations[:-1])/math.sqrt(1-net.RHO**2)
                np.testing.assert_allclose(increments,eps,atol=1e-12,rtol=0)
            if role=='train':traces.append((z['states'],mu,latent))
            g=np.load(ep/'geometry.npy',allow_pickle=False,mmap_mode='r')
            gap=[float(min(g[:,b])) for b in [20,21,22]] if cold else g[:,20:23].min(0).tolist()
            for name in r['contacts']:gap[p.NAMES.index(name)]=0.
            assert gap[2]>.15 and len(r['contacts'])<=1
            costs=[max(0.,1.-max(0.,v)/.10) for v in gap[:2]]
            goal=r['outcome']=='arrival';crash=bool(r['contacts'])
            remain=float(np.linalg.norm(z['last'][:2]-z['goal']))
            reward=2.*goal-1.*(crash or r['outcome']=='boundary')-.35*remain-.20*n/CAP
            labels.append(dict(key=k,arm=arm,steps=n,decisions=len(mu),outcome=r['outcome'],gap=gap,
                costs=costs,prefix=net.history(g[:,20:22],len(mu),cold),reward=reward,goal=goal,clear=bool(goal and min(gap)>=.05),stopped=r['stopped_hit'],
                contact=p.NAMES.index(r['contacts'][0]) if crash else None,remain=remain,
                latent_sha=hashlib.sha256(latent.tobytes()).hexdigest()))
        assert len(prefix)==(16 if role=='train' else 32)
        return labels,traces,frames,L.torch

def counts(rows):
    out=dict(n=len(rows),arrival=0,collision=0,boundary=0,timeout=0,clear=0,front=0,rear=0,stopped=0,steps=0,decisions=0)
    for r in rows:
        out[r['outcome']]+=1
        for name in ('clear','stopped','steps','decisions'):out[name]+=int(r[name])
        if r['contact'] is not None:out[('front','rear')[r['contact']]]+=1
    assert out['n']==sum(out[k] for k in ('arrival','collision','boundary','timeout'))
    assert out['collision']==out['front']+out['rear']
    return out

def paired(labels,cold=False):
    by={a:{r['key']:r for r in labels if r['arm']==a} for a in TEST}
    keys=[f'H{i:02d}' for i in range(32)]
    assert len(labels)==128 and all(sorted(v)==keys for v in by.values())
    total={a:counts(v.values()) for a,v in by.items()}
    draws=np.random.default_rng(978).integers(0,32,(10000,32))
    pairs={}
    for arm in TEST[:-1]:
        v=by[arm];s=by['remaining'];info={}
        for field in ('goal','clear'):
            lost=[k for k in keys if v[k][field] and not s[k][field]]
            new=[k for k in keys if s[k][field] and not v[k][field]]
            delta=np.array([int(s[k][field])-int(v[k][field]) for k in keys])
            sample=delta[draws].sum(1)
            if cold:
                ix=np.array([keys.index(k) for k in new]);iy=np.array([keys.index(k) for k in lost])
                assert np.array_equal(sample,np.isin(draws,ix).sum(1)-np.isin(draws,iy).sum(1))
            info[field]=dict(new=new,lost=lost,retained=sum(s[k][field] and v[k][field] for k in keys),
                gain=int(delta.sum()),ci_pp=np.quantile(sample*100./32,[.025,.975]).tolist())
        common=[(s[k]['steps']-v[k]['steps'])*.002 for k in keys if s[k]['goal'] and v[k]['goal']]
        info['median_common_seconds']=float(np.median(common)) if common else None
        info['no_harm']=all(total['remaining'][k]<=total[arm][k] for k in ('collision','front','rear','stopped','timeout'))
        pairs[arm]=info
    gate=dict(boundaries_zero=all(v['boundary']==0 for v in total.values()),
              remaining_clear_ci=pairs['split']['clear']['ci_pp'][0]>0,
              remaining_arrival_ci=pairs['split']['goal']['ci_pp'][0]>0)
    for arm in TEST[:-1]:
        info=pairs[arm]
        gate[arm+'_retention']=not info['goal']['lost'] and not info['clear']['lost']
        gate[arm+'_gain']=all(info[k]['gain']>0 for k in ('goal','clear'))
        gate[arm+'_no_harm']=info['no_harm']
    return dict(total=total,pairs=pairs,gate=gate,passed=all(gate.values()))

def run(role):
    cal.resource()
    if role in ('dry','prepare'):return register(role=='dry')
    d=read(AUTH);leases.verify_inputs(d);guard()
    assert d['cards']==cards() and d['roles']==ROLES
    if role!='zero':end(ROLES[ROLES.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
        files=[HERE,PROTO,CHAIN,AUTH,SOURCES,Path(net.__file__),*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['physics'],a['analysis']['passed'],flush=True);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return prev.native(work,d,role)
        if role in ('train','test'):
            if role=='test':
                assert end('fit')['train_sha']==fixed.sha(OUT/'train/RESULT.json')
                write(work/'FIT_SEAL.json',dict(sha=fixed.sha(OUT/'fit/RESULT.json')))
            slots=smt.supervise(work,d,role,HERE)
            return [slots[j%16][str(j//16)] for j in range(len(jobs(d,role)))]
        if role=='train_geometry':
            labels,_,n,_=collect(work,d,'train',True)
            assert n>0 and labels==end('fit')['labels']
            return dict(counts=counts(labels),geometry=n)
        if role in ('fit','train_audit'):
            cold=role=='train_audit'
            labels,traces,_,T=collect(work,d,'train',False)
            models=net.train(T,traces,labels,guard,cold=cold)
            result=dict(models=models,labels=labels,train_sha=fixed.sha(OUT/'train/RESULT.json'))
            if not cold:return result
            assert result==end('fit')
            assert end('train_geometry')['counts']==counts(labels)
            return dict(counts=counts(labels),geometry=end('train_geometry')['geometry'],discarded=sum(len(m['updates']) for m in models.values()),
                states={a:m['sha'] for a,m in models.items()},sha=fixed.sha(OUT/'fit/RESULT.json'))
        if role in ('score','test_audit'):
            cold=role=='test_audit'
            labels,_,n,_=collect(work,d,'test',cold)
            result=dict(labels=labels,analysis=paired(labels,cold),test_sha=fixed.sha(OUT/'test/RESULT.json'))
            if not cold:return result
            assert result==end('score')
            return dict(counts=counts(labels),geometry=n,sha=fixed.sha(OUT/'score/RESULT.json'))
        assert role=='audit'
        a=end('train_audit');b=end('test_audit');fit=end('fit');score=end('score')
        assert read(OUT/'test/FIT_SEAL.json')==dict(sha=fixed.sha(OUT/'fit/RESULT.json'))==dict(sha=a['sha'])
        assert fixed.sha(OUT/'score/RESULT.json')==b['sha']
        assert fixed.sha(OUT/'train/RESULT.json')==fit['train_sha'] and fixed.sha(OUT/'test/RESULT.json')==score['test_sha']
        assert [a['counts']['n'],b['counts']['n']]==[64,128]
        counts_all=counts(fit['labels']+score['labels'])
        assert counts_all['steps']<=d['maximum']
        updates={k:len(v['updates']) for k,v in fit['models'].items()}
        assert sum(updates.values())==a['discarded']==18
        assert a['geometry'] and b['geometry']
        return dict(state='AUDIT_PASS',physics=counts_all['steps'],decisions=counts_all['decisions'],
            geometry_rechecked=a['geometry']+b['geometry'],train=a['counts'],test=b['counts'],
            analysis=score['analysis'],actor_updates=updates,cold_discarded=a['discarded'],states=a['states'],
            distinct_trained=len(set(a['states'].values())),missing=0,score_sha=b['sha'])
    result=l.record(work,execute)
    print(role,'PASS',len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        smt.worker(sys.argv[2],int(sys.argv[3]),prev.native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            role=sys.argv[1]
            assert role in ['dry','prepare',*ROLES]
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:run(role)
            except BaseException:
                import traceback
                if OUT.is_dir():write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise

