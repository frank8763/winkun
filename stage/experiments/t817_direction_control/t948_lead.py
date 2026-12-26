"""Bounded frozen-policy contact forecasting. The scoring process cannot act on the simulator."""
import sys,fcntl,time,os,math
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t947_calibrate as cal
import t945_clear as old
import t948_predict as pred
import t948_score as score
import t948_sensor as sensor
from t945_clear import pilot,w,oldrun,legacy,p,l,t,fixed,base,smt,leases,read,write,end,guard,tracks
HERE=Path(__file__).resolve()
OUT=fixed.RUNS/'t948_lead'
AUTH=base.DOC/'T948_LEAD_AUTHORIZATION.json'
PROTO=base.DOC/'T948_LEAD_PROTOCOL.md'
FROZEN=old.OUT/'fit/RESULT.json'
ORDER=['zero','verify','train','fit','test','score','audit','close']
for mod in [pilot,w,oldrun,legacy]:
    mod.OUT=OUT;mod.AUTH=AUTH
def cards():
    result={}
    for group,(x0,y0,phase) in enumerate([(-3.271,-1.782,.13),(-2.531,1.947,.47),(-2.941,-2.114,.28),(-3.372,.932,.62)]):
        for i,s in enumerate([1.,-1.]):
            for j,kind in enumerate(('front','rear','slant','offset')):
                x=x0-.113*i-.038*j;y=y0+.223*i+.047*j
                tf=[9.87,12.85,11.96,10.37][j]+phase
                tb=[11.88,10.24,10.82,11.31][j]+phase
                xf=[1.87,2.04,1.91,2.13][j]+.04*phase
                xb=[.14,.01,.21,-.54][j]+.055*phase
                vf,vb=[(0.,0.),(0.,0.),(-.026,.021),(-.019,.012)][j]
                yf=1.945+.05*phase;yr=2.025+.045*phase
                org=[[x+xf-vf*tf,y+s*yf],[x+xb-vb*tb,y-s*yr],[x+3.21,y-s*1.38]]
                paths=[[[tf+9.,vf,-s*yf/tf]],[[tb+9.,vb,s*yr/tb]],[[15.,.029,-s*.11]]]
                result[f'{group}{i}{kind}']=dict(pose=[x,y,0.],goal=[x+2.74+.027*group,y],limit=p.CAP,
                                                    org=org,paths=paths,radii=[.26,.238,.219])
    return result
def register():
    assert not OUT.exists() and not AUTH.exists()
    for f in [cal.OUT/'LOCAL_READBACK.json',old.OUT/'LOCAL_READBACK_FINAL.json']:t.check_receipt(f)
    audit=read(cal.OUT/'audit/RESULT.json')
    assert audit['state']=='AUDIT_PASS' and audit['qualified'] and audit['counts']['stress_passed']==87
    assert sum(v['passed'] for v in audit['counts']['groups'].values())==204
    starts=[read(f) for folder in (cal.OUT,old.OUT) for f in folder.rglob('START.json')]
    assert all(fixed.base.service.startticks(r['pid'])!=r['ticks'] for r in starts)
    prior=read(old.AUTH);leases.verify_inputs(prior)
    new=cards()
    extra=[base.DOC/('T'+n+'_AUTHORIZATION.json') for n in
        ['916_YIELD','917_RISK','920_PAIR','921_DELAY','923_WINDOW','924_JOINT','927_TRIO','928_TRIAL',
         '931_REFRESH','934_TRIAL','938_SPEEDCHECK','939_ESCAPE','942_DUAL','945_CLEAR']]
    d=l.y.provenance(new,extra)
    d['inputs'].update(prior['inputs'])
    for path in (HERE,PROTO,Path(sensor.__file__),Path(pred.__file__),Path(score.__file__),cal.HERE,cal.AUTH,
                 cal.PROTO,cal.OUT/'LOCAL_READBACK.json',cal.OUT/'audit/RESULT.json',cal.prev.HERE,Path(cal.prev.geo.__file__),
                 Path(cal.sensor.__file__),old.HERE,old.AUTH,FROZEN,old.OUT/'LOCAL_READBACK_FINAL.json',
                 Path(smt.__file__),Path(smt.team.__file__),Path(old.surface.__file__),Path(old.policy.__file__),
                 Path(w.__file__),Path(oldrun.__file__),Path(legacy.__file__),Path(p.__file__),cal.prev.MJB):
        d['inputs'][base.pin(path)]=fixed.sha(path)
    for card in new.values():tracks(card)
    assert len(set(tuple(v['pose']) for v in new.values()))==32
    d.update(roles=ORDER,theta=prior['theta'],maximum=96*p.CAP,arms=score.ARMS,cpus=smt.topology(),
             starts=starts,resource=cal.resource(),actor_updates=0,panel=False,dsrnn=False,
             threshold=.5,lead_steps=[200,400],max_bytes=2**30,role_seconds=1800)
    leases.verify_inputs(d);guard();write(AUTH,d);OUT.mkdir()
    print('T948 REGISTERED',len(d['inputs']),d['min_gap'],fixed.sha(AUTH),flush=True)

class Actor(old.Actor):
    def __init__(self,L,arm,model,card,cfg):
        if arm!='T945':
            assert arm in ('T917','T934','brake')
            super().__init__(L,arm,model,card,cfg);return
        self.q=old.policy.make(L,cfg['theta'],read(FROZEN)['safe']['weights'],None,True)
        self.L=L;self.hidden=None;self.ctrl=None;self.sat=[0,0];self.spin=0
        base.set_stream(self.q,None)
    def command(self,k,x,pose,centers):
        return super().command(k,x,None,None)

def jobs(d,role):
    assert role in ('train','test')
    keys=sorted(k for k in d['cards'] if k[0] in ('01' if role=='train' else '23'))
    return [(key,arm,dict(theta=d['theta'],offset=[-1.,0.] if arm=='brake' else None))
            for arm in score.ARMS for key in keys]
legacy.jobs=jobs
legacy.Actor=w.Actor=oldrun.Actor=Actor

def native(work,d,role,i=None):
    with patch.object(p,'episode',sensor.measured):
        return legacy.native(work,d,role,i)
def collect(L,d,role,ctx):
    result=[];frames=0
    for j,(r,q,z,a,c) in enumerate(legacy.verify(L,d,role)):
        ep=OUT/role/f'slot{j%16}'/str(j//16)
        frames+=sensor.validate(ep,r,a,ctx,c,tracks,p,guard)
        assert bool(len(a)>500 and a[-1,3] and np.linalg.norm(a[-1,:2]-a[-501,:2])<.025)==r['stopped_hit']
        x=pred.features(z['states'])
        assert x.shape==(len(z['states']),2,len(pred.NAMES)) and np.isfinite(x).all()
        if ctx is not None:
            # Truncate before the original next decision. No access to subsequent outcomes.
            cut=len(x)//2
            np.testing.assert_array_equal(x[:cut],pred.features(z['states'][:cut]))
        result.append((r,z,a,x))
    assert len(result)==48
    return result,frames
def offline(work,d,role):
    with ExitStack() as stack:
        L,N=l.bind(stack,work,14);sys.argv[1]='audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,base.core.forbid))
        if role=='fit':
            data,_=collect(L,d,'train',None)
            return score.training(data,guard)
        if role=='score':
            data,_=collect(L,d,'test',None)
            return score.evaluate(data,d,end('fit'),work,False,guard)
        assert role=='audit'
        guard();N.start(6,time.time()+1790);stack.callback(N.close)
        key=sorted(d['cards'])[0];h,_=tracks(d['cards'][key])
        with patch.object(p.sc,'layout',lambda model,card:p.layout(model,h)):
            session,_=p.sc.opened(d,key,N.worker,guard,work)
        stack.callback(session.close)
        m=session.env.model
        ctx=mj,m,mj.MjData(m),old.surface.geometry_pairs(session.env)
        train,n1=collect(L,d,'train',ctx)
        fit=score.training(train,guard)
        assert fit==end('fit')
        test,n2=collect(L,d,'test',ctx)
        metrics=score.evaluate(test,d,fit,OUT/'score',True,guard)
        assert metrics==end('score')
        assert set(r['key'] for r,_,_,_ in train).isdisjoint(r['key'] for r,_,_,_ in test)
        total=fit['physics']+metrics['physics']
        assert total<=d['maximum']
        for tag in ['train','test']:
            for j,cpu in enumerate(smt.CPUS):
                assert read(OUT/tag/f'slot{j}/START.json')['cpu']==cpu
            assert read(OUT/tag/'FIT_SEAL.json')==dict(sha256=fixed.sha(OUT/'fit/RESULT.json') if tag=='test' else None)
        return dict(state='AUDIT_PASS',physics=total,missing=0,actor_updates=0,global_validation=False,
                    geometry_rechecked=n1+n2,decision_replays=sum(len(x) for _,_,_,x in train+test),
                    summary=metrics['summary'],train=fit['totals'],test=metrics['totals'],packet_scores=metrics['packet_scores'],
                    eligible=metrics['eligible'],fit_sha=fixed.sha(OUT/'fit/RESULT.json'),score_sha=fixed.sha(OUT/'score/RESULT.json'))
def run(role):
    cal.resource()
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(ORDER[ORDER.index(role)-1])
    if role=='close':
        a=end('audit')
        assert a['state']=='AUDIT_PASS' and a['score_sha']==fixed.sha(OUT/'score/RESULT.json')
        files=[HERE,PROTO,AUTH,Path(pred.__file__),Path(score.__file__),Path(sensor.__file__),
               *sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files),a['eligible']);return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):return native(work,d,role)
        if role in ('fit','score','audit'):return offline(work,d,role)
        write(work/'FIT_SEAL.json',dict(sha256=fixed.sha(OUT/'fit/RESULT.json') if role=='test' else None))
        slots=smt.supervise(work,d,role,HERE)
        return [slots[j%16][str(j//16)] for j in range(48)]
    result=l.record(work,execute)
    print(role,'PASS',result.get('totals',result.get('eligible',len(result))) if isinstance(result,dict) else len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':smt.worker(sys.argv[2],int(sys.argv[3]),native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(sys.argv[1])
