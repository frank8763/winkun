"""T911 only: preserve T908's actuator conversion and isolation, replace policy with MIT RVO."""
import sys,os,fcntl,hashlib,traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
import t908_same_plant as harness
import t911_rvo as author
from t905_panel import fixed,base,leases,read,write,side
import t905_panel as t

ENTRY=Path(__file__).resolve()
DOC=base.DOC
PRE=DOC/'T911_PORT_PREFLIGHT.json'
DESIGN=DOC/'T911_PORT_DESIGN.json'
OUT=fixed.RUNS/'t911_port'
NAMES=['t911_rvo_port_00','t911_rvo_port_01']
ORIGINAL=harness.ENTRY
OriginalPort=harness.Port
old_review=harness.review
old_report=harness.report
assert __debug__

class Port(OriginalPort):
    def __init__(self,L,case,j,spec):
        super().__init__(L,case,j,spec)
        policy=type(self.ego.policy)
        self.ego.policy=policy()
        assert self.ego.policy.dt==.2 and self.ego.policy.sim.getTimeStep()==np.float32(.2)
        self.stationary=0
    def command(self,pose,k):
        a,b=self.ego,self.other
        xy=harness.mit.xy(self.card['motion'],k*100)
        if np.array_equal(xy,b.goal_global_frame):
            # In the MIT wrapper only, enforce zero preferred velocity for an agent at its exact goal.
            # The RVO simulator consumes the velocity, not the target.
            self.stationary+=1
            with patch.object(b,'goal_global_frame',xy+np.array([1.,0.])),patch.object(b,'pref_speed',0.):
                result=self.convert(pose,k)
                assert np.array_equal(a.policy.pref_vel_agents[1],[0.,0.])
            b.dynamics_model.update_ego_frame()
            return result
        return self.convert(pose,k)

    def convert(self,pose,k):
        a,b=self.env.agents
        motion=self.card['motion']
        xy=harness.mit.xy(motion,k*100)
        if k:
            for agent,x,yaw in ((a,pose[:2],pose[2]),(b,xy,b.heading_global_frame)):
                agent.vel_global_frame=(x-agent.pos_global_frame)/.2
                agent._store_past_velocities()
                agent.turning_dir=harness.turn(agent.turning_dir,yaw)
        a.pos_global_frame=pose[:2].copy()
        a.heading_global_frame=pose[2]
        b.pos_global_frame=xy
        a.dynamics_model.update_ego_frame()
        b.dynamics_model.update_ego_frame()
        u=np.asarray(a.policy.find_next_action({},self.env.agents,0),dtype=np.float32)
        assert np.isfinite(u).all() and 0<=u[0]<=a.pref_speed+1e-4
        speed=.12*float(u[0])/a.pref_speed
        drive=(speed-self.cal['intercept'])/self.cal['slope']
        steer=float(u[1])/(.2*speed*self.cal['gain']) if speed else 0.
        raw=np.array([drive,steer],dtype=np.float64)
        if sys.argv[1]=='audit':
            assert abs(raw[0]*self.cal['slope']+self.cal['intercept']-speed)<1e-12
            assert (not speed and not steer) or abs(.2*speed*self.cal['gain']*steer-float(u[1]))<1e-12
            assert abs(a.policy.sim.getAgentCollabCoeff(0)-.5)<1e-8
            if k:
                np.testing.assert_allclose(a.vel_global_frame,np.diff(self.poses[k-1:k+1,:2],axis=0)[0]*5,rtol=0,atol=1e-12)
                centers=harness.mit.positions(motion,np.arange(max(0,k-2),k+1)*100)
                np.testing.assert_allclose(b.past_global_velocities[:min(2,k)],np.diff(centers,axis=0)[::-1]*5,rtol=0,atol=1e-12)
        return u,raw,raw.clip(-1,1).astype('f4')

def review(L,q,j,ep,*args):
    row=old_review(L,q,j,ep,*args)
    with np.load(ep/'trace.npz') as data:
        speed,heading=data['location'].T
        spin=(speed==0)&(heading!=0)
        assert not data['actions'][spin,1].any()
        return dict(row,stationary_other=q.stationary,spin=int(spin.sum()))

def prepare():
    author.end('audit')
    for p in [author.OUT/'LOCAL_READBACK.json',fixed.RUNS/'t908_same_plant/LOCAL_READBACK.json']:
        t.check_receipt(p)
    assert read(author.OUT/'CHECKED_RESULTS.json')['measured']==8
    assert not any((base.BASE/n).exists() or fixed.authorization(n).exists() for n in NAMES)
    assert not OUT.exists() and not PRE.exists() and not DESIGN.exists()
    src=read(DOC/'T908_DESIGN.json')
    leases.verify_inputs(src)
    pins=dict(src['inputs'])
    for p in [ENTRY,ORIGINAL,*author.inputs(),author.AUTH,author.RUN,author.OUT/'first/ZERO.json',author.OUT/'CHECKED_RESULTS.json',
              author.OUT/'LOCAL_READBACK.json',DOC/'T908_DESIGN.json',fixed.RUNS/'t908_same_plant/LOCAL_READBACK.json']:
        pins[base.pin(p)]=fixed.sha(p)
    assert sum(c['limit'] for c in src['cards'].values())==306669
    identity=hashlib.sha256((fixed.sha(ENTRY)+fixed.sha(ORIGINAL)+fixed.sha(author.HERE)+author.NET_SHA+fixed.sha(author.PROTO)).encode()).hexdigest()
    write(PRE,dict(inputs=pins,policy=identity,cards=src['cards'],cal=src['cal'],physics=0,optimizer=0))
    OUT.mkdir()

def preflight(role):
    original=write
    def tag(path,record):
        if path==DESIGN:
            for jobs in record['blocks'].values():
                for j in jobs:
                    assert j['arm']=='SA_CADRL_port'
                    j['arm']='MIT_RVO_port'
        original(path,record)
    with patch.object(harness,'write',tag):
        harness.preflight(role)

def setup():
    harness.ENTRY,harness.PROTOCOL,harness.PRE,harness.DESIGN,harness.OUT,harness.NAMES=ENTRY,author.PROTO,PRE,DESIGN,OUT,NAMES
    harness.auth=author
    harness.Port=Port
    harness.review=review

if __name__=='__main__':
    setup()
    mode,*args=sys.argv[1:]
    if mode in ('prepare','first','cold','report'):
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            t.guard()
            try:
                if mode in ('first','cold'):preflight(mode)
                elif mode=='prepare':prepare()
                else:old_report()
            except BaseException:
                if OUT.exists() and not (OUT/(mode+'_FAILED.json')).exists():
                    write(OUT/(mode+'_FAILED.json'),dict(error=traceback.format_exc()))
                raise
    else:
        assert all(j['arm']=='MIT_RVO_port' for jobs in read(DESIGN)['blocks'].values() for j in jobs)
        harness.run(mode,args)
