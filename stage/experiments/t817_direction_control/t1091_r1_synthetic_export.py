"""In-memory sensor/plant fixtures, no model, physics or training. Test the complete serialization path."""
import copy
import math
from collections import deque
import sys
import numpy as np
import t1091_r1_cold as cold
import t1091_r1_exporter as x
import t1091_r1_export_contract_validator as original


def fixture(family,b,status,length,folder,units):
    # Use only the observation methods on a mock. No simulator instance or MjData.
    sys.path.insert(0,str(x.V1))
    from phase10_scene_e2e_env import Phase10SceneE2ELidarEnv as Env
    class Mock:
        HISTORY_FRAMES=4
        OBS_DIM=112
        _goal_state=Env._goal_state
        _clearance=staticmethod(Env._clearance)
        _history_frame=Env._history_frame
        _observation=Env._observation
        history=deque(maxlen=4)
        goal_xy=np.array([1.56,-.13])
        def _pose(self):
            return (*q['pose'],*q['velocity'])
        def _lidar48(self):
            return (np.array(q['ray_m'])/6).astype('f4')
    env=Mock()
    limits=dict(wheel=5.,steer=.45,ctrl=[[-.45,.45]]*2+[[-5,5]]*2)
    frames=[]
    inner=deque(maxlen=4)
    for i in [0]+[k*100-j for k in range(1,6) for j in [3,2,1,0]]:
        a=x.draw(int(family[-2:]),b,(i-1)//100)[0] if i else [0.,0.]
        q=dict(time=i*.002,step=i,prev=a,pose=[.0003*i,.02,.12],velocity=[.04,-.2,.25],
               goal=env.goal_xy.tolist(),ray_m=np.minimum(np.arange(48)*.15+.01+.0001*i,6).tolist())
        inner.append(q)
        if not i:
            inner.extend([q]*3)
        env.prev_action=np.array(a,dtype='f4')
        obs=env._observation(bool(i))
        if i%100==0:
            v=[.1,-.12,.43,-.25]
            count=100 if i else 0
            p=np.r_[obs,1-i/900,np.array(v)/[.5,.5,3,3],a,count/100].astype('f4')
            frames.append(dict(step=i,time=q['time'],packet=p.tolist(),previous=a,previous_count=count,
                inner=list(inner),front_steer=v,mask=[d<6 for d in q['ray_m']],valid=[True]*48,role_ids=[-1]*48))
    pre=x.freeze(family,b,frames,limits,units,True)
    center=x.physical(pre['action_normalized'],limits)
    ticks=[]
    for i in range(1,length+1):
        ticks.append(dict(time=(i+500)/500,step=i+500,center=center,ctrl=x.transform(center,limits)[1],
                          gap=[.8,0. if i==length and status=='collision' else .051],
                          status=status if i==length else 'running'))
    path=folder/f'fixture_{b}.json'
    x.write(path,dict(pre=pre,ticks=ticks,frames=frames,limits=limits))
    raw=x.read(path)
    return x.finish(raw['pre'],raw['ticks'],limits),raw


def run(folder):
    folder.mkdir()
    unit=x.unit_map()
    path=folder/'FIELD_UNIT_MAP.json'
    x.write(path,unit)
    bounds=cold.check_units(x.read(path))
    records=[]
    for b,(status,length) in enumerate([('running',300),('running',300),('running',300),('timeout',300),
                    ('collision',125),('arrival',135),('offroad',184),('timeout',85),('missing',155),('running',300)]):
        family=list(x.design())[0 if b<9 else 2]
        r,w=fixture(family,b,status,length,folder,x.sha(path))
        for f in w['frames']:
            cold.packet(f)
        cold.validate(r,w['pre'],w['frames'],w['ticks'],w['limits'],bounds,x.sha(path))
        records.append(r)
    x.bundle(folder,records)
    rows=[x.json.loads(s) for s in (folder/'manifest.jsonl').read_text().splitlines()]
    assert rows==records
    assert original.row_schema_gate(rows)['status']==original.time_gate(rows)['status']==original.unit_gate(unit)['status']=='PASS'
    cold.recount(rows,x.read(folder/'support_contract.json'))
    rejected=[]
    def reject(name,func):
        try:
            func()
        except (AssertionError,ValueError):
            rejected.append(name)
        else:
            raise RuntimeError(name)
    for name,idx,field,value in [
        ('future_sensor',0,'sensor_time_s',[0,.2,.4,.6,.8,1.01]),('nonmonotone',0,'sensor_time_s',[0,.2,.4,.3,.8,1.]),
        ('wrong_step',0,'physics_step_index',499),('nan',0,'decision_time_s',math.nan),
        ('short_history',0,'observation',rows[0]['observation'][1:]),('mask_shape',0,'visible_mask',[[True]*48]*5),
        ('action_outside',0,'action_normalized',[.91,0.]),('global_box',0,'action_support_low',[-1,-1]),
        ('censored_as_safe',7,'y_collision',0),('partial_regression',6,'eligible_regression',True),
        ('collision_as_safe',4,'y_collision',0),('wrong_mm',0,'c_f_mm',.8),
        ('brier_missing',8,'eligible_brier',True),('predecision_event',4,'event_time_s',-.1)]:
        reject(name,lambda:cold.check_row(dict(rows[idx],**{field:value}),bounds))
    bad=copy.deepcopy(unit)
    bad['entries'][115]['unit']='m/s'
    reject('wrong_steering_rate_unit',lambda:cold.check_units(bad))
    bad=copy.deepcopy(w['frames'][1])
    bad['packet'][0]=1-bad['packet'][0]
    reject('inverted_range',lambda:cold.packet(bad))
    bad=copy.deepcopy(w['ticks'])
    bad[0]['ctrl'][2]+=.02
    reject('wrong_actuator',lambda:x.finish(w['pre'],bad,w['limits']))
    bad=copy.deepcopy(w['ticks'])
    bad[0]['step']=500
    reject('label_at_cutoff',lambda:x.finish(w['pre'],bad,w['limits']))
    reject('fixed_three',lambda:x.support(rows[:3]))
    rr=rows[0]
    c=dict(rr,label_hash='changed',row_hash='conflict')
    u=dict(rr,start_id=None,row_hash='unresolved')
    kept,q=x.canonical([rr,rr,c,u])
    assert not kept and [len(v) for v in q.values()]==[1,2,1]
    assert x.transform([4.9,.45],w['limits'])[2]==[True,False,False,True]
    assert x.transform([4.9,-.45],w['limits'])[2]==[False,True,True,False]
    sys.path.insert(0,str(x.V7))
    import stage9_runtime_fullplant_fix_v5_2 as plant
    assert x.Path(plant.__file__).resolve()==x.PLANT and plant.STAGE17_E1E_REAR_DIFF_GAP_SCALE==2.
    for a in [x.LOW,x.HIGH,[.4,0.],[.32,.27],[.32,-.27]]:
        w0,c0=x.physical(a,w['limits'])
        expected=[*plant.ackermann(c0),*plant.rear_differential(c0,w0)]
        cold.same(x.transform([w0,c0],w['limits'])[0],expected)
        cold.same(cold.action(a,w['limits'])[1],expected)
    result=dict(production_plant_cases=5,status='PASS',synthetic_only=True,physics_steps=0,rows=len(rows),negative_tests=rejected,
        quarantine=q,signed_saturation=True,original_checks=['row_schema_gate','time_gate','unit_gate'],
        terminal_cases=[r['terminal_status'] for r in rows],**x.BASE)
    x.write(folder/'RESULT.json',result)
    print(result)


if __name__=='__main__':
    with x.locked():
        guard=x.Guard()
        if sys.argv[1]=='test':
            import tempfile
            with tempfile.TemporaryDirectory(dir=x.RUNS) as tmp:
                run(x.Path(tmp)/'unit')
        else:
            assert sys.argv[1]=='seal'
            x.OUT.mkdir()
            run(x.OUT/'synthetic')
