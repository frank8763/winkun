"""Independent replay of measurements at saved poses. No simulated time advances and no learning."""
import collections
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

import t1091_r1_cold as c
from t1091_r1_exporter import Guard, locked  # isolation only
import t1091_r1_export_contract_validator as schema

ROOT=Path(__file__).resolve().parents[3]
O=ROOT/'stage/runs/t817_direction_control/t1091_r1_export_smoke_v1'
F=O/'export'
A=O/'audit'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
lines=lambda p:[json.loads(s) for s in p.read_text().splitlines()]


def write(p,a):
    with p.open('x') as f:
        json.dump(a,f,allow_nan=False,ensure_ascii=False,indent=2,sort_keys=True)
        f.write('\n')


def retired(w):
    x=read(w/'START.json')
    path=Path('/proc')/str(x['pid'])/'stat'
    assert not path.exists() or int(path.read_text().rsplit(')',1)[1].split()[19])!=x['ticks']
    assert x['cpu']==[14]
    return x


def check_tree():
    assert sha(O/'REGISTRATION.json')==read(O/'native/START.json')['auth']==read(O/'CONTINUATION.json')['parent_sha']
    assert sha(O/'CONTINUATION.json')==read(O/'remaining/START.json')['auth']
    for k,v in read(O/'REGISTRATION.json')['sources'].items():
        p=ROOT/k
        saved=O/'initial_sources'/p.name
        assert sha(saved if saved.exists() else p)==v,k
    for k,v in read(O/'CONTINUATION.json')['sources'].items():
        assert sha(ROOT/k)==v,k
    return [retired(O/w) for w in ['native','remaining']]


class World:
    def __init__(self):
        import mujoco as mj
        import t947_range as rangecheck
        sys.path.insert(0,str(ROOT/'stage/experiments/t761_shared_native_transfer'))
        import t761_geometry
        self.mj=mj
        self.measure=rangecheck.measure
        self.refit=t761_geometry.refit_world
        model=ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/assets/phase10_original_scene.mjb'
        self.m=m=mj.MjModel.from_binary_path(str(model))
        m.opt.timestep=.002
        self.d=mj.MjData(m)
        self.g=[m.geom(f'real_circle_obs_{i}').id for i in range(5)]
        self.parts=[i for i in range(m.ngeom) if m.geom_bodyid[i] and
            (m.geom_contype[i]&m.geom_conaffinity[self.g[0]] or m.geom_contype[self.g[0]]&m.geom_conaffinity[i])]
        assert len(self.parts)==26
        self.certificates=0
        self.max_gap_err=0.
        self.max_ray_err=0.

    def reset(self,card):
        self.card=card
        m=self.m
        for i in range(1,22):
            if i not in self.g:
                m.geom_pos[i]=[50.+10*i,40.,.25]
                for j in range(int(m.body_bvhadr[0]),int(m.body_bvhadr[0]+m.body_bvhnum[0])):
                    if m.bvh_nodeid[j]==i and (m.bvh_child[j]==-1).all():
                        m.bvh_aabb[j,:3]=m.geom_pos[i]
        for i,g in enumerate(self.g):
            m.geom_size[g,:2]=[card['radius'][i],.25]
            m.geom_pos[g]=[*card['origin'][i],.25]
        self.refit(m,self.g)
        # Use mj_geomDistance on each explicit pair. The world BVH is not used
        # for the minimum. Refit it independently at ray and contact checks.
        self.start=np.array(card['origin'])
        self.velocity=np.array(card['velocity'])

    def position(self,qpos,step,refit):
        m,d=self.m,self.d
        m.geom_pos[self.g,:2]=self.start+(step/500)*self.velocity
        if refit:
            self.refit(m,self.g)
        d.qpos[:]=qpos
        self.mj.mj_forward(m,d)
        assert d.time==0

    def check_frame(self,f):
        self.position(f['qpos'],f['step'],True)
        q=f['inner'][-1]
        px,py,yaw=q['pose']
        v=f['qpos']
        c.same([px,py,yaw],[v[0],v[1],math.atan2(2*(v[3]*v[6]+v[4]*v[5]),1-2*(v[5]**2+v[6]**2))])
        c.same(q['velocity'],[f['qvel'][i] for i in [0,1,5]])
        c.same(f['front_steer'],[v[7],v[9],f['qvel'][6],f['qvel'][8]])
        c.same(f['rear_qvel'],f['qvel'][10:12])
        origin=np.array([px+.48*math.cos(yaw),py+.48*math.sin(yaw),.36])
        gid=np.array([-1],dtype='i4')
        for j,angle in enumerate(np.linspace(-math.pi*.75,math.pi*.75,48,dtype='f4')):
            a=yaw+float(angle)
            dist=self.mj.mj_ray(self.m,self.d,origin,np.array([math.cos(a),math.sin(a),0.]),
                                np.ones(6,dtype='u1'),1,int(self.m.geom_bodyid[23]),gid)
            role=self.g.index(gid[0]) if 0<=dist<6 and gid[0] in self.g else -1
            assert f['role_ids'][j]==role
            err=abs(q['ray_m'][j]-(min(dist,6.) if dist>=0 else 6.))
            self.max_ray_err=max(self.max_ray_err,err)
            assert err<=1e-9,(f['step'],j,err)

    def check_tick(self,z):
        # Compute minima independently over 52 body/person pairs, not saved minima.
        self.position(z['qpos'],z['step'],bool(z['contact']))
        hit=set()
        if z['contact']:
            hit={(int(r.geom1),int(r.geom2)) for r in self.d.contact}
            hit|={(b,a) for a,b in hit}
        for person,g in enumerate(self.g[:2]):
            best=1.
            for i in self.parts:
                raw=self.mj.mj_geomDistance(self.m,self.d,i,g,1.,None)
                if raw<=0 or self.m.geom_type[i]==6 and math.hypot(self.d.geom_xmat[i,2],self.d.geom_xmat[i,5])<=1.000001e-10:
                    if raw<=0 and not z['contact'] and not hit:
                        # A fresh broad-phase for the contact predicate in a nonpositive-distance case.
                        self.position(z['qpos'],z['step'],True)
                        hit={(int(r.geom1),int(r.geom2)) for r in self.d.contact}
                        hit|={(b,a) for a,b in hit}
                    out=self.measure(self.mj,self.m,self.d,i,g,hit,True)
                    self.certificates+=int(out['method']=='interval')
                    raw=out['gap']
                best=min(best,raw)
            err=abs(z['surface'][person]-best)
            self.max_gap_err=max(self.max_gap_err,err)
            assert err<2e-8,(z['step'],person,best,z['surface'])
            name=self.m.geom(g).name
            if name in z['contact']:
                assert any((i,g) in hit for i in self.parts)
                best=0.
            assert abs(z['gap'][person]-best)<2e-8


def audit(guard):
    pids=check_tree()
    reg=read(O/'REGISTRATION.json')
    units=read(F/'FIELD_UNIT_MAP.json')
    unitsha=sha(F/'FIELD_UNIT_MAP.json')
    bounds=c.check_units(units)
    assert unitsha==sha(O/'native/FIELD_UNIT_MAP.json')==sha(O/'synthetic_corrected/FIELD_UNIT_MAP.json')
    w=World()
    rows=lines(F/'manifest.jsonl')
    assert schema.row_schema_gate(rows)['status']==schema.unit_gate(units)['status']==schema.time_gate(rows)['status']=='PASS'
    assert len({(r['observation_hash'],r['action_hash']) for r in rows})==len({r['row_hash'] for r in rows})==len(rows)
    assert len({(r['episode_id'],r['decision_index']) for r in rows})==len(rows)
    for k in ['conflict_quarantine','unresolved_quarantine','duplicate_aliases']:
        assert read(F/(k+'.json'))==[]
    episodes={}
    times=[]
    packet_error=[]
    control_error=[]
    masks=[]
    seen=collections.Counter()
    by_role=collections.Counter()
    keys=collections.defaultdict(list)
    frozen={}
    captured=0
    splits=read(F/'split_manifest.json')
    assert set(splits)==set(reg['cards'])
    for f,card in reg['cards'].items():
        j=int(hashlib.sha256(('T1091-R1-layout-split-v1|'+f).encode()).hexdigest(),16)%100
        assert splits[f]==card['split']==('TRAIN' if j<60 else 'CALIBRATION' if j<75 else 'DEVELOPMENT' if j<85 else 'HOLDOUT')
        assert splits[f]!='HOLDOUT'
        w.reset(card)
        for b in range(4):
            guard.check(True)
            name=f+f'-b{b}'
            ep,=[p/name for p in [O/'native',O/'remaining'] if (p/name).is_dir()]
            limits=read(ep/'limits.json')
            assert limits==read(O/'zero_bound/RESULT.json')['reset'][f]['limits']
            assert limits['wheel']==5 and abs(limits['steer']-math.radians(25))<1e-12
            ticks,frames,pre,cmds=[lines(ep/(k+'.jsonl')) for k in ('ticks','frames','pre','commands')]
            done=read(ep/'DONE.json')
            assert len(ticks)==done['steps']<=900 and len(frames)==len(cmds)==math.ceil(len(ticks)/100)
            assert done['status']==ticks[-1]['status']!='running'
            assert len(frames)-5==len(pre)==done['rows']
            assert c.hash_obj(frames[0])==read(O/'zero_bound/RESULT.json')['reset'][f]['initial']
            for k,(q,command) in enumerate(zip(frames,cmds,strict=True)):
                assert q['time']==command['time'] and q['step']==k*100==command['step']
                if k:
                    assert q['time']==ticks[k*100-1]['time'] and q['qpos']==ticks[k*100-1]['qpos']
                    assert q['previous']==cmds[k-1]['a'] and q['previous_count']==100
                seed=[109118,int(f[-2:]),0 if k<5 else b+1,k]
                assert command['key']==seed
                c.same(command['a'],np.random.Generator(np.random.PCG64(seed)).uniform([.08,-.96],[.76,.96]).astype('f4'),0)
                packet_error.append(c.packet(q))
                w.check_frame(q)
                for person in [0,1]:
                    by_role[person]+=int(person in q['role_ids'])
            assert frozen.setdefault(f,c.hash_obj(frames[:6]))==c.hash_obj(frames[:6])
            last=0.
            for i,z in enumerate(ticks,1):
                guard.check()
                assert i==z['step'] and last<z['time']
                last=z['time']
                times.append(abs(last-i/500))
                assert times[-1]<1e-10
                cmd=cmds[(i-1)//100]
                assert cmd['a']==z['entered']
                pair,raw,v,sat=c.action(z['entered'],limits)
                c.same(z['center'],pair)
                c.same(z['ctrl'],v)
                control_error.append(max(abs(a-b) for a,b in zip(z['ctrl'],v)))
                seen['saturated_steps']+=int(any(sat))
                assert (z['status']=='running')==(i<len(ticks))
                coll,arr,timeout,boundary=z['flags']
                assert coll==bool(z['contact']) and boundary==(max(map(abs,z['qpos'][:2]))>7.5)
                assert timeout==(i==900 and not coll and not arr)
                assert z['status']==('collision' if coll else 'offroad' if boundary else 'arrival' if arr else 'timeout' if timeout else 'running')
                w.check_tick(z)
            rs=[r for r in rows if r['episode_id']==name]
            assert len(rs)==len(pre)
            for k,(r,p) in enumerate(zip(rs,pre,strict=True),5):
                assert not r['synthetic'] and r['branch']==b and r['layout_family_id']==f
                assert r['split']==splits[f] and r['decision_index']==k and r['action_normalized']==cmds[k]['a']
                c.validate(r,p,frames,ticks,limits,bounds,unitsha)
                keys[(f,k,r['observation_hash'])].append(r['action_normalized'])
                ids=[frame['role_ids'] for frame in frames[k-5:k+1]]
                masks.append(dict(row_hash=r['row_hash'],front=[[a==0 for a in v] for v in ids],
                                  rear=[[a==1 for a in v] for v in ids],source='simulator role IDs, audit only'))
            seen['steps']+=len(ticks)
            seen['frames']+=len(frames)
            captured+=len(rs)
            episodes[name]=dict(steps=len(ticks),status=done['status'],contacts=ticks[-1]['contact'],rows=len(rs))
    assert len(episodes)==12 and captured==len(rows)
    for f in splits:
        a,=[actions for (family,k,_),actions in keys.items() if family==f and k==5]
        assert len(a)==4 and np.linalg.matrix_rank(np.subtract(a,a[0]))==2
    ledger=b''.join((O/p/'steps.u8').read_bytes() for p in ['native','remaining'])
    assert ledger==b'1'*seen['steps'] and len(ledger)==read(F/'RESULT.json')['steps']<=reg['max_physics']
    sup=read(F/'support_contract.json')
    bound=c.recount(rows,sup)
    eligible=[r for r in rows if r['eligible_regression']]
    counts=dict(rows=len(rows),families=len(splits),episodes=len(episodes),complete=len(eligible),
                censored=sum(r['censoring_reason']!='none' for r in rows),collisions=sum(r['collision'] for r in rows))
    assert counts==read(F/'manifest_counts.json')
    assert all(r['y_collision'] is None and not r['eligible_brier'] for r in rows if r['censoring_reason']!='none')
    assert all(r['event_time_s'] is not None for r in rows if r['collision'])
    return dict(status='PASS_MEASUREMENT_AUDIT_ONLY',training='NO-GO',training_authorized=False,
        actor_updates=0,optimizer_steps=0,risk_head_fit=False,q_hat_fit=False,closed_loop_benefit='NOT_MEASURED',
        independent_checks=dict(frames=seen['frames'],unique_observation_action=len(rows),distinct_histories=len(keys),
             ray_tests=seen['frames']*48,body_person_distances=len(ledger)*52,interval_certificates=w.certificates,
             max_gap_abs_m=w.max_gap_err,max_ray_abs_m=w.max_ray_err,max_packet_abs=max(packet_error),
             max_time_abs_s=max(times),max_control_abs=max(control_error),saturated_steps=seen['saturated_steps'],
             frames_with_visible_front=by_role[0],frames_with_visible_rear=by_role[1],input_dimensions=120,physics_steps_added=0),
        episodes=episodes,counts=counts,terminal_counts=dict(collections.Counter(v['status'] for v in episodes.values())),
        total_steps=len(ledger),train_families_with_complete_rows=sorted({r['layout_family_id'] for r in eligible if r['split']=='TRAIN'}),
        window_cases=dict(collections.Counter(r['terminal_status']+'/'+r['clearance_scope'] for r in rows)),
        early_positive=sum(r['collision'] and not r['window_complete'] for r in rows),
        safe_negative_imputations=0,eligible_positive=sum(r['collision'] for r in eligible),
        support=dict(train_unique=sup['train_unique'],rank=sup['rank'],d_max=bound,outside=sup['outside'],
               queries=len(sup['queries']),max_dev=max(v['distance'] for v in sup['queries']),
               initial_histories=len(frozen),branches_per_initial_history=4,
               all_rows_unique_actions=len(set(tuple(r['action_normalized']) for r in rows)),actor_tested=False),
        split=splits,collectors_retired=pids,resources=guard.stats(),remote='NOT_VERIFIED'),masks


if __name__=='__main__':
    with locked():
        assert not A.exists()
        try:
            guard=Guard()
            result,masks=audit(guard)
            print(json.dumps({k:v for k,v in result.items() if k!='episodes'}))
            if sys.argv[1]=='seal':
                A.mkdir()
                write(A/'RESULT.json',result)
                write(A/'ROLE_MASKS_AUDIT_ONLY.json',masks)
        except BaseException:
            write(O/('audit_failure_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),new_steps=0))
            raise
