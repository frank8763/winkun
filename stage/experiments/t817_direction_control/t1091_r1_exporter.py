"""Stage contract smoke. Only new, clocked decisions. No learner or historical row import."""
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT/'stage/runs/t817_direction_control'
OUT = RUNS/'t1091_r1_export_smoke_v1'
DOC = ROOT/'stage/docs/day_20261206/global_static_fixed_panel'
V1 = ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v1'
V7 = V1.parent/'e2e_phase10_lidar_v7_curriculum'
ENV = V1/'phase10_scene_e2e_env.py'
STRICT = V7/'phase10_strict_mujoco_env.py'
PLANT = V7/'stage9_runtime_fullplant_fix_v5_2.py'
EX = HERE.parent
SUPPORT = 'local_uniform_drive_steer_v1'
LOW, HIGH = [0.08, -0.96], [0.76, 0.96]
SEED, HOLD, CAP, WINDOW = 109118, 100, 900, 300
DT = .002
SPLIT = 'T1091-R1-layout-split-v1'
LIMIT = 32 * 2**20
IDS = [f'observation_{i:03d}' for i in range(120)]
BASE = dict(actor_updates=0, optimizer_steps=0, risk_head_fit=False, q_hat_fit=False,
            training_authorized=False, closed_loop_benefit='NOT_MEASURED', remote='NOT_VERIFIED')


def dumps(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(',', ':'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(dumps(obj).encode()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    with p.open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
        f.write('\n')


def line(f, obj):
    f.write(dumps(obj)+'\n')
    f.flush()


def identity():
    pid = os.getpid()
    return dict(pid=pid, ticks=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]),
                cpu=sorted(os.sched_getaffinity(0)), wall_ns=time.time_ns())


@contextlib.contextmanager
def locked():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={14}
    assert Path('/sys/devices/system/cpu/cpu14/topology/thread_siblings_list').read_text().strip()=='14,30'
    assert shutil.disk_usage(ROOT).free > 40 * 2**30
    with contextlib.ExitStack() as stack:
        for p in [RUNS.parent/'.stage_writer.lock', RUNS/'.stage_writer.lock']:
            f=stack.enter_context(p.open('rb'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


class Guard:
    def __init__(self):
        sys.path.insert(0,str(EX/'retention_memory'))
        import resource_isolation
        self.snapshot=resource_isolation.snapshot
        self.start=time.monotonic()
        self.samples=self.waits=self.last=0
        self.min_mem=1e6
        self.check(True)

    def check(self, force=False):
        now=time.monotonic()
        if not force and now-self.last < .08:
            return
        while True:
            assert time.monotonic()-self.start < 210 and not (OUT/'STOP').exists()
            assert os.sched_getaffinity(0)=={14}
            mem=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20
            self.min_mem=min(self.min_mem,mem)
            self.samples+=1
            if not self.snapshot()['overlap'] and mem>4:
                break
            self.waits+=1
            time.sleep(.4)
        self.last=time.monotonic()

    def stats(self):
        self.check(True)
        return dict(samples=self.samples,waits=self.waits,minimum_available_GiB=self.min_mem,
                    cpu=14,sibling=30,gpu=False,phase_scope='resource metadata only',elapsed_s=time.monotonic()-self.start)


def unit_map():
    entries=[]
    def add(name,unit,scale,lo,hi,source,fn,expr=None):
        i=len(entries)
        entries.append(dict(field_id=IDS[i],channel_index=i,source_array='observation',name=name,
            stored_unit='1' if scale!=1 or unit in ('1','step') else unit,unit=unit,
            scale_transform=expr or f'clip(native / {scale}, {lo}, {hi})',
            physical_per_stored=scale,valid_range=[lo,hi],is_input=True,is_label=False,
            source=str(source.relative_to(ROOT)),producer=fn,status='SOURCE_MAPPED'))
    def beam(name,fn):
        add(name,'m',6,0,1,ENV,fn,'stored = capped range in m / 6. No return or range >= 6 m gives 1')
    for i in range(48):
        beam(f'ray_{i:02d}','_lidar48')
    for name,u,m,lo,hi in [('goal_distance','m',10,0,2),('sin_goal_bearing','1',1,-1,1),
              ('cos_goal_bearing','1',1,-1,1),('body_goal_x','m',10,-2,2),('body_goal_y','m',10,-2,2),
              ('body_vx','m/s',1,-2,2),('body_vy','m/s',1,-2,2),('base_qvel_5','rad/s',2,-2,2),
              ('planar_speed','m/s',1,0,2)]:
        add(name,u,m,lo,hi,ENV,'_goal_state')
    for a in ['drive','steer']:
        add('prev_native_'+a,'1',1,-1,1,ENV,'_observation')
    for n in ['global_min','front_min','left_min','right_min','all_mean']:
        beam(n,'_clearance' if 'min' in n else '_observation')
    for k in range(4):
        prefix=f'history_{k}_'
        for j in range(8):
            beam(prefix+f'mean_beams_{6*j}_{6*j+5}','_history_frame')
        for n,u,m,lo,hi in [('goal_distance','m',10,0,2),('goal_bearing','rad',math.pi,-1,1),
                             ('prev_drive','1',1,-1,1),('prev_steer','1',1,-1,1)]:
            add(prefix+n,u,m,lo,hi,ENV,'_history_frame')
    add('remaining_fraction','1',1,0,1,EX/'t200_residual_placement/common.py','observation','clip(1-step/cap,0,1)')
    for n,u,m in [('lf_steer','rad',.5),('rf_steer','rad',.5),('lf_steer_rate','rad/s',3),('rf_steer_rate','rad/s',3)]:
        add(n,u,m,-3,3,EX/'t251_actuator_recovery/actuator_support.py','packet')
    for n in ['prev_hold_drive','prev_hold_steer','prev_hold_length']:
        add(n,'step' if n.endswith('length') else '1',100 if n.endswith('length') else 1,
            0 if n.endswith('length') else -1,1,EX/'t255_overnight/mem_actor.py','packet',
            'previous_count / 100, 500 steps/s' if n.endswith('length') else 'previous normalized action')
    assert len(entries)==120 and all((ROOT/e['source']).is_file() for e in entries)
    return dict(entries=entries, entry_count=120, field_order=IDS,
        interpretation='unit names physical source. Clipping is lossy. History oldest first, reset padded. Outer history is six decisions.',
        sidecar_units=dict(pose=['m','m','rad'],velocity=['m/s','m/s','rad/s'],rear_qvel=['rad/s']*2,
            acceleration=['m/s^2','m/s^2'],action_normalized=['1','1'],action_physical=['rad/s','rad'],
            actuator_applied=['rad','rad','rad/s','rad/s'],label_clearance='m, upper capped at 1 m, mm = 1000*m',
            time='s',safety_line_mm=50),
        exclusions='rear wheel speeds and qacc are separate witnesses, not channels 113:117. Simulator IDs, labels and geometry are audit-only.')


def partition(family):
    j=int(hashlib.sha256((SPLIT+'|'+family).encode()).hexdigest(),16)%100
    return 'TRAIN' if j<60 else 'CALIBRATION' if j<75 else 'DEVELOPMENT' if j<85 else 'HOLDOUT'


def design():
    cards={}
    for j,(x,y,front,rear,vf,vr) in enumerate([
        (-3.114,-1.412,1.12,1.08,.19,.17),(-2.925,.187,1.05,.962,.20,.31),
        (-2.704,.986,1.22,1.16,.23,.21)],1):
        family=f'T1091-R1-smoke-{j:02d}'
        cards[family]=dict(pose=[x,y,0.],goal=[x+1.64,y+.022*j],limit=CAP,
            origin=[[x+.96,y+front],[x-.18,y-rear],[x+2.9,y+1.1],[x+3.1,y-1.7],[x+3.7,y+.15]],
            velocity=[[0.,-vf],[0.,vr],[0.,0.],[0.,0.],[0.,0.]],radius=[.22,.22,.21,.21,.21],
            split=partition(family))
    return cards


def draw(j,b,k):
    # Independent branch draws after a shared stochastic prefix. Draws do not depend on outcomes.
    key=[SEED,j,0 if k<5 else b+1,k]
    return np.random.default_rng(key).uniform(LOW,HIGH).astype('f4').tolist(),key


def physical(a,limits):
    return [((1+a[0])/2)**2*limits['wheel'], a[1]*limits['steer']]


def transform(pair,limits):
    w,c=pair
    r=.60/math.tan(abs(c)) if abs(c)>=1e-12 else math.inf
    if math.isinf(r):
        raw=[0.,0.,w,w]
    else:
        i,o=math.atan2(.6,r-.27),math.atan2(.6,r+.27)
        wi,wo=w*(r-.27)/r,w*(r+.27)/r
        raw=[i,o,wi,wo] if c>0 else [-o,-i,wo,wi]
    # Stage17 E1E wraps the base rear differential after the module's install hook.
    mean=(raw[2]+raw[3])*.5
    half_gap=(raw[3]-raw[2])*.5*2.
    raw[2:]=[mean-half_gap,mean+half_gap]
    applied=np.clip(raw,*np.array(limits['ctrl']).T)
    return raw,applied.tolist(),(np.array(raw)!=applied).tolist()


def freeze(family,b,frames,limits,unit_sha,synthetic=False):
    assert len(frames)==6
    f=frames[-1]
    k=f['step']//100
    obs=dict(sensor_time_s=[q['time'] for q in frames],sensor_step=[q['step'] for q in frames],
             observation=[q['packet'] for q in frames], visible_mask=[q['mask'] for q in frames],
             valid_mask=[q['valid'] for q in frames], observation_field_ids=IDS,unit_map_sha256=unit_sha)
    a,key=draw(int(family[-2:]),b,k)
    row=dict(**obs,episode_id=f'{family}-b{b}',layout_family_id=family,mirror_id=0,speed_variant_id=0,
         start_id=family+'-start',decision_index=k,decision_time_s=f['time'],physics_step_index=f['step'],
         feature_version='raw120-v1',split=partition(family),observation_hash=digest(obs),action_hash=digest(a),
         action_normalized=a,action_support_id=SUPPORT,action_support_low=LOW,action_support_high=HIGH,
         branch_source='shared_prefix_then_independent_PCG64_uniform',draw_seed=key,branch=b,
         conditional_density_before_float32=1/math.prod(np.subtract(HIGH,LOW)),future_window_s=WINDOW*DT,
         synthetic=synthetic)
    row['pre_action_hash']=digest(row)
    return row


def labels(row,ticks):
    # ticks is strictly post-decision. Terminal is specific to this window, never a later episode outcome.
    t=ticks[:WINDOW]
    n=len(t)
    assert n and t[0]['step']==row['physics_step_index']+1
    for i,x in enumerate(t,1):
        assert x['step']==row['physics_step_index']+i and x['time']>row['decision_time_s']
        assert x['status']=='running' or i==n
    status=t[-1]['status']
    if status=='running':
        status='window_complete' if n==WINDOW else 'missing'
    censored=n<WINDOW and status!='collision'
    event=next((x['time']-row['decision_time_s'] for x in t if min(x['gap'])<.05 or x['status']=='collision'),None)
    g=np.min([x['gap'] for x in t],0).tolist()
    complete=n==WINDOW and status!='missing'
    return dict(terminal_status=status,observed_steps=n,window_complete=complete,
        observed_until_s=t[-1]['time'],observed_horizon_s=t[-1]['time']-row['decision_time_s'],
        censoring_reason=status if censored or status=='missing' else 'none',
        collision=status=='collision',arrival=status=='arrival',timeout=status=='timeout',
        offroad=status=='offroad',missing=status=='missing',event_time_s=event,
        y_collision=1 if status=='collision' else 0 if complete else None,
        eligible_regression=complete,eligible_brier=complete,
        front_clearance_m=g[0],rear_clearance_m=g[1],c_f_mm=g[0]*1000,c_r_mm=g[1]*1000,
        clearance_scope='complete_window' if complete else 'observed_prefix_only')


def finish(pre,ticks,limits):
    row=dict(pre)
    first=ticks[0]
    raw,applied,sat=transform(first['center'],limits)
    assert np.allclose(first['ctrl'],applied,atol=1.e-10,rtol=0)
    row.update(action_physical=first['center'],actuator_applied=first['ctrl'],actuator_unclipped=raw,
               actuator_limits=limits['ctrl'],saturated=sat,normalized_clipped=False)
    lab=labels(pre,ticks)
    row.update(**lab,label_hash=digest(lab))
    row['row_hash']=digest(row)
    return row


def canonical(rows):
    seen,labels_by_key,aliases,unresolved={},{},[],[]
    for r in rows:
        if not all(r.get(k) for k in ['layout_family_id','start_id','episode_id']):
            unresolved.append(r['row_hash'])
            continue
        h=r['row_hash']
        if h in seen:
            aliases.append(h)
            continue
        seen[h]=r
        labels_by_key.setdefault((r['observation_hash'],r['action_hash']),set()).add(r['label_hash'])
    keys={k for k,v in labels_by_key.items() if len(v)>1}
    rejected=[h for h,r in seen.items() if (r['observation_hash'],r['action_hash']) in keys]
    return [r for h,r in seen.items() if h not in rejected],dict(duplicate_aliases=aliases,
            conflict_quarantine=rejected,unresolved_quarantine=unresolved)


def support(rows):
    # Empirical support on unique, complete TRAIN actions. Never include the query itself in nearest-neighbour calibration.
    a=np.unique([r['action_normalized'] for r in rows if r['split']=='TRAIN' and r['eligible_regression']],axis=0)
    assert len(a)>=4 and np.linalg.matrix_rank(a-a.mean(0))==2
    dist=np.linalg.norm(a[:,None]-a[None],axis=2)
    np.fill_diagonal(dist,np.inf)
    k=math.ceil(.95*len(a))
    bound=float(np.sort(dist.min(1))[k-1])
    assert 0<bound<math.inf
    queries=[dict(row_hash=r['row_hash'],split=r['split'],distance=float(np.linalg.norm(a-r['action_normalized'],axis=1).min()))
             for r in rows if r['split']!='TRAIN']
    return dict(train_unique=len(a),train_actions=a.tolist(),rank=k,d_max=bound,
                definition='normalized 2D L2, nearest distinct action, nearest rank 95%, complete TRAIN only',
                queries=queries,outside=sum(q['distance']>bound for q in queries),actor_support='NOT_TESTED')


def bundle(folder,rows):
    with (folder/'manifest.jsonl').open('x') as f:
        for r in rows:
            line(f,r)
    valid,quarantine=canonical(rows)
    for name,v in quarantine.items():
        write(folder/(name+'.json'),v)
    assert len(valid)==len(rows)
    write(folder/'split_manifest.json',{r['layout_family_id']:r['split'] for r in valid})
    write(folder/'support_contract.json',support(valid))
    write(folder/'label_contract.json',dict(interval='(decision, decision+0.600 s]',steps=WINDOW,
          interval_type='observed native physical ticks',incomplete_negative=None,complete_only=['regression','Brier'],
          threshold_m=.05,early_collision='known positive, exclude incomplete windows from regression and Brier',
          partial_clearance='observed minimum only, no imputation',mask='visible_mask = any ray hit <6m. Per-role ids audit only. valid_mask denotes functioning beam.'))
    write(folder/'manifest_counts.json',dict(rows=len(valid),families=len({r['layout_family_id'] for r in valid}),
          complete=sum(r['window_complete'] for r in valid),censored=sum(r['censoring_reason']!='none' for r in valid),
          collisions=sum(r['collision'] for r in valid),episodes=len({r['episode_id'] for r in valid})))
