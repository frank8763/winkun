"""Second implementation. Reads captured witnesses and sealed JSON, never calls producer code."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def hash_obj(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def same(x,y,atol=1e-10):
    a,b=np.asarray(x),np.asarray(y)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and np.max(abs(a-b))<=atol,(a,b)


def check_units(units):
    names=['m']*48+['m','1','1','m','m','m/s','m/s','rad/s','m/s','1','1']+['m']*5
    names+=(['m']*9+['rad','1','1'])*4+['1','rad','rad','rad/s','rad/s','1','1','step']
    factors=[6]*48+[10,1,1,10,10,1,1,2,1,1,1]+[6]*5
    factors+=([6]*8+[10,math.pi,1,1])*4+[1,.5,.5,3,3,1,1,100]
    entries=units['entries']
    assert len(entries)==len(names)==len(factors)==120
    signed=[-1,1]
    ray=[0,1]
    ranges=[ray]*48+[[0,2],signed,signed]+[[-2,2]]*5+[[0,2],signed,signed]+[ray]*5
    ranges+=([ray]*8+[[0,2],signed,signed,signed])*4+[ray]+[[-3,3]]*4+[signed,signed,ray]
    for i,e in enumerate(entries):
        assert e['field_id']==f'observation_{i:03d}' and e['channel_index']==i
        assert e['unit']==names[i] and e['physical_per_stored']==factors[i] and e['valid_range']==ranges[i]
        assert e['is_input'] and not e['is_label'] and e['scale_transform'] and e['producer']
        assert e['source'].startswith('stage/') and e['status']=='SOURCE_MAPPED'
    return np.array(ranges).T


def geometric(q):
    x,y,yaw=q['pose']
    vx,vy,w=q['velocity']
    c,s=math.cos(yaw),math.sin(yaw)
    dx,dy=q['goal'][0]-x,q['goal'][1]-y
    f,l=c*dx+s*dy,c*dy-s*dx
    dist=math.hypot(dx,dy)
    a=math.atan2(l,f)
    feature=[min(dist/10,2), math.sin(a),math.cos(a), f/10,l/10,c*vx+s*vy,c*vy-s*vx,w/2,math.hypot(vx,vy)]
    return np.clip(feature,-2,2).tolist(),a


def packet(f):
    # Reconstruct the 112+1+4+3 packet using instantaneous SI witnesses, not the recorded packet.
    q=f['inner'][-1]
    def scan(t):
        assert len(t['ray_m'])==48 and min(t['ray_m'])>=0 and max(t['ray_m'])<=6
        return [float(np.float32(r/6)) for r in t['ray_m']]
    rays=scan(q)
    az=np.linspace(-135,135,48)
    sectors=[min(rays)]+[min(d for d,a in zip(rays,az) if pred(a)) for pred in
            (lambda a:abs(a)<=22.5,lambda a:22.5<a<=110,lambda a:-110<=a<-22.5)]
    vals=rays+geometric(q)[0]+q['prev']+sectors+[sum(rays)/48]
    assert len(f['inner'])==4
    for i,m in enumerate(f['inner']):
        assert m['step']==max(0,f['step']-3+i)
        assert abs(m['time']-.002*m['step'])<1e-10 and m['time']<=f['time']
        v=scan(m)
        vals.extend(sum(v[j:j+6])/6 for j in range(0,48,6))
        feat,angle=geometric(m)
        vals.extend([feat[0],angle/math.pi,*m['prev']])
    assert q['time']==f['time']
    vals.extend([1-f['step']/900,*np.clip(np.array(f['front_steer'])/[.5,.5,3.,3.],-3,3),
                 *f['previous'],f['previous_count']/100])
    same(q['prev'],f['previous'])
    same(f['packet'],vals,3.e-7)
    assert f['mask']==[r<6 for r in q['ray_m']] and all(f['valid']) and len(f['valid'])==48
    assert all((gid<0 or mask) for gid,mask in zip(f['role_ids'],f['mask'],strict=True))
    return float(np.max(np.abs(np.array(f['packet'])-vals)))


def action(a,limits):
    w=limits['wheel']*(a[0]+1)**2*.25
    angle=limits['steer']*a[1]
    z=math.tan(angle)
    t=.45*z
    v=[math.atan(z/(1-t)),math.atan(z/(1+t)),w*(1-2*t),w*(1+2*t)]
    clipped=[min(hi,max(lo,x)) for (lo,hi),x in zip(limits['ctrl'],v)]
    return [w,angle],v,clipped,[x!=y for x,y in zip(clipped,v)]


def check_row(r,bounds):
    s=r['sensor_time_s']
    t=r['decision_time_s']
    assert len(s)==6 and s[-1]==t and all(a<b<=t for a,b in zip(s,s[1:]))
    assert r['sensor_step']==list(range(r['physics_step_index']-500,r['physics_step_index']+1,100))
    same(s,np.array(r['sensor_step'])/500)
    assert r['physics_step_index']==r['decision_index']*100
    assert np.shape(r['observation'])==(6,120)
    assert (r['observation']>=bounds[0]).all() and (r['observation']<=bounds[1]).all()
    for key in ('visible_mask','valid_mask'):
        assert np.shape(r[key])==(6,48) and np.asarray(r[key]).dtype==bool
    assert r['observation_field_ids']==[f'observation_{i:03d}' for i in range(120)]
    assert r['action_support_low']==[.08,-.96] and r['action_support_high']==[.76,.96]
    assert r['action_support_id']=='local_uniform_drive_steer_v1'
    assert all(lo<=x<=hi for lo,x,hi in zip(r['action_support_low'],r['action_normalized'],r['action_support_high'],strict=True))
    assert not r['normalized_clipped'] and abs(r['conditional_density_before_float32']-1/(.68*1.92))<1e-12
    assert r['branch_source']=='shared_prefix_then_independent_PCG64_uniform'
    key=[109118,int(r['layout_family_id'][-2:]),1+r['branch'],r['decision_index']]
    assert r['draw_seed']==key
    a=np.random.Generator(np.random.PCG64(key)).uniform([.08,-.96],[.76,.96]).astype('f4')
    same(a,r['action_normalized'],0)
    assert 0<r['observed_steps']<=300 and r['future_window_s']==.6
    assert r['observed_until_s']>t and abs(r['observed_horizon_s']-r['observed_steps']/500)<1e-10
    terminal=r['terminal_status']
    assert terminal in ('arrival','offroad','collision','timeout','missing','window_complete')
    assert all(r[k]==(terminal==k) for k in ('collision','arrival','offroad','timeout','missing'))
    full=r['observed_steps']==300 and not r['missing']
    assert r['window_complete']==r['eligible_brier']==r['eligible_regression']==full
    assert r['y_collision']==(1 if r['collision'] else 0 if full else None)
    assert r['censoring_reason']==('none' if full or r['collision'] else terminal)
    assert r['clearance_scope']==('complete_window' if full else 'observed_prefix_only')
    assert (terminal!='window_complete' or full)
    same([r['front_clearance_m'],r['rear_clearance_m']],np.array([r['c_f_mm'],r['c_r_mm']])/1000)
    assert r['event_time_s'] is None or 0<r['event_time_s']<=r['observed_horizon_s']+1e-12


def validate(r,pre,frames,ticks,limits,bounds,mapsum):
    check_row(r,bounds)
    k=r['decision_index']
    assert all(r[k]==v for k,v in pre.items())
    assert pre['pre_action_hash']==hash_obj({k:v for k,v in pre.items() if k!='pre_action_hash'})
    assert r['unit_map_sha256']==mapsum and r['action_hash']==hash_obj(r['action_normalized'])
    obs={k:r[k] for k in ('sensor_time_s','sensor_step','observation','visible_mask','valid_mask','observation_field_ids','unit_map_sha256')}
    assert hash_obj(obs)==r['observation_hash']
    assert r['row_hash']==hash_obj({k:v for k,v in r.items() if k!='row_hash'})
    for i,f in enumerate(frames[k-5:k+1]):
        assert f['step']==r['sensor_step'][i] and f['time']==r['sensor_time_s'][i]
        assert f['packet']==r['observation'][i] and f['mask']==r['visible_mask'][i] and f['valid']==r['valid_mask'][i]
    center,raw,applied,clipped=action(r['action_normalized'],limits)
    same(r['action_physical'],center)
    same(r['actuator_unclipped'],raw)
    same(r['actuator_applied'],applied)
    assert r['actuator_limits']==limits['ctrl'] and r['saturated']==clipped
    future=[q for q in ticks if q['time']>r['decision_time_s'] and q['time']<=r['decision_time_s']+.6+1e-10]
    assert len(future)==r['observed_steps'] and future[-1]['time']==r['observed_until_s']
    assert future[-1]['status']==('running' if r['terminal_status']=='window_complete' else r['terminal_status'])
    assert future[0]['step']==k*100+1
    same([r['front_clearance_m'],r['rear_clearance_m']],[min(x['gap'][j] for x in future) for j in [0,1]])
    events=[x['time'] for x in future if x['status']=='collision' or any(g<.05 for g in x['gap'])]
    assert r['event_time_s']==(min(events)-r['decision_time_s'] if events else None)
    label_keys='terminal_status observed_steps window_complete observed_until_s observed_horizon_s censoring_reason collision arrival timeout offroad missing event_time_s y_collision eligible_regression eligible_brier front_clearance_m rear_clearance_m c_f_mm c_r_mm clearance_scope'.split()
    assert r['label_hash']==hash_obj({k:r[k] for k in label_keys})


def recount(rows,support):
    train=sorted(set(tuple(r['action_normalized']) for r in rows if r['split']=='TRAIN' and r['window_complete']))
    nearest=sorted(min(math.dist(a,b) for b in train if b!=a) for a in train)
    bound=nearest[(95*len(train)+99)//100-1]
    assert len(train)==support['train_unique'] and [list(a) for a in train]==support['train_actions']
    assert abs(bound-support['d_max'])<1e-12
    query={r['row_hash']:min(math.dist(a,r['action_normalized']) for a in train) for r in rows if r['split']!='TRAIN'}
    assert len(query)==len(support['queries'])
    for q in support['queries']:
        assert abs(query[q['row_hash']]-q['distance'])<1e-12
    assert sum(d>bound for d in query.values())==support['outside']
    return bound
