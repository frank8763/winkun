"""T1129 paired pre-action observability, batched analytic rays, and reset checks."""
import json,math,itertools,fcntl,traceback
import numpy as np
from t1129_entry import x,O,U,F,T,REG,active,verify
from t1123_entry import pair_ok
from t1102_packet import packet
PLAN=O/'ANALYZE_PLAN.json'
def err(a,b):
    a,b=np.asarray(a),np.asarray(b)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return float(np.abs(a-b).max())
def reflect(z):
    q=np.array(z)
    q[:48]=q[:48][::-1].copy()
    q[[49,52,54,55,58,118]]*=-1
    q[[61,62]]=q[[62,61]]
    for j in range(64,112,12):
        q[j:j+8]=q[j:j+8][::-1].copy()
        q[[j+9,j+11]]*=-1
    q[113:117]=-q[[114,113,116,115]]
    return q
def ray_batch(scans,g):
    from t1098_fit import Device
    dev=Device(g);t=dev.t
    assert len(scans)<=832
    pose=dev.tensor([s['pose'] for _,s in scans])
    center=dev.tensor([c['origin'] for c,_ in scans])+dev.tensor([c['velocity'] for c,_ in scans])*dev.tensor([s['step'] for _,s in scans])[:,None,None]*.002
    radius=dev.tensor([c['radius'] for c,_ in scans])[:,None]
    with t.inference_mode():
        dev.check()
        phi=pose[:,2]
        xy=pose[:,:2]+.48*t.stack((t.cos(phi),t.sin(phi)),dim=1)
        angles=phi[:,None]+dev.tensor(np.linspace(-.75*math.pi,.75*math.pi,48,dtype='f4'))
        cs=t.cos(angles)[:,:,None];sn=t.sin(angles)[:,:,None]
        dx,dy=(center-xy[:,None,:]).unbind(-1)
        dx,dy=dx[:,None,:],dy[:,None,:]
        along=dx*cs+dy*sn
        disc=radius**2-(dy*cs-dx*sn)**2
        near=along-t.sqrt(disc.clamp_min(0))
        d,role=t.where((disc>=0)&(near>=0)&(near<6),near,6.).min(2)
        role=t.where(d<6,role,-1)
        measured=dev.tensor([s['ray_m'] for _,s in scans])
        hit=dev.tensor([s['role_ids'] for _,s in scans])
        val=abs(measured-d).amax(1).cpu().numpy()
        bad=(hit!=role).sum(1).cpu().numpy()
        with (O/'RAYS.npz').open('xb') as f:np.savez(f,d=d.cpu().numpy(),role=role.cpu().numpy(),error=val,bad=bad)
        dev.last=0.;dev.check()
    return dict(static_max=float(max(val[:64])),static_bad=int(sum(bad[:64])),motion_max=float(max(val[64:],default=0.)),
         motion_bad=int(sum(bad[64:])),scans=len(scans),rays=len(scans)*48,array_sha=x.sha(O/'RAYS.npz')),dev.summary()
def compare(s,f,k):
    a,b=s[k],f[k]
    v,w=a['frame'],b['frame']
    u=np.array(v['packet']);z=np.array(w['packet'])
    prev=lambda rows:[r['command']['a'] for r in rows[:k]]
    diff=np.flatnonzero(u!=z).tolist()
    sensor=set(range(48))|set(range(59,64))|{j+d for j in range(64,112,12) for d in range(8)}
    rear=[q['role_ids'].count(1) for q in [v,w]]
    inner_hits=[[q['role_ids'].count(1) for q in row['inner']] for row in (v,w)]
    unexplained=0
    for left,right in zip(v['inner'],w['inner']):
        for i,(p,q) in enumerate(zip(left['ray_m'],right['ray_m'])):
            if p!=q and 1 not in (left['role_ids'][i],right['role_ids'][i]):unexplained+=1
    ds=[err(i['frame']['packet'],j['frame']['packet']) for i,j in zip(s[:k+1],f[:k+1])]
    return dict(k=k,rear=rear,inner_hits=inner_hits,either=bool(sum(rear)),both=bool(min(rear)),
        four_any=any(map(any,inner_hits)),raw48=bool(set(diff)&set(range(48))),input_diff=bool(diff),indices=diff,
        non_lidar=sorted(set(diff)-sensor),unexplained=unexplained,delta=ds[-1],last6=max(ds[-6:]),prefix=max(ds),
        query=err(a['query'],b['query']),query_signed=(np.array(b['query'])-a['query']).tolist(),
        same_previous=prev(s)==prev(f),same_vehicle=all(v[j]==w[j] for j in ('qpos','qvel')),
        same_applied=a['command']['a']==b['command']['a'])
def run(g):
    verify(PLAN,g);reg=verify(REG,g)
    rows=[json.loads(z) for z in (O/'NATIVE.jsonl').read_text().splitlines()]
    native={r['tag']:r for r in rows}
    cards=reg['cards'];contract=x.read(U/'ASSEMBLY_CONTRACT.json')
    assert list(native)==sorted(cards) and len(native)==len(rows)==64
    zero=x.read(F/'zero/RESULT.json')['cards']
    old=x.read(T/'STATIC.json')
    scans=[];rcheck={};mirror={};speeds={};pairs={};readout={};raw={};timing=[];pe=[]
    for tag,r in native.items():
        g.check()
        c=cards[tag];name=tag[:-2];v=r['frame'];lim=r['limits']
        assert r['settings']==contract and r['config']==x.digest(contract) and r['assembly']==reg['model']
        assert v['step']==v['time']==v['previous_count']==0 and v['previous']==[0.,0.] and not any(v['qvel'])
        assert all(q==v['inner'][-1] for q in v['inner']) and v['inner'][-1]['goal']==c['goal']
        assert r['initial']==x.digest(v) and lim==zero[name]['limits'] and v['inner'][0]['pose']==c['pose']
        if tag.endswith('_O'):assert zero[name]['initial']==r['initial'] and zero[name]['scene']==r['scene']
        assert len(r['parts'])==26 and len(r['geometry'])==len(r['posts'])==5
        assert all(len(h['gaps_mm'])==26 and h['min_mm']==min(h['gaps_mm']) for h in r['geometry'])
        scans.append((c,v['inner'][-1]));cmd_err=[]
        for cmd,a in zip(r['commands'],reg['actions'],strict=True):
            assert cmd['a']==np.asarray(a,dtype='f4').tolist()
            center=x.physical(cmd['a'],lim)
            orig,target,clip=x.transform(center,lim)
            assert not any(clip) and cmd['target']==cmd['raw']
            cmd_err.extend([err(center,cmd['center']),err(orig,cmd['raw']),err(target,cmd['target'])])
        l,h=r['commands'];p=h['target']
        cmd_err.extend([err(l['target'],[-p[1],-p[0],p[3],p[2]]),err(l['center'],[h['center'][0],-h['center'][1]])])
        assert r['clock']==old['cards'][tag]['clock']
        rcheck[tag]=dict(packet=packet(v),cmd=max(cmd_err),min_mm=min(vv['min_mm'] for vv in r['geometry']),
            touch=sum(len(z['contacts']) for z in r['geometry']),time_ok=bool(r['clock']['roles'] and r['clock']['window']))
        if tag.endswith('_O'):
            other=native[name+'_M']
            u=other['frame']
            mirror[name]=dict(packet=err(reflect(v['packet']),u['packet']),rays=err(v['inner'][0]['ray_m'][::-1],u['inner'][0]['ray_m']),
                roles=v['role_ids'][::-1]==u['role_ids'],clock=err(r['clock']['times'],other['clock']['times']))
        if c['speed']==0:
            fast=tag[:-3]+'1'+tag[-2:]
            speeds[tag]=pair_ok(c,cards[fast]) and v==native[fast]['frame']
    for name,path in reg['frames'].items():
        g.check()
        c=cards[name+'_O']
        with (x.ROOT/path).open() as f:seq=[json.loads(s) for s in itertools.islice(f,7)]
        raw[name]=seq
        assert seq[0]['frame']==native[name+'_O']['frame']
        for k,a in enumerate(seq):
            v=a['frame'];pe.append(packet(v))
            assert a['k']==k and v['step']==k*100 and v['previous_count']==(100 if k else 0)
            timing.append(abs(v['time']-.2*k))
            if k:
                assert v['previous']==seq[k-1]['command']['a']
                assert a['observation_hash']==x.digest([i['frame']['packet'] for i in seq[max(0,k-5):k+1]])
                assert a['action_hash']==x.digest(a['command']['a'])
                scans.extend((c,h) for h in v['inner'])
            if 1<=k<=5:assert a['command']==dict(a=rows[0]['commands'][0]['a'],source='fixed')
            else:assert a['command']==dict(a=a['query'],source='frozen')
    for name in sorted(raw):
        if name.endswith('V1'):continue
        slow=raw[name];fast=raw[name[:-1]+'1']
        vals=[compare(slow,fast,k) for k in range(min(len(slow),len(fast)))]
        pairs[name[:-3]]=dict(rows=vals,first=next((r['k'] for r in vals if r['input_diff']),None),
                  first_query=next((r['k'] for r in vals if r['query']>0),None))
    for k in range(7):
        a=[p['rows'][k] for p in pairs.values() if len(p['rows'])>k]
        readout[str(k)]=dict(n=len(a),**{name:sum(bool(z[name]) for z in a) for name in
            ['either','both','four_any','raw48','input_diff','last6','prefix','query','non_lidar','unexplained','same_previous','same_vehicle','same_applied']},
            max_packet=max((z['delta'] for z in a),default=None),max_query=max((z['query'] for z in a),default=None))
    assert len(mirror)==len(speeds)==32 and len(pairs)==16
    analytic,res=ray_batch(scans,g)
    checks=dict(geometry=all(h['min_mm']>=50 and not h['touch'] for h in rcheck.values()),
        packet=all(h['packet']<=3e-7 for h in rcheck.values()),controls=all(h['cmd']<=1e-10 for h in rcheck.values()),
        times=all(h['time_ok'] for h in rcheck.values()),speed_zero=all(speeds.values()),
        reflection=all(v['roles'] and v['packet']<=3e-7 and v['rays']<=1e-8 and v['clock']<=1e-10 for v in mirror.values()),
        reset_rays=analytic['static_max']<=1e-8 and analytic['static_bad']==0)
    diagnostics=dict(complete=len(pe)==224 and len(scans)==832,old_times=max(timing)<=1e-10,old_packet=max(pe)<=3e-7,
       old_rays=analytic['motion_max']<=1e-8 and analytic['motion_bad']==0,
       matched=all(z['same_vehicle']==z['same_previous']==z['n'] for z in readout.values()),
       isolated=all(z['non_lidar']==z['unexplained']==0 for z in readout.values()))
    status='PASS' if all(checks.values()) and all(diagnostics.values()) else 'FAIL'
    x.write(O/'RESULT.json',dict(status=status,checks=checks,diagnostics=diagnostics,plan_sha=x.sha(PLAN),reg_sha=x.sha(REG),
        old_rows=len(pe),max_time_error=max(timing),old_packet_max=max(pe),native=rcheck,mirror=mirror,slow_fast=speeds,
        pairs=pairs,by_k=readout,analytic=analytic,physics=0,policy_calls=0,resources=res,**x.identity(),**x.BASE))
    print(status,checks,diagnostics,analytic,res)
    for k,r in readout.items():print(k,r)
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard();active(g)
        x.write(O/'ANALYZE_START.json',dict(plan_sha=x.sha(PLAN),**x.identity()))
        try:run(g)
        except BaseException:
            x.write(O/'FAILED_ANALYZE.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
