"""Independent T1129 audit. Scalar beam roots, rebuilt inputs, bounds and pair counts."""
import hashlib,struct,itertools,math,gzip,json,traceback,fcntl
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
import t1091_r1_cold as cold
import t1128_guard as provenance
from t1123_independent import planned,check_world
from t1096_geometry_audit import refit_world
O=x.RUNS/'t1129_entry';F=x.RUNS/'t1109_fork';U=x.RUNS/'t1128_factory'
A=O/'AUDIT_PLAN.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def f32(v):return struct.unpack('f',struct.pack('f',v))[0]
def delta(a,b):
    return max(abs(i-j) for i,j in zip(a,b,strict=True))
def confirm(p,g):
    r=x.read(p)
    for k,h in r['pins'].items():
        g.check();assert sha(x.ROOT/k)==h,k
    f=Path('/proc',str(r['pid']),'stat')
    assert not f.exists() or int(f.read_text().rsplit(')',1)[1].split()[19])!=r['ticks']
    return r
def check_mirror(c,r):
    assert c.keys()==r.keys()
    assert all(v==r[k] for k,v in c.items() if k not in ('origin','goal','mirror','velocity'))
    assert c['mirror']+r['mirror']==1 and c['pose'][2]==0
    for u,v in zip(c['origin']+[c['goal']],r['origin']+[r['goal']],strict=True):
        assert u[0]==v[0] and abs((u[1]+v[1])*.5-c['pose'][1])<=1e-12
    assert all(a==u and b==-v for (a,b),(u,v) in zip(c['velocity'],r['velocity'],strict=True))
def speed_pair(c,r):
    assert c['speed']==0 and r['speed']==1 and c.keys()==r.keys()
    assert all(v==r[k] for k,v in c.items() if k not in ('speed','velocity'))
    for j,(a,b) in enumerate(zip(c['velocity'],r['velocity'],strict=True)):
        if j==1:assert a[0]==b[0]==0 and 0<a[1]/b[1]<1
        else:assert a==b
class Assembled:
    def __init__(self,mj):
        archive=x.RUNS.parent/'t444_paired_retention/geometry.mjb.gz'
        plain=gzip.decompress(archive.read_bytes())
        assert hashlib.sha256(plain).hexdigest()=='349c988bbdf19a6557be9c86070d8515a088f98b3a14dcb20de5e36730f6f3b8'
        assert plain==(U/'patched.mjb').read_bytes()
        self.mj=mj;self.m=m=provenance.load_baseline()
        self.g=[m.geom('real_circle_obs_'+str(j)).id for j in range(5)]
        self.parts=[i for i in range(m.ngeom) if int(m.geom_bodyid[i]) and
            all((int(m.geom_contype[i])&int(m.geom_conaffinity[j])) or (int(m.geom_contype[j])&int(m.geom_conaffinity[i])) for j in self.g)]
        assert len(self.parts)==26 and m.ngeom==53
        self.obstacles=sorted(m.geom(i).name for i in range(1,22))
        self.calls=0
    def reset(self,c):
        m=self.m
        self.d=self.mj.MjData(m)
        assert self.d.time==0
        for seq,name in enumerate(self.obstacles):
            i=m.geom(name).id
            if i in self.g:
                j=self.g.index(i)
                m.geom_pos[i]=c['origin'][j]+[.25]
                m.geom_size[i,0:2]=[c['radius'][j],.25]
            else:
                m.geom_pos[i]=[30.+seq*10,40.,.25]
                leaf=[v for v in range(int(m.body_bvhadr[0]),int(m.body_bvhadr[0]+m.body_bvhnum[0]))
                         if m.bvh_nodeid[v]==i and max(m.bvh_child[v])==-1]
                assert len(leaf)==1
                m.bvh_aabb[leaf[0],:3]=m.geom_pos[i]
        refit_world(m,self.g)
        assert provenance.require_card(m,c)
    def position(self,q,k,refit):
        assert k==0 and refit and self.calls<64
        self.calls+=1
        self.d.qpos[:]=q
        self.mj.mj_forward(self.m,self.d)
        assert self.d.time==0
    def fields(self,template):
        m=self.m
        cfg=dict(timestep=m.opt.timestep,cone=int(m.opt.cone),noslip=int(m.opt.noslip_iterations),
            actuator_names=[m.actuator(i).name for i in range(m.nu)],geom_names=[m.geom(i).name for i in range(m.ngeom)])
        for key in template:
            if key in cfg:continue
            if key.startswith('vehicle_'):
                cfg[key]=[getattr(m,key[8:])[i].tolist() for i in range(m.ngeom) if m.geom_bodyid[i]]
            else:cfg[key]=getattr(m,key).tolist()
        assert len(cfg)==54
        return cfg
def reflected_distance(a,b):
    index=list(range(120));neg={49,52,54,55,58,113,114,115,116,118}
    index[:48]=range(47,-1,-1)
    index[61:63]=[62,61]
    index[113:117]=[114,113,116,115]
    for m in (64,76,88,100):
        index[m:m+8]=range(m+7,m-1,-1)
        neg.update([m+9,m+11])
    return max(abs(a[i]-(-b[j] if i in neg else b[j])) for i,j in enumerate(index))
def inputs(f):
    seq=f['inner'];s=seq[-1]
    assert len(seq)==4 and len(f['packet'])==120
    def pose(q):
        x0,y0,p=q['pose'];dx=q['goal'][0]-x0;dy=q['goal'][1]-y0
        vel=complex(*q['velocity'][:2])*complex(math.cos(p),-math.sin(p))
        target=complex(dx,dy)*complex(math.cos(p),-math.sin(p))
        bearing=math.atan2(target.imag,target.real)
        return [min(2.,abs(target)*.1),math.sin(bearing),math.cos(bearing),target.real*.1,target.imag*.1,vel.real,vel.imag,q['velocity'][2]*.5,abs(vel)],bearing
    bins=lambda q:[f32(v/6.) for v in q['ray_m']]
    z=bins(s)
    v=z+pose(s)[0]+s['prev']+[min(z),min(z[20:28]),min(z[28:43]),min(z[5:20]),math.fsum(z)/48]
    for j,q in enumerate(seq):
        assert q['step']==max(f['step']-3+j,0) and abs(q['time']-q['step']/500)<1e-10 and q['time']<=f['time']
        t=bins(q);w,theta=pose(q)
        v+=[math.fsum(t[l:l+6])/6 for l in range(0,48,6)]+[w[0],theta/math.pi]+q['prev']
    assert s['prev']==f['previous'] and s['time']==f['time'] and s['role_ids']==f['role_ids']
    assert f['valid']==[True]*48 and f['mask']==[d<6 for d in s['ray_m']]
    v+=[(1800-f['step'])/1800]+[max(-3.,min(3.,q/a)) for q,a in zip(f['front_steer'],[.5,.5,3.,3.])]+f['previous']+[f['previous_count']*.01]
    assert len(v)==120 and all(map(math.isfinite,v+f['packet']))
    return delta(f['packet'],v)
def beam(c,q):
    px,py,yaw=q['pose']
    sx,sy=px+.48*math.cos(yaw),py+.48*math.sin(yaw)
    obs=[]
    for (a,b),(u,v),r in zip(c['origin'],c['velocity'],c['radius'],strict=True):
        dx,dy=a+u*(q['step']/500)-sx,b+v*(q['step']/500)-sy
        const=dx*dx+dy*dy-r*r
        assert const>0
        obs.append((dx,dy,const))
    vals=[];ids=[]
    for i in range(48):
        ang=yaw+f32((i/47-.5)*math.pi*1.5)
        co,si=math.cos(ang),math.sin(ang)
        best,role=6.,-1
        for j,(dx,dy,const) in enumerate(obs):
            mid=dx*co+dy*si
            d=mid*mid-const
            if mid<=0 or d<0:continue
            root=const/(mid+math.sqrt(d))
            if root<best:best,role=root,j
        vals.append(best);ids.append(role)
    return vals,ids
def verify_pairs(hist,result):
    counts={};identical59=[];each={}
    for stem in sorted({n.rsplit('-',1)[0] for n in hist}):
        slow,fast=(hist[stem+'-V'+v] for v in '01')
        a=result['pairs'][stem];entries=[]
        actual=True;changed=[];first=[];response=[]
        for k,(r,s) in enumerate(zip(slow,fast)):
            f,h=r['frame'],s['frame']
            assert r['k']==s['k']==k
            ra,rb=f['packet'],h['packet']
            differences=[i for i,(u,v) in enumerate(zip(ra,rb)) if u!=v]
            changed.append(delta(ra,rb))
            used=[i for i in differences if i<57 or i in (117,118)]
            if not used:identical59.append([stem,k])
            assert bool(used)==bool(differences)
            if differences:first.append(k)
            if r['query']!=s['query']:response.append(k)
            hits=[];foreign=0
            for z in (f,h):hits.append([sum(j==1 for j in q['role_ids']) for q in z['inner']])
            for p,q in zip(f['inner'],h['inner']):
                for u,v,i,j in zip(p['ray_m'],q['ray_m'],p['role_ids'],q['role_ids']):
                    if u!=v and i!=1 and j!=1:foreign+=1
            current=[h[-1] for h in hits]
            v=dict(k=k,rear=current,inner_hits=hits,either=any(current),both=all(current),four_any=any(sum(t) for t in hits),
              raw48=ra[:48]!=rb[:48],input_diff=ra!=rb,indices=differences,non_lidar=[i for i in differences if
               48<=i<59 or i>=112 or (64<=i<112 and (i-64)%12>=8)],unexplained=foreign,
              delta=changed[-1],last6=max(changed[max(k-5,0):]),prefix=max(changed),query=delta(r['query'],s['query']),
              query_signed=[v-u for u,v in zip(r['query'],s['query'])],same_previous=actual,
              same_vehicle=f['qpos']+f['qvel']==h['qpos']+h['qvel'],same_applied=r['command']['a']==s['command']['a'])
            actual=actual and v['same_applied']
            assert a['rows'][k]==v,(stem,k)
            entries.append(v)
        assert len(entries)==len(a['rows']) and a['first']==min(first,default=None) and a['first_query']==min(response,default=None)
        each[stem]=entries
    assert len(each)==16
    for k in range(7):
        col=[v[k] for v in each.values() if len(v)>k]
        d={key:sum(1 for r in col if r[key]) for key in
           'either both four_any raw48 input_diff last6 prefix query non_lidar unexplained same_previous same_vehicle same_applied'.split()}
        d.update(n=len(col),max_packet=max((r['delta'] for r in col),default=None),max_query=max((r['query'] for r in col),default=None))
        assert d==result['by_k'][str(k)]
        counts[str(k)]=d
    return counts,identical59
def audit(g,log,stack):
    confirm(A,g);confirm(O/'ANALYZE_PLAN.json',g);reg=confirm(O/'REGISTRATION.json',g)
    a=x.read(O/'RESULT.json')
    assert a['reg_sha']==sha(O/'REGISTRATION.json') and a['analytic']['array_sha']==sha(O/'RAYS.npz')
    import mujoco as mj
    def forbid(*args,**kw):raise RuntimeError('integration refused')
    for k in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,k,forbid))
    w=Assembled(mj)
    contract=x.read(U/'ASSEMBLY_CONTRACT.json')
    source=x.read(F/'REGISTRATION.json')
    frames=x.read(x.RUNS/'t1127_mirror/STATIC_PLAN.json')['frames']
    assert frames==reg['frames'] and source['units']==sha(F/'FIELD_UNIT_MAP.json')
    cold.check_units(x.read(F/'FIELD_UNIT_MAP.json'))
    assert source['actor_sha']==reg['actor'] and source['zero']==sha(F/'verify/RESULT.json')
    zero=x.read(F/'verify/RESULT.json')['cards']
    refs=source['cards']
    cards=reg['cards']
    with (O/'NATIVE.jsonl').open() as fp:rows={r['tag']:r for r in map(json.loads,fp)}
    assert len(rows)==64 and sorted(cards)==sorted(rows)==sorted(a['native'])
    assert len(frames)==32 and len(set(v['layout'] for v in refs.values()))==8
    scans=[];mirrors=[];clocks=[];seqs={};bounds={};errors=[];native_err=[];commands=[];timing=[];old_err=[]
    for tag in sorted(rows):
        g.check()
        assert not (O/'STOP').exists()
        log.append(tag)
        assert len(log)<=64
        r=rows[tag];name=tag[:-2];c=cards[tag];f=r['frame'];q=f['qpos'];lim=r['limits']
        assert c['split']=='TRAIN' and int(hashlib.sha256(('T1091-R1-layout-split-v1|'+c['layout']).encode()).hexdigest(),16)%100<60
        assert c['limit']==1800 and r['initial']==cold.hash_obj(f)
        assert r['assembly']==sha(U/'patched.mjb')==reg['model']
        assert f['time']==f['step']==f['previous_count']==0 and f['previous']==[0.,0.]
        assert q[:2]==c['pose'][:2] and q[3]==1 and not any(q[4:]+f['qvel']+f['front_steer']+f['rear_qvel'])
        assert len(f['inner'])==4 and all(t==f['inner'][0] for t in f['inner'])
        assert f['inner'][0]['pose']==c['pose'] and f['inner'][0]['goal']==c['goal']
        assert r['posts']==w.g and r['parts']==w.parts
        b=check_world(w,c,q);bounds[tag]=b
        assert w.fields(contract)==r['settings']==contract and r['config']==cold.hash_obj(contract)
        assert w.m.geom_pos[:22].tolist()==r['world_pos'] and w.m.geom_size[:22].tolist()==r['world_size']
        for ind,cert in enumerate(b):
            z=r['geometry'][ind]
            assert cert['contacts']==z['contacts'] and (cert['state']=='clear')==(z['min_mm']>=50 and not z['contacts'])
            assert min(cert['lower_mm'],1000.)<=z['min_mm']+1e-5
        times,roles,window=planned(c)
        assert window and roles and r['clock']['roles'] and r['clock']['window']
        clocks.append(delta(times,r['clock']['times']))
        assert r['clock']['meeting_step']==int(times[0]*500+.5)
        assert lim==zero[name]['limits'] and lim['dt']==w.m.opt.timestep==.002
        assert lim['actuator_indices']==[0,1,2,3] and lim['ctrl']==w.m.actuator_ctrlrange[:4].tolist()
        assert w.m.jnt_qposadr[w.m.actuator_trnid[:4,0]].tolist()==lim['joint_qpos']
        assert w.m.jnt_dofadr[w.m.actuator_trnid[:4,0]].tolist()==lim['joint_qvel']
        for idx in w.m.actuator_trnid[:2,0]:
            assert w.m.jnt_limited[idx] and delta(w.m.jnt_range[idx],[-math.pi/6,math.pi/6])<1e-10
        for i,turn in enumerate([-.9,.9]):
            u=[f32(.76),f32(turn)]
            z,orig,target,clip=cold.action(u,lim)
            prev=r['commands'][i]
            assert prev['a']==u and not any(clip)
            commands.append(max(delta(prev['center'],z),delta(prev['raw'],orig),delta(prev['target'],target)))
        p,t=r['commands']
        assert delta(p['target'],[-t['target'][1],-t['target'][0],t['target'][3],t['target'][2]])<=1e-10
        native_err.append(inputs(f))
        scans.append((c,f['inner'][-1]))
        if tag.endswith('_O'):
            assert c==refs[name] and r['initial']==zero[name]['initial'] and r['scene']==zero[name]['scene']
            other=name+'_M';check_mirror(c,cards[other])
            m=rows[other]['frame']
            mirrors.append(reflected_distance(f['packet'],m['packet']))
            assert m['role_ids']==list(reversed(f['role_ids']))
            errors.append(delta(m['inner'][-1]['ray_m'],reversed(f['inner'][-1]['ray_m'])))
            clocks.append(delta(times,planned(cards[other])[0]))
        if not c['speed']:
            fast=name[:-1]+'1'+tag[-2:]
            speed_pair(c,cards[fast])
            assert rows[fast]['frame']==f and a['slow_fast'][tag]
    for name in sorted(frames):
        g.check()
        with (x.ROOT/frames[name]).open() as fin:seqs[name]=seq=[json.loads(line) for line in itertools.islice(fin,7)]
        assert seq[0]['frame']==rows[name+'_O']['frame']
        history=[]
        for k,row in enumerate(seq):
            f=row['frame'];history.append(f['packet'])
            assert f['step']==100*k and row['k']==k
            assert f['previous_count']==(0 if not k else 100)
            timing.append(abs(f['time']-k/5))
            old_err.append(inputs(f))
            if k:
                assert cold.hash_obj(history[-6:])==row['observation_hash']
                assert cold.hash_obj(row['command']['a'])==row['action_hash']
                assert f['previous']==seq[k-1]['command']['a']
                for h in f['inner']:
                    assert h['goal']==refs[name]['goal']
                    scans.append((refs[name],h))
            if k in (0,6):assert row['command']=={'a':row['query'],'source':'frozen'}
            else:assert row['command']=={'a':[f32(.76),f32(-.90)],'source':'fixed'}
    counts,identical=verify_pairs(seqs,a)
    with np.load(O/'RAYS.npz',allow_pickle=False) as arr:
        ranges=arr['d'];roles=arr['role'];err=arr['error'];bad=arr['bad']
    assert ranges.shape==roles.shape==(len(scans),48) and len(scans)<=832
    ray_error=[];gpu=[];mismatches=0
    for j,(c,q) in enumerate(scans):
        g.check()
        vals,ids=beam(c,q)
        assert ids==roles[j].tolist()
        ray_error.append(delta(vals,q['ray_m']));gpu.append(delta(vals,ranges[j]))
        n=sum(i!=k for i,k in zip(ids,q['role_ids'],strict=True))
        assert n==bad[j] and abs(delta(ranges[j],q['ray_m'])-err[j])<1.e-13
        mismatches+=n
    assert max(ray_error+gpu+errors)<=1e-8 and not mismatches
    assert max(clocks+timing+commands)<=1e-10 and max(mirrors+native_err+old_err)<=3e-7
    assert len(commands)==128 and len(mirrors)==32 and len(bounds)==w.calls==64
    assert all(z['state']=='clear' and z['lower_mm']>=50 for b in bounds.values() for z in b)
    assert all(d['n']==d['same_previous']==d['same_vehicle']==16 and d['non_lidar']==d['unexplained']==0 for d in counts.values())
    assert len(old_err)==224 and len(scans)==832 and a['status']=='PASS' and all(a['checks'].values()) and all(a['diagnostics'].values())
    out=dict(status='PASS_INDEPENDENT_RECONSTRUCTION',entry='PASS',observability='PASS_SEEN_ONLY',bounds=bounds,
        min_bound_mm=min(v['lower_mm'] for b in bounds.values() for v in b),static=w.calls,geometry=130*w.calls,
        matching_originals=len(frames),model_fields=54,commands=len(commands),old_rows=len(old_err),same_actor_input_59=identical,
        by_k=counts,max_packet=max(native_err),max_old_packet=max(old_err),max_reflection=max(mirrors),max_mirror_ray=max(errors),
        max_command=max(commands),max_clock=max(clocks+timing),rays=48*len(scans),max_ray_static=max(ray_error[:64]),
        max_ray_old=max(ray_error[64:]),max_ray_vs_gpu_or_cpu=max(gpu),role_mismatches=mismatches,
        plan_sha=sha(A),result_sha=sha(O/'RESULT.json'),physics=0,policy_calls=0,resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'INDEPENDENT.json',out)
    print({k:v for k,v in out.items() if k not in ('bounds','by_k','same_actor_input_59')})
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as fd,ExitStack() as stack:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        g=x.Guard();log=[]
        x.write(O/'AUDIT_START.json',dict(plan_sha=sha(A),result_sha=sha(O/'RESULT.json'),**x.identity()))
        try:audit(g,log,stack)
        except BaseException:
            x.write(O/'FAILED_AUDIT.json',dict(trace=traceback.format_exc(),attempted=log,**x.identity(),**x.BASE))
            raise
