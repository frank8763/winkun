"""T1150 CPU audit. Reconstruct from raw files before opening the primary numeric results."""
import math,gzip,json,sys,hashlib
from collections import Counter
from unittest.mock import patch
import mujoco
import numpy as np
from t1150_io import x,E,L,S,M,BIN,O,REG,BASE,get,run,check,retired
from t1134_independent import geometry,synthetic
sys.path.insert(0,str(E.parent/'t761_shared_native_transfer'))
import t761_geometry

def build():
    m=mujoco.MjModel.from_binary_path(str(BIN));m.opt.timestep=1/500
    people={m.geom('real_circle_obs_%d'%i).id:i for i in range(5)}
    person=next(iter(people))
    robot=[i for i,b in enumerate(m.geom_bodyid) if b!=0 and
        (m.geom_contype[person]&m.geom_conaffinity[i] or m.geom_conaffinity[person]&m.geom_contype[i])]
    assert len(robot)==26 and mujoco.__version__=='3.9.0'
    left=int(m.body_bvhadr[0])
    for j in range(left,left+int(m.body_bvhnum[0])):
        h=int(m.bvh_nodeid[j])
        if 0<h<22 and h not in people and max(m.bvh_child[j])<0:
            m.bvh_aabb[j,:3]=m.geom_pos[h]=[50+10*h,40,.25]
    d=mujoco.MjData(m)
    def lookup(card,car,i):
        for gid,idx in people.items():
            m.geom_size[gid,:2]=[card['radius'][idx],.25]
            m.geom_pos[gid]=[a+b*(i*.002) for a,b in zip(card['origin'][idx],card['velocity'][idx])]+[.25]
        t761_geometry.refit_world(m,list(people));d.qpos[:]=car
        mujoco.mj_fwdPosition(m,d);assert d.time==0.
        found=[]
        for k in range(d.ncon):
            u=d.contact[k];a,b=map(int,u.geom)
            if a in robot and b in people:found.append([people[b],a,float(u.dist)*1000])
            if b in robot and a in people:found.append([people[a],b,float(u.dist)*1000])
        return sorted(found)
    return lookup

def envelope(pt):
    u,v=pt.real,pt.imag
    def dist(x0,half,width):
        return abs((u-np.clip(u,x0-half,x0+half))+1j*(v-np.clip(v,-width,width)))
    return (np.minimum(dist(0,.43,.27),np.minimum(dist(-.3,.12,.305),dist(.3,.12,.305)))-.22)*1000
def hit(a):
    w=np.flatnonzero(a<=0)
    return 1+int(w[0]) if len(w) else 0
def replace(centers,axis,person,t,h,v,prev):
    delta=np.arange(h)/500
    q=centers[t-1:t+h-1];base=axis[t-1]
    move=(q-q[0])/base;turn=axis[t-1:t+h-1]/base
    forward=complex(*v['ego'][:2])*delta;orient=np.exp(1j*v['ego'][2]*delta)
    a,b,c,d=v['fit'][4:];est=complex(a,b)+complex(c,d)*(delta+1/500)
    actual=(person[t-500:t-500+h]-q[0])/base
    out={}
    for group,point,left,right in [('true',actual,'P','J'),('est',est,'B','V')]:
        mm=[];times=[]
        for mode in range(8):
            z=(move.real if mode&1 else forward.real)+1j*(move.imag if mode&2 else forward.imag)
            gap=envelope((point-z)/(turn if mode&4 else orient))
            times.append(hit(gap));mm.append(float(gap[-1]))
        for idx,code in [(0,left),(7,right)]:
            j,_,m=prev['pred'][code]
            assert times[idx]==(0 if j>h else j) and abs(m-mm[idx])<=1e-4
        effect=[]
        for bit in (1,2,4):
            terms=[(mm[u]-mm[u+bit])/(6 if u.bit_count()==1 else 3) for u in range(8) if not bit&u]
            effect.append(math.fsum(terms))
        assert abs(math.fsum(effect)-mm[0]+mm[-1])<1e-4
        size=sorted(map(abs,effect),reverse=True)
        winner=-1 if size[0]-size[1]<1e-6 else max(range(3),key=lambda i:abs(effect[i]))
        out[group]=dict(hit=times,mm=mm,drop=effect,dominant=winner)
    return out

def rebuild(g,reg):
    lookup=build();model=x.read(M);assert synthetic(model)==4
    fam=set(x.read(S/'split_manifest.json')['TRAIN']);cards=x.read(S/'REGISTRATION.json')['cards']
    frozen=x.read(L/'VISIBLE.json');prior=x.read(L/'CASES.json')
    paths={p.parent.name:str(p.parent) for p in map(x.Path,reg['pins']) if p.name=='ticks.jsonl.gz' and p.parents[3]==S.relative_to(x.ROOT)}
    assert paths==reg['paths'] and len(paths)==648 and len(fam)==32
    mat=[];rows={};episodes={};tick=frame=calls=pos=0;clk=0.
    for key in sorted(paths):
        check(g);c=cards[key.rsplit('-',1)[0]];layout=c['layout'];path=x.ROOT/paths[key]
        assert c['split']=='TRAIN' and layout in fam and c['radius'][1]==.22
        assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+layout).encode()).hexdigest(),16)%100<60
        q=[];breach=[0,0];contact=None;side='timeout'
        with gzip.open(path/'ticks.jsonl.gz','rt') as f:
            for n,line in enumerate(f,1):
                z=json.loads(line);assert n==z['step']<=900 and not contact
                q.append(z['qpos']);clk=max(clk,abs(z['time']-n/500))
                contact=z['contact']
                for a in (0,1):
                    mm=0. if 'real_circle_obs_%d'%a in contact else z['surface'][a]
                    assert mm==z['gap'][a]
                    if mm<.05 and not breach[a]:breach[a]=n
                if contact:
                    side=['front','rear'][int(contact[0][-1])];assert z['flags'][0] and z['status']=='collision'
                else:assert z['status']==('timeout' if n==900 else 'running')
        assert n>500 and (contact or n==900)
        tick+=n;safe=not contact and max(breach)==0
        checks=[]
        for vehicle,ped in [(n-2,n-1),(n-1,n),(n,n)]:
            calls+=1;assert calls<=1944
            checks.append(lookup(c,q[vehicle-1],ped))
        assert not checks[0] and {item[0] for item in checks[1]}=={int(h[-1]) for h in contact}
        episodes[key]=dict(end=side,n=n,offset=pos,first=breach,contacts=checks,pass50=safe)
        origin=complex(*c['origin'][1]);v=complex(*c['velocity'][1])
        person=origin+v*(np.arange(501,n+1)/500)
        car=np.array(q)
        centers=car[:,0]+1j*car[:,1];w,a,b,d=car[:,3:7].T
        axis=(1-2*(b*b+d*d))+2j*(w*d+a*b);axis/=np.abs(axis)
        tab=geometry(car[499:n-1],np.c_[person.real,person.imag],.22,model)
        J=envelope((person-centers[499:-1])/axis[499:-1])
        abc=np.vstack([np.minimum.reduce([tab[:,k] for k in cols])*1000 for cols in ((2,3,4),(2,5,6),(7,8,9))])
        block=np.vstack([J,abc]);mat.append(block.T)
        pack=[]
        with (path/'decisions.jsonl').open() as f:
            for k,ln in enumerate(f):
                d=json.loads(ln);fr=d['frame'];assert k==d['k'] and fr['step']==100*k
                frame+=1;clk=max(clk,abs(fr['time']-k/5));pack.append(fr['packet'])
                if k<5:continue
                name=key+':'+str(k);obs=frozen[name];old=prior[name];r=pack[-1]
                assert obs['ego']==r[53:55]+[2*r[55]] and obs['obs']==d['observation_hash']==x.digest(pack[-6:])
                assert obs['action']==d['action_hash']==x.digest(d['command']['a'])
                t=k*100;last=min(n,t+300);h=last-t
                label=side if contact and last==n else 'censored' if h<300 else 'full'
                first=[]
                for step in breach:
                    value=0 if h==300 else -2
                    if 0<step<=last:value=-1 if step<=t else step-t
                    first.append(value)
                assert (label,h,first,safe)==(old['label'],old['n'],old['first'],old['pass50'])
                res=replace(centers,axis,person,t,h,obs,old)
                table=block[:,t-500:last-500];times=list(map(hit,table))
                assert times[0]==old['pred']['J'][0]==res['true']['hit'][7]
                assert abs(table[0,-1]-old['pred']['J'][2])<1e-4
                rows[name]=dict(label=label,n=h,offset=pos+t-500,first=first,pass50=safe,
                                hit=times,mm=table[:,-1].tolist(),**res)
        assert len(pack)==(n-1)//100+1
        pos+=n-500
    assert tick==530869 and frame==5454 and calls==1944 and clk<=1e-10 and pos==206869
    assert len(rows)==2214 and rows.keys()==prior.keys()==frozen.keys()
    return episodes,rows,np.concatenate(mat),clk

def derive(ep,rows,mm):
    ids={k:[] for k in 'front rear censored full missed tail siblings'.split()}
    for k,z in rows.items():
        ids[z['label']].append(k)
        if z['label']=='rear':
            if z['n'] in (299,300):ids['tail'].append(k)
            if z['hit'][0]==0:ids['missed'].append(k)
    tails={k.split('-B')[0] for k in ids['tail']}
    ids['siblings']=[k for k in rows if k.split('-B')[0] in tails and k.split(':')[1]=='6']
    out={}
    for group,keys in ids.items():
        names={k.split(':')[0] for k in keys};parts=Counter()
        for k in names:
            ids1={r for human,r,dist in ep[k]['contacts'][1] if human==1}
            parts[','.join(str(s) for s in sorted(ids1)) if ids1 else 'none']+=1
        cell=dict(parts=dict(parts),episodes=len(names),windows=len(keys),starts=len({p.rsplit('-',1)[0] for p in names}),
            families=len({p.split('-')[1] for p in names}))
        for name,count in [('est',8),('true',8),('geo',4)]:
            hist=np.zeros((count,3),dtype=int);wins=Counter()
            for key in keys:
                r=rows[key];v=r if name=='geo' else r[name]
                for j,num in enumerate(v['hit']):hist[j,2 if not num else int(num<r['n'])]+=1
                if name!='geo':wins[v['dominant']]+=1
            cell[name]=hist.tolist()
            if name!='geo':cell[name+'_dominant']=[wins[j] for j in [0,1,2,-1]]
        out[group]=cell
    diff=[];wrong=np.zeros(4,dtype=int);unseen=np.zeros_like(wrong)
    for k,z in ep.items():
        i=z['offset'];observed=mm[i:i+z['n']-500]<=0
        if z['end']=='rear':
            unseen+=~observed[-1];observed=observed[:-1]
        wrong+=observed.sum(axis=0)
        if {a for a,b,c in z['contacts'][1]}!={a for a,b,c in z['contacts'][2]}:diff.append(k)
    flips=np.zeros((3,3),dtype=int)
    for key in ids['rear']:
        z=rows[key];correct=[int(m==z['n']) for m in z['hit']]
        for i,delta in enumerate(np.diff(correct)):flips[i,{1:0,-1:1,0:2}[delta]]+=1
    assert [len(ids[k]) for k in ('rear','full','front','censored','missed','tail','siblings')]==[600,706,216,692,27,5,18]
    gate=all(rows[k]['hit'][3]==rows[k]['n'] for k in ids['rear']) and not any(rows[k]['hit'][3] for k in ids['full'])
    return dict(groups=out,missed=sorted(ids['missed']),tail=sorted(ids['tail']),post_changed=sorted(diff),
        step_false=wrong.tolist(),step_miss=unseen.tolist(),pass50=sum(r['pass50'] for r in ep.values()),transitions=flips.tolist(),gate=gate)

def compare(a,b):
    assert type(a)==type(b),(type(a),type(b))
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max((compare(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b)
        return max((compare(i,j) for i,j in zip(a,b)),default=0.)
    if isinstance(a,float):
        assert abs(a-b)<=1e-4,(a,b)
        return abs(a-b)
    assert a==b,(a,b)
    return 0.

def audit(g,stack):
    assert {p.name for p in O.iterdir()}==set('REGISTRATION.json START.json CASES.json EPISODES.json STEPS.npy RESULT.json'.split())
    retired(get('START'))
    marks={k:x.sha(O/p) for k,p in dict(reg='REGISTRATION.json',result='RESULT.json',matrix='STEPS.npy',cases='CASES.json',episodes='EPISODES.json').items()}
    x.write(O/'AUDIT_START.json',dict(primary_retired=retired(get('START')),**marks,**BASE,**x.identity()))
    for method in ['mj_step1','mj_step2','mj_step']:stack.enter_context(patch.object(mujoco,method,side_effect=RuntimeError('disabled')))
    ep,rows,mat,clock=rebuild(g,get('REGISTRATION'));s=derive(ep,rows,mat);check(g)
    ref=get('RESULT');assert retired(ref)==retired(get('START')) and ref['status']=='COMPLETE' and ref['start']==x.sha(O/'START.json')
    assert all(ref[k]==marks[k] for k in ('matrix','cases','reg','episodes'))
    assert x.dumps(s)==x.dumps(ref['summary'])
    saved=np.load(O/'STEPS.npy',allow_pickle=False)
    assert saved.shape==mat.shape==(206869,4) and np.array_equal(saved<=0,mat<=0)
    err=float(np.max(np.abs(saved-mat)));assert err<=1e-4
    rowerr=compare(rows,get('CASES'));eperr=compare(ep,get('EPISODES'));check(g)
    total=sum(z['n'] for z in rows.values())*16
    assert total==ref['pose_distances']<=10627200
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',summary=s,start=x.sha(O/'AUDIT_START.json'),
        frames=5454,steps=530869,clock_error=clock,static_forward=1944,fixtures=4,pose_distances=total,full_comparison=True,
        case_error_mm=rowerr,contact_error_mm=eperr,step_error_mm=err,resources=g.stats(),**marks,**BASE,**x.identity()))
    print('PASS',rowerr,eperr,err,s['gate'],x.sha(O/'INDEPENDENT.json'))
if __name__=='__main__':run(audit)
