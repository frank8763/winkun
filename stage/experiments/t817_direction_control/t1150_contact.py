"""T1150. Offline contact reconstruction and component substitutions, TRAIN only."""
import sys,os,itertools,fcntl,gzip,json,math
from collections import Counter
from unittest.mock import patch
import numpy as np
import mujoco as mj
from t1150_io import x,R,E,L,S,M,BIN,O,BASE,REG,check,get,run
from t1093_gpu import UUID,smi
from t1134_projection import geometry,synthetic
sys.path.insert(0,str(E.parent/'t761_shared_native_transfer'))
from t761_geometry import refit_world

class Scene:
    def __init__(self):
        m=self.m=mj.MjModel.from_binary_path(str(BIN));m.opt.timestep=.002
        self.d=mj.MjData(m)
        self.ids=[m.geom('real_circle_obs_'+str(i)).id for i in range(5)]
        r=self.ids[0]
        self.parts={i for i in range(m.ngeom) if m.geom_bodyid[i] and
            (m.geom_contype[i]&m.geom_conaffinity[r] or m.geom_contype[r]&m.geom_conaffinity[i])}
        assert len(self.parts)==26 and mj.__version__=='3.9.0'
        for i in set(range(1,22))-set(self.ids):
            m.geom_pos[i]=[50.+10*i,40.,.25]
            for node in range(m.body_bvhadr[0],m.body_bvhadr[0]+m.body_bvhnum[0]):
                if m.bvh_nodeid[node]==i and (m.bvh_child[node]==-1).all():m.bvh_aabb[node,:3]=m.geom_pos[i]
        self.calls=0
    def take(self,c,step,q):
        self.calls+=1;assert self.calls<=1944
        m,d=self.m,self.d
        m.geom_pos[self.ids,:2]=np.asarray(c['origin'])+(.002*step)*np.asarray(c['velocity'])
        m.geom_pos[self.ids,2]=.25;m.geom_size[self.ids,0]=c['radius'];m.geom_size[self.ids,1]=.25
        refit_world(m,self.ids);d.qpos[:]=q;mj.mj_forward(m,d);assert d.time==0
        contacts=[]
        for z in d.contact:
            a,b=int(z.geom1),int(z.geom2)
            if b in self.ids:a,b=b,a
            if a in self.ids and b in self.parts:contacts.append([self.ids.index(a),b,float(z.dist*1000)])
        return sorted(contacts)

def nominal(u,v):
    a,b=abs(u),abs(v)
    return np.minimum(np.hypot(np.maximum(a-.43,0),np.maximum(b-.27,0)),
        np.hypot(np.maximum(abs(a-.30)-.12,0),np.maximum(b-.305,0)))-.22
def first(a):
    return np.where((a<=0).any(0),(a<=0).argmax(0)+1,0).tolist()
def pose(q,c,t,n,visible,old):
    dt=np.arange(1,n+1)*.002
    p=q[t-1:t+n-1];w,i,j,k=p[:,3:7].T
    theta=np.arctan2(2*(i*j+w*k),1-2*(j*j+k*k))
    cs,sn=np.cos(theta[0]),np.sin(theta[0])
    rot=np.array([[cs,-sn],[sn,cs]])
    exact=np.column_stack([(p[:,:2]-p[0,:2])@rot,theta-theta[0]])
    forecast=(dt[:,None]-.002)*np.array(visible['ego'])
    u=np.asarray(visible['fit'][4:])
    persons=[u[:2]+dt[:,None]*u[2:],(np.asarray(c['origin'][1])-p[0,:2]+
             (.002*t+dt[:,None])*np.asarray(c['velocity'][1]))@rot]
    mask=(np.arange(8)[:,None] & (1<<np.arange(3)))>0
    a,b,d=np.where(mask[None,:,:],exact[:,None,:],forecast[:,None,:]).transpose(2,0,1)
    si=np.sin(d);co=np.cos(d);results={}
    for y,tag,ends in zip(persons,['est','true'],['BV','PJ']):
        dx=y[:,0,None]-a;dy=y[:,1,None]-b
        gap=nominal(co*dx+si*dy,co*dy-si*dx)
        hits=first(gap);end=gap[-1]*1000
        for m,code in zip([0,7],ends):
            h,_,e=old['pred'][code]
            assert hits[m]==(h if h<=n else 0) and abs(end[m]-e)<=1e-4
        values=np.zeros(3)
        for seq in itertools.permutations(range(3)):
            h=0
            for bit in seq:
                new=h|(1<<bit);values[bit]+=(end[h]-end[new])/6;h=new
        assert abs(sum(values)-(end[0]-end[7]))<=1e-4
        order=np.argsort(abs(values))
        dominant=int(order[-1]) if abs(values[order[-1]])-abs(values[order[-2]])>=1e-6 else -1
        results[tag]=dict(hit=hits,mm=end.tolist(),drop=values.tolist(),dominant=dominant)
    return results

def collect(g,reg,scene):
    cards={a:b for a,b in x.read(S/'REGISTRATION.json')['cards'].items() if b['split']=='TRAIN'}
    assert len(cards)==72 and set(z['layout'] for z in cards.values())==set(x.read(S/'split_manifest.json')['TRAIN'])
    vis=x.read(L/'VISIBLE.json');prior=x.read(L/'CASES.json')
    clk=0.;frames=count=offset=0;episodes={};cases={};poses=[];points=[]
    for key,path in sorted(reg['paths'].items()):
        check(g);c=cards[key[:-3]];root=x.ROOT/path;assert c['radius'][1]==.22
        with (root/'decisions.jsonl').open() as f:
            ds=[json.loads(s) for s in f]
        frames+=len(ds);assert frames<=5832
        for k,d in enumerate(ds):
            fr=d['frame'];assert k==d['k'] and fr['step']==k*100
            clk=max(clk,abs(fr['time']-.2*k))
            if k>=5:
                z=vis[f'{key}:{k}'];p=fr['packet']
                assert z['obs']==x.digest([r['frame']['packet'] for r in ds[k-5:k+1]])==d['observation_hash']
                assert z['action']==x.digest(d['command']['a'])==d['action_hash'] and z['ego']==[p[53],p[54],p[55]*2]
        q=[];gap=[];end=None
        with gzip.open(root/'ticks.jsonl.gz','rb') as f:
            for j,line in enumerate(f,1):
                z=json.loads(line);assert not end and j==z['step']<=900
                clk=max(clk,abs(z['time']-.002*j));q.append(z['qpos']);gap.append(z['gap'])
                assert bool(z['contact'])==(z['status']=='collision')
                if z['status']!='running':
                    end={('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear',():'timeout'}[tuple(z['contact'])]
                    assert z['status']==('timeout' if end=='timeout' else 'collision')
        n=len(q);count+=n
        assert end and 500<n<=900 and (end!='timeout' or n==900) and len(ds)==(n+99)//100
        q=np.asarray(q);gap=np.asarray(gap)
        hits=[scene.take(c,n-1,q[-3]),scene.take(c,n,q[-2]),scene.take(c,n,q[-1])]
        assert not hits[0] and sorted({f'real_circle_obs_{p[0]}' for p in hits[1]})==z['contact']
        breach=[int(v[0])+1 if len(v) else 0 for v in (np.flatnonzero(gap[:,i]<.05) for i in range(2))]
        safe=end=='timeout' and not any(breach)
        episodes[key]=dict(n=n,offset=offset,contacts=hits,first=breach,pass50=safe,end=end)
        poses.append(q[499:-1]);points.append(np.array(c['origin'][1])+np.arange(501,n+1)[:,None]*.002*c['velocity'][1])
        for t in range(500,n,100):
            name=f'{key}:{t//100}';old=prior[name];j=min(n-t,300)
            label=end if n-t<=300 and end!='timeout' else ('full' if j==300 else 'censored')
            codes=[-1 if m and m<=t else m-t if m and m<=t+j else 0 if j==300 else -2 for m in breach]
            assert [j,label,codes,safe]==[old[k] for k in ('n','label','first','pass50')]
            cases[name]=dict(n=j,label=label,offset=offset+t-500,first=codes,pass50=safe,**pose(q,c,t,j,vis[name],old))
        offset+=n-500
    assert cases.keys()==prior.keys()==vis.keys() and len(cases)==2214 and offset==206869
    assert frames==5454 and count==530869 and clk<=1e-10 and scene.calls==1944
    return episodes,cases,np.vstack(poses),np.vstack(points),clk,prior

def project(g,stack,q,p):
    for path in (R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock'):
        f=stack.enter_context(path.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def ready():
        g.check(True);check(g)
        assert not set(smi('compute-apps=pid').split())-{str(os.getpid())}
        assert int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    ready();os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch
    class Device:
        t=torch
        def tensor(self,v):return torch.as_tensor(np.asarray(v),device='cuda',dtype=torch.float64)
    model=x.read(M);dev=Device();assert synthetic(dev,model)==4
    distances=[]
    for k in range(0,len(p),16384):
        check(g);s=slice(k,k+16384)
        if k%65536==0:ready()
        z=geometry(dev,q[s],p[s],np.full(len(p[s]),.22),model)
        distances.append(np.column_stack([nominal(z[:,0],z[:,1]),z[:,2:5].min(1),z[:,[2,5,6]].min(1),z[:,7:].min(1)]))
    ready()
    return np.vstack(distances)*1000,torch.cuda.max_memory_allocated()

def summary(ep,rows,steps):
    rear=[k for k,v in rows.items() if v['label']=='rear']
    missing=sorted(k for k in rear if not rows[k]['hit'][0]);assert len(missing)==27
    tail=sorted(k for k in rear if rows[k]['n']>=299);assert len(tail)==5
    names={k[:-5] for k in tail}
    groups={label:[k for k,v in rows.items() if v['label']==label] for label in ('rear','front','full','censored')}
    groups.update(missed=missing,tail=tail,siblings=[k for k in rows if k[:-5] in names and k.endswith(':6')])
    out={}
    for name,ids in groups.items():
        keys={k.split(':')[0] for k in ids}
        def counts(tag,i):
            hits=[(rows[k]['n'],(rows[k] if tag=='geo' else rows[k][tag])['hit'][i]) for k in ids]
            return [sum(h==n for n,h in hits),sum(0<h<n for n,h in hits),sum(h==0 for n,h in hits)]
        cell=dict(windows=len(ids),episodes=len(keys),starts=len({k[:-3] for k in keys}),families=len({k.split('-V')[0] for k in keys}),
            parts=dict(Counter(','.join(map(str,sorted({z[1] for z in ep[k]['contacts'][1] if z[0]==1}))) or 'none' for k in keys)))
        for tag in ('geo','est','true'):
            cell[tag]=[counts(tag,i) for i in range(4 if tag=='geo' else 8)]
            if tag!='geo':cell[tag+'_dominant']=[sum(rows[k][tag]['dominant']==i for k in ids) for i in (0,1,2,-1)]
        out[name]=cell
    real=np.zeros(len(steps),bool)
    for z in ep.values():
        if z['end']=='rear':real[z['offset']+z['n']-501]=True
    diff=[k for k,z in ep.items() if set(i[0] for i in z['contacts'][1])!=set(i[0] for i in z['contacts'][2])]
    changes=[]
    for m in range(3):
        a=[(rows[k]['hit'][m]==rows[k]['n'],rows[k]['hit'][m+1]==rows[k]['n']) for k in rear]
        changes.append([sum(not i and j for i,j in a),sum(i and not j for i,j in a),sum(i==j for i,j in a)])
    return dict(groups=out,tail=tail,missed=missing,post_changed=sorted(diff),transitions=changes,
        step_false=(steps[~real]<=0).sum(0).tolist(),step_miss=(steps[real]>0).sum(0).tolist(),
        pass50=sum(z['pass50'] for z in ep.values()),gate=out['rear']['geo'][3][0]==600 and out['full']['geo'][3][2]==706)
def main(g,stack):
    assert set(O.iterdir())=={REG}
    x.write(O/'START.json',dict(reg=x.sha(REG),**BASE,**x.identity()))
    for f in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,f,side_effect=AssertionError('No integration')))
    reg=get('REGISTRATION');ep,rows,q,p,clk,prior=collect(g,reg,Scene())
    mm,peak=project(g,stack,q,p);assert mm.shape==(206869,4) and np.isfinite(mm).all()
    for k,z in rows.items():
        b=z['offset'];values=mm[b:b+z['n']];z['hit']=first(values);z['mm']=values[-1].tolist()
        ref=prior[k]['pred']['J']
        assert z['hit'][0]==ref[0] and abs(z['mm'][0]-ref[2])<=1e-4 and z['hit'][0]==z['true']['hit'][7]
    s=summary(ep,rows,mm);check(g)
    with (O/'STEPS.npy').open('xb') as f:np.save(f,mm,allow_pickle=False)
    x.write(O/'CASES.json',rows);x.write(O/'EPISODES.json',ep)
    res=g.stats();res['gpu']=True
    x.write(O/'RESULT.json',dict(reg=x.sha(REG),status='COMPLETE',start=x.sha(O/'START.json'),summary=s,
        episodes=x.sha(O/'EPISODES.json'),cases=x.sha(O/'CASES.json'),matrix=x.sha(O/'STEPS.npy'),frames=5454,steps=530869,
        static_forward=1944,fixtures=4,pose_distances=sum(z['n'] for z in rows.values())*16,clock_error=clk,
        resources=res,gpu_uuid=UUID,peak_bytes=peak,**BASE,**x.identity()))
    print(s['groups']['rear']['geo'],s['groups']['full']['geo'],s['groups']['missed']['parts'],s['gate'],x.sha(O/'RESULT.json'))
if __name__=='__main__':run(main)
