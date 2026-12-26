"""T1312. k=6 single-command contract. No simulator entry point."""
from t1178_control import *
from t1290_motion import poolmap
from t1240_response import resource
import math,itertools,struct,numpy as np
PLAN=R/'t1310_redundant_domain'
OLD=R/'t1172_train_vertex/REGISTRATION.json'
SENTINELS=[[.125,-.25],[.375,.5]]

def issue(job,k,frame,query,obs_hash):
    # Caller advances its own recurrent policy exactly once before calling.
    assert type(k)==int and 0<=k<=8 and frame['step']==100*k
    assert abs(frame['time']-.2*k)<=1e-10
    assert len(query)==2 and all(abs(x)<=1 for x in query)
    if k!=6:return dict(a=list(query),source='frozen')
    assert obs_hash==job['hist'] and job['branch']==3000+job['id']
    a=job['a'];assert len(a)==2 and np.asarray(a,dtype='<f4').tolist()==a
    return dict(a=list(a),source='TRAIN_K6',proposal=job['id'])

def prepare(out,cold):
    import t1097_returns as g
    from t1093_gru import step
    from t1091_r1_cold import action,hash_obj
    import t965_policy as net
    z=load(PLAN/('INDEPENDENT.json' if cold else 'MAIN.json'))['design']
    assert z['summary']['ready'] and len(z['plan'])==760
    parent=load(OLD);paths=load(out/'REGISTRATION.json')['source']['prefixes']
    fs=z['families'];assert len(fs)==len(paths)==32
    if cold:
        weights=load(g.ACT)['models']['ordinary_remaining']['state']
        digest=hashlib.sha256()
        for key in sorted(weights):
            digest.update(key.encode());digest.update(np.asarray(weights[key],dtype='<f8').tobytes())
        assert digest.hexdigest()==g.HASH==parent['actor_sha']
    else:
        weights=g.state();assert net.digest(weights)==parent['actor_sha']
    starts={};limits={};qs={}
    for fam in fs:
        name=fam+'-V0';ep=name+'-B0'
        path=ROOT/paths[ep];ref=parent['initial'][name]
        assert parent['cards'][name]['split']=='TRAIN'
        with path.open('rb') as f:
            ds=[json.loads(line) for line in itertools.islice(f,7)]
        assert len(ds)==7
        frames=[d['frame'] for d in ds]
        for k,d in enumerate(ds):
            f=frames[k]
            assert k==d['k'] and f['step']==100*k and abs(f['time']-.2*k)<=1e-10
            assert len(f['packet'])==120 and d['command']==dict(a=d['query'],source='frozen')
            if k:assert f['previous']==ds[k-1]['query'] and f['previous_count']==100
        if cold:
            h=hash_obj([frames[k]['packet'] for k in range(1,7)])
            _,u=step(weights,np.zeros(24),np.asarray(frames[0]['packet']))
            first=u.astype('<f4').tolist()
            h0=hash_obj(frames[0])
        else:
            h=g.x.digest([w['packet'] for w in frames[-6:]])
            actor=g.actor(weights);first=actor.step(np.array(frames[0]['packet'])).tolist()
            assert net.digest(net.export(actor.net))==g.HASH and len(actor.draws)==1
            h0=g.x.digest(frames[0])
        assert h==ds[6]['observation_hash']==z['clocks'][ep]
        assert h0==ref['initial'] and first==ref['action']==ds[0]['query']
        assert h!=ds[5]['observation_hash']
        starts[name]=[h0,first,h];limits[name]=ref['limits']
        qs[name]=[d['query'] for d in ds]+SENTINELS
    jobs=[]
    for i,(f,p) in enumerate(z['plan']):
        name=fs[f]+'-V0';a=z['points'][p];hist=starts[name][-1]
        assert i%32==f and np.array(a,dtype=np.float32).tolist()==a
        jobs.append(dict(id=i,slot=i%14,branch=3000+i,name=name,hist=hist,site=p,a=a))
    assert len({(t['hist'],*t['a']) for t in jobs})==len(jobs)==760
    assert sorted(sum(t['slot']==i for t in jobs) for i in range(14))==[54]*10+[55]*4
    def calendar(j):
        a=j['a'];q=qs[j['name']]
        if cold:
            seq=b''.join(struct.pack('<ff',*(a if 600<t<=700 else q[(t-1)//100])) for t in range(1,901))
        else:
            cmds=[issue(j,k,dict(step=k*100,time=k*.2),query,j['hist'] if k==6 else None) for k,query in enumerate(q)]
            assert [k for k,c in enumerate(cmds) if c['source']!='frozen']==[6]
            assert [c['a'] for c in cmds[7:]]==SENTINELS
            seq=np.repeat(np.asarray([c['a'] for c in cmds],dtype='<f4'),100,axis=0).tobytes()
        assert len(seq)==7200
        return hashlib.sha256(seq).hexdigest()
    calendars=poolmap(jobs,calendar,out)
    if cold:
        ctrl=[list(action(j['a'],limits[j['name']])) for j in jobs]
    else:
        import torch as t
        resource(out)
        x=t.tensor([j['a'] for j in jobs],dtype=t.float64,device='cuda')
        lim=t.tensor([[limits[j['name']][w] for w in ['wheel','steer']] for j in jobs],device='cuda',dtype=t.float64)
        mx=t.tensor([limits[j['name']]['ctrl'] for j in jobs],device='cuda',dtype=t.float64)
        speed=lim[:,0]*((1+x[:,0])/2)**2;angle=x[:,1]*lim[:,1]
        z0=angle.tan();a=.45*z0
        raw=t.stack([(z0/(1-a)).atan(),(z0/(1+a)).atan(),speed*(1-2*a),speed*(1+2*a)],1)
        clipped=t.maximum(mx[:,:,0],t.minimum(raw,mx[:,:,1]))
        ctrl=[list(row) for row in zip(t.stack([speed,angle],1).tolist(),raw.tolist(),clipped.tolist(),(raw!=clipped).tolist())]
    return dict(starts=starts,jobs=jobs,ctrl=ctrl,calendars=calendars,offline_forward=32,weights=g.HASH,
                saturation=sum(any(x[3]) for x in ctrl),slots=[sum(j['slot']==s for j in jobs) for s in range(14)])
