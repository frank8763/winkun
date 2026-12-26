"""TRAIN only. Freeze both separators before reading reference cards. CUDA float64."""
from hashlib import sha256
from itertools import combinations
from fractions import Fraction
import json,re,math
from t1162_control import R,start,load,finish,isolation,health

def digest(item):
    return sha256(json.dumps(item,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def separator(z,track):
    f=z['feature']
    assert len(f)==28 and track['obs']==z['observation_hash'] and track['action']==z['action_hash']
    y=f[11]
    w=f[13]
    n=track['count']
    alt=track['fit']
    q=dict(n=n,lag=track['lag'],y=None,w=None,position=[None,None],speed=[None,None])
    if n<2 or alt is None or f[14] not in [-1,1] or abs(f[15]*6-n)>=1e-9:return q
    if max(abs(f[14]*y-alt[1]),abs(f[14]*w+alt[3]))>1e-9:return q
    q.update(y=y,w=w)
    b=z['decision_index']*.2
    for j,t in enumerate([1.53,1.807]):
        if j==0 and z['decision_index']==6:
            upper=1.014-1.2*(1.014-.525)/1.53
            lower=.946-1.2*.22
            margin=upper+lower-2*y
        else:
            margin=.525+(.946-t*.22)-2*(y+(b-t)*w)
        vmargin=2*w-.22-.421/t
        q['position'][j]=(margin>0)-(margin<0)
        q['speed'][j]=(vmargin>0)-(vmargin<0)
    return q

def project(t,a,b,centers,r):
    diff=b-a
    size=t.linalg.vector_norm(diff,dim=1)
    u=diff/size.masked_fill(size==0,1)[:,None]
    rel=centers[None,:,:]-a[:,None,:]
    dots=(rel*u[:,None,:]).sum(2)
    cross=rel[:,:,0]*u[:,None,1]-rel[:,:,1]*u[:,None,0]
    delta=r**2-cross.square()
    span=t.sqrt(delta.clamp_min(0))
    left=t.linalg.vector_norm(rel,dim=2)<=r
    right=t.linalg.vector_norm(centers[None,:,:]-b[:,None,:],dim=2)<=r
    root=t.stack([dots-span,dots+span],2)
    root[delta<0]=float('inf')
    return list(zip(size.tolist(),left.tolist(),right.tolist(),root.tolist(),strict=True))

def walk(data,labels,remove):
    length,a,b,arcs=data
    ok=[i for i,s in enumerate(labels) if s!=remove]
    x=any(a[i] for i in ok)
    y=any(b[i] for i in ok)
    extent=0.
    for l,r in sorted(arcs[i] for i in ok):
        if l>extent:break
        extent=max(extent,r)
    return [x,y,x and y and extent>=length]

def read_cards(names):
    raw=(R/'t1097_returns/REGISTRATION.json').read_bytes()
    cards={}
    for m in re.finditer(rb'^    "(T1097-F[0-9]{4}-V[012])": (\{\n.*?^    \})[,]?$',raw,flags=re.M|re.S):
        key=m[1].decode()
        if key not in names:continue
        assert key not in cards and b'"split": "TRAIN"' in m[2]
        cards[key]=json.loads(m[2])
    assert cards.keys()==names and len(cards)==72
    return cards

def run():
    out=start('MAIN')
    import torch as t
    def vec(x):return t.tensor(x,dtype=t.float64,device='cuda:0')
    tests=[([2,0],[[0,0],[2,0]],[True,True,True]),([3,0],[[0,0],[3,0]],[True,True,False]),
           ([0,0],[[1,0]],[True,True,True]),([2,0],[[0,0]],[True,False,False]),
           ([0,0],[[2,0]],[False,False,False])]
    for b,cloud,ans in tests:
        assert walk(project(t,vec([[0,0]]),vec([b]),vec(cloud),1.)[0],[1]*len(cloud),None)==ans
    check=health()
    reg=load(out/'REGISTRATION.json')['source']
    eps={k:float(Fraction(v)) for k,v in reg['epsilon'].items()}
    visible=load(R/'t1149_tail/VISIBLE.json')
    families=load(R/'t1097_returns/split_manifest.json')['TRAIN']
    all_keys=set()
    sample={}
    k5={}
    cloud=[]
    history={}
    for n,raw in enumerate((R/'t1098_readout/preflight/manifest.jsonl').open('rb'),1):
        if n%600==0:isolation.require_available()
        if b'"split":"TRAIN"' not in raw:continue
        z=json.loads(raw)
        family=z['layout_family_id']
        assert family in families and int(sha256(('T1091-R1-layout-split-v1|'+family).encode()).hexdigest(),16)%100<60
        assert z.pop('row_hash')==digest(z)
        assert digest(z['action_normalized'])==z['action_hash'] and digest(z['label'])==z['label_hash']
        k=z['decision_index']
        assert z['sensor_steps']==[100*(k-5+j) for j in range(6)]
        assert len(z['sensor_times_s'])==6 and max(abs(a*.002-b) for a,b in zip(z['sensor_steps'],z['sensor_times_s']))<1e-10
        key=z['episode_id']+':'+str(k)
        assert key not in all_keys and key in visible
        assert visible[key]['obs']==z['observation_hash'] and visible[key]['action']==z['action_hash']
        all_keys.add(key)
        if k==5:
            k5.setdefault(z['start_id'],{})[z['branch']]=z
            if z['eligible_regression']:
                assert z['label']['full']
                cloud.append(z)
        if k==6 or (k==5 and z['branch']==0):
            sample[key]=z
            history[key]=separator(z,visible[key])
    assert n==4437 and len(all_keys)==len(visible)==2214
    assert len(cloud)==360 and len(k5)==72 and len(history)<=720
    for key,d in k5.items():
        assert len(d)==9 and len({v['observation_hash'] for v in d.values()})==1
        assert len({digest(v['feature']) for v in d.values()})==1
        for v in d.values():assert (v['episode_id']+':6' in sample)==(v['label']['end_step']>600)
    predictions_digest=digest(history)
    cards=read_cards(set(k5))
    truth=[]
    for key,z in sample.items():
        c=cards[z['start_id']]
        assert c['speed']==z['speed_variant_id'] and c['layout']==z['layout_family_id'] and c['split']=='TRAIN'
        r=abs(c['origin'][1][1]-c['pose'][1])
        v=abs(c['velocity'][1][1])
        assert .946<=r<=1.014 and c['pose'][2]==0
        assert c['velocity'][1][1]*(c['origin'][1][1]-c['pose'][1])<0
        if c['speed']==1:
            tau=(r-.525)/v
            assert (1.792<=tau<=1.807) if c['edge'] else (1.33<=tau<=1.53)
        else:assert .164<=v<=.220
        x=history[key]
        truth.append([r,v,z['decision_index']/5,x['y'] or 0.,x['w'] or 0.])
    a=vec(truth)
    times=a[:,2:3]+vec([-1,-.8,-.6,-.4,-.2,0])[None,:]
    fit=a[:,3:4]+(a[:,2:3]-times)*a[:,4:5]
    target=a[:,0:1]-a[:,1:2]*times
    error=(target-fit).abs().amax(1).tolist()
    for (key,z),e in zip(sample.items(),error,strict=True):
        q=history[key]
        c=cards[z['start_id']]
        k=z['decision_index']
        j=int(c['edge'])
        role=['main','edge'][j]
        fast=c['speed']==1
        valid=q['y'] is not None
        six=valid and q['lag']==0 and q['n']==6 and z['feature'][14]*c['velocity'][1][1]<0
        cert=six and e<eps['A_'+role+'_W'+str(k-2)]
        assert not cert or q['position'][j]==(1 if fast else -1)
        label=z['label']
        tail=label['hit_step'] if k==6 and label['cause']=='rear' and label['hit_step'] in (299,300) else None
        q.update(k=k,role=role,fast=fast,six=six,error=e if valid else None,strict=cert,tail=tail)
    counts={}
    for role,j in [('main',0),('edge',1)]:
        for k in (5,6):
            rows=[w for w in history.values() if w['role']==role and w['k']==k]
            def ok(r):return 1 if r['fast'] else -1
            counts[role+str(k)]=[len(rows),sum(r['error'] is not None for r in rows),
                sum(r['six'] for r in rows),sum(r['strict'] for r in rows),
                sum(r['position'][j]==ok(r) for r in rows),sum(r['speed'][j]==ok(r) for r in rows),
                sum(r['position']==[ok(r),ok(r)] for r in rows),
                sum(len(set(r['position']))>1 for r in rows),sum(r['tail'] is not None for r in rows)]
    health()
    def order(g):return int(g>1e-10)-int(g< -1e-10)
    spec=[]
    for family in families:
        m=[k5[family+'-V'+str(i)] for i in (0,1)]
        for i,j in combinations(range(1,5),2):
            x=m[0][i]['action_normalized']
            y=m[0][j]['action_normalized']
            assert x==m[1][i]['action_normalized'] and y==m[1][j]['action_normalized']
            signs=[order(d[i]['label']['rtg']-d[j]['label']['rtg']) for d in m]
            both=history[family+'-V0-B0:5']['strict'] and history[family+'-V1-B0:5']['strict']
            spec.append((family+':%d%d'%(i,j),family,x,y,signs,both))
    assert len(spec)==192
    disks=vec([z['action_normalized'] for z in cloud])
    owners=[z['layout_family_id'] for z in cloud]
    cuts=project(t,vec([z[2] for z in spec]),vec([z[3] for z in spec]),disks,reg['geometry_radius'])
    pairs={s[0]:[s[4],walk(cut,owners,None),walk(cut,owners,s[1]),s[5]] for s,cut in zip(spec,cuts,strict=True)}
    finish(out,'MAIN','TRAIN_TRANSFER_COMPLETE',findings=dict(history=history,counts=counts,pairs=pairs),
           train_rows=len(all_keys),cards=len(cards),fixtures=len(tests),score_after_predictions=True,
           gpu_peak_bytes=t.cuda.max_memory_allocated(),pre_label_prediction_digest=predictions_digest)
if __name__=='__main__':run()
