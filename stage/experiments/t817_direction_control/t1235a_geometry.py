"""Post hoc corroboration on logged poses; no native simulation or forecasts."""
from t1178_control import *
from t1165_compare import match
import numpy as np,gzip,itertools,math
B=R/'t1235_action_timing'
A=R/'t1167_train_capture/REGISTRATION.json'
M=R/'t1128_factory/ASSEMBLY_CONTRACT.json'
PRE='5df416d0e429d3e164d677ec4ec7d3ec382bfbe8968f6942c932db4ee8ea3834'
DOC=D/'T1235A_GEOMETRY_CHECK.md'
def index(f):return {s[66:]:s[:64] for s in f.read_text().splitlines() if s}
def freeze():
    p={rel(B/'RECEIPT.sha256'):'92386b0625b61ce86377cc1b41e5a70600a75c1ac4cf6730a08d5eabad3f1b14',
       rel(A):'00dc1f9f94b7a6d6c9f7f187ab47ed6eae9ffb97cb68fd956a6806eb1226697e',
       rel(M):'95f579ccdfae88cbf7de420675e04b3082debe3b29ca7f34a26a9c993d38e046'}
    verify(p);p.update(index(B/'RECEIPT.sha256'));verify(p)
    p.update(index(B/'SHA256.txt'))
    for f in ['t1179_cold.py','t1179_main.py','t1177_gpu.py','t1134_projection.py','t1168_io.py','t948_sensor.py','t947_range.py']:
        p[rel(E/f)]=sha(E/f)
    verify(p)
    z=load(B/'REGISTRATION.json');ids=set(map(tuple,z['retired']))
    for f in [B/'REGISTRATION.json',B/'LOCAL_READBACK.json',B/'CLOSEOUT.json',*B.glob('*_IDENTITY.json')]:
        r=load(f);ids.add((r['pid'],r['ticks']))
    s=z['source'];card=load(A)['cards']
    assert len(card)==72 and all(row['split']=='TRAIN' and row['radius'][:2]==[.22,.22] for row in card.values())
    assert set(card)=={k.rsplit('-B',1)[0] for k in s['raw']}
    return p,ids,dict(paths=s['raw'],posthoc=True)
def prepare(out):
    old=load(B/'SEAL.json')
    assert old['wall_ns']<load(B/'INDEPENDENT_START.json')['wall_ns']
    verify(old['previous_forecast_hashes']);verify(load(B/'CLOSEOUT.json')['completed'])
    return dict(groups=old['groups'],labels_used_as_input=False)
def project(out,src,cold):
    s=load(out/'SEAL.json')
    assert s['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
    if cold:
        assert not (out/'MAIN_START.json').exists()
        from t1179_cold import geometry
    else:
        from t1179_main import geometry,Device
        dev=Device();dev.t.set_num_threads(1)
    cards=load(A)['cards'];model=load(M)
    original=load(B/'RESULT.json')['groups']
    keys=sorted(src['paths']);data=[];length={};n=0
    for j in range(0,len(keys),40):
        if j%200==0:health()
        assert not (out/'STOP').exists()
        isolation.require_available()
        poses=[];centers=[];raw=[];contacts=[];extra=[]
        for k in keys[j:j+40]:
            card=cards[k.rsplit('-B',1)[0]]
            orig=card['origin'][:2];v=card['velocity'][:2]
            with gzip.open(ROOT/src['paths'][k],'rb') as stream:
                if cold:
                    arr=[json.loads(line) for i,line in enumerate(stream) if i>=500]
                else:arr=list(map(json.loads,itertools.islice(stream,500,None)))
            length[k]=len(arr);n+=len(arr)
            assert arr[0]['step']==501 and arr[-1]['step']==500+len(arr)
            poses.extend(r['qpos'][:13] for r in arr)
            raw.extend(r['gap'] for r in arr)
            extra.extend([[*r['qpos'][:2],r['qpos'][7],r['qpos'][9],*r['surface'][3:5]] for r in arr])
            if cold:
                centers.extend([[[a+.002*r['step']*u,b+.002*r['step']*w] for (a,b),(u,w) in zip(orig,v)] for r in arr])
                contacts.extend([[('real_circle_obs_'+str(i)) in r['contact'] for i in (0,1)] for r in arr])
            else:
                centers.extend(np.array(orig)+np.arange(501,len(arr)+501)[:,None,None]*.002*np.array(v))
                mask=np.zeros((len(arr),2),dtype=bool)
                for name in arr[-1]['contact']:
                    if name in ('real_circle_obs_0','real_circle_obs_1'):mask[-1,int(name[-1])]=True
                contacts.extend(mask)
        q=np.array(poses);people=np.asarray(centers)
        if cold:
            dist=np.column_stack([geometry(q,people[:,i],.22,model).min(1) for i in (0,1)])
        else:
            dist=geometry(dev,np.repeat(q,2,axis=0),people.reshape(-1,2),np.full(2*len(q),.22),model).min(1).reshape(-1,2)
        dist[np.asarray(contacts)]=0.
        data.append(np.column_stack((np.array(raw)*1000,dist*1000,np.asarray(extra))))
    matrix=np.concatenate(data)
    assert n==526877 and matrix.shape==(n,10) and np.isfinite(matrix).all()
    path=out/('INDEPENDENT.npy' if cold else 'MAIN.npy')
    with path.open('xb') as f:np.save(f,matrix,allow_pickle=False)
    ix={};start=0
    for k in keys:ix[k]=matrix[start:start+length[k]];start+=length[k]
    def crossing(x):
        if cold:return next((i for i,g in enumerate(x,1) if g<50),0)
        return int(np.argmax(x<50)+1) if min(x)<50 else 0
    by_arm={};by_group={};flags=[]
    for k,z in ix.items():
        a=z[:,:2].min(1);b=z[:,2:4].min(1)
        by_arm[k]=[float(a.min()),float(b.min()),crossing(a),crossing(b),float(abs(a-b).max())]
    for group in s['groups'].values():
        fam=group[0].rsplit('-B',1)[0]
        last=min(map(lambda k:len(ix[k]),group))
        z=np.stack([ix[k][:last] for k in group])
        a=z[:,:,:2].min(2);b=z[:,:,2:4].min(2)
        lim=original[fam]['first'] or last
        spread=np.ptp(a[:,:lim],axis=0)
        j=int(spread.argmax());i=int(a[:,j].argmin());h=int(a[:,j].argmax())
        assert abs(float(spread[j])-(original[fam]['max_before'] if original[fam]['first'] else original[fam]['max_common']))<1e-9
        ref1=z[i,j];ref2=z[h,j]
        pair_counts=[0,0,0,0]
        for k,w in itertools.combinations(group,2):
            p1,p2=by_arm[k],by_arm[w];dims=min(len(ix[k]),len(ix[w]))
            if min(p1[0],p2[0])>=50:continue
            if cold:
                def flag(col):
                    stop=min([dims]+[x[2+col//2] for x in (p1,p2) if x[2+col//2]])
                    return bool(any(abs(min(u[col:col+2])-min(v[col:col+2]))>=1 for u,v in zip(ix[k][:stop],ix[w][:stop])))
                orig,proj=flag(0),flag(2)
            else:
                def test(col):
                    ts=np.stack([ix[x][:dims,col:col+2].min(1) for x in (k,w)])
                    under=(ts<50).any(0)
                    h0=int(under.argmax()+1) if under.any() else dims
                    return bool(np.any(np.abs(ts[0,:h0]-ts[1,:h0])>=1))
                orig,proj=test(0),test(2)
            pair_counts[2*int(orig)+int(proj)]+=1
        by_group[fam]=dict(j=j+1,lo=group[i],hi=group[h],recorded=float(spread[j]),
            projection_same_pair=float(abs(b[h,j]-b[i,j])),projection_peak=float(np.ptp(b[:,:lim],axis=0).max()),
            lo_record=ref1.tolist(),hi_record=ref2.tolist(),pair_counts=pair_counts,
            projected_best=max(by_arm[k][1] for k in group))
    return dict(arms=by_arm,groups=by_group,row_order=length),{rel(path):sha(path)}
def result(out):
    docs=[load(out/(k+'.json')) for k in ('INDEPENDENT','MAIN')]
    assert docs[0]['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    a,b=[np.load(out/(k+'.npy'),allow_pickle=False) for k in ('INDEPENDENT','MAIN')]
    assert a.shape==b.shape and np.array_equal(a[:,:2],b[:,:2]) and np.array_equal(a[:,4:],b[:,4:])
    diff=float(abs(a[:,2:4]-b[:,2:4]).max());assert diff<=1e-9,diff
    stat=dict(exact=0,numeric=0,max_error=0.)
    u,v=[k['findings'] for k in docs];match(u,v,stat)
    arr=np.array(list(u['arms'].values()))
    changed=[k for k,v in u['arms'].items() if (v[0]<50)!=(v[1]<50)]
    raw_counts=np.sum([r['pair_counts'] for r in u['groups'].values()],axis=0)
    assert sum(raw_counts)==4951 and sum(raw_counts[2:])==1486
    return dict(agreement=stat,step_projection_max_error=diff,label_changes=changed,
        clock_changes=int(sum(arr[:,2]!=arr[:,3])),max_clock_delta=int(np.max(abs(arr[:,2]-arr[:,3]))),
        min_changes_over_1mm=int(sum(abs(arr[:,0]-arr[:,1])>1)),instant_over_1mm=int(sum(arr[:,4]>1)),
        max_min_error=float(np.max(abs(arr[:,0]-arr[:,1]))),max_transient_error=float(arr[:,4].max()),
        pair_counts=raw_counts.tolist(),groups=u['groups'],training_authorized=False)
def main():
    role=os.getenv('STAGE_ROLE')
    if not role:
        return launch('T1235A','t1235a_geometry_check',DOC,PRE,freeze,
            [[r,'t1235a_geometry.py'] for r in ['SEAL','INDEPENDENT','MAIN','RESULT']],dict(MiB=96,no_fit=True,step_limit=1290877))
    out=start(role);src=load(out/'REGISTRATION.json')['source']
    if role=='SEAL':finish(out,role,'ARCHIVE_SEALED',**prepare(out))
    elif role in ('INDEPENDENT','MAIN'):
        findings,arrays=project(out,src,role=='INDEPENDENT')
        finish(out,role,'POSTHOC_GEOMETRY',findings=findings,arrays=arrays)
    else:finish(out,role,'AGREEMENT_ONLY',**result(out))
if __name__=='__main__':main()
