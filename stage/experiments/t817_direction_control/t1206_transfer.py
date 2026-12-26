"""Frozen T1205 cohort comparison and observation fence. All calculations are offline."""
from t1178_control import *
from t1165_compare import match
import numpy as np
import math, gzip
P=D/'T1206_YAW_TRANSFER_PROTOCOL.md'
PRIOR='8040752f1b9b9b35de70917f5761a9ced7943dc82832294469277694aeaeff47'
A=R/'t1205_body_yaw_rear_tilt_r3a_score'
B=R/'t1205_body_yaw_rear_tilt_r3'
B2=R/'t1205_body_yaw_rear_tilt_r2_baseline'
G=R/'t1184_wheel_constraint'
MOD=R/'t1128_factory/ASSEMBLY_CONTRACT.json'
O=R/'t1206_yaw_transfer'
CH=[0,1,5,9]
LABELS=['y_mm','yaw_mrad','left_mrad','right_mrad']
NAMES=['prefix','terminal','steps_1_100','steps_101_200','steps_201_300']+['fold_'+str(f) for f in range(5)]
GROUPS=['tiny','opposite_or_zero_target','overshoot','toward']
KEYS=['base_mae','base_mse','delta_mae','delta_mse']
CASES=[f'T1097-F{f:04d}-V1-B{b}' for f,bb in [(62,[1106,1107,1128]),(23,[1021,1150,1151,1172,1173]),(1,[1001])] for b in bb]
def stat():return dict(exact=0,numeric=0,max_error=0.)
def freeze():
    assert sha(P)=='8dbf4524858d11aa19a8ca7556cb18787d5a7ae2d926ab9a105073d58c44c0fe'
    pins={rel(A/'RECEIPT.sha256'):'5d0d9bbbd95182dead35b3f87cb51f7bd511bdb735561bdb72053bf984250d39'}
    for name in ['RECEIPT.sha256','SHA256.txt']:
        f=A/name
        assert sha(f)==pins[rel(f)]
        for s in f.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    assert all(rel(f) in pins for f in A.iterdir())
    for f in [P,*E.glob('t1206_*.py'),D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    verify(pins)
    assert sha(S)==load(A/'LOCAL_READBACK.json')['status_after']==PRIOR
    pairs=set(map(tuple,load(A/'SUP_CLOSEOUT.json')['retired']))
    for f in [A/'SUP_CLOSEOUT.json',A/'LOCAL_READBACK.json',A/'SEAL_ATTEMPT_FAILURE_001.json']:
        x=load(f);pairs.add((x['pid'],x['ticks']))
    for tag in ['BASE','FIT','GAP']:
        q=load(B/('CHECK_'+tag+'.json'))
        assert q['status']=='SEALED' and not q['grid_labels']
        verify(q['snapshot'])
    src=load(B/'REGISTRATION.json')['source']
    assert len(src['files']['fit'])==648 and len(src['files']['grid'])==572 and len(src['family_fold'])==32
    for n in src['family_fold']:
        assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n).encode()).hexdigest(),16)%100<60
    assert set(src['family_fold'].values())==set(range(5))
    assert {rel((ROOT/p).with_name('ticks.jsonl.gz')):pins[rel((ROOT/p).with_name('ticks.jsonl.gz'))] for p in src['files']['grid'].values()}==load(A/'REGISTRATION.json')['source']['label_hashes']
    return pins,pairs,src
def array(p):
    x=np.load(p,allow_pickle=False)
    assert np.isfinite(x).all(),p
    return x
def context(src,tag):
    names=[sorted(src['files'][k]) for k in ['fit','grid']]
    records=[load(B2/(tag+'_BASE.json'))['rows'],load(B/(tag+'_INPUT.json'))['detail']['rows']]
    history={};pairs=set()
    fam=sorted(src['family_fold'])
    families=[];folds=[]
    for keys,rows in zip(names,records):
        assert keys==sorted(rows)
        for n in keys:
            h,a,f=rows[n][:3]
            key=n.partition('-V')[0]
            assert f==src['family_fold'][key]==history.setdefault(h[0],f)
            assert tuple(h) not in pairs
            pairs.add(tuple(h))
            families.append(fam.index(key))
            folds.append(f)
    return names,np.array(families),np.array(folds),len(history)
def feature_data(tag):
    x,scale,w,p,g=[array(B/(tag+'_'+suffix+'.npy')) for suffix in
      ['INPUT_features','FIT_scale','FIT_coef','FIT_prediction','GAP_distances']]
    assert x.shape==(1220,73) and scale.shape==(5,2,73) and w.shape==(5,300,74,10)
    assert p.shape==(572,300,10) and g.shape==(5,572,300,2)
    assert (scale[:,1]>0).all()
    return x,scale,w[:,:,:,CH],p[:,:,CH],g
def save(out,role,key,x):
    f=out/(role+'_'+key+'.npy')
    assert np.isfinite(x).all()
    with f.open('xb') as fp:
        np.save(fp,x,allow_pickle=False)
        fp.flush();os.fsync(fp.fileno())
    assert np.array_equal(array(f),x)
    return {rel(f):sha(f)}
def guard(out):
    s=load(out/'CHECK_SEAL.json')
    assert s['status']=='SEALED' and s['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
    verify(s['snapshot'])
def post(src,tag):
    guard(O)
    oof=array(O/('COLD_READ' if tag=='COLD' else 'MAIN_READ')+'_original.npy')
    pred=array(B/(tag+'_FIT_prediction.npy'))[:,:,CH]
    lengths=array(B/(tag+'_FIT_lengths.npy'))
    residual=array(B/(tag+'_FIT_residual.npy'))[:,:,CH]
    expected=load(A/('SUP_'+tag+'.json'))['data']
    assert residual.shape==oof.shape==(648,300,4) and pred.shape==(572,300,4)
    return oof,pred,lengths,residual,expected

def check_prior(r,p,L,keys,prior,metrics):
    s=stat()
    for i,n in enumerate(keys):
        k=int(L[i])
        assert k==prior['rows'][n]['length']
        match([(-r[i,k-1]).tolist(),(p[i,k-1]-r[i,k-1]).tolist()],prior['rows'][n]['end_signed'],s,n)
        err=prior['errors'][n]['prefix']
        assert k==err['points']
        v=np.stack((-r[i,:k],p[i,:k]-r[i,:k]),2)
        z=np.stack((np.abs(v).mean(0),np.sqrt(np.square(v).mean(0))),2).reshape(4,4)
        match(z.tolist(),err['values'],s,n)
    for k in ['prefix','terminal']:
        old=prior['errors']['all'][k]
        assert old['points']==metrics[k]['n']
        match([[metrics[k][c][t] for t in ['base_mae','base_rmse','joint_mae','joint_rmse']] for c in LABELS],old['values'],s)
    return s
def score_summary(t):
    gate=load(A/'SUP_CHECK.json')['summary']
    assert not gate['joint_gate'] and not gate['training_authorized']
    selected={}
    for k in ['prefix','terminal']:
        selected[k]={}
        for name in LABELS:
            a,b=[t[x][k][name] for x in ['original','grid']]
            def sign(v):
                return 'tie' if abs(v)<=1e-10 else 'worse' if v>0 else 'better'
            selected[k][name]={m:dict(original=sign(a['delta_'+m]),grid=sign(b['delta_'+m]),
                        grid_minus_original=b['delta_'+m]-a['delta_'+m]) for m in ('mae','rmse')}
    return dict(deltas=selected,original_gate=gate['joint_gate'],collision=gate['group_counts']['joint'],
                strict_improvements=gate['strict_wins'],training_authorized=False)
def work():
    role=os.environ['STAGE_ROLE']
    out=start(role);assert out==O
    src=load(out/'REGISTRATION.json')['source']
    if role in ('CHECK_SEAL','RESULT'):
        pre=role=='CHECK_SEAL'
        l,r=(['COLD_READ','MAIN_READ'] if pre else ['INDEPENDENT','MAIN'])
        x,y=[load(out/(k+'.json')) for k in (l,r)]
        assert x['wall_ns']<load(out/(r+'_START.json'))['wall_ns'] and not x['read_other'] and not y['read_other']
        s=stat();match(x['findings'],y['findings'],s)
        snapshot={}
        for k,v in [(l,x),(r,y)]:
            snapshot[rel(out/(k+'.json'))]=sha(out/(k+'.json'))
            snapshot.update(v.get('arrays',{}))
        verify(snapshot)
        if pre:
            err=float(np.max(abs(array(out/(l+'_original.npy'))-array(out/(r+'_original.npy')))))
            assert err<=1e-9 and not (out/'INDEPENDENT_START.json').exists()
            finish(out,role,'SEALED',snapshot=snapshot,max_oof_delta=err,comparison=s,labels_read=False)
        else:
            guard(out)
            sr=score_summary(x['findings'])
            finish(out,role,'MATCH_DIAGNOSTIC_ONLY',snapshot=snapshot,comparison=s,
                   summary=sr,cases=x['findings']['cases'],distribution=x['findings']['distribution'],
                   registration_gate=False,training_authorized=False,physics=0,policy_queries=0)
        return
    cold=role in ('COLD_READ','INDEPENDENT')
    tag='COLD' if cold else 'MAIN'
    if cold:
        assert not (out/('MAIN_READ_START.json' if role=='COLD_READ' else 'MAIN_START.json')).exists()
        import t1206_reference as calc
    else:
        import t1206_vector as calc
    if role.endswith('READ'):
        assert not (out/'INDEPENDENT_START.json').exists()
        pred,detail=calc.predict(src)
        assert pred.shape==(648,300,4)
        finish(out,role,'SAVED',arrays=save(out,role,'original',pred),findings=detail,
               read_other=False,labels_read=False,physics=0,policy_queries=0)
    else:
        guard(out)
        findings,prior=calc.analyze(src)
        finish(out,role,'DIAGNOSTIC',findings=findings,read_other=False,prior=prior,
               grid_label_rows=482808,labels_read=True,physics=0,policy_queries=0)
if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        try:work()
        except BaseException:
            put(O/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**BASE,**who(),trace=traceback.format_exc()))
            raise
    else:
        launch('T1206',O.name,P,PRIOR,freeze,[[n,'t1206_transfer.py'] for n in
           ['COLD_READ','MAIN_READ','CHECK_SEAL','INDEPENDENT','MAIN','RESULT']],
           dict(MiB=96,seconds=900,fit=648,grid=572,folds=5,coefficients_updated=0,training_authorized=False,
                physics_limit=0,policy_queries_limit=0,columns=CH,labels_after_seal=True,tolerance=1e-9))
