"""Single sealed test of the five visible channels. No fitting."""
from t1178_control import *
from t1206_transfer import B,B2,A,O,G,CASES,stat,context,array,save,match
import numpy as np
import gzip,math
PRE=R/'t1206a_label_recovery'
OUT=R/'t1207_sixth_direction'
PRO=D/'T1207_SIXTH_DIRECTION_PROTOCOL.md'
PRIOR='f114b695f7061be944252fb041a4f576bcc7411b9c474447408de7f512c37027'
SCALE=[2.,.5,.5,3.,3.]
LIMIT=[2.,3.,3.,3.,3.]
EPS=1e-10
ROLES=['COLD_SIGN','MAIN_SIGN','CHECK_SEAL','INDEPENDENT','MAIN','RESULT']
PARTS=['observed','step','innovation','contributions','score','vote','old','probe','saturation']
def freeze():
    assert sha(PRO)=='16ebcfbc09621e477cff4b219965381269b9fe9b11029bca299e3177976a6798'
    pins={rel(PRE/'RECEIPT.sha256'):'94325aa7f602d3a04519f0e1d29dd9806b1e1fe95d394b7c55c7757e4ff6c0d6'}
    for name in ['RECEIPT.sha256','SHA256.txt']:
        f=PRE/name
        assert sha(f)==pins[rel(f)]
        for s in f.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    assert all(rel(f) in pins for f in PRE.iterdir())
    for f in [PRO,*E.glob('t1207_*.py'),E/'t1181_state.py',E/'t1206_transfer.py']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    verify(pins)
    assert sha(S)==PRIOR==load(PRE/'LOCAL_READBACK.json')['status_after']
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in [PRE/'REGISTRATION.json',PRE/'CLOSEOUT.json',PRE/'LOCAL_READBACK.json',*PRE.glob('*_IDENTITY.json')]:
        d=load(p);ids.add((d['pid'],d['ticks']))
    src=reg['source']
    assert src==load(B/'REGISTRATION.json')['source'] and len(src['family_fold'])==32
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n).encode()).hexdigest(),16)%100<60 for n in src['family_fold'])
    unit=load(R/'t1097_returns/FIELD_UNIT_MAP.json')['entries']
    for k,i in enumerate([55,113,114,115,116]):
        u=unit[i]
        assert u['is_input'] and not u['is_label'] and u['physical_per_stored']==SCALE[k]
        assert u['valid_range']==[-LIMIT[k],LIMIT[k]]
        assert u['name']==['base_qvel_5','lf_steer','rf_steer','lf_steer_rate','rf_steer_rate'][k]
    assert load(O/'CHECK_SEAL.json')['status']=='SEALED'
    verify(load(O/'CHECK_SEAL.json')['snapshot'])
    for v in src['files']['grid'].values():
        assert rel((ROOT/v).with_name('ticks.jsonl.gz')) in pins
    return pins,ids,src

def inputs(tag):
    # Only copy the five predeclared fields from each of the six frames.
    feat=np.load(B/(tag+'_INPUT_features.npy'),allow_pickle=False,mmap_mode='r')
    x=feat[:,:54].reshape(1220,6,9)[:,:,2:7].copy()
    assert np.all(np.abs(x)<=np.array(LIMIT))
    scales=array(B/(tag+'_FIT_scale.npy'))[:,:,47:52]
    weights=array(B/(tag+'_FIT_coef.npy'))[:,:,48:53,1]
    assert scales.shape==(5,2,5) and weights.shape==(5,300,5)
    return x,scales,weights
def magnitude_reference(tag):
    return np.concatenate([array(O/(tag+'_READ_original.npy'))[:,:,1],array(B/(tag+'_FIT_prediction.npy'))[:,:,1]])
def view(role):
    return {k:array(OUT/(role+'_'+k+'.npy')) for k in PARTS}
def fence():
    doc=load(OUT/'CHECK_SEAL.json')
    assert doc['status']=='SEALED' and doc['wall_ns']<load(OUT/'INDEPENDENT_START.json')['wall_ns']
    verify(doc['snapshot'])
def scoreset(tag,src):
    fence()
    keys,_,fold,h=context(src,tag)
    assert [len(x) for x in keys]==[648,572] and h==1220
    v=view(tag+'_SIGN')
    L=array(B/(tag+'_FIT_lengths.npy'))
    Y=array(B/(tag+'_FIT_residual.npy'))[:,:,1]
    return keys,fold,v,L,Y
def check_reference(tag,tgt,l,keys,stats):
    prior=load(PRE/('COLD_ATTRIB.json' if tag=='COLD' else 'MAIN.json'))['findings']
    ref=load(A/('SUP_'+tag+'.json'))['data']['rows']
    st=stat()
    for i,n in enumerate(keys[1],648):
        assert int(l[i])==ref[n]['length']
        match(float(-tgt[i,l[i]-1]),ref[n]['end_signed'][0][1],st)
    for key in ('original','grid'):
        for m in ['prefix','terminal','steps_1_100','steps_101_200','steps_201_300']+['fold_'+str(i) for i in range(5)]:
            a=prior[key][m]
            b=stats[key][m]
            assert a['n']==b['n']
            match(b['errors'][:2],[[a['yaw_mrad'][v+'_'+q] for q in ['mae','rmse']] for v in ['base','joint']],st)
    return st
def finish_result(d):
    cases=d['focus']
    for n,z in zip(CASES[:4],[1,1,-1,-1]):assert cases[n]['target_sign']==z
    focus_ok=all(cases[n]['vote']==cases[n]['target_sign']==cases[n]['probe_sign'] for n in CASES[:4])
    lost=any(d['groups'][g]['prefix']['transitions'][2] for g in ['original','grid'])
    both=all(e[2][j]<min(e[0][j],e[1][j])-EPS for e in
             [d['groups'][g][k]['errors'] for g in ('original','grid') for k in ('prefix','terminal')] for j in (0,1))
    return dict(focus_all_correct=focus_ok,no_previous_hit_lost=not lost,
                all_errors_below_both=both,diagnostic_useful=focus_ok and not lost and both,
                training_authorized=False,other_12_metrics_unchanged=True,
                closed_loop_evaluated=False,collision_recomputed=False)
def run(role):
    out=start(role)
    assert out==OUT
    src=load(OUT/'REGISTRATION.json')['source']
    if role in ('CHECK_SEAL','RESULT'):
        early=role=='CHECK_SEAL'
        left,right=(ROLES[:2] if early else ROLES[3:5])
        a,b=[load(OUT/(z+'.json')) for z in (left,right)]
        assert a['wall_ns']<load(OUT/(right+'_START.json'))['wall_ns'] and not a['read_other'] and not b['read_other']
        snap={}
        for n,v in zip([left,right],[a,b]):
            snap[rel(OUT/(n+'.json'))]=sha(OUT/(n+'.json'))
            snap.update(v.get('arrays',{}))
        verify(snap)
        st=stat()
        match(a['findings'],b['findings'],st)
        if early:
            assert not (OUT/'INDEPENDENT_START.json').exists()
            u,v=view(left),view(right)
            err={}
            for k in PARTS:
                assert u[k].shape==v[k].shape
                err[k]=float(np.max(np.abs(u[k].astype(float)-v[k].astype(float))))
                assert err[k]<=1e-9,k
                if k in ['saturation','vote','observed']:assert np.array_equal(u[k],v[k]),k
            for k in ['old','probe','step','innovation']:
                def sg(z):return np.where(abs(z)<=EPS,0,np.sign(z))
                assert np.array_equal(sg(u[k]),sg(v[k])),k
            finish(OUT,role,'SEALED',snapshot=snap,max_error=err,comparison=st,labels_read=False)
        else:
            fence()
            d=a['findings']
            finish(OUT,role,'MATCH_DIAGNOSTIC_ONLY',comparison=st,snapshot=snap,
                   gates=finish_result(d),groups=d['groups'],focus=d['focus'],order=d['order'],
                   conflicts=d['conflicts'],by_arm=d['by_arm'],training_authorized=False,physics=0,policy_queries=0)
        return
    cold=role in ('COLD_SIGN','INDEPENDENT')
    if cold:
        assert not (OUT/('MAIN_SIGN_START.json' if role=='COLD_SIGN' else 'MAIN_START.json')).exists()
        import t1207_cold as calc
    else:import t1207_cuda as calc
    if role.endswith('_SIGN'):
        assert not (OUT/'INDEPENDENT_START.json').exists()
        keys,_,fold,h=context(src,'COLD' if cold else 'MAIN')
        assert [len(x) for x in keys]==[648,572] and h==1220
        z=calc.forecast(fold)
        assert set(z)==set(PARTS) and z['vote'].shape==(1220,300) and z['contributions'].shape==(1220,300,5)
        assert np.max(abs(z['score']-z['contributions'].sum(2)))<=1e-9
        pins={}
        for k in PARTS:pins.update(save(out,role,k,z[k]))
        finish(out,role,'SAVED',arrays=pins,read_other=False,labels_read=False,
               findings=dict(histories=h,order=hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
                 saturated=z['saturation'].sum((0,1)).tolist(),votes=np.bincount(z['vote'].ravel().astype(int)+1,minlength=3).tolist()))
    else:
        fence()
        result,ref=calc.audit(src)
        finish(out,role,'SCORED',findings=result,prior=ref,read_other=False,labels_read=True,
               grid_log_lines=482808,physics=0,policy_queries=0)
if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        try:run(os.environ['STAGE_ROLE'])
        except BaseException:
            put(OUT/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**BASE,**who(),trace=traceback.format_exc()))
            raise
    else:
        launch('T1207',OUT.name,PRO,PRIOR,freeze,[[k,'t1207_six.py'] for k in ROLES],
               dict(MiB=128,seconds=900,physics_limit=0,policy_queries_limit=0,optimizer_steps=0,actor_updates=0,
                    training_authorized=False,fit=648,grid=572,folds=5,tolerance=1e-9,sign_zero=EPS))
