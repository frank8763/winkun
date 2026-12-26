"""T1208. Split the sealed readout only. Do not invoke any historical role."""
from t1207_six import OUT as PRED, B, G, EPS, CASES, context, array, save, stat, match
from t1178_control import *
import numpy as np

PRE=R/'t1207a_sealed_completion'
OUT=R/'t1208_cancellation'
DOC=D/'T1208_CANCELLATION_PROTOCOL.md'
PRIOR='e51d5c325df0f9b5fa8a696cd1d3285d17e46b38e66663b27390f37684f15284'
ROLES=('COLD_SPLIT','MAIN_SPLIT','CHECK_SEAL','INDEPENDENT','MAIN','RESULT')
SPLIT=('response','cancel','flags')
AUDIT=('target','classes','per_arm')
def register():
    assert sha(DOC)=='35c3b0c178794fc10d3475e365946d06696f9f230f67c106cd363ee7b975bff5'
    pins={rel(PRE/'RECEIPT.sha256'):'2c2cd42157b154b9c6aa55470da2773d92eba6fd67704faa455d20cd6e126f9d'}
    for n in ('RECEIPT.sha256','SHA256.txt'):
        p=PRE/n
        assert sha(p)==pins[rel(p)]
        for line in p.read_text().splitlines():
            assert pins.setdefault(line[66:],line[:64])==line[:64]
    assert all(rel(p) in pins for d in (PRE,PRED) for p in d.iterdir())
    for p in [DOC,*E.glob('t1208_*.py')]:pins[rel(p)]=sha(p)
    assert load(PRE/'LOCAL_READBACK.json')['status_after']==PRIOR==sha(S)
    reg=load(PRE/'REGISTRATION.json')
    ids=set(map(tuple,reg['retired']))
    for p in [PRE/'REGISTRATION.json',PRE/'CLOSEOUT.json',PRE/'LOCAL_READBACK.json',*PRE.glob('*_IDENTITY.json')]:
        v=load(p);ids.add((v['pid'],v['ticks']))
    src=reg['source']
    assert src==load(PRED/'REGISTRATION.json')['source']
    assert len(src['family_fold'])==32 and set(src['family_fold'].values())==set(range(5))
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+k).encode()).hexdigest(),16)%100<60 for k in src['family_fold'])
    assert len(ids)==42 and len(list(PRE.glob('Q_*.npy')))==572
    return pins,ids,src

def ordered(src,tag):
    keys,_,fold,h=context(src,tag)
    assert h==1220 and list(map(len,keys))==[648,572]
    stamp=hashlib.sha256(json.dumps(keys).encode()).hexdigest()
    assert stamp==load(PRED/(tag+'_SIGN.json'))['findings']['order']
    return keys[0]+keys[1],fold,stamp

def fixed(tag,part):
    return array(PRED/(tag+'_SIGN_'+part+'.npy'))

def frozen():
    a=load(OUT/'CHECK_SEAL.json')
    assert a['status']=='SEALED' and not a['labels_read']
    assert a['wall_ns']<load(OUT/'INDEPENDENT_START.json')['wall_ns']
    verify(a['snapshot'])

def evidence(tag,names):
    frozen()
    route=tag+'_SPLIT'
    w,c,h=[array(OUT/(route+'_'+k+'.npy')) for k in SPLIT]
    p=fixed(tag,'old');q=fixed(tag,'probe')
    y=array(B/(tag+'_FIT_residual.npy'))[:,:,1]
    lens=array(B/(tag+'_FIT_lengths.npy')).astype(np.int64)
    cache=[array(PRE/('Q_'+n+'.npy')) for n in names[648:]]
    assert all(x.ndim==2 and x.shape[1]==4 for x in cache)
    lengths=np.r_[lens,[len(x) for x in cache]].astype(np.int64)
    assert np.all((lengths>=1)&(lengths<=300))
    assert lengths.sum()==281677 and lens.sum()==142069 and (lengths==300).sum()==733
    return w,c,h,p,q,y,cache,array(G/(tag+'6.npy'))[:,:300,3:7],lengths

def reconcile(tag,names,parts,result):
    # Only compare with previously frozen scores after computing this route.
    hist=load(PRED/'INDEPENDENT.json' if tag=='COLD' else PRE/'MAIN_COMPARE.json')['findings']
    z=stat()
    p=fixed(tag,'old');q=fixed(tag,'probe')
    grid=parts['classes'];r=parts['target']
    assert grid.shape==(1220,300,2) and r.shape==(1220,300)
    assert parts['per_arm'].shape==(1220,3,11)
    for i,n in enumerate(names):
        old=hist['per_arm'][n];length=old['length']
        assert np.all(grid[i,:length]>=0) and np.all(grid[i,length:]==-1)
        assert (np.flatnonzero(grid[i,:,0]==2)+1).tolist()==old['lost_steps']
        end=length-1
        match([float(a[i,end]) for a in (r,p,q)],old['end'],z)
        a=parts['per_arm'][i]
        assert int(a[:,0].sum())==length
        sums=a[:,5:].sum(0).reshape(3,2)/length
        sums[:,1]=np.sqrt(sums[:,1])
        match(sums.tolist(),old['errors'],z)
    for k,m in hist['groups'].items():
        for name,b in m.items():
            a=result['cells'][k+'/'+name]
            assert a['n']==b['n'] and a['trans']==b['transitions'] and a['arms']==b['arms']
            match(a['errors'],b['errors'],z)
    item=result['focus'][CASES[2]]
    assert item['length']==300 and item['end'][0]<0 and item['end'][2]<0
    r0,p0,q0=item['end']
    assert abs(q0-r0)<min(abs(p0-r0),abs(r0))-EPS
    errors=item['prefix']['errors']
    assert all(errors[2][i]<min(errors[0][i],errors[1][i])-EPS for i in (0,1))
    assert np.array_equal(q[names.index(CASES[2])],fixed(tag,'probe')[names.index(CASES[2])])
    return z

def compare(role):
    early=role=='CHECK_SEAL'
    first,last=ROLES[:2] if early else ROLES[3:5]
    a,b=[load(OUT/(k+'.json')) for k in (first,last)]
    assert a['wall_ns']<load(OUT/(last+'_START.json'))['wall_ns']
    assert not a['read_other'] and not b['read_other']
    assert a['labels_read']==b['labels_read']==(not early)
    snap={}
    for name,data in [(first,a),(last,b)]:
        f=OUT/(name+'.json');snap[rel(f)]=sha(f);snap.update(data['arrays'])
    verify(snap)
    errors={}
    for k in (SPLIT if early else AUDIT):
        l,r=[array(OUT/(t+'_'+k+'.npy')) for t in (first,last)]
        assert l.shape==r.shape and l.dtype==r.dtype
        diff=float(np.max(np.abs(l.astype(float)-r.astype(float))))
        assert diff<=1e-9,(k,diff)
        if k in ('classes','flags'):assert np.array_equal(l,r)
        if k=='per_arm':assert np.array_equal(l[:,:,:5],r[:,:,:5])
        errors[k]=diff
    z=stat()
    match(a['findings'],b['findings'],z)
    if early:
        assert not (OUT/'INDEPENDENT_START.json').exists()
        finish(OUT,role,'SEALED',comparison=z,max_error=errors,snapshot=snap,labels_read=False)
        return
    frozen()
    d=a['findings']
    assert d['cells']['all/prefix']['n']==281677
    main=d['cells']['grid/prefix']
    rect=[d['cells']['grid/'+v] for v in ('f2_late','f2_early','others_late','others_early')]
    assert np.array_equal(np.sum([v['trans'] for v in rect],0),main['trans'])
    assert sum(v['n'] for v in rect)==main['n']
    finish(OUT,role,'RECONCILED_DIAGNOSTIC_ONLY',comparison=z,max_error=errors,snapshot=snap,
           findings=d,prior_reconciliation=[a['prior'],b['prior']],protected_b1128=True,
           previous_rejection_unchanged=True,training_authorized=False,collision_recomputed=False,
           unchanged_old_and_probe=True,new_predictions=0,grid_log_decodes=0)
def run(role):
    assert start(role)==OUT
    if role in ('CHECK_SEAL','RESULT'):return compare(role)
    cold=role in ('COLD_SPLIT','INDEPENDENT')
    if cold:
        assert not (OUT/('MAIN_SPLIT_START.json' if role=='COLD_SPLIT' else 'MAIN_START.json')).exists()
        import t1208_cpu as calc
    else:
        import t1208_vector as calc
    tag='COLD' if cold else 'MAIN'
    names,fold,stamp=ordered(load(OUT/'REGISTRATION.json')['source'],tag)
    split=role.endswith('_SPLIT')
    if split:
        assert not (OUT/'INDEPENDENT_START.json').exists()
        parts=calc.split(tag)
        assert set(parts)==set(SPLIT)
        assert parts['response'].shape==(1220,300,5) and parts['cancel'].shape==(1220,300,5)
        assert parts['flags'].shape==(1220,300,14)
        assert np.max(abs(parts['response'][:,:,4]-fixed(tag,'score')))<=1e-9
        assert np.array_equal(parts['flags'][:,:,12],fixed(tag,'vote'))
        findings=dict(order=stamp,points=366000)
        prior=None
    else:
        frozen()
        parts,findings=calc.score(tag,names,fold)
        assert set(parts)==set(AUDIT)
        findings['order']=stamp
        prior=reconcile(tag,names,parts,findings)
    pins={}
    for k,v in parts.items():pins.update(save(OUT,role,k,v))
    finish(OUT,role,'SPLIT' if split else 'ACCOUNTED',findings=findings,prior=prior,
           arrays=pins,labels_read=not split,read_other=False)
if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        try:run(os.environ['STAGE_ROLE'])
        except BaseException:
            put(OUT/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**BASE,**who(),trace=traceback.format_exc()))
            raise
    else:
        launch('T1208',OUT.name,DOC,PRIOR,register,[[k,'t1208_control.py'] for k in ROLES],
               dict(MiB=128,seconds=900,physics_limit=0,policy_queries_limit=0,optimizer_steps=0,actor_updates=0,
                    rows=1220,grid_logs=0,cached_grid=572,valid=281677,tolerance=1e-9,sign_zero=EPS,training_authorized=False))
