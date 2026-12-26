from t1178_control import *
def versions():
    current=E/'t1209_control.py'
    src=current.read_text()
    for key in ('','a','b','c','d','e'):
        path=R/('t1209'+key+'_direction_magnitude')
        rec=load(path/'REGISTRATION.json')
        doc=ROOT/rec['protocol']
        assert sha(doc)==rec['pins'][rel(doc)]
        txt=src.replace('t1209e_direction_magnitude',path.name).replace('T1209E_DIRECTION_MAGNITUDE_COMPLETION.md',doc.name).replace("launch('T1209E',","launch('"+rec['task']+"',").replace('a9f38477f87701a85cf3a4c28d4f2cb58b3ebf79600836e5d1504ff029b9e956',sha(doc))
        if key in ('','a','b'):txt=txt.replace('OUT=NEW\n','')
        if key in ('','a'):
            txt=txt.replace("    role='INDEPENDENT' if tag=='COLD' else 'MAIN'\n",'').replace('PREV8/(role+','PREV8/(tag+')
        if key=='':txt=txt.replace('from t1207_six import CASES,context,save,match,array','from t1206_transfer import CASES,context')
        assert hashlib.sha256(txt.encode()).hexdigest()==rec['pins'][rel(current)],key
        yield rec['task'],txt

import t1178_control as root
from t1206_transfer import array,context,stat,match,save,CASES,B,B2
import numpy as np
OLD=R/'t1208_cancellation'
PRED=R/'t1207_sixth_direction'
OUT=R/'t1209f_sealed_audit'
DOC=D/'T1209F_SEALED_AUDIT.md'
PRIOR='d68cbb0ca4bdac4c0510c28a7f43b591bcc6516968860549a356223163c591d3'
EPS=1e-10
def wait_clear():
    end=time.monotonic()+120
    while True:
        try:return admission()
        except RuntimeError as e:
            if str(e)!='Other research line overlaps Stage physical cores' or time.monotonic()>=end:raise
            time.sleep(1)
root.health=wait_clear

def register():
    assert sha(DOC)=='b46fc15a38f9470710bb2989a412a617055faf5e8f2b22246cc689e9026bb25e'
    ledger={rel(OLD/'RECEIPT.sha256'):'1d7e3f8b206751db0dba22dbc6a0de26b6fc4d41ed7a1eade11463271d9097fb'}
    for n in ['RECEIPT.sha256','SHA256.txt']:
        f=OLD/n
        assert sha(f)==ledger[rel(f)]
        for row in f.read_text().splitlines():
            assert ledger.setdefault(row[66:],row[:64])==row[:64]
    assert load(OLD/'LOCAL_READBACK.json')['status_after']==sha(S)==PRIOR
    pins={}
    def add(p):
        h=sha(p)
        assert h==ledger[rel(p)]
        pins[rel(p)]=h
    for p in OLD.iterdir():add(p)
    for p in [PRED/'CHECK_SEAL.json',E/'t1206_transfer.py',E/'t1165_compare.py',
              D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1208_CANCELLATION_PROTOCOL.md']:add(p)
    for tag in ['COLD','MAIN']:
        for p in [B2/(tag+'_BASE.json'),B/(tag+'_INPUT.json'),PRED/(tag+'_SIGN.json'),
                  PRED/(tag+'_SIGN_old.npy'),PRED/(tag+'_SIGN_probe.npy')]:add(p)
    prior=load(OLD/'REGISTRATION.json')
    ids=set(map(tuple,prior['retired']))
    for p in OLD.glob('*.json'):
        # Metadata only; do not parse scientific outputs before this run's seal.
        if p.name in ['REGISTRATION.json','CLOSEOUT.json','LOCAL_READBACK.json'] or p.name.endswith('_IDENTITY.json'):
            z=load(p);ids.add((z['pid'],z['ticks']))
    oldruns=sorted(R.glob('t1209*_direction_magnitude'))
    assert len(oldruns)==6 and sum(bytes_used(f) for f in oldruns)<32*2**20
    for d in oldruns:
        assert len(list(d.glob('FAILURE*')))==1 and not list(d.glob('*.npy')) and not (d/'COLD_READ.json').exists()
        reg=load(d/'REGISTRATION.json')
        assert reg['source']==prior['source'] and reg['prior_status']==PRIOR
        for p in d.iterdir():
            pins[rel(p)]=sha(p)
            v=load(p);ids.add((v['pid'],v['ticks']))
        pins[reg['protocol']]=reg['pins'][reg['protocol']]
    assert len(list(versions()))==6
    for p in [DOC,E/'t1209_control.py',*E.glob('t1209f_*.py')]:pins[rel(p)]=sha(p)
    assert len(prior['source']['family_fold'])==32
    return pins,ids,prior['source']

def basis(tag):
    p,q=[array(PRED/(tag+'_SIGN_'+k+'.npy')) for k in ['old','probe']]
    response=array(OLD/(tag+'_SPLIT_response.npy'))
    code=array(OLD/(tag+'_SPLIT_flags.npy'))[:,:,8:]
    assert p.shape==q.shape==(1220,300) and response.shape==(1220,300,5) and code.shape==(1220,300,6)
    return p,q,response,code

def seal_basis(src):
    rec={}
    for k,t in versions():
        f=OUT/(k+'_source.py.txt');put(f,t); rec[rel(f)]=sha(f)
    snap={}
    for tag in ('COLD','MAIN'):
        keys,_,fold,n=context(src,tag)
        assert [len(v) for v in keys]==[648,572] and n==1220
        assert hashlib.sha256(json.dumps(keys).encode()).hexdigest()==load(PRED/(tag+'_SIGN.json'))['findings']['order']
        base=basis(tag)
        p,q,x,c=base
        z=np.concatenate((x,p[:,:,None]),2)
        assert np.array_equal(c,np.where(abs(z)<=EPS,0,np.sign(z)))
        assert np.array_equal(q,c[:,:,4]*abs(p))
        assert np.max(abs(abs(q)-abs(p)))<=EPS
        for f in [PRED/(tag+'_SIGN_'+k+'.npy') for k in ['old','probe']]+[OLD/(tag+'_SPLIT_'+k+'.npy') for k in ['response','flags']]:
            snap[rel(f)]=sha(f)
        if tag=='COLD':prev=base; prev_k=keys;prev_f=fold
        else:
            assert prev_k==keys and np.array_equal(prev_f,fold)
            assert np.array_equal(prev[3],c)
            gaps=[float(np.max(abs(a-b))) for a,b in zip(prev[:3],base[:3])]
            assert max(gaps)<=1e-9
    verify(snap);verify(rec)
    assert not (OUT/'COLD_AUDIT_START.json').exists()
    finish(OUT,'BASIS','SEALED',snapshot=snap,source_versions=rec,labels_read=False,order=keys[0]+keys[1],
           folds=fold.tolist(),max_errors=gaps,new_predictions=0)

def evidence(tag):
    m=load(OUT/'BASIS.json')
    assert m['status']=='SEALED' and m['wall_ns']<load(OUT/'COLD_AUDIT_START.json')['wall_ns']
    verify(m['snapshot'])
    p,q,x,code=basis(tag)
    who8='INDEPENDENT' if tag=='COLD' else 'MAIN'
    r=array(OLD/(who8+'_target.npy'))
    cl=array(OLD/(who8+'_classes.npy'))
    v=cl[:,:,0]>=0
    assert np.all((cl[:,:,1]>=0)==v) and np.all(v==(np.arange(300)<v.sum(1)[:,None]))
    assert v.sum()==281677 and v[648:].sum()==139608 and v[:,-1].sum()==733
    return (m['order'],np.array(m['folds']),p,q,x,code,r,cl,v)

def checks(tag,rows,study,scores,ids,ev):
    names,fold,p,q,x,code,r,cl,v=ev
    past=load(OLD/('INDEPENDENT.json' if tag=='COLD' else 'MAIN.json'))['findings']
    assert names==past['names']
    ref=stat()
    assert scores.shape==(281677,10) and ids.shape==(281677,3)
    assert np.min(scores)>=-1e-9
    assert np.max(abs(scores[:,6]+scores[:,7]-scores[:,4]))<=1e-9
    assert np.max(abs(scores[:,8]+scores[:,9]-scores[:,5]))<=1e-9
    assert np.array_equal(ids[:,:2],cl[v])
    for k,z in past['cells'].items():
        a=rows[k]
        assert a['n']==z['n'] and a['arms']==z['arms']
        if not z['n']:continue
        assert z['trans']==a['trans'] and [v[0] for v in z['categories']]==a['counts']
        match(a['errors'],z['errors'],ref)
        match(a['loss'][6:],z['components'][1],ref)
        match(a['vs_zero_old'],[v[1:] for v in z['categories']],ref)
    protection={}
    for n in CASES:
        i=names.index(n); row=rows[n+'/prefix']; end=study['end'][n]
        hist=past['focus'][n]
        assert int(v[i].sum())==hist['length']==300
        match(row['errors'],hist['prefix']['errors'],ref)
        match(end,hist['end'],ref)
        eq=sha(PRED/(tag+'_SIGN_probe.npy'))==load(OLD/'REGISTRATION.json')['pins'][rel(PRED/(tag+'_SIGN_probe.npy'))]
        assert eq and np.array_equal(q[i],array(PRED/(tag+'_SIGN_probe.npy'))[i])
        u,a,b=end; per=row['errors']
        protection[n]=dict(frozen=eq,negative=b< -EPS,correct_sign=bool(np.sign(u)==np.sign(b)),
              endpoint_better=abs(b-u)<min(abs(a-u),abs(u))-EPS,
              prefix_better=all(per[2][j]<min(per[0][j],per[1][j])-EPS for j in (0,1)))
    assert all(protection[CASES[2]].values())
    return protection,ref

def execute(role):
    assert start(role)==OUT
    src=load(OUT/'REGISTRATION.json')['source']
    if role=='BASIS':return seal_basis(src)
    if role=='RESULT':
        cold,main=[load(OUT/(k+'.json')) for k in ['COLD_AUDIT','MAIN_AUDIT']]
        assert cold['wall_ns']<load(OUT/'MAIN_AUDIT_START.json')['wall_ns'] and not cold['read_other'] and not main['read_other']
        st=stat();match(cold['findings'],main['findings'],st)
        errs={}
        for k in ('loss','keys'):
            a,b=[array(OUT/(t+'_AUDIT_'+k+'.npy')) for t in ('COLD','MAIN')]
            assert a.shape==b.shape and a.dtype==b.dtype
            if k=='keys':assert np.array_equal(a,b)
            errs[k]=float(np.max(abs(a-b)));assert errs[k]<=1e-9
        verify(load(OUT/'BASIS.json')['source_versions'])
        return finish(OUT,role,'RECONCILED_OFFLINE_ONLY',comparison=st,point_max_error=errs,findings=cold['findings'],
              prior=[cold['prior'],main['prior']],training_authorized=False,new_predictions=0,collision_recomputed=False)
    if role=='COLD_AUDIT':
        assert not (OUT/'MAIN_AUDIT_START.json').exists()
        import t1209f_cpu as calc
        tag='COLD'
    else:
        assert role=='MAIN_AUDIT'
        import t1209f_gpu as calc
        tag='MAIN'
    ev=evidence(tag)
    rows,study,scores,ids=calc.audit(*ev)
    protection,ref=checks(tag,rows,study,scores,ids,ev)
    pins=save(OUT,role,'loss',scores)
    pins.update(save(OUT,role,'keys',ids))
    finish(OUT,role,'ACCOUNTED',arrays=pins,findings=dict(rows=rows,study=study,protection=protection),
           labels_read=True,read_other=False,prior=ref)

if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        role=os.environ['STAGE_ROLE']
        try:execute(role)
        except BaseException:
            put(OUT/(role+'_TRACE.json'),dict(**who(),**BASE,trace=traceback.format_exc()))
            raise
    else:
        launch('T1209F',OUT.name,DOC,PRIOR,register,[[k,'t1209f_control.py'] for k in ('BASIS','COLD_AUDIT','MAIN_AUDIT','RESULT')],
               dict(MiB=96,seconds=600,optimizer_steps=0,actor_updates=0,training_authorized=False,
                   forecasts=0,log_decodes=0,physical_steps=0,rows=1220,accepted_points=281677,tolerance=1e-9))
