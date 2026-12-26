"""T1205-R3 causal data access, separate input and label barriers."""
from t1205_r2_inputs import *
from t1165_compare import match
from collections import Counter
O=R/'t1205_body_yaw_rear_tilt_r3'
old=R/'t1185_wheel_score'
win=R/'t1203_order_witnesses'
methods=['base','lateral','yaw','rear_projection','joint']
critical=[0,1,5,9]
focus=[f'T1097-F{f:04d}-V1-B{b}' for f,arms in [(62,[1106,1107,1128]),(1,[1001]),(23,[1150,1172,1173,1021,1151])] for b in arms]
def stats():
    return dict(exact=0,numeric=0,max_error=0.)
def guard(out,name):
    gate=load(out/(name+'.json'))
    assert gate['status']=='SEALED' and gate['wall_ns']<load(out/(os.environ['STAGE_ROLE']+'_START.json'))['wall_ns']
    verify(gate['snapshot'])
    return gate

def compare(out,role,a,b,parts):
    x,y=[load(out/(r+'.json')) for r in (a,b)]
    assert x['wall_ns']<load(out/(b+'_START.json'))['wall_ns'] and not x['read_other'] and not y['read_other']
    assert x['grid_labels']==y['grid_labels']==(role=='RESULT')
    err={};snapshot={}
    for tag,z in [(a,x),(b,y)]:
        verify(z['arrays'])
        snapshot[rel(out/(tag+'.json'))]=sha(out/(tag+'.json'))
        snapshot.update(z['arrays'])
    for part in parts:
        l=arr(out,a,part);r=arr(out,b,part)
        assert l.shape==r.shape and l.dtype==r.dtype
        err[part]=float(abs(l-r).max())
        assert err[part]<=1e-9,(part,err[part])
        if part=='distances':assert np.array_equal(l<=0,r<=0)
        if part=='lengths':assert np.array_equal(l,r)
    st=stats()
    match(x['detail'],y['detail'],st)
    return snapshot,err,st

def load_labels(src,kind,names,cold):
    # CPU route uses the original byte-partition reader. The second route
    # only decodes allowed time, step and preterminal state columns.
    training=kind=='fit'
    guard(O,'CHECK_BASE' if training else 'CHECK_GAP')
    if training:assert not (O/'COLD_GAP_START.json').exists()
    if cold:return logs(O,src,kind,names)
    buf=np.zeros((len(names),300,13));buf[:,:,3]=1
    L=np.zeros(len(names),dtype=np.int64);events=[]
    for i,n in enumerate(names):
        if i%60==0:health()
        p=(ROOT/src['files'][kind][n]).with_name('ticks.jsonl.gz')
        assert p.parent.name==n and (orig if training else C) in p.parents
        with gzip.open(p,'rb') as f:
            prev=None
            for k,row in enumerate(f,1):
                if k<600:continue
                assert k<=900 and int(re.search(rb'"step":(\d+)',row)[1])==k
                assert abs(float(re.search(rb'"time":([-+0-9.eE]+)',row)[1])-k/500)<1e-10
                if prev is not None:
                    v=prev.partition(b'"qpos":[')[2].partition(b']')[0]
                    buf[i,k-601]=np.fromstring(v,sep=',',count=13)
                prev=row
        assert 600<k<=900
        L[i]=k-600
        if not training:
            end=json.loads(prev)
            events.append({():'none',('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear'}[tuple(end['contact'])])
            assert end['status']==('timeout' if events[-1]=='none' else 'collision')
    return buf,L,events

def input_frame(out,src,cold,calc):
    assert not (out/'COLD_FIT_START.json').exists()
    prefix='COLD' if cold else 'MAIN'
    route=prefix+'_BASE'
    summary=load(base_dir/'RESULT.json')
    assert summary['status']=='BASELINE_SEALED' and not summary['labels_read']
    verify(summary['trace_hashes'])
    bas=load(base_dir/(route+'.json'))['rows']
    assert sorted(bas)==sorted(src['files']['fit']) and len(bas)==648
    hist={};seen=set()
    for n,(sig,a,fold,_,_) in bas.items():
        assert fold==src['family_fold'][n.split('-V')[0]]==hist.setdefault(sig[0],fold)
        assert tuple(sig) not in seen
        seen.add(tuple(sig))
    meta=load(grid/(prefix+'6.json'))['findings']
    names=sorted(src['files']['grid'])
    assert list(meta)==names and len(names)==572
    bounds=check_units(load(orig/'FIELD_UNIT_MAP.json')); X=[]; rows={}
    for i,n in enumerate(names):
        if i%72==0:health()
        p=ROOT/src['files']['grid'][n]
        assert p.parent.name==n and C in p.parents
        h,a,sig=read_input(p,bounds,cold)
        r=meta[n];fold=src['family_fold'][n.partition('-V')[0]]
        assert sig==r['input'] and decision(h)==6 and len(r['people'])==2
        assert a.astype('f4').tolist()==r['actions'][0]
        assert hist.setdefault(sig[0],fold)==fold
        assert tuple(sig) not in seen
        seen.add(tuple(sig))
        rows[n]=[sig,a.tolist(),fold]
        X.append(calc.features(h,a,r))
    x=np.vstack([arr(base_dir,route,'features'),np.array(X)])
    assert x.shape==(1220,73)
    return {'features':x},dict(rows=rows,histories=len(hist),crossed=0,unique=len(seen))

def fit_motion(out,src,cold,calc):
    guard(out,'CHECK_BASE')
    prefix='COLD' if cold else 'MAIN'
    x=arr(out,prefix+'_INPUT','features')
    fits,tests=[sorted(src['files'][k]) for k in ('fit','grid')]
    q,L,_=load_labels(src,'fit',fits,cold)
    assert len(L)==648 and min(L)>0 and max(L)<=300
    y=calc.channels(q,load(MODEL))-arr(base_dir,prefix+'_BASE','channels')[:,:300]
    y[np.arange(300)[None,:]>=L[:,None]]=0
    assert y.shape==(648,300,10)
    fold=np.array([src['family_fold'][n.split('-V')[0]] for n in fits+tests])
    flags=np.arange(1220)<648
    pred=np.empty((572,300,10));coeff=[];scales=[];shapes=[];covered=np.zeros(572,dtype=int)
    target=np.zeros((1220,300,10));target[:648]=y
    length=np.zeros(1220,dtype=int);length[:648]=L
    for f in range(5):
        health()
        train=flags&(fold!=f);test=(~flags)&(fold==f)
        assert train.any() and test.any() and (length[train]>0).all()
        z,w,p=calc.fit(x,target,length,train,test)
        coeff.append(w);scales.append(z);pred[test[648:]]=p;covered[test[648:]]+=1
        shapes.append([int(train.sum()),int(test.sum()),int((length[train]==300).sum())])
    assert (covered==1).all()
    return dict(residual=y,lengths=L,scale=np.stack(scales),coef=np.stack(coeff),prediction=pred),dict(
        fold_sizes=shapes,fit_points=int(L.sum()),ticks=int(L.sum()+600*len(L)),systems=1500)

def gap_forecast(out,src,cold,calc):
    guard(out,'CHECK_FIT')
    assert not (out/'INDEPENDENT_START.json').exists()
    pred=arr(out,('COLD' if cold else 'MAIN')+'_FIT','prediction')
    meta,q=archive(cold)
    assert sorted(src['files']['grid'])==list(meta)
    model=load(MODEL);q=q[:,:300]
    p=np.array([v['people'] for v in meta.values()])
    assert p.shape==(572,2,4)
    base=calc.channels(q,model)
    gaps=np.empty((5,572,300,2))
    for i in range(0,572,52):
        health()
        s=slice(i,i+52)
        for k in range(5):
            gaps[k,s]=calc.project(q[s],p[s],base[s],pred[s],k,model)
    return dict(distances=gaps),dict(methods=methods,person_times=gaps.size,units='m',step_s=.002)

def first_hit(d):
    ix=np.flatnonzero((d<=0).any(axis=1))
    return int(ix[0]+1) if len(ix) else 0

def score_one(out, src, names, cold, route, calc):
    # Label access is intentionally after CHECK_GAP and route arrays are sealed.
    q,L,events=load_labels(src,'grid',names,True)
    _,baseq=archive(True); baseq=baseq[:,:300]
    pred=arr(out,route+'_FIT','prediction'); gaps=arr(out,route+'_GAP','distances')
    model=load(MODEL)
    truth=calc.channels(q,model); base=calc.channels(baseq,model); joint=base+pred
    assert truth.shape==base.shape==joint.shape==(572,300,10)
    groups={
      'all':np.arange(572),
      'complete':np.flatnonzero(L==300),
      'last_rear':np.flatnonzero((np.array(events)=='rear')&(L==300)),
      'early_rear':np.flatnonzero((np.array(events)=='rear')&(L<300)),
      'front':np.flatnonzero(np.array(events)=='front'),
      'complete_none':np.flatnonzero((np.array(events)=='none')&(L==300))}
    assert [len(groups[k]) for k in ('last_rear','early_rear','front','complete_none')]==[5,144,44,379]
    methods_out={}
    for mi,m in enumerate(methods):
        hit_prefix=[];hit_full=[];records={}
        for i,n in enumerate(names):
            hp=first_hit(gaps[mi,i,:L[i]])
            hf=first_hit(gaps[mi,i])
            hit_prefix.append(hp);hit_full.append(hf)
            expected=int(L[i]) if events[i]!='none' else 0
            records[n]=dict(event=events[i],length=int(L[i]),prefix_hit=hp,full_hit=hf,
                miss=bool(events[i]!='none' and hp==0),early=bool(events[i]!='none' and 0<hp<expected),
                late=bool(events[i]!='none' and hp>expected),false_prefix=bool(events[i]=='none' and hp>0),
                false_full=bool(events[i]=='none' and hf>0))
        counts={}
        for g,ix in groups.items():
            rr=[records[names[i]] for i in ix]
            counts[g]=dict(n=len(rr),miss=sum(r['miss'] for r in rr),early=sum(r['early'] for r in rr),
                           late=sum(r['late'] for r in rr),false_prefix=sum(r['false_prefix'] for r in rr),
                           false_full=sum(r['false_full'] for r in rr))
        methods_out[m]=dict(counts=counts,records=records)
    # Component errors are scored only after labels are opened.
    components={}
    for g,ix in groups.items():
        mask=np.arange(300)[None,:] < L[ix,None]
        for ch in (0,1,5,9):
            a=(base[ix,:,ch]-truth[ix,:,ch])[mask]; b=(joint[ix,:,ch]-truth[ix,:,ch])[mask]
            components.setdefault(g,{})[str(ch)]=dict(base_mae=float(np.abs(a).mean()),base_rmse=float(np.sqrt(np.mean(a*a))),
                joint_mae=float(np.abs(b).mean()),joint_rmse=float(np.sqrt(np.mean(b*b))),
                improved_mae=bool(np.abs(b).mean()<np.abs(a).mean()-1e-10),improved_rmse=bool(np.sqrt(np.mean(b*b))<np.sqrt(np.mean(a*a))-1e-10))
    focus_rows={n:methods_out['joint']['records'][n] for n in globals()['focus'] if n in methods_out['joint']['records']}
    return dict(names=names,events=events,lengths=L.tolist(),methods=methods_out,components=components,
                labels_read=True,grid_rows=572,score_route=route,focus=focus_rows)

def run_score():
    role=os.environ['STAGE_ROLE'];out=O
    assert role=='INDEPENDENT'
    # Both route arrays and CHECK_GAP are complete before any label is read.
    assert load(out/'CHECK_GAP.json')['status']=='SEALED'
    src=load(out/'REGISTRATION.json')['source'];names=sorted(src['files']['grid'])
    import t1205_cold as calc
    cold=score_one(out,src,names,True,'COLD',calc)
    main=score_one(out,src,names,True,'MAIN',calc)
    assert cold['events']==main['events'] and cold['lengths']==main['lengths']
    # Numeric scoring is intentionally from the CPU reference route for both sealed predictions.
    st=stats();match(cold,main,st)
    put(out/'SCORE_INDEPENDENT.json',dict(cold=cold,main=main,comparison=st,labels_read=True))
    finish(out,role,'SCORED_AFTER_SEAL',score_sha=sha(out/'SCORE_INDEPENDENT.json'),comparison=st,
           labels_read=True,grid_labels=True,physics=0,policy_queries=0,optimizer_steps=0,actor_updates=0)

def run_result():
    role=os.environ['STAGE_ROLE'];out=O
    assert role=='RESULT'
    ind=load(out/'INDEPENDENT.json');score=load(out/'SCORE_INDEPENDENT.json')
    assert ind['status']=='SCORED_AFTER_SEAL' and score['labels_read'] is True
    assert score['comparison']['max_error']<=1e-9
    s=score['cold']; joint=s['methods']['joint']['counts']
    # Report gate status honestly. This role never promotes training.
    passed=(joint['last_rear']['miss']==0 and joint['last_rear']['false_prefix']==0 and
            all(v['joint_mae']<v['base_mae']-1e-10 and v['joint_rmse']<v['base_rmse']-1e-10 for v in s['components']['all'].values()))
    put(out/'RESULT_SUMMARY.json',dict(status='SCIENTIFIC_SCORE_COMPLETE',joint_gate=passed,score_sha=sha(out/'SCORE_INDEPENDENT.json'),
         focus=s['focus'],joint_counts=joint,components=s['components'],labels_read=True,actor_gate='NO-GO',training_authorized=False,
         q_hat_fit=False,risk_head_fit=False,optimizer_steps=0,actor_updates=0,closed_loop_benefit='NOT_MEASURED'))
    finish(out,role,'SCIENTIFIC_SCORE_COMPLETE',score_sha=sha(out/'SCORE_INDEPENDENT.json'),summary_sha=sha(out/'RESULT_SUMMARY.json'),
           labels_read=True,grid_labels=True,joint_gate=passed,physics=0,policy_queries=0,optimizer_steps=0,actor_updates=0,
           actor_gate='NO-GO',closed_loop_benefit='NOT_MEASURED')

def run():
    role=os.environ['STAGE_ROLE'];out=start(role)
    assert out==O
    src=load(out/'REGISTRATION.json')['source']
    if role.startswith('CHECK'):
        part=role[6:]
        data={'BASE':('INPUT',['features']),'FIT':('FIT',['residual','lengths','scale','coef','prediction']),
              'GAP':('GAP',['distances'])}
        code,items=data[part]
        pins,err,st=compare(out,role,'COLD_'+code,'MAIN_'+code,items)
        finish(out,role,'SEALED',snapshot=pins,max_abs=err,comparison=st,grid_labels=False,train_targets=part!='BASE')
        return
    if role=='INDEPENDENT':
        run_score(); return
    if role=='RESULT':
        run_result(); return
    prefix,step=role.split('_');cold=prefix=='COLD'
    if cold:
        assert not (out/('MAIN_'+step+'_START.json')).exists()
        import t1205_cold as calc
    else:
        assert prefix=='MAIN' and (out/('COLD_'+step+'.json')).exists()
        import t1205_hot_fixed as calc
    arrays,detail={'INPUT':input_frame,'FIT':fit_motion,'GAP':gap_forecast}[step](out,src,cold,calc)
    pins={}
    for name,x in arrays.items():put_array(out,role,name,x,pins)
    finish(out,role,'SAVED',arrays=pins,detail=detail,grid_labels=False,train_targets=step=='FIT',labels_read=step=='FIT',read_other=False)
if __name__=='__main__':run()

