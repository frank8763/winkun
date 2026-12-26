"""Decode logged states and controls only after the two prediction seals agree."""
from t1178_control import *
from t1244_math import cpu,tensor,components,segments,signs,sg
import numpy as np, math,itertools,gzip
X=R/'t1243_contact_attribution'
A=R/'t1242_remainder'
def decode(job,cold):
    n,k,folder,L,original=job
    start=100*k
    with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as f:
        if cold:records=[json.loads(s) for s in itertools.islice(f,start-1,start+L)]
        else:records=list(map(json.loads,list(itertools.islice(f,start-1,start+L))))
    assert len(records)==L+1
    assert all(z['step']==i+start and not z['contact'] for i,z in enumerate(records))
    q=np.asarray([z['qpos'][:13] for z in records])
    u=np.asarray([z['entered'] for z in records[1:]],dtype=np.float64).reshape(-1,2)
    ctrl=np.asarray([z['ctrl'][2:4] for z in records[1:]],dtype=np.float64).reshape(-1,2)
    assert np.array_equal(u,u.astype('f4').astype(float))
    if L:
        assert u[0].tolist()==original
        assert np.array_equal(u,np.repeat(u[::100],100,axis=0)[:L])
    return n,q,u,ctrl
def compare_arm(n,pred,act,q,u,ctrl,source,cold):
    L=len(u)
    real,check=q
    assert real.shape==pred.shape==(L+1,10)
    target_error=float(np.max(np.abs(check-ctrl),initial=0.))
    assert target_error<=1.e-9,(n,target_error)
    if cold:
        err=pred-real
    else:
        err=np.subtract(pred,real)
    spot=source['points'][0];step=spot['j']-1
    assert 0<=step<=L
    assert np.max(np.abs(err[step,:3]-np.array([*spot['xy'],spot['yaw']])))<=1.e-9,n
    rows=[]
    for b,(i,j) in enumerate(segments(L)):
        du=(np.asarray(act[b])-u[i]).tolist()
        if not b:assert du==[0.,0.]
        if cold:de=err[j]-err[i]
        else:de=(pred[j]-pred[i])-(real[j]-real[i])
        vals=components(de,cold)
        vals.update(begin=i,end=j,action_delta=du,steer_delta=err[j,8:].tolist(),
                    cumulative=err[j,:3].tolist())
        rows.append(vals)
    h=min(100,L)
    fs=components(err[h]-err[0],cold)
    rest=components(err[-1]-err[h],cold)
    net=components(err[-1]-err[0],cold)
    for key in ('along','turn'):
        assert np.max(abs(np.asarray(net[key])-fs[key]-np.asarray(rest[key])))<=1e-9
    first=signs(fs['x'],rest['x']);turn=signs(fs['yaw'],rest['yaw'])
    uerr=np.abs(np.asarray([b['action_delta'] for b in rows]).reshape(-1,2))
    rec=dict(group=source['group'],L=L,full_beats=L//100,partial=L%100,unused=len(act)-len(rows),ctrl_error=target_error,
             head=fs,continuation=rest,net=net,longitudinal=first,angular=turn,
             actions_max=uerr.max(0,initial=0.).tolist(),beats=rows)
    return rec,err[:,:3].copy()
def worker(cpu_id,out,jobs,cold):
    os.sched_setaffinity(0,{cpu_id});os.environ['CUDA_VISIBLE_DEVICES']=''
    me=who();assert me['cpu']==[cpu_id]
    data=[]
    for i,job in enumerate(jobs):
        if i%4==0:
            assert not (out/'STOP').exists()
            isolation.require_available()
        n,x,u,ctrl=decode(job,cold)
        data.append((n,cpu(x,u) if cold else x,u,ctrl))
    return me,data
def assess(src,out,cold,parallel):
    tag='INDEPENDENT' if cold else 'MAIN'
    prior=load(X/(tag+'.json'))['rows']
    orig=load(A/(tag+'.json'))['data']
    forecast='FORECAST' if cold else 'MAIN_FORECAST'
    meta=load(out/(forecast+'.json'));p=meta['arms']
    predicted=np.load(out/(forecast+'.npy'),allow_pickle=False,mmap_mode='r')
    jobs=[]
    for n in meta['order']:
        ref=prior[n];act=p[n]['actions']
        cutoff=min(p[n]['limit'],ref['native'][1]-int(ref['native'][0]!='none'))
        assert cutoff==ref['L']-int(ref['native'][0]!='none' or ref['pred_event']!='none')
        jobs.append((n,*src['tasks'][n],cutoff,act[0]))
    ids,items=parallel(worker,out,jobs,cold)
    assert len(items)==610
    output={};errors={}
    for start in range(0,len(items),32):
        isolation.require_available()
        batch=items[start:start+32]
        vals=[v for _,v,_,_ in batch] if cold else tensor([(x,u) for _,x,u,_ in batch],'cuda')
        for j,(n,_,u,ctrl) in enumerate(batch):
            z=p[n]
            output[n],errors[n]=compare_arm(n,predicted[z['index'],:len(u)+1],z['actions'],vals[j],u,ctrl,prior[n],cold)
    assert len(output)==610
    pairs={}
    for key,(a,b) in src['pairs'].items():
        old=orig['pairs'][key];valid=a in output and b in output
        assert valid==old['valid']
        rec=pairs[key]=dict(valid=valid,kind=old['kind'],s=old['s'],support=old['supported'],correct=old.get('correct'),tie=old.get('tie'))
        if not valid:continue
        N=min(len(errors[a]),len(errors[b]))-1;h=min(N,100)
        if cold:
            x=errors[b][N]-errors[a][N];first=errors[b][h]-errors[a][h];tail=x-first
        else:
            d=errors[b][:N+1]-errors[a][:N+1]
            x=d[-1];first=d[h];tail=(errors[b][N]-errors[b][h])-(errors[a][N]-errors[a][h])
        rec.update(L=N,head=first.tolist(),tail=tail.tolist(),total=x.tolist())
    return dict(arms=output,pairs=pairs,workers=ids)
def dominant(v):
    m=max(map(abs,v));return [i for i,x in enumerate(v) if m-abs(x)<=1.e-9]
def reduce_rows(rows):
    group=dict(n=len(rows),zero=sum(v['L']==0 for v in rows),first_only=sum(0<v['L']<=100 for v in rows),
               continuation=sum(v['L']>100 for v in rows),max_cmd_error=max(v['ctrl_error'] for v in rows))
    for axis,key,label in [('longitudinal','along','x'),('angular','turn','yaw')]:
        def one(vs):
            count=len(vs)
            if not count:return dict(n=0)
            return dict(n=count,nonzero=sum(bool(sg(v[axis]['total'])) for v in vs),
                 same=sum(v[axis]['first_same'] for v in vs),continuation_dominant=sum(v[axis]['continuation_dominates'] for v in vs),
                 cancel=sum(v[axis]['cancel'] for v in vs),
                 mae=[math.fsum(abs(v[t][label]) for v in vs)/count for t in ('head','continuation','net')],
                 components={t:dict(mean_abs=np.mean(abs(np.array([v[t][key] for v in vs])),axis=0).tolist(),
                      biggest=[sum(j in dominant(v[t][key]) for v in vs) for j in range(len(vs[0][t][key]))])
                      for t in ('head','continuation','net')})
        group[axis]=dict(all=one(rows),continuing=one([v for v in rows if v['L']>100]))
    return group
def report(a,b):
    allrows=b['arms'];groups={};exceptions={}
    for tag in ('FP','FN','matched','clear','all','errors'):
        sub={n:v for n,v in allrows.items() if tag=='all' or tag==v['group'] or (tag=='errors' and v['group'] in ('FP','FN'))}
        groups[tag]=reduce_rows(list(sub.values()))
        for label,axis in [('x','longitudinal'),('yaw','angular')]:
            t=groups[tag][axis]['all']
            f=np.asarray([[a['arms'][n][k][label] for k in ('head','continuation','net')] for n in sub])
            assert abs(np.abs(f).mean(0)-t['mae']).max()<=1.e-9
            assert int(((np.abs(f[:,1])-np.abs(f[:,0])>1e-9)&(f[:,1]*f[:,2]>0)&(abs(f[:,2])>1e-10)).sum())==t['continuation_dominant']
        if tag=='errors':
            for n,v in sub.items():
                exceptions[n]={k:v[k] for k in ('group','L','head','continuation','net','longitudinal','angular','actions_max')}
                exceptions[n]['largest_x']=dominant(v['net']['along'])
                exceptions[n]['largest_yaw']=dominant(v['net']['turn'])
                exceptions[n]['largest_x_segment']=[i+1 for i in dominant([s['x'] for s in v['beats']])]
    assert [g['n'] for g in groups.values()]==[7,1,239,363,610,8]
    pairbook={}
    for tag in ('all','correct','safety','ties'):
        ps=[p for p in b['pairs'].values() if p['valid'] and (tag=='all' or (tag=='correct' and p['correct']) or
            (tag=='safety' and p['kind'] in ('gain','loss')) or (tag=='ties' and p['tie']))]
        pairbook[tag]=dict(n=len(ps),supported=sum(v['support'] for v in ps),
            abs_mean={k:np.mean(np.abs([v[k] for v in ps]),axis=0).tolist() for k in ('head','tail','total')})
    assert [v['n'] for v in pairbook.values()]==[406,51,13,7]
    periods={}
    for j in range(13):
        steps=[v['beats'][j] for v in allrows.values() if len(v['beats'])>j]
        if steps:periods[str(j+1)]=dict(n=len(steps),full=sum(t['end']-t['begin']==100 for t in steps),
            mean_abs=np.mean(np.abs([[t['x'],t['y'],t['yaw'],*t['action_delta']] for t in steps]),axis=0).tolist())
    return dict(groups=groups,pairbook=pairbook,exceptions=exceptions,periods=periods,unestimated=62,
            common_steps=sum(t['L'] for t in allrows.values()),beats=sum(len(t['beats']) for t in allrows.values()),
            criterion=groups['errors']['longitudinal']['all']['continuation_dominant']==8)
