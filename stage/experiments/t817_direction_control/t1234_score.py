"""Two separate event decoders on one immutable TRAIN corpus; no post hoc fitting."""
from t1178_control import *
from collections import Counter
import statistics as st
import math,gzip,numpy as np
from t1165_compare import match
def scalar(seq):
    assert 501<=len(seq)<=900
    hit=0
    for j,r in enumerate(seq,1):
        assert r['step']==j and abs(r['time']-.002*j)<=1e-9
        assert len(r['gap'])==2 and all(math.isfinite(g) for g in r['gap'])
        assert not any(r['flags']) or j==len(seq)
        if r['flags'][0]:
            who=[i+1 for i in range(2) if f'real_circle_obs_{i}' in r['contact']]
            assert len(who)==1
            hit=who[0]
    col,arr,to,off=seq[-1]['flags']
    end='collision' if col else 'offroad' if off else 'arrival' if arr else 'timeout' if to else 'running'
    assert end!='running'
    def piece(start,stop):
        if start>=len(seq):return None
        a=seq[start:stop];complete=len(seq)>=stop
        y=hit if hit and len(seq)<=stop else 0 if complete else -1
        mm=[min(v['gap'][i] for v in a)*1000 for i in [0,1]]
        cross=[next((k for k,r in enumerate(a,start+1) if r['gap'][i]<.05),0) for i in (0,1)]
        return [len(a),complete,y,mm,cross,0 if any(cross) else 1 if complete else -1]
    return dict(end=end,step=len(seq),first=piece(500,800),tail=piece(800,900),
                whole=piece(500,900),run=piece(0,900))
def vector(seq):
    n=len(seq);assert 500<n<=900
    t=np.arange(1,n+1)
    assert np.array_equal(t,[x['step'] for x in seq]) and np.max(np.abs(np.array([x['time'] for x in seq])-t/500))<=1e-9
    status=[r['status'] for r in seq]
    assert status.count('running')==n-1 and status[-1]!='running'
    names=set(seq[-1]['contact'])
    role=int('real_circle_obs_0' in names)+2*int('real_circle_obs_1' in names)
    assert role<=2 and bool(role)==(status[-1]=='collision')
    gaps=np.asarray([r['gap'] for r in seq],dtype='f8')
    assert gaps.shape==(n,2) and np.isfinite(gaps).all()
    data={'end':status[-1],'step':n}
    for key,l,r in [('run',1,900),('whole',501,900),('first',501,800),('tail',801,900)]:
        ix=(t>=l)&(t<=r);arr=gaps[ix]
        if not len(arr):data[key]=None;continue
        full=len(arr)==r-l+1
        target=0 if full else -1
        if ix[-1] and role:target=role
        under=arr<.05
        enter=np.where(under.any(0),under.argmax(0)+l,0)
        data[key]=[len(arr),full,target,(arr*1000).min(0).tolist(),enter.tolist(),0 if under.any() else 1 if full else -1]
    return data

def fixture():
    count=0
    for n in (501,799,800,801,899,900):
        for y in (0,1,2):
            for z in (.05,.049999):
                seq=[dict(step=i,time=i*.002,status='running',gap=[.06,.07],contact=[],flags=[False]*4) for i in range(1,n+1)]
                seq[-1].update(contact=[] if not y else [f'real_circle_obs_{y-1}'],status='collision' if y else 'timeout',
                               gap=[z,.07],flags=[y>0,False,not y,False])
                one=scalar(seq);other=vector(seq)
                assert one==other and (one['tail'] is None)==(n<=800)
                assert one['first'][2]==(y if y and n<=800 else 0 if n>=800 else -1)
                assert one['whole'][2]==(y if y else 0 if n==900 else -1)
                assert one['run'][4][0]==(n if z<.05 else 0)
                if n>800:assert one['tail'][2]==(y if y else 0 if n==900 else -1)
                count+=1
    return count

def cpu_stats(names,truth,pred):
    n=len(names);results={}
    for segment in ['first','tail','whole','run']:
        rows=[(k,truth[k][segment]) for k in names if truth[k][segment] is not None]
        cm=[[0]*3 for _ in range(3)];fullcm=[[0]*3 for _ in range(3)]
        under=unknown=ok=censored=0
        hist=Counter();families=set()
        for k,r in rows:
            y=r[2];q=pred[k]
            under+=r[5]==0;unknown+=r[5]==-1;ok+=r[5]==1
            if y<0:censored+=1;continue
            if y>0:
                hist[str(truth[k]['step'])]+=1
                families.add(k.split('-V')[0])
            if segment=='run':continue
            a=q['early'] if segment=='first' else q['late'] if segment=='tail' else (q['early'] or q['late'])
            cm[y][a]+=1
            if r[1]:fullcm[y][a]+=1
        results[segment]=dict(n=len(rows),unavailable=n-len(rows),complete=sum(r[1] for _,r in rows),
            known_cm=cm if segment!='run' else None,complete_cm=fullcm if segment!='run' else None,first_contact_step=dict(hist),
            event_families=len(families),censored=censored,unsafe=under,safe=ok,unknown=unknown)
    data=[];fams=set();loss=[];bins=[0.]*10
    def cm0():return [[0]*3 for _ in range(3)]
    prior=cm0();effective=cm0();grid=cm0()
    clocks=[];refclocks=[]
    for k in names:
        v=truth[k];q=pred[k]
        if v['first'][1]:
            y=int(v['first'][2]>0);p=q['p']
            loss.append((p-y)**2);bins[min(int(10*p),9)]+=p-y
        if v['tail'] is not None and v['tail'][2]>=0:
            y=v['tail'][2];a=q['early'] or q['late']
            effective[y][a]+=1
            if y>0 and q['late']==y:clocks.append(500+q['step']-v['step'])
            if q['ref'] is not None:
                b,t=q['ref'][1];prior[y][b]+=1
                if y>0 and b==y and t>300:refclocks.append(500+t-v['step'])
                grid[y][a]+=1
        if q['permit'][0]:
            data.append(k)
            fams.add(k.split('-V')[0])
    def allowed(keys):
        whole=[truth[k]['whole'] for k in keys]
        return dict(n=len(keys),first_bad=sum(truth[k]['first'][5]==0 for k in keys),
            prefix_bad=sum(truth[k]['run'][5]==0 for k in keys),
            tail_hit=sum(truth[k]['tail'] is not None and truth[k]['tail'][2]>0 for k in keys),
            tail_bad=sum(truth[k]['tail'] is not None and truth[k]['tail'][5]==0 for k in keys),
            hit=sum(r[2]>0 for r in whole),safe=sum(r[5]==1 for r in whole),unsafe=sum(r[5]==0 for r in whole),
            unknown=sum(r[5]<0 for r in whole))
    def timing(x):
        return dict(n=len(x),exact=x.count(0),abs_steps=sum(abs(t) for t in x),signed_steps=sum(x))
    results.update(n=n,first_brier=math.fsum(loss)/len(loss) if loss else None,first_ece=sum(map(abs,bins))/len(loss) if loss else None,
        near_only=allowed(data),joint=allowed([k for k in data if pred[k]['permit'][1]]),permitted_families=len(fams),
        effective=effective,prior_grid=prior,effective_grid=grid,tail_clock=timing(clocks),ref_clock=timing(refclocks),
        status=dict(Counter(truth[k]['end'] for k in names)))
    return results

def device_stats(names,truth,pred):
    import torch as t
    t.set_num_threads(1)
    def gpu(values):return t.as_tensor(values,device='cuda',dtype=t.float64)
    def size(mask):return int(mask.sum())
    def cm(y,call,mask):
        return t.bincount(3*y[mask].long()+call[mask].long(),minlength=9).reshape(3,3).tolist()
    masks={}
    group=np.array([k[:k.index('-V')] for k in names])
    obs=[truth[k] for k in names];pr=[pred[k] for k in names];n=len(obs)
    ticks0=gpu([r['step'] for r in obs])
    first=gpu([v['early'] for v in pr]);later=gpu([v['late'] for v in pr])
    cum=t.where(first==0,later,first)
    ans={}
    for seg,a in [('run',None),('first',first),('tail',later),('whole',cum)]:
        arr=gpu([[r[seg][2],r[seg][1],r[seg][5]] if r[seg] is not None else [-2,False,-2] for r in obs])
        y,f,s=arr.T;has=y>=-1;full=f.bool()
        times,count=t.unique(ticks0[y>0].long(),return_counts=True)
        ans[seg]=dict(n=size(has),unavailable=size(~has),complete=size(full),known_cm=cm(y,a,y>=0) if a is not None else None,
            complete_cm=cm(y,a,full) if a is not None else None,
            first_contact_step={str(i):j for i,j in zip(times.tolist(),count.tolist())},
            event_families=len(np.unique(group[(y>0).cpu().numpy()])),censored=size(y==-1),
            unsafe=size(s==0),safe=size(s==1),unknown=size(s==-1))
        masks[seg]=(y,full,s)
    fy,ff,fs=masks['first'];ty,tf,ts=masks['tail'];wy,wf,ws=masks['whole'];ry,rf,rs=masks['run']
    p=gpu([z['p'] for z in pr])[ff];res=p-(fy[ff]>0).double();bins=(p*10).long().clamp(0,9)
    flags=gpu([z['permit'] for z in pr]).bool()
    def allowed(mask):
        return dict(n=size(mask),first_bad=size(mask&(fs==0)),prefix_bad=size(mask&(rs==0)),
                    tail_hit=size(mask&(ty>0)),tail_bad=size(mask&(ts==0)),hit=size(mask&(wy>0)),
                    safe=size(mask&(ws==1)),unsafe=size(mask&(ws==0)),unknown=size(mask&(ws<0)))
    def timing(v):
        return dict(n=len(v),exact=size(v==0),abs_steps=int(v.abs().sum()),signed_steps=int(v.sum()))
    grid=gpu([z['ref'][1] if z['ref'] else [-1,0] for z in pr])
    ok=(ty>=0)&(grid[:,0]>=0)
    dt=gpu([z['step'] for z in pr])+500-ticks0
    dr=grid[:,1]+500-ticks0
    labels,ns=np.unique([v['end'] for v in obs],return_counts=True)
    ans.update(n=n,first_brier=float(res.square().mean()) if len(p) else None,
        first_ece=sum(abs(float(res[bins==i].sum())) for i in range(10))/len(p) if len(p) else None,
        near_only=allowed(flags[:,0]),joint=allowed(flags.all(1)),permitted_families=len(set(group[flags[:,0].cpu().numpy()])),
        effective=cm(ty,cum,ty>=0),prior_grid=cm(ty,grid[:,0],ok),effective_grid=cm(ty,cum,ok),
        tail_clock=timing(dt[(ty>0)&(ty==later)]),ref_clock=timing(dr[(ty>0)&(ty==grid[:,0])&(grid[:,1]>300)]),
        status=dict(zip(labels.tolist(),ns.tolist())))
    return ans

def audit(out,ind,src):
    seal=load(out/'SEAL.json')
    assert seal['status']=='PREDICTIONS_SEALED' and seal['wall_ns']<load(out/'INDEPENDENT_START.json')['wall_ns']
    verify(seal['snapshot'])
    pred=load(out/('FORECAST.json' if ind else 'MAIN_FORECAST.json'))['rows']
    truth={};groups=src['groups']
    if ind:assert not (out/'MAIN_START.json').exists()
    for i,k in enumerate(sorted(pred)):
        if i%48==0:
            assert not (out/'STOP').exists()
            isolation.require_available()
        path=(ROOT/src['files'][k]).with_name('ticks.jsonl.gz')
        with gzip.open(path,'rb') as stream:
            if ind:
                seq=[json.loads(line) for line in stream]
                truth[k]=scalar(seq)
            else:
                seq=list(map(json.loads,stream))
                truth[k]=vector(seq)
        assert seq[500]['entered']==pred[k]['action']
    assert sum(x['step'] for x in truth.values())<=1375200
    summary={g:(cpu_stats if ind else device_stats)(names,truth,pred) for g,names in {**groups,'all':sorted(truth)}.items()}
    return dict(rows=truth,stats=summary)

def compare(a,b):
    st=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,st)
    return st
def seal_inputs(out,src):
    assert not (out/'INDEPENDENT_START.json').exists()
    x,y=[load(out/(k+'.json')) for k in ['FORECAST','MAIN_FORECAST']]
    assert x['wall_ns']<load(out/'MAIN_FORECAST_START.json')['wall_ns']
    assert not any(z['labels_read'] or z['read_other'] for z in [x,y])
    stats=compare(x['rows'],y['rows'])
    assert set(src['files'])==set(x['rows'])
    keys=set();hist={}
    for k,r in x['rows'].items():
        h,a=r['ids'];f=k.split('-V')[0]
        assert (h,a) not in keys
        keys.add((h,a))
        assert hist.setdefault(h,src['folds'][f])==src['folds'][f]
        assert (r['ref'] is not None)==(k in src['groups']['grid'])
    snap={rel(f):sha(f) for f in [out/'FORECAST.json',out/'MAIN_FORECAST.json']}
    return dict(snapshot=snap,labels_read=False,agreement=stats,histories=len(hist),unique_inputs=len(keys))
def close(out,src):
    u=load(out/'INDEPENDENT.json');v=load(out/'MAIN.json')
    assert u['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    a=u['findings'];b=v['findings'];stats=compare(a,b)
    pred=load(out/'FORECAST.json')['rows']
    tracked={};losses=[];rescued=[];unsafe=[]
    for k,z in a['rows'].items():
        r=pred[k]
        if k.rsplit('-B',1)[1] in {'1106','1107','1128','1172','1021','1150'}:tracked[k]=[z,r]
        if r['permit'][0] and not r['permit'][1]:
            if z['whole'][5]==1:losses.append(k)
            if z['whole'][5]==0:rescued.append(k)
        if all(r['permit']) and z['whole'][5]==0:unsafe.append(k)
    full=a['stats']['all'];x,y=full['near_only'],full['joint']
    assert (len(losses),len(rescued),len(unsafe))==(x['safe']-y['safe'],x['unsafe']-y['unsafe'],y['unsafe'])
    assert full['tail']['n']+full['tail']['unavailable']==1528
    return dict(agreement=stats,summary=a['stats'],tracked=tracked,correct_safe_excluded=losses,
                unsafe_excluded=rescued,unsafe_still_permitted=unsafe,prior_labels_seen=True,training_authorized=False,
                steps_read_per_route=sum(v['step'] for v in a['rows'].values()),late_calibration='NOT_MEASURED',
                postfit_effect='NOT_MEASURED',scope='TRAIN_ONLY')
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];out=start(role)
    src=load(out/'REGISTRATION.json')['source']
    if role=='FIXTURE':finish(out,role,'SYNTHETIC_ONLY',cases=fixture())
    elif role=='SEAL':finish(out,role,'PREDICTIONS_SEALED',**seal_inputs(out,src))
    elif role in ('INDEPENDENT','MAIN'):
        result=audit(out,role=='INDEPENDENT',src)
        finish(out,role,'TRAIN_DIAGNOSTIC',findings=result)
    elif role=='RESULT':finish(out,role,'MATCHED_NOT_AUTHORIZED',**close(out,src))
    else:raise ValueError(role)
