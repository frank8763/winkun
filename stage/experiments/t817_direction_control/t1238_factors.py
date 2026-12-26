"""T1238. Paired decomposition on sealed estimates. No forward pass or fit."""
from t1178_control import *
from t1165_compare import match
import math,cmath,itertools,gzip,re,collections
import numpy as np
T=R/'t1236_handoff_feasibility'
B=R/'t1237_risk_direction'
A=R/'t1237a_score_continuation'
P=D/'T1238_RISK_FACTORS.md'
PRIOR='315c2d2934b7e5cfcf725409dc7aee99ef447202bfbd4336d3b53d0d192e033f'
Q=1.9238976427636034
def freeze():
    ack=A/'RECEIPT.sha256'
    assert sha(ack)=='6f2b5fae0338ae323adbd1235b8493562af58770ab4e1553a70dbcc4962a3e76'
    pins={rel(ack):sha(ack)}
    for f in (ack,A/'SHA256.txt'):
        verify(pins)
        for line in f.read_text().splitlines():
            assert pins.setdefault(line[66:],line[:64])==line[:64]
    verify(pins)
    reg=load(A/'REGISTRATION.json');ids=set(map(tuple,reg['retired']))
    for f in [A/'REGISTRATION.json',A/'LOCAL_READBACK.json',A/'CLOSEOUT.json',*A.glob('*_IDENTITY.json')]:
        m=load(f);ids.add((m['pid'],m['ticks']))
    assert sha(B/'SEAL.json')=='d8629335970ae07dae9f5d2d450b6e2064e857089345f59e3f908f976ebb1597'
    verify(load(B/'SEAL.json')['files'])
    src=reg['source'];assert len(src['tasks'])==672 and len(src['pairs'])==448
    assert src==load(B/'REGISTRATION.json')['source']
    return pins,ids,src
def check(x,y):
    s=dict(exact=0,numeric=0,max_error=0.)
    match(x,y,s)
    return s
def digest(a):return hashlib.sha256(json.dumps(a,separators=(',',':')).encode()).hexdigest()
def packets(task,cold):
    k,path=task
    with (ROOT/path/'decisions.jsonl').open('rb') as f:
        t=list(itertools.islice(f,k-5,k+1))
    if cold:
        seq=[json.loads(re.search(rb'"packet"\s*:\s*(\[[^\]]+\])',s)[1]) for s in t]
        a=json.loads(re.search(rb'"command"\s*:\s*\{[^}]*?"a"\s*:\s*(\[[^\]]+\])',t[-1])[1])
    else:
        seq=[json.loads(s.partition(b'"packet":')[2].partition(b']')[0]+b']') for s in t]
        a=json.loads(t[-1].partition(b'"command":')[2].partition(b'"a":')[2].partition(b']')[0]+b']')
    h=np.array(seq,dtype=float);assert h.shape==(6,120)
    return [digest(seq),digest(a)],h,a
def scalar_track(h):
    from t1176_cold_continued import infer
    theta=np.linspace(-.75*math.pi,.75*math.pi,48,dtype='f4').tolist()
    tracks=[{},{}];counts=[]
    for i,row in enumerate(h):
        counts.append([0,0])
        for side in (-1,1):
            rays=[cmath.rect(6*d,ang) for d,ang in zip(row[:48],theta) if 0<6*d<1.5 and side*ang>0]
            if len(rays)<2:continue
            u,w=rays[0],rays[-1];dist=abs(u-w)
            if not 1e-6<dist<=.44001:continue
            mid=(u+w)*.5
            d=1j*(u-w)/dist*math.sqrt(max(0.,.0484-dist*dist/4))
            z=max(mid+d,mid-d,key=abs)+.48
            j=int(z.real<.15);counts[i][j]+=1
            tracks[j][i]=z-10*complex(*row[51:53])
    f,r=tracks
    if max(max(v) for v in counts)>1:return counts,'duplicate_role',None
    if 5 not in f:return counts,'no_front_last',None
    if len(f)<3:return counts,'front_lt3',None
    if len(f.keys()&r.keys())<2:return counts,'joint_lt2',None
    v=infer(f,r,10*complex(*h[-1,51:53]))
    return (counts,'ok',v) if v else (counts,'degenerate',None)
def array_track(h):
    from t1176_gpu import solve,angles,beams
    dist=h[:,:48]*6
    tracks=[{},{}];mask=np.zeros((6,2),dtype=int)
    for side in [1,-1]:
        ok=(dist>0)&(dist<1.5)&(angles[None,:]*side>0)
        for i in np.flatnonzero(ok.sum(1)>=2):
            j=np.flatnonzero(ok[i])[[0,-1]]
            a,b=beams[j]*dist[i,j,None]
            l=np.linalg.norm(b-a)
            if not 1e-6<l<=.44001:continue
            normal=np.array([a[1]-b[1],b[0]-a[0]])/l
            mid=(a+b)/2
            center=mid+np.sign(mid@normal)*np.sqrt(max(.22**2-l*l/4,0.))*normal+[.48,0.]
            ix=int(center[0]<.15)
            tracks[ix][int(i)]=center-h[i,51:53]*10
            mask[i,ix]+=1
    ms=mask.tolist()
    flags=[(mask>1).any(),mask[5,0]==0,mask[:,0].sum()<3,(mask>0).all(1).sum()<2]
    if any(flags):return ms,['duplicate_role','no_front_last','front_lt3','joint_lt2'][flags.index(True)],None
    m=solve(*tracks,h[5,51:53]*10)
    return (ms,'ok',m) if len(m) else (ms,'degenerate',None)
def cold_geom(v,u):
    from t1176_cold_continued import gap
    rows=[[1000*gap(complex(x+dx*(j/500)-u*((j-1)/500),y+dy*(j/500))) for j in range(1,301)] for x,y,dx,dy in v]
    return [[r[-1] for r in rows],[min(r) for r in rows]]
def gpu_geom(vals):
    import torch as t
    gpu=lambda a:t.as_tensor(a,device='cuda',dtype=t.float64)
    u=gpu([r[1] for r in vals])[:,None,None]
    v=gpu([r[0] for r in vals])
    c=t.arange(1,301,dtype=t.float64,device='cuda')
    x=(v[:,:,0,None]+v[:,:,2,None]*(c/500)-u*((c-1)/500)).abs()
    y=(v[:,:,1,None]+v[:,:,3,None]*(c/500)).abs()
    dist=t.minimum(t.hypot(t.relu(x-.43),t.relu(y-.27)),t.hypot(t.relu((x-.30).abs()-.12),t.relu(y-.305)))
    g=(dist-.22)*1000
    return t.stack((g[:,:,-1],g.amin(2)),1).tolist()
def cold_terms(rows):
    def penalty(m,s):return 10*max(0.,(50-min(x-Q*y for x,y in zip(m,s)))/50)**2
    ans=[]
    for a,b,high in rows:
        ma,sa,pa,_=a;mb,sb,pb,_=b
        aa,ab,ba,bb,ah,bh=[penalty(*v) for v in [(ma,sa),(ma,sb),(mb,sa),(mb,sb),(ma,high),(mb,high)]]
        assert ah>=aa and bh>=bb
        ans.append([(aa-ba+ab-bb)/2,(aa-ab+ba-bb)/2,5*(pa-pb),ah-bh,aa,bb,ah,bh])
    return ans
def gpu_terms(rows):
    import torch as t
    tensor=lambda z:t.as_tensor(z,dtype=t.float64,device='cuda')
    mu=tensor([[a[0],b[0]] for a,b,h in rows])
    sig=tensor([[a[1],b[1],h] for a,b,h in rows])
    low=mu[:,:,None,:]-Q*sig[:,None,:,:]
    v=t.relu(50-low.amin(-1)).square()/250
    assert (v[:,0,2]>=v[:,0,0]).all() and (v[:,1,2]>=v[:,1,1]).all()
    dm=(v[:,0,:2]-v[:,1,:2]).mean(1)
    ds=(v[:,:,0]-v[:,:,1]).mean(1)
    dp=tensor([a[2]-b[2] for a,b,h in rows])*5
    return t.stack((dm,ds,dp,v[:,0,2]-v[:,1,2],v[:,0,0],v[:,1,1],v[:,0,2],v[:,1,2]),1).tolist()
def before(src,cold):
    y=load(B/'MAIN_FORECAST.json')['forecasts']
    hist={};bykey={};members=collections.defaultdict(list);inputs={}
    for key,task in src['tasks'].items():
        ids,h,act=packets(task,cold)
        assert [ids,act]==y[key][:2]
        tag=ids[0];bykey[key]=tag;members[tag].append(key)
        if tag in hist:continue
        counts,cause,v=(scalar_track if cold else array_track)(h)
        hist[tag]=dict(counts=counts,cause=cause,geometry=None,envelope=None)
        if v:inputs[tag]=(v,h[-1,53])
    health()
    geom=[cold_geom(*v) for v in inputs.values()] if cold else gpu_geom(list(inputs.values()))
    for tag,g in zip(inputs,geom):
        hist[tag]['geometry']=g
        ss=[y[x][2][1] for x in members[tag]]
        hist[tag]['envelope']=[max(t) for t in zip(*ss)] if cold else np.max(ss,axis=0).tolist()
    for key,h in bykey.items():assert (hist[h]['cause']=='ok')==(y[key][2] is not None)
    rows={};allpairs={}
    for name,(l,r) in src['pairs'].items():
        h=bykey[l];assert h==bykey[r]
        allpairs[name]=None
        if h in inputs:rows[name]=(y[l][2],y[r][2],hist[h]['envelope'])
    vals=(cold_terms if cold else gpu_terms)(list(rows.values()))
    for n,z in zip(rows,vals):
        assert abs(z[0]+z[1]-z[4]+z[5])<1e-9
        allpairs[n]=z
    assert len(rows)==406
    return dict(history=hist,bykey=bykey,terms=allpairs)

def near(k,folder,cold):
    with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as stream:
        rows=list(itertools.islice(stream,k*100,k*100+300))
    assert rows
    if cold:
        mm=[math.inf,math.inf]
        for j,line in enumerate(rows,k*100+1):
            r=json.loads(line)
            assert r['step']==j and len(r['surface'])>=2
            for i in range(2):
                x=0. if 'real_circle_obs_'+str(i) in r['contact'] else r['surface'][i]
                assert x==r['gap'][i]
                mm[i]=min(mm[i],x*1000)
        if len(rows)<300:assert r['contact']
    else:
        tab=list(map(json.loads,rows))
        assert tab[0]['step']==100*k+1 and tab[-1]['step']==100*k+len(tab)
        g=np.array([v['gap'] for v in tab]);assert g.shape==(len(tab),2)
        mm=(g.min(0)*1000).tolist()
        if len(tab)<300:assert tab[-1]['status']=='collision'
    return len(rows),mm
def orient(v):return None if v is None else (1 if v>1e-10 else (-1 if v< -1e-10 else 0))
def score(src,pred,cold):
    forecasts=load(B/'MAIN_FORECAST.json')['forecasts']
    base=load(A/('INDEPENDENT.json' if cold else 'MAIN.json'))['data']['rows']
    old=load(T/('INDEPENDENT.json' if cold else 'MAIN.json'))['findings']['arms']
    cases={};pairs={}
    for idx,(key,(k,path)) in enumerate(src['tasks'].items()):
        if idx%100==0:health()
        count,mm=near(k,path,cold)
        assert count==min(old[path]['steps']-100*k,300)
        h=pred['bykey'][key];z=forecasts[key][2];hist=pred['history'][h]
        case=cases[key]=dict(h=h,steps=count,mm=mm,err=None,lower=None)
        if count<300 or z is None:continue
        end,minimum=hist['geometry'];mu,sd=z[:2]
        if cold:
            case['err']=[[a-b,b-c,c-d,a-d] for a,b,c,d in zip(mu,end,minimum,mm)]
            case['lower']=[a-Q*b for a,b in zip(mu,sd)]
        else:
            mat=np.array([mu,end,minimum,mm])
            case['err']=np.vstack((-np.diff(mat,axis=0),mat[0]-mat[-1])).T.tolist()
            case['lower']=(mat[0]-Q*np.array(sd)).tolist()
        for row in case['err']:assert abs(sum(row[:3])-row[3])<=1e-9
    for name,(left,right) in src['pairs'].items():
        t=pred['terms'][name];b=base[name];sg=b['sign']
        xa,xb=cases[left],cases[right]
        assert (t is not None)==b['observed'] and xa['h']==xb['h']
        assert (min(xa['steps'],xb['steps'])==300)==b['both_full']
        if b['near_mm'] is not None:assert max(abs(x-y) for x,y in zip([min(xa['mm']),min(xb['mm'])],b['near_mm']))<=1e-9
        a0=b['anchored']
        row=pairs[name]=dict(kind=b['kind'],group=b['group'],full=b['both_full'],h=xa['h'],
             cause=pred['history'][xa['h']]['cause'],base=a0,safer=sg,old=None,common=None,
             effects=None,without_scale=None,dominant=None,actual_difference=None,mean_difference=None)
        if t is None:continue
        dm,ds,pc,common,aa,bb,ah,bh=t
        if cold:
            prior=a0+dm+ds+pc;now=a0+common+pc
        else:
            prior=math.fsum([a0,aa,-bb,pc]);now=math.fsum([a0,ah,-bh,pc])
        assert abs(prior-b['forecast'])<=1e-9,(name,prior,b['forecast'])
        assert orient(prior)==orient(b['forecast'])
        row.update(old=prior,common=now,effects=[dm,ds,pc],without_scale=a0+dm+pc,
                 dominant=['mean','scale','p'][max(range(3),key=lambda i:abs(t[i]))])
        if b['both_full']:
            row['actual_difference']=[v-u for u,v in zip(xa['mm'],xb['mm'])]
            row['mean_difference']=[v-u for u,v in zip(forecasts[left][2][0],forecasts[right][2][0])]
    return dict(cases=cases,pairs=pairs)
def collapse(data,meta):
    cases,pairs=data['cases'],data['pairs'];hist=meta['history']
    count=lambda xs:dict(collections.Counter(xs))
    counts=dict(history=count(h['cause'] for h in hist.values()),inputs=count(hist[x['h']]['cause'] for x in cases.values()),pairs=count(x['cause'] for x in pairs.values()))
    groups={}
    for kind in ['gain','loss','collision','full_collision','all']:
        sub={n:x for n,x in pairs.items() if x['kind']==kind or kind=='all' or (kind=='full_collision' and x['kind']=='collision' and x['full'])}
        est={n:x for n,x in sub.items() if x['effects'] is not None}
        old={n for n,x in est.items() if orient(x['old'])*x['safer']==1}
        alt={n for n,x in est.items() if orient(x['common'])*x['safer']==1}
        groups[kind]=dict(n=len(sub),est=len(est),flips=sum(orient(x['old'])!=orient(x['common']) for x in est.values()),
                          dominant=count(x['dominant'] for x in est.values()))
        if kind!='all':
            groups[kind].update(old=len(old),common=len(alt),kept=len(alt&old),fixed=sorted(alt-old),lost=sorted(old-alt),
                scale_against=sum(x['effects'][1]*x['safer']< -1e-10 for x in est.values()),
                mean_against=sum(x['effects'][0]*x['safer']< -1e-10 for x in est.values()))
    valid=[c for c in cases.values() if c['err'] is not None]
    errors=[]
    for j in (0,1):
        arr=np.array([c['err'][j] for c in valid])
        errors.append(dict(n=len(valid),mae=np.abs(arr).mean(0).tolist(),
             bias=arr.mean(0).tolist(),undercovered=sum(c['lower'][j]>c['mm'][j] for c in valid),
             false_reject=sum(c['lower'][j]<50<=c['mm'][j] for c in valid),actual_clear=sum(c['mm'][j]>=50 for c in valid)))
    return dict(causes=counts,groups=groups,errors=errors,complete=sum(c['steps']==300 for c in cases.values()))
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role in ('COLD_FACTORS','MAIN_FACTORS'):
            assert not (out/'INDEPENDENT_START.json').exists()
            z=before(src,role=='COLD_FACTORS')
            finish(out,role,'HISTORY_ONLY',data=z,opened_scoring_labels=False)
        elif role=='SEAL':
            files=[out/(k+'_FACTORS.json') for k in ('COLD','MAIN')]
            cm=check(*(load(f)['data'] for f in files))
            finish(out,role,'MATCHED',compare=cm,files={rel(f):sha(f) for f in files},opened_scoring_labels=False)
        elif role in ('INDEPENDENT','MAIN'):
            verify(load(out/'SEAL.json')['files'])
            cold=role=='INDEPENDENT'
            v=load(out/('COLD_FACTORS.json' if cold else 'MAIN_FACTORS.json'))['data']
            data=score(src,v,cold)
            finish(out,role,'PAIRED_DIAGNOSTIC',data=data,seal=sha(out/'SEAL.json'))
        else:
            assert role=='RESULT'
            a,b=[load(out/(n+'.json'))['data'] for n in ('INDEPENDENT','MAIN')]
            stats=check(a,b);report=collapse(b,load(out/'MAIN_FACTORS.json')['data'])
            for name,g in report['groups'].items():
                if name=='all':continue
                rs=[x for x in a['pairs'].values() if (x['kind']==name or (name=='full_collision' and x['kind']=='collision' and x['full'])) and x['old'] is not None]
                tab=np.array([[x['old'],x['common']] for x in rs])*np.array([x['safer'] for x in rs])[:,None]
                wins=tab>1e-10
                assert wins.sum(0).tolist()==[g['old'],g['common']]
                assert int((wins[:,0]&wins[:,1]).sum())==g['kept']
            assert [report['groups'][k]['n'] for k in ('gain','loss','collision','full_collision','all')]==[10,5,47,18,448]
            finish(out,role,'NOT_A_TRAINING_GATE_PASS',summary=report,compare=stats,before=load(out/'SEAL.json')['compare'],
                   audit=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1238','t1238_risk_factors',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
       ('COLD_FACTORS','MAIN_FACTORS','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=96,inputs=672,pairs=448,near_steps=300))
