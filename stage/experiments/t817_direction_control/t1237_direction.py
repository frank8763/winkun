"""T1237. Frozen risk transfer. The forecast paths do not open outcome files."""
from t1178_control import *
from t1165_compare import match
import numpy as np, math,re,gzip,itertools
T=R/'t1236_handoff_feasibility'
F=R/'t1202_motion_risk'
U=R/'t1098_readout'
P=D/'T1237_RISK_DIRECTION.md'
PRIOR='2e53af5d8702166c523989642c8dbae7a7252cce71e27c9a2cead927644b00d2'
Q=1.9238976427636034
SCALE=7.292501866549102
def book(f):return {s[66:]:s[:64] for s in f.read_text().splitlines() if s}
def freeze():
    pins={};ids=set()
    for d,h in [(T,'1f202bcd897d8ee5986eb011ddc50a1f65e27fe7434b06490c79388b22b017f8'),
                (F,'9eeddff30d782e2e358c0af6393fa7a64bdfcf67e845debf655bcb2fda668bd2')]:
        assert sha(d/'RECEIPT.sha256')==h
        pins[rel(d/'RECEIPT.sha256')]=h
        pins.update(book(d/'RECEIPT.sha256'));verify(pins)
        for s,v in book(d/'SHA256.txt').items():
            p=ROOT/s
            if d==T or p.parent==E or (p.parent==F and p.name in ('FIT.json','REGISTRATION.json','Q95.json','CLOSEOUT.json')):
                assert pins.setdefault(s,v)==v
        verify(pins)
        ids.update(map(tuple,load(d/'REGISTRATION.json')['retired']))
        for f in [d/'REGISTRATION.json',d/'LOCAL_READBACK.json',d/'CLOSEOUT.json',*d.glob('*_IDENTITY.json')]:
            a=load(f);ids.add((a['pid'],a['ticks']))
    for w in ['t1202_cold.py','t1202_gpu.py','t1176_cold_continued.py','t1176_gpu.py','t1202_control.py','t1168_io.py']:
        assert rel(E/w) in pins
    k=U/'LOCAL_READBACK.json'
    assert sha(k)=='d1db2e247e4bd68974de390cfee821849b33de872583d661979a56e286c86a09'
    pins[rel(k)]=sha(k);pins[rel(U/'SHA256.txt')]=load(k)['sha256_list'];verify(pins)
    file=U/'q/MODEL.json';pins[rel(file)]=book(U/'SHA256.txt')[rel(file)]
    verify(pins)
    assert load(file)['train_rows']==648 and load(file)['gscale']==SCALE and load(F/'Q95.json')['data']['q']==Q
    src=load(T/'REGISTRATION.json')['source']
    pairs={};tasks={}
    for n,(k,l,r,card,grp) in src['pairs'].items():
        if not r:continue
        sides=[]
        for x in (l,r):
            folder=src['roots'][x]
            code=str(k)+'|'+folder
            tasks[code]=[k,folder]
            sides.append(code)
        pairs[n]=sides
    assert len(pairs)==448 and len(tasks)<=896
    return pins,ids,dict(tasks=tasks,pairs=pairs,training_authorized=False,reference_only=True)
def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def retrieve(k,folder,cold):
    with (ROOT/folder/'decisions.jsonl').open('rb') as f:
        lines=list(itertools.islice(f,k-5,k+1))
    assert len(lines)==6
    if cold:
        seq=[json.loads(re.search(rb'"packet"\s*:\s*(\[[^\]]+\])',s)[1]) for s in lines]
        act=json.loads(re.search(rb'"command"\s*:\s*\{[^}]*?"a"\s*:\s*(\[[^\]]+\])',lines[-1])[1])
    else:
        seq=[json.loads(s.split(b'"packet":',1)[1].split(b']',1)[0]+b']') for s in lines]
        act=json.loads(lines[-1].split(b'"command":',1)[1].split(b'"a":',1)[1].split(b']',1)[0]+b']')
    ids=[digest(seq),digest(act)]
    assert all(v.encode() in lines[-1] for v in ids)
    h=np.asarray(seq,dtype=np.float64)
    assert h.shape==(6,120) and np.isfinite(h).all() and len(act)==2 and max(map(abs,act))<=1.
    return ids,h,act
def cold_forecast(tasks,m):
    from t1202_cold import measure,gap,predict
    out={}
    for key,(k,folder) in tasks.items():
        ids,h,a=retrieve(k,folder,True)
        motion=measure(h)
        z=None
        if len(motion)==2:
            geom=[1000*gap(complex(x+.6*dx-.598*h[-1,53],y+.6*dy)) for x,y,dx,dy in motion]
            features=[ids,a,list(h[-1,53:56])+list(h[-1,113:119]),motion,geom]
            _,_,mu,sd,p,role,_,_=predict(features,m)
            z=[mu,sd,p,role]
        out[key]=[ids,a,z]
    return out
def main_forecast(tasks,m):
    import t1202_gpu as g
    t=g.t;t.set_num_threads(1);t.use_deterministic_algorithms(True)
    active={};out={}
    for name,(k,path) in tasks.items():
        ids,h,a=retrieve(k,path,False)
        seq=g.observe(h);out[name]=[ids,a,None]
        if len(seq)==2:active[name]=[ids,a,np.r_[h[5,53:56],h[5,113:119]].tolist(),seq]
    if not active:return out
    with t.inference_mode():
        motion=g.gpu([r[3] for r in active.values()])
        speed=g.gpu([r[2][0] for r in active.values()])
        x=(motion[:,:,0]+.6*motion[:,:,2]-.598*speed[:,None]).abs()
        y=(motion[:,:,1]+.6*motion[:,:,3]).abs()
        d=t.minimum(t.hypot(t.relu(x-.43),t.relu(y-.27)),t.hypot(t.relu((x-.30).abs()-.12),t.relu(y-.305)))
        for r,base in zip(active.values(),((d-.22)*1000).tolist()):r.append(base)
        X,base,u=g.pack(list(active.values()))
        h=t.tanh(g.fn.linear(((X-g.gpu(m['mean']))/g.gpu(m['scale'])).clamp(-6,6),g.gpu(m['w']),g.gpu(m['b'])))
        mu,sd,logit,j=g.compute(g.fn.linear(h,g.gpu(m['out']),g.gpu(m['bias'])),base,u)
        p=logit.sigmoid()
        role=t.where(p>=.5,j+1,0)
        for name,v in zip(active,zip(mu.tolist(),sd.tolist(),p.tolist(),role.tolist())):out[name][2]=list(v)
    return out
def comp(a,b):
    stat=dict(numeric=0,exact=0,max_error=0.)
    match(a,b,stat)
    return stat

def read300(folder,k,cold):
    with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as f:
        window=list(itertools.islice(f,k*100,k*100+300))
    assert len(window)==300
    if cold:
        lo=math.inf
        for i,line in enumerate(window,100*k+1):
            a=json.loads(line)
            assert a['step']==i and not a['contact']
            lo=min(lo,*a['surface'])
        return float(lo*1000)
    tab=list(map(json.loads,window))
    assert [z['step'] for z in tab]==list(range(k*100+1,k*100+301))
    return float(np.min([z['gap'] for z in tab])*1000)
def score(src,forecast,cold):
    base=load(T/('INDEPENDENT.json' if cold else 'MAIN.json'))['findings']
    geo=load(T/('COLD_SUPPORT.json' if cold else 'MAIN_SUPPORT.json'))['edges']
    regs=src['tasks'];mins={};result={}
    for name,(left,right) in src['pairs'].items():
        row=base['table'][name];k=regs[left][0]
        assert geo[name]['all'][2] and k==regs[right][0]
        l,r=forecast[left],forecast[right]
        assert l[0][0]==r[0][0]==geo[name]['h'] and [l[1],r[1]]==[geo[name]['a'],geo[name]['b']]
        change=row['safe1']!=row['safe0']
        old=row['from_end'] in ('front','rear');new=row['to_end'] in ('front','rear')
        assert not (change and (old or new))
        a,b=[base['arms'][regs[n][1]] for n in (left,right)]
        def near(key,arm):
            if key not in mins:mins[key]=read300(regs[key][1],k,cold)
            assert arm['steps']==1800 and all(j is None or j>k*100 for j in arm['first'])
            assert (mins[key]<50)==any(j is not None and j<=k*100+300 for j in arm['first'])
            return mins[key]
        near_mm=[near(left,a),near(right,b)] if change else None
        long_mm=[min(a['mm']),min(b['mm'])] if change else None
        avail=l[2] is not None and r[2] is not None
        if cold:
            q=row['delta']/SCALE;anch=.1*math.dist(l[1],r[1])**2
            def risk(mm):return 10*max(0.,(50-mm)/50)**2
            def calc(z):
                mu,sd,p,_=z
                return [risk(min(m-Q*s for m,s in zip(mu,sd))),5*p]
            terms=[calc(l[2]),calc(r[2])] if avail else None
            anchor=q-anch
            est=anchor+sum(terms[0])-sum(terms[1]) if avail else None
            true_near=anchor+risk(near_mm[0])-risk(near_mm[1]) if change else None
            true_long=anchor+risk(long_mm[0])-risk(long_mm[1]) if change else None
        else:
            u=np.array([l[1],r[1]])
            q=(b['G'][str(k)]-a['G'][str(k)])/SCALE
            anch=float(((u[1]-u[0])**2).sum()/10);anchor=q-anch
            terms=None;est=None;true_near=None;true_long=None
            if avail:
                v=np.array([l[2][:2],r[2][:2]])
                low=(v[:,0]-v[:,1]*Q).min(axis=1)
                mat=np.column_stack((np.maximum(0.,1.-low/50.)**2*10,np.array([l[2][2],r[2][2]])*5))
                terms=mat.tolist();est=float(anchor-np.diff(mat.sum(1))[0])
            if change:
                c=10*np.maximum(0.,1.-np.array([near_mm,long_mm])/50.)**2
                true_near,true_long=(anchor+c[:,0]-c[:,1]).tolist()
        sign=(1 if row['safe1'] else -1) if change else ((1 if old else -1) if old!=new else 0)
        tag=('gain' if row['safe1'] else 'loss') if change else ('collision' if old!=new else 'neither')
        result[name]=dict(group=row['group'],sign=sign,kind=tag,observed=avail,both_full=row['full'],
            supported=geo[name]['same'][4],near_mm=near_mm,long_mm=long_mm,anchor_cost=anch,
            terms=terms,G=q,anchored=anchor,forecast=est,near=true_near,whole=true_long)
    assert len(mins)<=30
    return dict(rows=result,minimum=mins)
def summary(tab):
    s={}
    for tag in ['gain','loss','safety','collision','all']:
        records=[v for v in tab.values() if v['kind']==tag or tag=='all' or (tag=='safety' and v['kind'] in ('gain','loss'))]
        z=dict(n=len(records),usable=sum(v['observed'] for v in records),full=sum(v['both_full'] for v in records))
        if tag!='all':
            for key in ('G','anchored','forecast','near','whole'):
                if tag=='collision' and key in ('near','whole'):continue
                vs=[v[key]*v['sign'] for v in records if v[key] is not None]
                z[key]=[sum(x>1e-10 for x in vs),sum(x< -1e-10 for x in vs),sum(abs(x)<=1e-10 for x in vs),len(records)-len(vs)]
            if tag!='collision':
                z['near_blind']=sum(min(v['near_mm'])>=50 for v in records)
                z['visible_not_enough']=sum(min(v['near_mm'])<50 and v['near']*v['sign']<=1e-10 for v in records)
        s[tag]=z
    return s
def work(role):
    out=start(role);src=load(out/'REGISTRATION.json')['source']
    if role in ('FORECAST','MAIN_FORECAST'):
        assert not (out/'INDEPENDENT_START.json').exists()
        m=load(F/'FIT.json')['data']['model']
        fn=cold_forecast if role=='FORECAST' else main_forecast
        forecasts=fn(src['tasks'],m)
        finish(out,role,'FROZEN_TRANSFER_ONLY',forecasts=forecasts,score_labels_opened=False)
    elif role=='SEAL':
        files=[out/(a+'.json') for a in ('FORECAST','MAIN_FORECAST')]
        a,b=[load(p)['forecasts'] for p in files]
        st=comp(a,b);assert set(a)==set(src['tasks'])
        finish(out,role,'MATCHED_BEFORE_LABELS',compare=st,files={rel(p):sha(p) for p in files},score_labels_opened=False,
               estimated=sum(v[2] is not None for v in a.values()),required=len(a))
    elif role in ('INDEPENDENT','MAIN'):
        verify(load(out/'SEAL.json')['files']);cold=role=='INDEPENDENT'
        pred=load(out/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))['forecasts']
        result=score(src,pred,cold)
        finish(out,role,'ANALYTICAL_COMPARISON',data=result,seal=sha(out/'SEAL.json'))
    else:
        assert role=='RESULT'
        a,b=[load(out/(k+'.json'))['data'] for k in ('INDEPENDENT','MAIN')]
        stats=comp(a,b);summ=summary(b['rows'])
        assert [summ[tag]['n'] for tag in ('all','collision','gain','loss')]==[448,47,10,5]
        for t in ('gain','loss','collision'):
            v=[z for z in a['rows'].values() if z['kind']==t]
            for metric in ('anchored','forecast','near','whole'):
                if t=='collision' and metric in ('near','whole'):continue
                signed=np.array([z['sign']*z[metric] if z[metric] is not None else np.nan for z in v])
                assert [int(x.sum()) for x in (signed>1e-10,signed< -1e-10,abs(signed)<=1e-10,np.isnan(signed))]==summ[t][metric]
        finish(out,role,'NOT_AN_ACTOR_UPDATE',compare=stats,forecast_check=load(out/'SEAL.json')['compare'],
           summary=summ,independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'),new_minima=len(a['minimum']))
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1237','t1237_risk_direction',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
        ['FORECAST','MAIN_FORECAST','SEAL','INDEPENDENT','MAIN','RESULT']],dict(MiB=64,upper_predictions=896,paired=448,max_new_minima=30))
