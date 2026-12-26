"""T1237A: sealed transfer scores only. No model access."""
from t1178_control import *
from t1165_compare import match
import numpy as np, math,re,gzip,itertools
T=R/'t1236_handoff_feasibility'
F=R/'t1202_motion_risk'
U=R/'t1098_readout'
P=D/'T1237A_SCORE_CONTINUATION.md'
PRIOR='2e53af5d8702166c523989642c8dbae7a7252cce71e27c9a2cead927644b00d2'
Q=1.9238976427636034
SCALE=7.292501866549102

B=R/'t1237_risk_direction'
def freeze():
    assert sha(B/'REGISTRATION.json')=='9e6396f3a2742c1520cb5480e9c2ec0275ef67b871a3fcfbec17e4e45b66dd88'
    assert sha(B/'SEAL.json')=='d8629335970ae07dae9f5d2d450b6e2064e857089345f59e3f908f976ebb1597'
    failed=list(B.glob('FAILURE*'));assert len(failed)==1
    assert sha(failed[0])=='8dea44dc5dcd3f703d3484473418cd7fd0a3702356cef5d3bb758e6b8723ea3b'
    assert load(failed[0])['phase']=='INDEPENDENT' and not (B/'INDEPENDENT.json').exists()
    assert not (B/'MAIN_START.json').exists() and not (B/'STOP').exists()
    parent=load(B/'REGISTRATION.json');pins=parent['pins'];verify(pins)
    verify(load(B/'SEAL.json')['files'])
    ids=set(map(tuple,parent['retired']))
    for p in B.iterdir():
        assert p.is_file()
        pins[rel(p)]=sha(p)
        if p.name.endswith('IDENTITY.json') or p.name=='REGISTRATION.json':
            q=load(p);ids.add((q['pid'],q['ticks']))
    for f in (E/'t1109_fork.py',E/'t1137_hold.py'):pins[rel(f)]=sha(f)
    return pins,ids,parent['source']
def comp(a,b):
    stat=dict(numeric=0,exact=0,max_error=0.)
    match(a,b,stat)
    return stat

def two_people(a):
    assert len(a['surface'])==10 and a['gap']==a['surface'][:2]
    return min(a['surface'][0],a['surface'][1])
artifact={}
def read300(folder,k,cold):
    with gzip.open(ROOT/folder/'ticks.jsonl.gz','rb') as f:
        window=list(itertools.islice(f,k*100,k*100+300))
    assert len(window)==300
    if cold:
        lo=math.inf;legacy=math.inf
        for i,line in enumerate(window,100*k+1):
            a=json.loads(line)
            assert a['step']==i and not a['contact']
            lo=min(lo,two_people(a))
            legacy=min(legacy,*a['surface'])
        artifact[folder]=dict(legacy_mm=legacy*1000,two_people_mm=lo*1000,changed_threshold=(lo<.05)!=(legacy<.05))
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
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role=='FIXTURE':
            for mm in [49.,50.,51.]:
                v=[mm/1000,.060]+[.001]*8
                assert two_people(dict(surface=v,gap=v[:2]))==mm/1000
                assert (two_people(dict(surface=v,gap=v[:2]))>=.05)==(mm>=50)
            verify(load(B/'SEAL.json')['files'])
            finish(out,role,'TWO_PERSON_BOUNDARY_AND_PRIOR_SEAL_VERIFIED',prior=sha(B/'SEAL.json'))
        elif role in ('INDEPENDENT','MAIN'):
            verify(load(B/'SEAL.json')['files'])
            cold=role=='INDEPENDENT'
            pred=load(B/('FORECAST.json' if cold else 'MAIN_FORECAST.json'))['forecasts']
            if not cold:
                import torch
                torch.set_num_threads(1)
                acts=torch.tensor([[pred[a][1],pred[b][1]] for a,b in src['pairs'].values()],device='cuda',dtype=torch.float64)
                cost=((acts[:,0]-acts[:,1])**2).sum(1)*.1
            data=score(src,pred,cold)
            if not cold:
                err=max(abs(v['anchor_cost']-x) for v,x in zip(data['rows'].values(),cost.tolist()))
                assert err<=1e-12
            finish(out,role,'SEALED_SCORE_ONLY',data=data,legacy_check=artifact,prior=sha(B/'SEAL.json'),
                   cuda_anchor_error=None if cold else err)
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
            bad=load(out/'INDEPENDENT.json')['legacy_check']
            finish(out,role,'NOT_AN_ACTOR_UPDATE',compare=stats,forecast_check=load(B/'SEAL.json')['compare'],
               summary=summ,independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'),new_minima=len(a['minimum']),
               wrong_column_flips=sum(v['changed_threshold'] for v in bad.values()))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()))
        raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1237A','t1237a_score_continuation',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
        ['FIXTURE','INDEPENDENT','MAIN','RESULT']],dict(MiB=64,new_predictions=0,paired=448,max_new_minima=30))
