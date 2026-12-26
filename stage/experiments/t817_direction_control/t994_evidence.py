"""Independent scalar accounting from sealed physical rows and held-out predictions."""
from pathlib import Path
from statistics import mean,median
import math,fcntl,os,json,sys
import t994_trial
import t994_readback as src
from t994_readback import D,R,E,AUTH,REPORT,OUT,read,write,fixed,guard,s,t

DEST=R/'t994_evidence'
FOLD=R/'t995_change'
PINS=D/'T995_CHANGE_AUTHORIZATION.json'
SIDES=('SS','SF','FS','FF')
PAIRS=((0,2),(1,3),(0,1),(2,3))
NAMES=('center','drive_a','drive_b')
TIE=1.e-12
def close(x,y):
    assert math.isclose(x,y,abs_tol=1.e-12,rel_tol=1.e-12),(x,y)
def rms(z):
    return math.sqrt(mean(x*x for x in z)) if z else None
def verify_prediction():
    x=read(PINS)
    assert x['physical_sha']==src.EXPECTED and fixed.sha(PINS)==os.environ['T995_SHA']
    assert fixed.base.service.startticks(x['service_pid'])!=x['service_ticks']
    s.leases.verify_inputs(x)
    t.check_receipt(FOLD/'LOCAL_READBACK.json')
    assert not list(FOLD.rglob('FAIL*'))
    for f in FOLD.rglob('START.json'):
        z=read(f);assert fixed.base.service.startticks(z['pid'])!=z['ticks']
    a=read(FOLD/'audit/RESULT.json');p=read(FOLD/'estimate/RESULT.json')
    assert a['state']=='AUDIT_PASS' and not a['missing'] and not a['actor_updates']
    assert a['sha']==fixed.sha(FOLD/'estimate/RESULT.json')
    for k in ['coverage','metrics','gate','passed','safety']:assert a[k]==p[k]
    assert a['passed']==all(a['gate'].values())
    assert sorted(i for f in p['folds'] for i in f['test'])==list(range(192))
    for j,f in enumerate(p['folds']):
        assert f['fold']==j and f['test']==[i for i in range(192) if (i//4)%6==j]
        assert f['train']==[i for i in range(192) if (i//4)%6!=j]
    assert p['order']==[[f'L{i:02d}','early',SIDES[i%4],'drive'] for i in range(192)]
    assert p['actor_sha']==s.plan.STATE
    return p,a

def counts(rows):
    return dict(n=len(rows),arrival=sum(r['outcome']=='arrival' for r in rows),
                clear=sum(r['outcome']=='arrival' and min(r['gap'])>=.05 for r in rows),
                front=sum(r['contact']==0 for r in rows),rear=sum(r['contact']==1 for r in rows),
                collision=sum(r['outcome']=='collision' for r in rows),
                stopped=sum(r['stopped'] for r in rows),timeout=sum(r['outcome']=='timeout' for r in rows),
                boundary=sum(r['outcome']=='boundary' for r in rows),
                steps=sum(r['steps'] for r in rows),decisions=sum(r['decisions'] for r in rows))
def physical():
    guard()
    audit,score,_=src.prior()
    t.check_receipt(REPORT/'LOCAL_READBACK.json')
    detail=read(REPORT/'DETAIL.json')
    assert detail['state']=='COLD_RECOUNT_PASS' and detail['auth']==fixed.sha(AUTH)
    by={(z['key'],z['arm']):z for z in score['rows']}
    assert len(by)==len(score['rows']) and counts(list(by.values()))==audit['totals']
    groups={}
    for j,name in enumerate((*SIDES,'all')):
        group={arm:counts([z for (k,a),z in by.items() if a==arm and (j==4 or int(k[1:])%4==j)]) for arm in NAMES}
        groups[name]=group
    assert groups['all']==detail['by_arm']
    samples=[];sign=[]
    for i in range(192):
        k=f'L{i:02d}';c,a,b=[by.get((k,v)) for v in NAMES]
        base=dict(key=k,family=i//4,condition=SIDES[i%4],center=c['clear'],center_mm=min(c['gap'])*1000,
                  closest=c['gap'].index(min(c['gap'])))
        if a is None:
            assert b is None
            samples.append(dict(**base,delta=None,active=False,flip=False));sign.append(0);continue
        assert a['prefix_min']==b['prefix_min']
        v=[a,b]
        effect=10*(min(.1,max(0.,b['future_min']))-min(.1,max(0.,a['future_min'])))
        close(effect,a['cost']-b['cost'])
        effect=a['cost']-b['cost']
        direction=(int(effect>=.01)-int(effect<=-.01)) if a['prefix_min']>=.05 else 0
        sign.append(direction)
        safe=[min(z['gap'])>=.05 and z['outcome']=='arrival' for z in v]
        assert safe==[z['clear'] for z in v]
        samples.append(dict(**base,delta=effect,active=bool(direction),flip=safe[0]!=safe[1],safe=safe,
            gaps_mm=[1000*min(z['gap']) for z in v],both_risks=[max(z['gap'][:2])<.1 for z in v],
            saturated=[z['cost'] in (0.,1.) for z in v]))
    assert sign==audit['analysis']['support']['signs']
    edges=[]
    for j in range(48):
        for e,(a,b) in enumerate(PAIRS):
            i,k=4*j+a,4*j+b
            pair=detail['families'][4*j+e]
            assert pair['edge_id']==4*j+e and pair['keys']==[samples[i]['key'],samples[k]['key']]
            product=sign[i]*sign[k]
            assert (product<0)==pair['reverse'] and (product>0)==pair['same']
            edges.append(dict(id=4*j+e,layout=j,front=e<2,ix=[i,k],category=['weak','same','reverse'][product],
                         comparable=pair['near'] and pair['history_different']))
    assert sum(z['flip'] for z in samples)==detail['safety_flips']
    return dict(eligible=detail['eligible'],groups=groups,samples=samples,edges=edges,sign=sign,
                score_sha=audit['score_sha'],extra_physics=0,extra_fit=0,actor_updates=0)

def components(values):
    result={'mean':[],'front':[],'rear':[],'interaction':[]}
    for i in range(0,192,4):
        x,y,z,w=values[i:i+4]
        terms=[(x+y+z+w)/4,(z+w-x-y)/4,(y+w-x-z)/4,(x+w-y-z)/4]
        for seq,v in zip(result.values(),terms):seq.append(v)
        close(sum(u*u for u in terms),mean(u*u for u in [x,y,z,w]))
    return result

def analysis(data):
    if not data['eligible']:
        assert not PINS.exists() and not FOLD.exists()
        return data
    p,a=verify_prediction()
    truth=[z['delta'] for z in data['samples']]
    reverse=[z for z in data['edges'] if z['category']=='reverse']
    same=[z for z in data['edges'] if z['category']=='same']
    assert [e['id'] for e in reverse]==p['coverage']['reverse_edges']
    assert [e['id'] for e in same]==p['coverage']['same_edges']
    ref=components(truth)
    flips=[i for i,v in enumerate(data['samples']) if v['flip']]
    metrics={};arms=p['arms'];candidates=dict(zip(arms,p['prediction'],strict=True))
    for n,(name,v) in enumerate(candidates.items()):
        guard()
        if n>=2:
            for item,(one,two) in zip(v,p['endpoints'][n-2],strict=True):close(item,one-two)
        m=p['metrics'][name]
        hits=[abs(pred)>TIE and pred*target>0 for pred,target in zip(v,truth,strict=True)]
        eligible=[i for i in range(192) if data['sign'][i]]
        assert m['direction']['correct']==sum(hits[i] for i in eligible)
        assert m['direction']['n']==len(eligible)
        residual=[x-y for x,y in zip(v,truth)]
        close(m['rmse'],rms(residual))
        decomp={}
        for term,values in components(v).items():
            decomp[term]=dict(truth_rms=rms(ref[term]),pred_rms=rms(values),
                              mse=mean((u-w)**2 for u,w in zip(values,ref[term])))
        close(m['rmse']**2,sum(s['mse'] for s in decomp.values()))
        for q,edges in [('reverse',reverse),('same',same)]:
            ok=[e['id'] for e in edges if all(hits[i] for i in e['ix'])]
            assert ok==m[q]['edges'] and len(ok)==m[q]['correct'] and m[q]['n']==len(edges)
        margins=[]
        for e in reverse:
            i,k=e['ix']
            avg,d=(truth[k]+truth[i])/2,(truth[k]-truth[i])/2
            predicted_avg,h=(v[k]+v[i])/2,(v[k]-v[i])/2
            response=math.copysign(1.,d)*h
            margin=response-abs(predicted_avg)
            real=abs(d)-abs(avg)
            deficit=abs(d)-response
            offset=abs(predicted_avg)-abs(avg)
            close(real-margin,deficit+offset)
            assert (margin>TIE)==(hits[i] and hits[k])
            margins.append(dict(id=e['id'],front=e['front'],real=real,margin=margin,
                         d=d,estimate=h,amplitude_deficit=deficit,excess_offset=offset,
                         reason='both' if margin>TIE else 'order' if response<=TIE else 'offset'))
        def aggregate(rows):
            if not rows:return {'n':0}
            return dict(n=len(rows),layouts=len({z['id']//4 for z in rows}),
                        **{q:sum(z['reason']==q for z in rows) for q in ('both','order','offset')},
                        pred_rms=rms([z['estimate'] for z in rows]),truth_rms=rms([z['d'] for z in rows]),
                        median_margin=median(z['margin'] for z in rows),
                        amplitude_deficit=mean(z['amplitude_deficit'] for z in rows),
                        excess_offset=mean(z['excess_offset'] for z in rows))
        full=[i for i in range(48) if all(data['sign'][i*4:i*4+4])]
        metrics[name]=dict(decomposition=decomp,margin=aggregate(margins),
            front=aggregate([z for z in margins if z['front']]),rear=aggregate([z for z in margins if not z['front']]),
            larger=sum(u>TIE for u in v),smaller=sum(u< -TIE for u in v),
            flips=len(flips),flip_hits=sum(hits[i] for i in flips),wrong_flips=[i for i in flips if not hits[i]],
            full=len(full),full_correct=sum(all(hits[4*i:4*i+4]) for i in full))
        # Derive safe direction from the successful physical outcome even for weak contrasts.
        safety=p['safety'][name]
        for key,lo in [('low',True),('high',False)]:
            direction= -1 if lo else 1
            for kind in ('flip','valid'):
                ids=([j for j in flips if data['samples'][j]['safe'][0]==lo] if kind=='flip'
                     else [j for j in eligible if data['sign'][j]==direction])
                good=[j for j in ids if direction*v[j]>TIE]
                assert safety[kind+'_'+key]==dict(n=len(ids),correct=len(good),ids=ids,
                           hits=good,layouts=len({j//4 for j in ids}))
        close(safety['rms_ratio'],metrics[name]['margin']['pred_rms']/metrics[name]['margin']['truth_rms'])
        metrics[name]['safe_preference_hits']=sum(safety[k]['correct'] for k in ['flip_low','flip_high'])
        metrics[name]['wrong_safe_preferences']=sorted(set(flips)-set(safety['flip_low']['hits'])-set(safety['flip_high']['hits']))
    benchmark=p['metrics']
    changes={}
    for side,source in [('all',reverse),('front',[e for e in reverse if e['front']]),('rear',[e for e in reverse if not e['front']]),('same',same)]:
        group='same' if side=='same' else 'reverse'
        e={z['id'] for z in source}
        h=e.intersection(benchmark['history'][group]['edges'])
        b=e.intersection(benchmark['mean'][group]['edges'])
        changes[side]=dict(n=len(e),both=len(h&b),gained=len(h-b),lost=len(b-h),neither=len(e-(h|b)))
    return dict(**data,metrics=metrics,changes=changes,estimate_sha=a['sha'],passed=a['passed'],
              safety=p['safety'],gate=p['gate'])

if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)=={14}
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (DEST/'LOCAL_READBACK.json').exists() and not s.cal.resource()['overlap']
        result=analysis(physical())
        DEST.mkdir(exist_ok=True)
        file=DEST/'MECHANISM.json'
        if not file.exists():write(file,result)
        assert read(file)==result
        print(result['eligible'],result.get('passed'),result.get('changes'))
        for name,z in result.get('metrics',{}).items():
            print(name,z['margin'],z['flip_hits'])
