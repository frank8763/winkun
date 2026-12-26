"""T1261. Do not feed this post-seal attribution into the forecast."""
from t1178_control import *
from t1240_response import resource,compare
from t1250_clock import cross
import numpy as np,math
P=R/'t1252_scan_clock'
D0=R/'t1260_chord_residual'
COLUMNS=['common_progress','common_proximity','common_other','tail_progress','tail_proximity','tail_other','net_collision']
def sg(x):return (1 if x>1e-10 else -1 if x< -1e-10 else 0)
def project(v):
    a,b=v['common_terms'],v['tail_terms']
    z=[a[0],a[1],a[2]-a[3],b[0],b[1],b[2]-b[3],a[3]+b[3]]
    assert abs(math.fsum(z)-v['G'])<=1e-9 and abs(z[1]+z[4]-v['prox'])<=1e-9
    return z
def freeze_forecasts(src):
    files={};parts=[]
    for base in (P,D0):
        seal=base/'SEAL.json'
        files[rel(seal)]=sha(seal);files.update(load(seal)['files'])
        sides=[]
        for tag in ('FORECAST','MAIN_FORECAST'):
            f=base/(tag+'.json')
            assert sha(f)==files[rel(f)]
            fc=load(f);assert not fc['labels_read']
            assert set(fc['records'])==set(src['tasks']) and sum(t['valid'] for t in fc['records'].values())==610
            x={key:fc[key] for key in ('orders','registered','squares')}
            assert list(map(len,x.values()))==[192,448,64]
            for group in ('orders','registered'):
                for v in x[group].values():
                    if v['valid']:project(v['new'])
            sides.append(x)
        parts.append(compare(*sides))
    verify(files)
    return dict(files=files,comparisons=parts,labels_read=False,new_predictions=0)

def real_segments(pairs,tab,cold,out):
    # Four values per segment: progress, proximity, residual excluding collision, collision.
    result={}
    if cold:
        def reduce(v):
            return [math.fsum(v[:,0]),math.fsum(v[:,6]),math.fsum(math.fsum(row[j] for j in (1,2,3,4,7,8,9)) for row in v),math.fsum(v[:,5])]
        for j,key in enumerate(pairs):
            if j%60==0:resource(out)
            x,y=[tab[n][1] for n in key];m=min(len(x),len(y))
            result[key]=[[a-b for a,b in zip(reduce(u),reduce(v))] for u,v in ((y[:m],x[:m]),(y[m:],x[m:]))]
    else:
        import torch as t
        for j in range(0,len(pairs),64):
            resource(out);chunk=pairs[j:j+64];arr=np.zeros((len(chunk),2,1300,10));stops=[]
            for i,key in enumerate(chunk):
                a,b=[tab[n][1] for n in key]
                arr[i,0,:len(a)]=a;arr[i,1,:len(b)]=b;stops.append(min(len(a),len(b)))
            v=t.tensor(arr,dtype=t.float64,device='cuda')
            common=t.arange(1300,device='cuda')[None,:]<t.tensor(stops,device='cuda')[:,None]
            q=v[:,1]-v[:,0]
            u=t.stack([q[:,:,0],q[:,:,6],q[:,:,[1,2,3,4,7,8,9]].sum(2),q[:,:,5]],2)
            val=t.stack([(u*flag[:,:,None]).sum(1) for flag in (common,~common)],1)
            assert val.is_cuda and t.isfinite(val).all()
            result.update(zip(chunk,val.tolist()))
    return result

def counterfactual(truth,estimate,cold):
    # Enumerate all subsets for marginal attribution, not for choosing a new estimator.
    if cold:
        vals=[];shares=[]
        for g,h in zip(truth,estimate):
            y=[math.fsum(g[j] if m&(1<<j) else h[j] for j in range(7)) for m in range(128)]
            sign=sg(math.fsum(g))
            hits=[int(sg(v)*sign==1) for v in y]
            a=[]
            for j in range(7):
                bit=1<<j
                a.append(math.fsum((hits[m+bit]-hits[m])/(7*math.comb(6,m.bit_count())) for m in range(128) if not m&bit))
            assert abs(sum(a)-(hits[-1]-hits[0]))<1e-9
            vals.append(y);shares.append(a)
        return np.array(vals),np.array(shares)
    import torch as t
    actual=t.tensor(truth,device='cuda',dtype=t.float64)
    proxy=t.tensor(estimate,device='cuda',dtype=t.float64)
    mask=((t.arange(128,device='cuda')[:,None]>>t.arange(7,device='cuda')[None,:]) & 1).bool()
    vals=t.where(mask[None],actual[:,None],proxy[:,None]).sum(2)
    hits=((vals.abs()>1e-10)&(vals[:,-1:].abs()>1e-10)&(vals.sign()==vals[:,-1:].sign())).double()
    size=mask.sum(1)
    a=[]
    for j in range(7):
        a.append(t.stack([hits[:,(size==k+1)&mask[:,j]].mean(1)-hits[:,(size==k)&~mask[:,j]].mean(1) for k in range(7)],1).mean(1))
    shares=t.stack(a,1)
    assert vals.is_cuda and t.max(abs(shares.sum(1)-hits[:,-1]+hits[:,0]))<1e-9
    return vals.cpu().numpy(),shares.cpu().numpy()

def bound(signs,cold):
    if cold:return sum(1 for risk,true in signs if true and not risk*true<0)
    return sum(max(int(h*true==1) for h in (-1,0,1) if not risk or risk==h) for risk,true in signs)
def fixtures():
    # Reverse a one-step tail, equal length proximity opposition, strict tie.
    x=[[0.,0.,0.,0.,-.2,0.,0.],[1.,-2.,0.,0.,0.,0.,0.],[0.]*7]
    y=[[0.,0.,0.,0.,.2,0.,0.],[1.,0.,0.,0.,0.,0.,0.],[0.]*7]
    v,a=counterfactual(x,y,True)
    assert abs(a[0,4]-1.)<1e-12 and abs(a[1,1]-1.)<1e-12 and not a[2].any()
    assert bound([(-1,-1),(1,-1),(0,0)],True)==bound([(-1,-1),(1,-1),(0,0)],False)==1
    return a.tolist()
def make_pair(row,labels,segments,arms,cold):
    key=tuple(row['names']);aa,bb=[arms[n] for n in key]
    common,tail=segments[key];vec=common[:3]+tail[:3]+[common[3]+tail[3]]
    length=[aa['length'],bb['length']]
    if cold:direction=int(bb['safe'])-int(aa['safe']) or int(aa['end'] in ('front','rear'))-int(bb['end'] in ('front','rear'))
    else:
        ranks=[2 if r['safe'] else int(r['end'] not in ('front','rear')) for r in (aa,bb)]
        direction=sg(ranks[1]-ranks[0])
    g=math.fsum(vec)
    ref=labels['actual']
    assert key==tuple(labels['names']) and direction==ref['s'] and length==ref['length']
    assert max(abs(x-y) for x,y in zip(vec,project(ref)))<=1e-9
    assert abs(g-(bb['G']-aa['G']))<=1e-9
    conflict=bool(direction*sg(g)<0)
    near=conflict and length[0]==length[1] and direction*sg(g-vec[1]-vec[4])>0
    clock=conflict and length[0]!=length[1] and direction*sg(math.fsum(common))>0
    assert [conflict,near,clock]==[ref['conflict'],ref['near'],ref['clock']]
    return dict(names=list(key),valid=row['valid'],complete=row['complete'] and min(length)>=100,kind=labels.get('kind'),
          support=labels.get('supported'),length=length,side=sg(length[1]-length[0]),actual=vec,G=g,
          events=[aa['end'],bb['end']],safe=[aa['safe'],bb['safe']],mm=[aa['mm'],bb['mm']],
          direction=direction,conflict=conflict,clock=clock,near=near,common=math.fsum(common),tail=math.fsum(tail))

def attach(g,versions,cold):
    keys=sorted(k for k,r in g.items() if r['valid'])
    for spec,lookup in zip(('P','D'),versions):
        truth=[g[k]['actual'] for k in keys]
        estimate=[project(lookup[k]['new']) for k in keys]
        vals,contrib=counterfactual(truth,estimate,cold)
        for k,z,v,phi in zip(keys,estimate,vals.tolist(),contrib.tolist()):
            r=g[k];a=lookup[k]['new'];side=a['side']
            assert abs(v[0]-a['G'])<=1e-9 and abs(v[127]-r['G'])<=1e-9
            mask=[i for i,h in enumerate(v) if sg(h)*sg(r['G'])==1]
            assert abs(sum(phi)-(int(127 in mask)-int(0 in mask)))<1e-9
            event_diff=[e!=('none' if t in ('timeout','arrival') else t) for e,t in zip(a['events'],r['events'])]
            r[spec]=dict(parts=z,G=v[0],length=a['length'],side=side,side_error=side!=r['side'],
              event_error=any(event_diff),events=a['events'],direction=a['s'],right=0 in mask,common=a['common'],tail=a['tail'],
              one_step=abs(a['length'][0]-a['length'][1])==1,
              individual=[v[1<<j] for j in range(7)],shares=phi,correct_masks=mask)

def stats(g,cold):
    valid={k:v for k,v in g.items() if v['valid']}
    rows={k:v for k,v in valid.items() if v['complete']}
    pool={k:v for k,v in valid.items() if v['direction']}
    def keys(h,fn):return sorted(k for k,v in h.items() if fn(v))
    n=len(rows);threshold=(95*n+99)//100
    cap=bound([(v['direction'],sg(v['G'])) for v in rows.values()],cold)
    conflicts=keys(rows,lambda r:r['conflict'])
    ties=keys(rows,lambda r:not sg(r['G']))
    assert cap==n-len(conflicts)-len(ties)
    result=dict(n=n,total=len(g),valid=len(valid),missing=keys(g,lambda v:not v['valid']),
       short=keys(valid,lambda v:not v['complete']),ordered=len(pool),supported=keys(pool,lambda v:v['support']),
       actual_conflict=keys(pool,lambda v:v['conflict']),clock=keys(pool,lambda v:v['clock']),near=keys(pool,lambda v:v['near']),
       complete_conflict=conflicts,ties=ties,cap=cap,threshold=threshold,possible_by_count=cap>=threshold)
    for spec in ('P','D'):
        bad=set(keys(rows,lambda v:not v[spec]['right']))
        ordered=keys(pool,lambda v:v[spec]['direction']==v['direction'])
        def err(v):return math.fsum(abs(u['G']-v(u)) for u in rows.values())/n
        reads=dict(wrong=sorted(bad),correct=n-len(bad),mae=err(lambda u:u[spec]['G']),safety=len(ordered),
                 side_wrong=keys(rows,lambda v:v[spec]['side_error']),
                 wrong_event=sorted(k for k in bad if rows[k][spec]['event_error']),
                 wrong_side=sorted(k for k in bad if rows[k][spec]['side_error']),
                 wrong_one_step=sorted(k for k in bad if rows[k][spec]['one_step'] or abs(rows[k]['length'][0]-rows[k]['length'][1])==1),
                 single={})
        for j,col in enumerate(COLUMNS):
            wrong=set(keys(rows,lambda v:(1<<j) not in v[spec]['correct_masks']))
            reads['single'][col]=dict(correct=n-len(wrong),fixed=sorted(bad-wrong),lost=sorted(wrong-bad),
                     mae=err(lambda v:v[spec]['individual'][j]),shapley=math.fsum(v[spec]['shares'][j] for v in rows.values()))
        result[spec]=reads
    result['D_fixed']=sorted(set(result['P']['wrong'])-set(result['D']['wrong']))
    result['D_lost']=sorted(set(result['D']['wrong'])-set(result['P']['wrong']))
    return result

def score(src,out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    fs=[load(p/(tag+'.json')) for p in (P,D0)]
    hist=load(P/(role+'.json'))['data']
    previous=load(D0/(role+'.json'))['summary']
    jobs=[(n,k,f) for n,(k,f) in sorted(src['tasks'].items())]
    tab={n:x for group in parallel(out,role,cold,jobs,True) for n,x in group.items()}
    arms={n:v[0] for n,v in tab.items()}
    assert len(arms)==672
    keys=sorted({tuple(v['names']) for field in ['orders','registered'] for v in fs[0][field].values()})
    raw=real_segments(keys,tab,cold,out);rows={};summary={}
    for group,field in [('pairs','orders'),('registered','registered')]:
        tables=[f[field] for f in fs];left,right=tables
        assert left.keys()==right.keys()==hist[group].keys()
        g=rows[group]={}
        for k,v in left.items():
            assert all(v[j]==right[k][j]==hist[group][k][j] for j in ('names','valid','complete'))
            g[k]=make_pair(v,hist[group][k],raw,arms,cold)
        attach(g,tables,cold)
        s=summary[group]=stats(g,cold)
        key='primary' if group=='pairs' else group
        assert [s[n]['correct'] for n in ('P','D')]==previous['rank'][key]['correct']
        assert s['D_fixed']==previous['rank'][key]['fixed'] and s['D_lost']==previous['rank'][key]['lost']
    squares={}
    for k,v in fs[0]['squares'].items():
        ns=v['names'];w=fs[1]['squares'][k]
        assert ns==w['names'] and v['valid']==w['valid']
        z=cross([arms[n]['G'] for n in ns],cold)
        assert abs(z-hist['squares'][k]['truth'])<1e-9
        r=squares[k]=dict(names=ns,valid=v['valid'],truth=z)
        if v['valid']:
            r.update(pred=[v['new'],w['new']],right=[sg(h['new'])*sg(z)==1 for h in (v,w)])
    sub={k:a for k,a in squares.items() if a['valid']}
    wrong=[sorted(k for k,v in sub.items() if not v['right'][i]) for i in range(2)]
    summary['interactions']=dict(n=len(sub),missing=sorted(set(squares)-set(sub)),wrong=wrong)
    assert len(sub)==58 and [len(u) for u in wrong]==[6,6]
    p,b=summary['pairs'],summary['registered']
    assert (p['n'],b['n'],b['ordered'])==(170,404,58)
    track={k:v for k,v in rows['registered'].items() if v['valid'] and v['direction'] and v['kind'] in ('loss','gain')}
    assert len(track)==13
    detail={}
    for kind in ('loss','gain'):
        g={k:v for k,v in track.items() if v['kind']==kind}
        detail[kind]=dict(n=len(g),supported=sum(bool(v['support']) for v in g.values()),
           safety=[sum(v[j]['direction']==v['direction'] for v in g.values()) for j in ('P','D')],
           near=sorted(k for k,v in g.items() if v['near']),conflict=sorted(k for k,v in g.items() if v['conflict']),
           breach={k:[i for i,m in enumerate(v['mm'][int(v['safe'][0])]) if m<50] for k,v in g.items()})
    tests={}
    for key in ('P','D'):
        a1,a2=[g[key]['single']['tail_proximity'] for g in (p,b)]
        tests[key]=a1['correct']>=p['threshold'] and not a1['lost'] and not a2['lost'] and a1['mae']<=p[key]['mae'] and a2['mae']<=b[key]['mae']
    q=rows['pairs']
    tests['D86_37']=all(16 in q[k]['D']['correct_masks'] for k in ('86','37'))
    summary.update(protection=detail,tail_tests=tests,tail_sufficient=all(tests.values()),
         single_score_not_excluded=p['possible_by_count'] and b['possible_by_count'],
         ticks=sum(r['steps'] for r in arms.values()),distinct_pairs=len(keys),
         attribution_cells=2*128*(p['valid']+b['valid']),actor_authorized=False)
    return dict(**rows,squares=squares,arms=arms,columns=COLUMNS),summary
