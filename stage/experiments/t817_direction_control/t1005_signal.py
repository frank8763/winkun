"""Numerical flow along the frozen T998 model. All old readouts stay fixed."""
from itertools import permutations
import math
import numpy as np
from t999_head import vector,scalar
from t996_trace import unpack
from t986_memory import KEYS
from t1003_readback import D,R,read,s
from t1005_beams import EPS

NAMES=('scan_now','scan_history','body_history','actor_state','history_h','history_rate')
EDGES=((0,2),(1,3),(0,1),(2,3))
SIDE=('front','rear')
OLD=R/'t1002_timing_rep/estimate/RESULT.json'
BOUND=R/'t1004_risk_readout/estimate/RESULT.json'
MODEL=R/'t998_rate/estimate/RESULT.json'
BASE=D/'T997_RATE_AUTHORIZATION.json'


def series(p,x,cold,device):
    if not cold:
        w,b,wi,wh,bi,bh=p[:6]
        z=np.tanh(x@w.T+b);hs=[]
        h=np.zeros((len(x),24))
        sig=lambda a:1./(1.+np.exp(-a))
        for v in z.transpose(1,0,2):
            ir,iz,inn=np.split(v@wi.T+bi,3,1)
            hr,hz,hn=np.split(h@wh.T+bh,3,1)
            g=sig(iz+hz)
            h=g*h+(1-g)*np.tanh(inn+sig(ir+hr)*hn)
            hs.append(h)
        return z,np.stack(hs,axis=1)
    import torch as t
    with t.no_grad():
        encoder=t.nn.Linear(59,32).double().to(device)
        cell=t.nn.GRUCell(32,24).double().to(device)
        for param,val in zip([*encoder.parameters(),*cell.parameters()],p[:6],strict=True):
            param.copy_(t.tensor(val,device=device))
        z=encoder(t.as_tensor(x,device=device)).tanh()
        h=None;hs=[]
        for a in z.unbind(1):
            h=cell(a,h);hs.append(h)
        return z.cpu().numpy(),t.stack(hs,1).cpu().numpy()


def mix(x,u,ids,a,b,j,cold):
    # Nothing outside the four intervening frames is assigned to a historical target beam.
    common=(ids[a,1:5]==j)&(ids[b,1:5]==j)
    swap=(ids[a,1:5]==j)^(ids[b,1:5]==j)
    assert not (common&swap).any()
    if cold:
        xx=[];uu=[]
        for mask in range(8):
            v=x[b if mask&4 else a].copy()
            for k in range(1,5):
                for ray in range(48):
                    n=int(ids[a,k,ray]==j)+int(ids[b,k,ray]==j)
                    if n:v[k,ray]=x[b if mask&(3-n) else a,k,ray]
            xx.append(v);uu.append(u[b if mask&4 else a])
        xx,uu=np.array(xx),np.array(uu)
    else:
        select=np.full((6,59),4)
        select[1:5,:48]=np.where(common,1,np.where(swap,2,4))
        masks=np.arange(8)[:,None,None]
        xx=np.where(masks&select,x[b],x[a]);uu=np.where(masks&4,u[b],u[a])
    assert np.array_equal(xx[[0,-1]],x[[a,b]]) and np.array_equal(uu[[0,-1]],u[[a,b]])
    return xx,uu,common,swap


def credit(d,cold):
    vals=[0.,0.,0.]
    if cold:
        for j in range(3):
            bit=2**j
            for m in range(8):
                if not m&bit:
                    vals[j]+=(d[m+bit]-d[m])/(12 if m.bit_count()==1 else 6)
    else:
        for order in permutations(range(3)):
            k=0
            for j in order:
                vals[j]+=(d[k+2**j]-d[k])/12
                k+=2**j
    assert abs(sum(vals)-(d[7]-d[0])/2)<1e-11
    return list(map(float,vals))


def meta(i,rows,common,swap,cold):
    j=i%4//2
    a,b=[4*(i//4)+k for k in EDGES[i%4]]
    l,r=rows[a],rows[b]
    p,q=l['people'][j],r['people'][j]
    other=l['people'][1-j]['crossing']
    assert abs(other-r['people'][1-j]['crossing'])<1e-10
    crossing=[p['crossing'],q['crossing']]
    timing=crossing[1]-crossing[0]
    assert timing<0
    truth=[o['cost'][0]-o['cost'][1] for o in (l,r)]
    valid=min(l['prefix'],r['prefix'])>=.05 and min(map(abs,truth))>=.01
    if cold:
        signs=[int(t>=.01)-int(t<=-.01) for t in truth]
        code=signs[0]*signs[1] if min(l['prefix'],r['prefix'])>=.05 else 0
        group={-1:'reverse',1:'same',0:'weak'}[code]
    else:group=('reverse' if truth[0]*truth[1]<0 else 'same') if valid else 'weak'
    geo=None if p['geometry'] is None or q['geometry'] is None else q['geometry']-p['geometry']
    hits=[[u['n'] for u in z['prefix']] for z in (p,q)]
    raw=6*abs(np.asarray(l['x'])[:, :48]-np.asarray(r['x'])[:, :48])
    change=raw[1:5][common]
    near=[z['near'] for z in (p,q)]
    vis=('unseen' if any(not any(v) for v in hits) else 'lost' if min(v[-1] for v in hits)==0
         else 'sparse' if min(v[-1] for v in hits)<3 else 'wide')
    limiter=[o['limiter'] for o in (l,r)]
    assert all(o['key']==f'L{k:02d}' for o,k in [(l,a),(r,b)])
    return dict(edge=i,family=i//4,side=SIDE[j],group=group,keys=[l['key'],r['key']],truth=truth,
         target=(truth[1]-truth[0])/2,crossing=crossing,other=other,timing=timing,geometry=geo,
         trade=bool(crossing[1]<other<crossing[0]),wide_time=bool(-timing>=.8),
         vis=vis,hits=hits,now_both=all(v[-1]>0 for v in hits),past_both=all(any(v[1:5]) for v in hits),
         outside_now=sum(int(z['prefix'][-1]['outside']) for z in (p,q)),
         near=near,near_outside=sum(int(z['outside']) for z in near),near_seen=sum(int(z['n']>0) for z in near),
         near_seconds=[v['t'] for v in near],switched=bool(swap.any()),switches=int(swap.sum()),
         limiter=limiter,limiter_switch=sorted(limiter[0])!=sorted(limiter[1]),
         target_always_limits=all(m==j for u in limiter for m in u),
         common_beams=len(change),common_med_m=float(np.median(change)) if len(change) else None,
         common_max_m=float(change.max()) if len(change) else None,
         history_max_m=float(raw[1:5].max()),now_max_m=float(raw[5].max()))


def evaluate(rows,cold,device,guard):
    if cold:
        import torch as t
        t.set_num_threads(1)
    assert len(rows)==192
    old=read(OLD);saved=read(BOUND);model=read(MODEL)
    old_cards=read(BASE)['cards']
    probes={(q['fold'],q['side'],q['task'],q['name']):q for q in old['weights']}
    params=[np.asarray(s.state()[k],dtype=float) for k in KEYS]
    raw=np.array([o['x'] for o in rows])
    if cold:
        x=np.array([[[1.-q for q in u[:48]]+u[48:57]+u[117:119] for u in r['x']] for r in rows])
    else:x=np.concatenate([1-raw[:,:,:48],raw[:,:,48:57],raw[:,:,117:119]],axis=2)
    ids=np.array([o['ids'] for o in rows]);act=np.array([o['actions'] for o in rows])
    actor=series(params,x,cold,device)[1][:,-1]
    out=[]
    for fold in range(6):
        guard()
        idx=fold*len(model['models'])+model['models'].index('history')
        par=unpack(model['final'][idx])
        which=[i for i in range(192) if i//4%6==fold]
        assert model['folds'][fold]['test']==which
        pairs=[];xx=[];uu=[]
        for i in which:
            j=i%4//2
            a,b=[4*(i//4)+k for k in EDGES[i%4]] if not cold else [saved['labels'][v][i] for v in ('left','right')]
            seq,u,c,w=mix(x,act,ids,a,b,j,cold)
            xx.extend(seq);uu.extend(u)
            pairs.append((a,b,meta(i,rows,c,w,cold)))
        xx,uu=np.array(xx),np.array(uu)
        zs,hs=series(par,xx,cold,device)
        y,terms=scalar(par,xx,uu,'history',device) if cold else vector(par,xx,uu,'history')
        d=y[:,0]-y[:,1]
        np.testing.assert_allclose(d,terms.sum(1),rtol=0,atol=1e-10)
        for loc,(a,b,m) in enumerate(pairs):
            i=m['edge'];j=i%4//2
            pos=[8*loc,8*loc+7]
            def diff(arr):return arr[pos[1]]-arr[pos[0]]
            def norm(arr):
                v=arr.ravel()
                if cold:return math.sqrt(math.fsum(v*v)/len(v))
                return float(np.sqrt(np.mean(v*v)))
            rate=(hs[:,5]-hs[:,3])/.4
            attr=credit(d[8*loc:8*loc+8],cold)
            state=diff(hs)
            values={'scan_now':diff(xx)[5,:48],'scan_history':diff(xx)[:,:48].flatten(),
                    'body_history':diff(xx)[:,48:].flatten(),'actor_state':actor[b]-actor[a],
                    'history_h':state[5],'history_rate':diff(rate)}
            m['layer']={k:norm(z) for k,z in values.items()}
            m['layer'].update(encoded=norm(diff(zs)[1:5]),h06=norm(state[3]),h08=norm(state[4]))
            for task in ('timing','risk'):
                result={}
                for k in NAMES:
                    prob=probes[fold,j,task,k]
                    assert all(t//4%6!=fold and t%4//2==j for t in prob['train'])
                    mult=np.asarray(prob['coef'])
                    result[k]=math.fsum(values[k]*mult) if cold else float(values[k]@mult)
                m[task+'_probe']=result
            mean=[]
            for t in probes[fold,j,'timing','scan_history']['train']:
                k,l=[4*(t//4)+v for v in EDGES[t%4]]
                mean.append(old_cards[f'L{l:02d}']['crossings'][j]-old_cards[f'L{k:02d}']['crossings'][j])
            assert len(mean)==80
            m['timing_probe']['mean']=math.fsum(mean)/len(mean)
            m['parts']=dict(zip(('stable','switch','rest'),attr))
            m['components']=(diff(terms)/2).tolist()
            val=saved['values'][SIDE[j]]
            base=d[pos]
            np.testing.assert_allclose(base,np.array(val['history'])[[a,b]],rtol=0,atol=1e-10)
            np.testing.assert_allclose(m['risk_probe']['history_h'],saved['old_probe'][i],rtol=0,atol=1e-9)
            weight=next(q for q in saved['weights'] if q['side']==SIDE[j] and q['fold']==fold)
            h=(hs[pos,5]-weight['mean'])/weight['scale']
            corr=np.clip(h,-3,3)@weight['coefficients']
            bounded=np.clip(base+np.clip(corr,-.1,.1),-1.,1.)
            np.testing.assert_allclose(bounded,np.array(val['bounded'])[[a,b]],atol=1e-10,rtol=0)
            for name,z in [('head',base),('bounded',bounded)]:
                pred=float((z[1]-z[0])/2)
                m[name]=dict(values=z.tolist(),pred=pred,bias=float(np.mean(z)),
                   near_zero=bool(abs(pred)<.01*abs(m['target'])) if abs(m['target'])>EPS else None,
                   correct=bool(abs(pred)>EPS and pred*m['target']>0),
                   both=all(abs(v)>EPS and v*t>0. for v,t in zip(z.tolist(),m['truth'])))
            assert m['group']==('reverse' if i in saved['labels']['reverse'] else 'same'
                            if i in saved['labels']['same'] else 'weak')
            assert abs(m['target']-saved['labels']['risk'][i])<EPS
            for key,reference in [('head','history'),('bounded','bounded')]:
                if m['group']!='weak':
                    orig=saved['summary'][m['side']][m['group']]['arms'][reference]
                    assert m[key]['both']==(i in orig['both_ids'])
            out.append(m)
    return sorted(out,key=lambda m:m['edge'])
