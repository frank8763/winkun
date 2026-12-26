"""Pre-specified transfer contrasts. Re-evaluate the frozen GRU and ten returns in double precision."""
import collections,math,traceback,json,gzip,time,itertools
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
from t1098_fit import Device
from t965_policy import digest
from t1106_independent import bounds
S=x.RUNS/'t1107_transfer'
O=S/'analysis'
def main(g):
    reg=x.read(S/'REGISTRATION.json')
    cold=x.read(S/'cold/RESULT.json')
    assert cold['status']=='PASS' and cold['episodes']==160
    cards=reg['cards']
    refs=[S/'REGISTRATION.json',S/'cold/RESULT.json',S/'cold/AUTH.json',x.DOC/'T1107_TRANSFER_PROTOCOL.md',
          Path(__file__).resolve(),x.HERE/'t1106_independent.py',x.HERE/'t1098_fit.py',x.HERE/'t1107_check.py']
    O.mkdir()
    x.write(O/'PLAN.json',dict(inputs={str(f.relative_to(x.ROOT)):x.sha(f) for f in refs},**x.identity(),**x.BASE))
    for k,h0 in x.read(S/'cold/AUTH.json')['pins'].items():
        g.check()
        assert x.sha(x.ROOT/k)==h0
    m=x.read(x.RUNS/'t979_policy/fit/RESULT.json')['models']['ordinary_remaining']['state']
    assert digest(m)==reg['actor_sha']
    V=Device(g);t=V.t
    w={k:V.tensor(v) for k,v in m.items()}
    data={};raw={};C={};results={};pairs={}
    for ep in sorted((S/'physical').glob('slot*/T1107*-B*')):
        V.check()
        name,b=ep.name.split('-B');b=int(b)
        card=cards[name];d=x.read(ep/'DONE.json')
        ds=[json.loads(l) for l in (ep/'decisions.jsonl').read_text().splitlines()]
        C[ep.name]=([s['frame']['packet'] for s in ds],[s['query'] for s in ds])
        with gzip.open(ep/'ticks.jsonl.gz','rt') as f:tt=list(map(json.loads,f))
        y=tt[-1];n=len(tt)
        assert n==d['steps'] and d['rows'][3]['step']==400
        full=y['status']=='timeout'
        hit={('real_circle_obs_1',):'rear',('real_circle_obs_0',):'front',():'timeout'}[tuple(y['contact'])]
        assert full==(hit=='timeout') and (not full or n==1800)
        gap=np.array([s['gap'] for s in tt])*1000
        lo=gap.min(0)
        ys=np.array(card['origin'])[:2,1];vs=np.array(card['velocity'])[:2,1]
        at=round((ys[1]-ys[0])/(vs[0]-vs[1])*500)
        cross=full and np.all((ys+n*.002*vs-y['qpos'][1])*np.sign(vs)>.305) and np.all(gap[-1]>gap[-51])
        results[ep.name]=dict(outcome=hit,first_contact=None if full else n,steps=n,min_mm=lo.tolist(),at_min=(1+gap.argmin(0)).tolist(),
           safe=bool(full and lo.min()>=50),crossed=bool(cross),upper_mm=bounds(card,tt[at-1]) if n>=at else None,
           meeting_tick=at,rtg=d['rows'][3]['rtg'],recovery_reached=n>[0,700,700,700,900][b])
        raw[name,b]=np.array([s['terms'] for s in tt[400:]])
    keys=sorted(C);assert len(keys)==160
    me=ae=0.;nobs=0
    with t.no_grad():
        h=V.tensor(np.zeros((len(keys),24)))
        for j in range(18):
            V.check()
            ids=[i for i,k in enumerate(keys) if len(C[k][0])>j]
            x0=V.tensor([C[keys[i]][0][j] for i in ids])
            act=np.array([C[keys[i]][1][j] for i in ids])
            y=t.cat([1.-x0[:,:48],x0[:,48:57],x0[:,117:119]],1)
            e=t.tanh(y@w['encoder.0.weight'].T+w['encoder.0.bias'])
            inp=t.chunk(e@w['memory.weight_ih'].T+w['memory.bias_ih'],3,1)
            hidden=t.chunk(h[ids]@w['memory.weight_hh'].T+w['memory.bias_hh'],3,1)
            reset=t.sigmoid(inp[0]+hidden[0]);update=t.sigmoid(inp[1]+hidden[1])
            h[ids]=update*h[ids]+(1-update)*t.tanh(inp[2]+reset*hidden[2])
            pred=t.tanh(h[ids]@w['head.weight'].T+w['head.bias']).cpu().numpy()
            assert np.array_equal(pred.astype('f4'),act)
            me=max(me,float(np.max(abs(pred-act))));nobs+=len(ids)
        assert nobs==cold['frames']
        for name in sorted(cards):
            V.check()
            M=V.tensor(np.stack([np.pad(raw[name,j],((0,1400-len(raw[name,j])),(0,0))) for j in range(5)]))
            cumulative=M.cumsum(1).cpu().numpy()
            worst=M[:,:,6].min(1).values.cpu().numpy()
            for j in range(5):
                r=results[f'{name}-B{j}']
                ae=max(ae,abs(float(cumulative[j,-1].sum())-r['rtg']))
                r.update(components=cumulative[j,-1].tolist(),worst_proximity=float(worst[j]))
            for i,j in itertools.combinations(range(5),2):
                left,right=[results[f'{name}-B{b}'] for b in (i,j)]
                n=min(len(raw[name,i]),len(raw[name,j]))
                delta=cumulative[i,-1]-cumulative[j,-1]
                common=cumulative[i,n-1]-cumulative[j,n-1]
                true=left['rtg']-right['rtg']
                pairs[f'{name}:{i}-{j}']=dict(actual=true,common=float(common.sum()),no_tail=float(true-delta[6]+common[6]),
                    once=float(true-delta[6]+worst[i]-worst[j]),survive=int(left['outcome']=='timeout')-int(right['outcome']=='timeout'),
                    safe=int(left['safe'])-int(right['safe']),first=i,second=j)
    assert ae<1e-8 and len(pairs)==320
    arms={}
    for b in range(5):
        arms[b]={}
        for group in ['all','W0','W1','V0','V1','W0-V0','W0-V1','W1-V0','W1-V1']:
            names=[n for n in sorted(cards) if group=='all' or group in n]
            curr=[results[f'{n}-B{b}'] for n in names]
            prev=[results[f'{n}-B0'] for n in names]
            p=list(zip(prev,curr))
            rear=[r for a,r in p if a['outcome']=='rear']
            org=sum(a['safe'] for a in prev)
            def summary(a):return [min(a),float(np.median(a)),max(a)] if a else None
            arms[b][group]=dict(n=len(names),rear=sum(r['outcome']=='rear' for r in curr),front=sum(r['outcome']=='front' for r in curr),
              survived=sum(r['outcome']=='timeout' for r in curr),crossed=sum(r['crossed'] for r in curr),safe=sum(r['safe'] for r in curr),
              base_safe=org,lost=sum(a['safe'] and not r['safe'] for a,r in p),base_rear=len(rear),
              rear_to_front=sum(r['outcome']=='front' for r in rear),rear_to_safe=sum(r['safe'] for r in rear),
              new_hit=sum(a['outcome']=='timeout' and r['outcome']!='timeout' for a,r in p),
              min_mm=summary([min(r['min_mm']) for r in curr]),survivor_mm=summary([min(r['min_mm']) for r in curr if r['outcome']=='timeout']),
              first_contact=summary([r['first_contact'] for r in curr if r['first_contact']]),
              pass_engineering=None if not org or not rear else bool(all(r['outcome']=='timeout' for r in curr) and any(r['safe'] for r in rear) and all(not a['safe'] or r['safe'] for a,r in p)))
    counts={}
    for group,lo in [('all',0),('fixed',1)]:
        sel=[r for r in pairs.values() if r['first']>=lo]
        counts[group]={'all_pairs':len(sel)}
        for target in ['survive','safe']:
            def tally(k):
                z=[r[k]*r[target] for r in sel if r[target]]
                return dict(n=len(z),better=sum(v>1e-10 for v in z),tie=sum(abs(v)<=1e-10 for v in z),worse=sum(v< -1e-10 for v in z))
            counts[group][target]={k:tally(k) for k in ['actual','common','no_tail','once']}
    x.write(O/'CASES.json',results);x.write(O/'PAIRS.json',pairs)
    x.write(O/'RESULT.json',dict(arms=arms,counts=counts,frames=nobs,actor_float32_exact=True,max_actor_error=me,max_rtg_error=ae,
      resources=V.summary(),**x.identity(),**x.BASE))
    print(counts)
if __name__=='__main__':
    with x.locked():
        try:main(x.Guard())
        except Exception:
            if O.is_dir():x.write(O/f'FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()))
            raise
