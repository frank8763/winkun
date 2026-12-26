"""Batched double precision verification of the fixed GRU and native return attribution."""
import itertools,collections,math,json,gzip,time,traceback
from pathlib import Path
import numpy as np
from t1098_fit import Device
import t1091_r1_exporter as x
from t965_policy import digest
S=x.RUNS/'t1100_timing'
O=x.RUNS/'t1101_contrast'
def sign(z):return int(z>1e-10)-int(z< -1e-10)
def run(g):
    a=x.read(O/'INDEPENDENT.json')
    assert a['status']=='PASS_RECOMPUTATION'
    cases=x.read(O/'CASES.json')
    cards=x.read(S/'REGISTRATION.json')['cards']
    m=x.read(x.RUNS/'t979_policy/fit/RESULT.json')['models']['ordinary_remaining']['state']
    assert digest(m)==x.read(S/'REGISTRATION.json')['actor_sha']
    V=Device(g);t=V.t
    w={k:V.tensor(v) for k,v in m.items()}
    nobs=0; me=ae=0.; C={}; first={}; raw={}
    for path in sorted((S/'physical').glob('slot*/T1100*-B*')):
        V.check()
        row=cases[path.name]
        ds=[json.loads(l) for l in (path/'decisions.jsonl').read_text().splitlines()]
        with gzip.open(path/'ticks.jsonl.gz','rt') as stream:
            terms=np.array([json.loads(l)['terms'] for l in itertools.islice(stream,400,None)])
        raw[row['name'],row['b']]=terms
        C[path.name]=([s['frame']['packet'] for s in ds],[s['query'] for s in ds])
    keys=sorted(C);assert len(keys)==720
    with t.no_grad():
        h=V.tensor(np.zeros((720,24)))
        for j in range(18):
            V.check()
            ids=[i for i,k in enumerate(keys) if len(C[k][0])>j]
            x0=V.tensor([C[keys[i]][0][j] for i in ids])
            act=np.array([C[keys[i]][1][j] for i in ids])
            y=t.cat([1.-x0[:,:48],x0[:,48:57],x0[:,117:119]],1)
            e=t.tanh(y@w['encoder.0.weight'].T+w['encoder.0.bias'])
            inp=t.chunk(e@w['memory.weight_ih'].T+w['memory.bias_ih'],3,1)
            hidden=t.chunk(h[ids]@w['memory.weight_hh'].T+w['memory.bias_hh'],3,1)
            reset=t.sigmoid(inp[0]+hidden[0]); update=t.sigmoid(inp[1]+hidden[1])
            h[ids]=update*h[ids]+(1-update)*t.tanh(inp[2]+reset*hidden[2])
            pred=t.tanh(h[ids]@w['head.weight'].T+w['head.bias']).cpu().numpy()
            assert np.array_equal(pred.astype('f4'),act)
            me=max(me,float(np.max(abs(pred-act))));nobs+=len(ids)
        assert nobs==x.read(S/'cold/RESULT.json')['frames']
        out={}
        for name in sorted(cards):
            V.check()
            M=V.tensor(np.stack([np.pad(raw[name,j],((0,1400-len(raw[name,j])),(0,0))) for j in range(15)]))
            cumulative=M.cumsum(1).cpu().numpy()
            for j in range(15):
                ae=max(ae,float(max(abs(cumulative[j,-1]-cases[f'{name}-B{j}']['components']))))
            for i,j in itertools.combinations(range(15),2):
                l,r=cases[f'{name}-B{i}'],cases[f'{name}-B{j}']
                n=min(len(raw[name,i]),len(raw[name,j]))
                allterms=cumulative[i,-1]-cumulative[j,-1]
                prefix=cumulative[i,n-1]-cumulative[j,n-1]
                tail=allterms-prefix
                assert abs(sum(allterms)-(l['full_return']-r['full_return']))<1e-8
                out[name,i,j]=dict(delta=float(sum(allterms)),penalty=float(allterms[5]),progress=float(allterms[0]),
                    heading=float(allterms[1]),other=float(sum(allterms)-allterms[0]-allterms[1]-allterms[5]),
                    shared_no_penalty=float(sum(prefix)-prefix[5]),tail=float(sum(tail)),earliest_step=n+400)
    assert ae<2e-9
    details={};counts={}
    for a,b in [(1,4),(5,8),(9,11),(12,14)]:
        c=collections.Counter();rows=[]
        for slow in sorted(cards)[::2]:
            for i,j in itertools.combinations(range(a,b+1),2):
                pair=[]
                for name in [slow,slow[:-1]+'1']:
                    u=out[name,i,j]
                    pair.append(u)
                    r,s=cases[f'{name}-B{i}'],cases[f'{name}-B{j}']
                    end=int(r['outcome']=='timeout')-int(s['outcome']=='timeout')
                    safe=int(r['safe'])-int(s['safe'])
                    c['end_discordant']+=int(end!=0)
                    c['prefers_hit']+=int(sign(u['delta'])*end<0)
                    c['safety_discordant']+=int(safe!=0)
                    c['prefers_below_50']+=int(sign(u['delta'])*safe<0)
                    c['return_tie']+=int(sign(u['delta'])==0)
                c['pairs']+=1
                def flip(fun):return sign(fun(pair[0]))*sign(fun(pair[1]))==-1
                if flip(lambda q:q['delta']):
                    c['flip']+=1
                    c['no_penalty_keeps']+=int(flip(lambda q:q['delta']-q['penalty']))
                    c['equal_time_keeps']+=int(flip(lambda q:q['shared_no_penalty']))
                    c['progress_keeps']+=int(flip(lambda q:q['progress']))
                    c['both_salient_004']+=int(all(abs(u['delta'])>=.04 for u in pair))
                    rows.append(dict(family=slow[:-3],arms=[i,j],slow=pair[0],fast=pair[1]))
        details[a]=rows;counts[a]=dict(c)
        if a<9:assert c['flip']==a_info(a).get('flip',0)
    x.write(O/'ATTRIBUTION.json',dict(native=counts,reversals=details,max_abs_terms=ae,frames=nobs,actor_max_abs=me,
       actor_float32_exact=True,actor_updates=0,resources=V.summary(),source=x.sha(Path(__file__).resolve()),**x.identity()))
def a_info(k):return x.read(O/'RESULT.json')['cross'][f'{k}_full_return']['counts']
if __name__=='__main__':
    with x.locked():
        try:run(x.Guard())
        except Exception:
            x.write(O/f'GPU_FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc()));raise
