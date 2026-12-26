"""T1123 one-shot, software controls and a read-only timing audit on seen TRAIN."""
import gzip
import json
import os
from contextlib import ExitStack
from pathlib import Path
import traceback
from unittest.mock import patch
import numpy as np
import t1091_r1_exporter as x
import t1123_entry as check

S=x.RUNS/'t1111_early'
U=x.RUNS/'t1122_local_action_preflight'
V=x.RUNS/'t1122_local_action_preflight_v2'
O=x.RUNS/'t1123_entry'
P=x.DOC/'T1123_ENTRY_PROTOCOL.md'
SUP=x.RUNS/'t1098_readout/preflight/support_contract.json'
ASSETS=x.V1/'assets'
REG=O/'REGISTRATION.json'


def key(p):
    return str(p.relative_to(x.ROOT))


def write(p,d):
    payload=json.dumps(d,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2,
                       default=lambda z:z.item() if isinstance(z,np.generic) else (_ for _ in ()).throw(TypeError(type(z))))+'\n'
    assert sum(q.stat().st_size for q in O.iterdir())+len(payload.encode())<16*2**20
    with p.open('x') as f:
        f.write(payload)


def register(g):
    assert x.sha(P)=='874c10c392671a9a9087e1d43230026232e31e4dddf887ccc65235532c0e9f32'
    sources=[x.HERE/n for n in ['t1091_r1_exporter.py','t1091_r1_export_audit.py','t1096_geometry_audit.py',
              't946_geometry.py','t947_range.py','t1093_gpu.py','t1098_fit.py','t1098_data.py',
              't1123_main.py','t1123_entry.py','t1123_independent.py']]
    sources.extend([P, x.EX/'retention_memory/resource_isolation.py',x.EX/'t761_shared_native_transfer/t761_geometry.py',
                    ASSETS/'phase10_original_scene.mjb',ASSETS/'phase10_original_scene_state.npz'])
    inputs=[S/n for n in ['REGISTRATION.json','zero/RESULT.json','verify/RESULT.json','cold/RESULT.json',
            'cold/AUTH.json','split_manifest.json','analysis/CASES.json','analysis/INDEPENDENT.json']]
    inputs.append(SUP)
    index=S/'analysis/SHA256.txt'
    receipt=S/'analysis/LOCAL_READBACK.json'
    assert x.sha(index)==x.read(receipt)['sha256_list']
    saved={k:h for h,k in (s.split('  ') for s in index.read_text().splitlines())}
    for f in inputs:
        assert x.sha(f)==saved[key(f)]
    assert x.read(S/'cold/RESULT.json')['status']=='PASS'
    prior=V/'geometry_audit/SHA256.txt'
    assert x.sha(prior)==x.read(prior.parent/'LOCAL_READBACK.json')['sha256_list']
    pins={k:h for h,k in (s.split('  ') for s in prior.read_text().splitlines())}
    controls=[U/'RESULT.json',V/'FAILURE_RECEIPT.json',prior.parent/'INDEPENDENT_RECOVERED.json']
    for f in controls:
        assert x.sha(f)==pins[key(f)]
    cards=x.read(inputs[0])['cards']
    assert len(cards)==32 and all(c['split']==x.partition(c['layout'])=='TRAIN' for c in cards.values())
    assert sorted({c['layout'] for c in cards.values()})==x.read(S/'split_manifest.json')['TRAIN']
    assert x.read(inputs[1])['cards']==x.read(inputs[2])['cards']
    raw={}
    for i,n in enumerate(sorted(cards)):
        for b in range(5):
            for fn in ('ticks.jsonl.gz','decisions.jsonl'):
                p=S/'physical'/f'slot{i%16}'/f'{n}-B{b}'/fn
                raw[key(p)]=saved[key(p)]
    assert len(raw)==320
    for p in sources[-2:]:
        assert x.read(inputs[0])['sources'][key(p)]==x.sha(p)
    fixture=dict(pose=[0.,0.,0.],origin=[[.30,.55],[-.90,-1.20],[3.,1.],[3.,-1.],[4.,0.]],
                 velocity=[[0.,-.4],[0.,.6],[0.,0.],[0.,0.],[0.,0.]],radius=[.22,.22,.21,.21,.21],
                 limit=1800,split='SYNTHETIC_STATIC_ONLY')
    refs=sources+inputs+controls+[receipt,index,prior,prior.parent/'LOCAL_READBACK.json']
    write(REG,dict(pins={key(p):x.sha(p) for p in refs},raw=raw,fixture=fixture,
                   split=x.read(S/'split_manifest.json'),purpose='controls and retrospective TRAIN only',
                   cap=dict(seconds_per_stage=210,static_per_stage=49,bytes=16*2**20,physics=0,updates=0),
                   resources=g.stats(),**x.identity(),**x.BASE))


def verify(reg,g):
    for k,h in reg['pins'].items():
        g.check()
        assert x.sha(x.ROOT/k)==h,k


def runtime_support(cmd,cloud,g):
    from t1098_fit import Device
    dev=Device(g)
    values=[]
    T=dev.tensor(cloud)
    with dev.t.inference_mode():
        for z in dev.tensor(cmd).reshape(-1,2).split(256):
            dev.check()
            values.extend(dev.t.linalg.vector_norm(z[:,None,:]-T,dim=-1).min(1).values.cpu().tolist())
    return np.asarray(values).reshape(-1,2),dev.summary()


def main(g,stack,log):
    import mujoco as mj
    from t1096_geometry_audit import IndependentWorld
    def forbidden(*args,**kwargs):
        raise RuntimeError('no physical steps')
    for fn in ['mj_step','mj_step1','mj_step2']:
        stack.enter_context(patch.object(mj,fn,forbidden))
    reg=x.read(REG)
    verify(reg,g)
    world=IndependentWorld()
    with np.load(ASSETS/'phase10_original_scene_state.npz',allow_pickle=False) as f:
        base=f['qpos'].copy()
    pos=x.read(S/'REGISTRATION.json')['cards']
    zero=x.read(S/'zero/RESULT.json')['cards']
    old=x.read(S/'analysis/CASES.json')
    neg1=x.read(U/'RESULT.json')['cards']
    neg2=x.read(V/'FAILURE_RECEIPT.json')['cards']
    cards={**pos,**neg1,**neg2,'wheel':reg['fixture']}
    cards_out={}; cache={}; index={n:i for i,n in enumerate(sorted(pos))}
    for name,c in cards.items():
        g.check()
        if name in pos:
            path=S/'physical'/f'slot{index[name]%16}'/f'{name}-B0'/'decisions.jsonl'
            assert x.sha(path)==reg['raw'][key(path)]
            with path.open() as f:
                d=json.loads(f.readline())['frame']
            assert x.digest(d)==zero[name]['initial'] and d['step']==0 and d['time']==0
            q=d['qpos']
        else:
            q=base.tolist()
            q[:2]=c['pose'][:2]
            q[3:7]=[1.,0.,0.,0.]
        uid=x.digest([c['origin'],c['radius'],q])
        if uid not in cache:
            assert len(log)<49
            log.append(name)
            cache[uid]=check.reset_check(world,c,q)
        h=check.schedule(c)
        cards_out[name]=dict(static_id=uid,**h,passed=h['roles'] and h['window'] and cache[uid]['clear'])
    pairs={}
    for batch,cc in [('positive',pos),('v1',neg1),('v2',neg2)]:
        for name in sorted(cc):
            if not name.endswith('-V0'):
                continue
            other=name[:-1]+'1'
            z=cache[cards_out[name]['static_id']]
            assert cards_out[name]['static_id']==cards_out[other]['static_id']
            valid=check.pair_ok(cc[name],cc[other])
            pairs[name[:-3]]=dict(group=batch,paired=valid,admit=check.admit_pair(cc[name],cc[other],z))
    assert len(pairs)==24
    first=sorted(pos)[0]
    tests=check.negative_tests(pos[first],pos[first[:-1]+'1'],cache[cards_out[first]['static_id']])
    write(O/'ENTRY.json',dict(cards=cards_out,static=cache,pairs=pairs,tests=tests,static_calls=len(log),
                registration=x.sha(REG),resources=g.stats(),**x.identity(),**x.BASE))
    # Frozen entry decisions are written before any outcome is analysed.
    episodes={};cmd=[];ticks=0
    for name,i in index.items():
        for b in range(5):
            g.check()
            tag=f'{name}-B{b}'
            folder=S/'physical'/f'slot{i%16}'/tag
            logs=folder/'ticks.jsonl.gz'
            dec=folder/'decisions.jsonl'
            assert all(x.sha(p)==reg['raw'][key(p)] for p in (logs,dec))
            ds=list(map(json.loads,dec.read_text().splitlines()))
            with gzip.open(logs,'rt') as f:
                rows=list(map(json.loads,f))
            assert len(ds)==(len(rows)+99)//100
            h=[rows[:400],ds[:4],ds[4]['frame']]
            if b==0:
                common=h
            assert common==h
            for k,d in enumerate(ds):
                assert d['k']==k and d['frame']['step']==k*100
                cmd.append([d['command']['a'],d['query']])
            for j,z in enumerate(rows):
                assert z['step']==j+1 and abs(z['time']-(j+1)*.002)<1e-10 and z['entered']==ds[j//100]['command']['a']
            r=check.events(pos[name],rows,cards_out[name]['meeting_step'])
            assert r['full50']==old[tag]['safe'] and r['mins']==old[tag]['mins']
            ticks+=len(rows)
            episodes[tag]=r
    assert ticks==216545 and len(cmd)==2200
    contract=x.read(SUP)
    assert contract['d_max']==.0618029965255788 and len(contract['train_actions'])==677
    dist,device=runtime_support(cmd,contract['train_actions'],g)
    verify(reg,g)
    write(O/'EVENTS.json',dict(records=episodes,decisions=len(cmd),saved_ticks=ticks,
           distances=dist.tolist(),maxima=dist.max(0).tolist(),outside=(dist>contract['d_max']).sum(0).tolist(),
           order='sorted positive name, arm 0..4, ascending k. Executed then query',gpu_check=device,
           physics=0,entry_sha=x.sha(O/'ENTRY.json'),resources=g.stats(),**x.identity(),**x.BASE))
    print('complete',len(log),len(episodes),ticks,device,dist.max(0))


if __name__=='__main__':
    import sys
    with x.locked(),ExitStack() as stack:
        g=x.Guard()
        stage=sys.argv[1]
        assert stage in ('register','main')
        if stage=='register':
            O.mkdir()
        else:
            assert REG.exists() and not (O/'START.json').exists()
            write(O/'START.json',dict(**x.identity(),registration=x.sha(REG)))
        log=[]
        try:
            if stage=='register':
                register(g)
            else:
                main(g,stack,log)
        except Exception:
            write(O/f'FAILED_{stage}.json',dict(trace=traceback.format_exc(),static_attempts=log,**x.identity(),**x.BASE))
            raise
