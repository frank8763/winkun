"""Second-process readback for T1119 recovery, with independent pairing code."""
import collections, gzip, hashlib, json, math, os, time
from pathlib import Path
import t1091_r1_exporter as x
ROOT=x.ROOT; RUNS=x.RUNS; DOC=x.DOC
O=RUNS/'t1119_action_error_audit'/'recovery'
DEV=RUNS/'t1099_value_r2'/'dev.json'
MANIFEST=RUNS/'t1098_readout'/'preflight'/'manifest.jsonl'
RESULT=O/'RESULT.json'; SCRIPT=Path(__file__).resolve()
TIE=1e-10; STEER=.18; DRIVE=.18; DIST=.35

def write(p,obj):
    with p.open('x') as f: json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False); f.write(chr(10))

def rr(n,k): return {'n':n,'ok':k,'err':n-k,'rate':k/n if n else None}

def source(key):
    p=ROOT/key; assert p.is_file(); return p

def main():
    guard=x.Guard(); dev=json.loads(DEV.read_text()); rows=[json.loads(z) for z in MANIFEST.read_text().splitlines()]
    byid={r['episode_id']:r for r in rows if r['decision_index']==5}
    assert len(dev)==243 and len(byid)==1296
    maxerr=0.; command_ok=0; raw_ok=0; terminal=collections.defaultdict(lambda:[0,0]); groups=collections.defaultdict(list)
    source_counter=collections.Counter()
    for z in dev:
        guard.check(); m=byid[z['id']]; s=m['source']; dec=source(next(k for k in s if k.endswith('decisions.jsonl')))
        ticks=source(next(k for k in s if k.endswith('ticks.jsonl.gz')))
        ds=[json.loads(q) for q in dec.read_text().splitlines()]; d=ds[5]
        a=[float(q) for q in d['command']['a']]
        assert d['k']==5 and d['frame']['step']==500 and x.digest(a)==m['action_hash'] and a==m['action_normalized']
        command_ok+=1; source_counter[d['command'].get('source')]+=1
        ts=[json.loads(q) for q in gzip.open(ticks,'rt')]
        assert ts[-1]['step']==m['label']['end_step'] and ts[-1]['status']==m['label']['end']
        rt=sum(sum(float(v) for v in q['terms']) for q in ts if 500<q['step']<=m['label']['end_step'])
        e=abs(rt-float(z['truth'])); maxerr=max(maxerr,e); raw_ok+=int(e<=1e-9)
        groups[m['start_id']].append(z)
    assert command_ok==243 and raw_ok==243 and len(groups)==27
    pair=[]
    model=collections.defaultdict(lambda:[0,0])
    for sid,g in sorted(groups.items()):
        assert len(g)==9; g=sorted(g,key=lambda z:byid[z['id']]['branch']); assert [byid[z['id']]['branch'] for z in g]==list(range(9))
        assert len({byid[z['id']]['observation_hash'] for z in g})==1
        for i in range(9):
            for j in range(i+1,9):
                y=float(g[i]['truth'])-float(g[j]['truth'])
                if abs(y)<=TIE: continue
                for name in ('additive','direct','split'):
                    p=float(g[i]['pred'][name])-float(g[j]['pred'][name]); model[name][0]+=1; model[name][1]+=int(p*y>0)
                ai=byid[g[i]['id']]['action_normalized']; aj=byid[g[j]['id']]['action_normalized']
                sd=abs(ai[1]-aj[1]); dd=abs(ai[0]-aj[0]); dist=math.sqrt((ai[0]-aj[0])**2+(ai[1]-aj[1])**2)
                ok=(float(g[i]['pred']['split'])-float(g[j]['pred']['split']))*y>0
                pair.append((sd,dd,dist,ok,g[i]['end'],g[j]['end']))
    assert len(pair)==972
    def strata(idx,bound,near=False):
        q=[r for r in pair if (r[idx]<bound if near else r[idx]>=bound)]
        return rr(len(q),sum(int(r[3]) for r in q))
    st={'steer':{'low':strata(0,STEER,True),'high':strata(0,STEER)},'drive':{'low':strata(1,DRIVE,True),'high':strata(1,DRIVE)},'distance':{'near':strata(2,DIST,True),'far':strata(2,DIST)}}
    for r in pair:
        k=' vs '.join(sorted((r[4],r[5]))); terminal[k][0]+=1; terminal[k][1]+=int(r[3])
    terminal={k:rr(v[0],v[1]) for k,v in sorted(terminal.items())}
    expected=json.loads(RESULT.read_text())
    assert expected['evaluation']['overall']==rr(972,884)
    assert expected['evaluation']['strata']==st
    assert expected['evaluation']['terminal_pairs']==terminal
    assert {k:expected['evaluation']['model_comparison'][k] for k in model}=={k:rr(v[0],v[1]) for k,v in model.items()}
    out={'status':'PASS_INDEPENDENT_RECHECK','decision':'NO-GO','result_sha':x.sha(RESULT),
         'rows':{'dev':len(dev),'decision5_manifest':len(byid),'matched':command_ok,'raw_reward_replay':raw_ok,'max_abs_truth_error':maxerr},
         'pairs':{'n':len(pair),'overall':rr(len(pair),sum(int(r[3]) for r in pair)),'strata':st,'terminal_pairs':terminal,'models':{k:rr(v[0],v[1]) for k,v in model.items()}},
         'command_source_counts':dict(source_counter),'thresholds':{'steer_lt':STEER,'drive_lt':DRIVE,'distance_lt':DIST,'tie_abs_lte':TIE},
         'actor_updates':0,'optimizer_steps':0,'risk_head_fit':False,'q_hat_fit':False,'closed_loop_benefit':'NOT_MEASURED','remote':'NOT_VERIFIED','resources':guard.stats(),**x.identity()}
    write(O/'INDEPENDENT_RECHECK.json',out)
    print(json.dumps(out,sort_keys=True),flush=True)
if __name__=='__main__':
    with x.locked(): main()
