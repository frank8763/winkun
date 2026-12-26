"""Offline split-horizon diagnostic. No integration, optimization, or policy selection."""
import t1091_r1_exporter as x
import json, math, collections, time, traceback
from pathlib import Path
import numpy as np
from t1098_fit import Device
S=x.RUNS/'t1107_transfer'
H=x.RUNS/'t1098_readout'
O=x.RUNS/'t1108_support'
def main(g):
    refs=[Path(__file__).resolve(),x.DOC/'T1108_SUPPORT_PROTOCOL.md',x.DOC/'T1091_MIN_REV1_PROTOCOL.md',
       H/'preflight/support_contract.json',H/'preflight/manifest.jsonl',H/'q/MODEL.json',H/'LOCAL_READBACK.json',S/'cold/AUTH.json',
       S/'analysis/INDEPENDENT.json',S/'analysis/CASES.json',S/'analysis/PAIRS.json',S/'REGISTRATION.json',x.HERE/'t1098_fit.py']
    O.mkdir()
    x.write(O/'REGISTRATION.json',dict(inputs={str(p.relative_to(x.ROOT)):x.sha(p) for p in refs},**x.identity(),**x.BASE))
    assert x.read(S/'analysis/INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
    h=x.read(H/'preflight/support_contract.json')
    dmax=h['d_max'];scale=x.read(H/'q/MODEL.json')['gscale']
    cases=x.read(S/'analysis/CASES.json')
    pairs=x.read(S/'analysis/PAIRS.json')
    V=Device(g);t=V.t
    actions=V.tensor(h['train_actions'])
    samples={};ds0={};sc={};late={};skips=[]
    for ep in sorted((S/'physical').glob('slot*/T1107-*-B*')):
        V.check()
        d=x.read(ep/'DONE.json')
        seq=[json.loads(l) for l in (ep/'decisions.jsonl').read_text().splitlines()]
        ds0[ep.name]=seq
        for v in seq:
            k=v['k'];q=ep.name+':'+str(k)
            samples[q]=dict(a=v['command']['a'],query=v['query'],source=v['command']['source'],k=k)
            if k not in [7,9]:continue
            r=d['rows'][k-1];w=r['r1'];z=cases[ep.name]
            assert r['step']==k*100
            assert w['window_complete'] or w['collision']
            sc[q]=dict(g=r['rtg'],hit=int(z['outcome']!='timeout'),safe=int(z['safe']),short_hit=int(w['collision']),
                short_gap=min(w['c_f_mm'],w['c_r_mm']),short_full=w['window_complete'],short_label=x.digest(w),
                start=v['observation_hash'],action=v['action_hash'],prior=any(r['horizons'][2]['prior_below']),
                first_below=r['horizons'][2]['first_below_steps'])
    ids=list(samples)
    inp=V.tensor([[samples[n][key] for key in ('a','query')] for n in ids]).reshape(-1,2)
    dist=[]
    for chunk in inp.split(512):
        V.check()
        dist.append(t.cdist(chunk,actions,compute_mode='donot_use_mm_for_euclid_dist').min(1).values.cpu().numpy())
    for n,(a,b) in zip(ids,np.concatenate(dist).reshape(-1,2)):
        u=samples[n];u.update(distance=float(a),query_distance=float(b))
        if n in sc:
            row=sc[n]
            row.update(d=float(a),anchor=math.dist(u['a'],u['query'])**2)
            value=row['g']/scale-.1*row['anchor']-.1*max(0.,a-dmax)**2
            row['value']=float(value)
            def score(hit,mm):
                gap=0 if hit else max(0,mm)
                return float(value-10*max(0,1-gap/50)**2-5*hit)
            row['short']=score(row['short_hit'],row['short_gap'])
    support={}
    for group,choose in [('all',lambda u:True),('frozen',lambda u:u['source']=='frozen'),('fixed',lambda u:u['source']=='fixed')]+[
              (f'k{j}',lambda u,j=j:u['k']==j) for j in range(18)]+[
              (str(a),lambda u,a=a:u['a']==list(a)) for a in sorted({tuple(u['a']) for u in samples.values() if u['source']=='fixed'})]:
        rs=[u for u in samples.values() if choose(u)]
        support[group]=dict(n=len(rs),outside=sum(u['distance']>dmax for u in rs),query_outside=sum(u['query_distance']>dmax for u in rs),
                    distance=[min(u['distance'] for u in rs),max(u['distance'] for u in rs)])
    import gzip
    names=sorted(x.read(S/'REGISTRATION.json')['cards']);sums={};alias={}
    for i,name in enumerate(names):
        V.check()
        for b in (1,2,3,4):
            lab=f'{name}-B{b}'
            ep=S/'physical'/f'slot{i%16}'/lab
            with gzip.open(ep/'ticks.jsonl.gz','rt') as f:tt=list(map(json.loads,f))
            for k in (7,9):
                q=f'{lab}:{k}'
                if q not in sc:continue
                r=sc[q];window=tt[k*100:]
                r['prior']=min(min(z['gap']) for z in tt[:100*k])<.05
                r['remaining_gap']=min(min(z['gap']) for z in window)*1000
                gap=0 if r['hit'] else max(0,r['remaining_gap'])
                r['remaining']=r['value']-10*max(0,1-gap/50)**2-5*r['hit']
                r['motion']=math.fsum(z['terms'][0]+z['terms'][1] for z in window)
                r['once']=math.fsum(z['reward']-z['terms'][6] for z in window)+min(z['terms'][6] for z in window)
        for k,a,b in [(7,1,2),(7,1,3),(7,2,3),(9,1,4),(7,1,4)]:
            qa,qb=[f'{name}-B{p}:{k}' for p in (a,b)]
            if qa not in sc or qb not in sc:
                assert qa not in sc and qb not in sc
                skips.append([name,k,a,b]);continue
            l,r=sc[qa],sc[qb]
            assert l['start']==r['start'] and l['prior']==r['prior']
            assert (l['action']==r['action'])==(k==7 and b==4)
            if k==7 and b==4:
                alias[name]=dict(short_conflict=l['short_label']!=r['short_label'],return_conflict=abs(l['g']-r['g'])>1e-10,
                    end_diff=l['hit']!=r['hit'],safe_diff=l['safe']!=r['safe'],delta_g=l['g']-r['g'])
                continue
            p=pairs[f'{name}:{a}-{b}']
            rec=dict(prior=l['prior'],both_inside=max(l['d'],r['d'])<=dmax,hit_diff=r['hit']-l['hit'],safe_diff=l['safe']-r['safe'],
                     short_hit_diff=r['short_hit']-l['short_hit'],full_both=l['short_full'] and r['short_full'],
                     short_safe_diff=int(not l['short_hit'] and l['short_gap']>=50)-int(not r['short_hit'] and r['short_gap']>=50),
                     residual=p['once']*p['survive']< -1e-10,**{j:l[j]-r[j] for j in ['g','value','short','remaining','once','motion']})
            sums[f'{name}:{k}:{a}-{b}']=rec
    sc={k:v for k,v in sc.items() if 'motion' in v}
    def count(rs):
        def table(key):
            sel=[r for r in rs if r[key]]
            return dict(n=len(sel),prior=sum(r['prior'] for r in sel),short_distinct=sum(r['short_'+key]!=0 for r in sel),
              **{j:[sum(r[key]*r[j]>1e-10 for r in sel),sum(abs(r[j])<=1e-10 for r in sel),sum(r[key]*r[j]< -1e-10 for r in sel)] for j in ['g','value','short','remaining','once']})
        return dict(n=len(rs),inside=sum(r['both_inside'] for r in rs),prior=sum(r['prior'] for r in rs),collision=table('hit_diff'),clearance=table('safe_diff'))
    results={key:count([r for q,r in sums.items() if q.endswith(key)]) for key in ('','1-2','1-3','2-3','1-4')}
    x.write(O/'COMMANDS.json',samples);x.write(O/'SPLITS.json',sc);x.write(O/'PAIRS.json',sums);x.write(O/'ALIASES.json',alias)
    x.write(O/'RESULT.json',dict(d_max=dmax,gscale=scale,support=support,comparisons=results,skips=skips,alias_n=len(alias),
       alias={key:sum(r[key] for r in alias.values()) for key in ['short_conflict','return_conflict','end_diff','safe_diff']},
       resources=V.summary(),**x.identity(),**x.BASE))
    print(results[''],support['all'],len(alias))
if __name__=='__main__':
    with x.locked():
        try:main(x.Guard())
        except Exception:
            if O.is_dir():x.write(O/f'FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()))
            raise
