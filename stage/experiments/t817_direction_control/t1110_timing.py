"""Post hoc localization only. Compare first changing control, pose, and observed threshold crossings."""
import statistics as st,math,json,gzip,time,collections,traceback
from pathlib import Path
import t1091_r1_exporter as x
S=x.RUNS/'t1110_natural';O=S/'analysis'
def main(g):
    a=x.read(O/'CASES.json');p=x.read(O/'PREFIX.json')
    assert x.read(O/'INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
    names=sorted(x.read(S/'REGISTRATION.json')['cards'])
    refs=[O/'CASES.json',O/'INDEPENDENT.json',S/'cold/AUTH.json',O/'PREFIX.json',Path(__file__).resolve()]
    x.write(O/'TIMING_PLAN.json',dict(analysis='post hoc, no fit. All matched B0 and B4. Native control, translation, first <50 mm and min per person. No new simulation.',inputs={str(f.relative_to(x.ROOT)):x.sha(f) for f in refs},**x.identity(),**x.BASE))
    data={};p0=x.read(x.RUNS/'t1109_fork/analysis/CASES.json')
    for b in range(5):
        rows=[(p0[k],z) for k,z in a.items() if k.endswith('-B'+str(b))]
        ref=p['changes'][str(b)]
        for before in ['timeout','front','rear']:
            for after in ['timeout','front','rear']:
                assert sum(u['outcome']==before and v['outcome']==after for u,v in rows)==ref['changes'].get(before+'->'+after,0)
        assert [sum((u['safe'],v['safe'])==pair for u,v in rows) for pair in [(False,True),(True,False),(True,True)]]==[ref[k] for k in ['gain','loss','both_safe']]
    for i,n in enumerate(names):
        g.check()
        t={}
        for b in [0,4]:
            tag=f'{n}-B{b}'
            with gzip.open(S/'physical'/f'slot{i%16}'/tag/'ticks.jsonl.gz','rt') as f:t[b]=list(map(json.loads,f))
            assert a[tag]['first_below']==min([z['step'] for z in t[b] if any(v*1000<50 for v in z['gap'])],default=None)
            assert a[tag]['mins']==[1000*min(k['gap'][j] for k in t[b]) for j in [0,1]]
        assert t[0][:600]==t[4][:600]
        def first(k,part):return next((v['step'] for u,v in zip(t[0],t[4]) if u[k][part]!=v[k][part]),None)
        ctrl=first('ctrl',slice(None));pos=first('qpos',slice(0,2))
        v,w=[a[f'{n}-B{b}'] for b in [0,4]]
        z=w['first_below']
        def diff(tick):
            return dict(x_mm=1000*(t[4][tick-1]['qpos'][0]-t[0][tick-1]['qpos'][0]),
                y_mm=1000*(t[4][tick-1]['qpos'][1]-t[0][tick-1]['qpos'][1]),
                rear_advantage_mm=1000*(t[4][tick-1]['gap'][1]-t[0][tick-1]['gap'][1]))
        data[n]=dict(before=v['outcome'],after=w['outcome'],control=ctrl,position=pos,first=z,
              who=[i for i,d in enumerate(t[4][z-1]['gap']) if d<.05] if z else [],latency_ms=2*(z-600) if z else None,
              delayed_ms=2*(z-v['first_below']) if z and v['first_below'] else None,near=min(w['mins']),minima=w['mins'],
              change_at_loss=diff(z) if z and z<=len(t[0]) else None)
    saved=[r for r in data.values() if r['before']=='rear' and r['after']=='timeout']
    def tri(v):return [min(v),st.median(v),max(v)]
    out=dict(transitions=dict(collections.Counter(r['before']+'->'+r['after'] for r in data.values())),saved=len(saved),
       latency_ms=tri([r['latency_ms'] for r in saved]),delayed_ms=tri([r['delayed_ms'] for r in saved]),
       minimum_mm=tri([r['near'] for r in saved]),rear_first=sum(r['who']==[1] for r in saved),during_first_hold=sum(r['first']<=700 for r in saved),
       after_pose=sum(r['first']>r['position']>=r['control']==601 for r in saved),
       rear_advantage_mm=tri([r['change_at_loss']['rear_advantage_mm'] for r in saved]),
       x_displacement_mm=tri([r['change_at_loss']['x_mm'] for r in saved]))
    print(out)
    x.write(O/'TIMING.json',dict(summary=out,cases=data,resources=g.stats(),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked():main(x.Guard())
