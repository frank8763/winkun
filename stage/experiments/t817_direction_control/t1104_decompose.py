"""Paired decomposition of recorded rewards. One pass over existing evidence."""
import numpy as np,gzip,json,time,sys,traceback,itertools,collections,math
from pathlib import Path
import t1091_r1_exporter as x
from t1098_fit import Device
O=x.RUNS/'t1104_decompose'
sources=[x.RUNS/'t1100_timing',x.RUNS/'t1102_coordination']
def geom(c):
    y,u=np.array(c['origin'])[:2],np.array(c['velocity'])[:2]
    step=round((y[0,1]-y[1,1])/(u[1,1]-u[0,1])/.002)
    assert 0<step<1800
    pts=y+step*.002*u
    return step,pts,1000*(np.linalg.norm(pts[0]-pts[1])*.5-.65)
def summarize(pairs):
    if not pairs:return {'n':0}
    z=np.array([r['delta'] for r in pairs]);pref=np.array([r['common'] for r in pairs]);tail=np.array([r['suffix'] for r in pairs])
    total=z.sum(1)
    def counts(v):return [int(sum(v>1e-10)),int(sum(abs(v)<=1e-10)),int(sum(v< -1e-10))]
    return dict(n=len(z),families=len({r['name'][:-3] for r in pairs}),starts=len({r['name'] for r in pairs}),
                actual=counts(total),no_proximity=counts(total-z[:,6]),no_tail_proximity=counts(total-tail[:,6]),
                common=counts(pref.sum(1)),omit_collision=counts(total-z[:,5]),
                mean_delta=z.mean(0).tolist(),mean_common=pref.mean(0).tolist(),mean_suffix=tail.mean(0).tolist(),
                median_delta=float(np.median(total)),mean=float(total.mean()),mean_suffix_steps=float(np.mean([r['extra'] for r in pairs])))
def main(g):
    O.mkdir()
    files=[Path(__file__).resolve(),x.DOC/'T1104_REWARD_PROTOCOL.md',x.V7/'phase10_stage1a_dense_env.py',x.HERE/'t1098_fit.py']
    for s in sources:files.extend([s/'REGISTRATION.json',s/'cold/RESULT.json',s/'cold/AUTH.json'])
    x.write(O/'REGISTRATION.json',dict(inputs={str(f.relative_to(x.ROOT)):x.sha(f) for f in files},**x.identity(),**x.BASE))
    dev=Device(g);pairs={};geometry={};err=0.;unique=0
    for src in sources:
        assert x.read(src/'cold/RESULT.json')['status']=='PASS'
        reg=x.read(src/'REGISTRATION.json')
        pins=x.read(src/'cold/AUTH.json')['pins']
        groups=({'one_early':[1,2,3,4],'one_late':[5,6,7,8],'five_early':[9,10,11],'five_late':[12,13,14]} if src==sources[0]
                else {str(2+j):list(range(4*j+1,4*j+5)) for j in range(3)})
        for n,name in enumerate(sorted(reg['cards'])):
            dev.check()
            c=reg['cards'][name];tick,pts,upper=geom(c)
            root=src/'physical'/f'slot{n%16}'
            series=[];labels=[];lens=[]
            for b in range(1+max(max(v) for v in groups.values())):
                dev.check()
                ep=root/f'{name}-B{b}'
                file=ep/'ticks.jsonl.gz'
                assert x.sha(file)==pins[str(file.relative_to(x.ROOT))]
                with gzip.open(file,'rt') as fp:t=[json.loads(line) for line in itertools.islice(fp,400,None)]
                a=np.array([z['terms'] for z in t])
                assert np.max(abs(a.sum(1)-[z['reward'] for z in t]))<1e-9
                end=t[-1]['contact']
                label='none' if not end else 'rear' if end==['real_circle_obs_1'] else 'front'
                assert (label=='none')==(len(t)==1400 and t[-1]['status']=='timeout')
                if label=='none':assert t[-1]['step']==1800
                if b==0:
                    if src==sources[0]:geometry[name]=dict(group=c['group'],upper_mm=upper,tick=tick,control=x.digest(t))
                    else:assert geometry[name]['control']==x.digest(t)
                lens.append(len(t));labels.append(label);series.append(a)
                unique+=1
            data=dev.tensor(np.stack([np.pad(a,((0,1400-len(a)),(0,0))) for a in series]))
            sums=data.cumsum(1).cpu().numpy()
            for key,branches in groups.items():
                block=pairs.setdefault(key,[])
                for i,j in itertools.combinations(branches,2):
                    if (labels[i]=='none')==(labels[j]=='none'):continue
                    if labels[i]=='none':i,j=j,i
                    stop=lens[i]
                    shared=sums[i,-1]-sums[j,stop-1]
                    delta=sums[i,-1]-sums[j,-1]
                    suffix=sums[j,stop-1]-sums[j,-1]
                    err=max(err,float(np.max(abs(shared+suffix-delta))))
                    assert abs(delta[5]+12)<1e-10
                    block.append(dict(name=name,hit=labels[i],arms=[i,j],extra=1400-stop,delta=delta.tolist(),common=shared.tolist(),suffix=suffix.tolist()))
    assert unique==1344 and err<1e-9
    x.write(O/'PAIRS.json',pairs)
    x.write(O/'RESULT.json',dict(groups={k:{who:summarize([r for r in v if who=='both' or r['hit']==who]) for who in ['both','front','rear']} for k,v in pairs.items()},
       geometry=geometry,terms=reg['reward_terms'],resources=dev.summary(),max_residual=err,episodes=unique,**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked():
        try:main(x.Guard())
        except Exception:
            if O.exists():x.write(O/f'FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc()))
            raise
