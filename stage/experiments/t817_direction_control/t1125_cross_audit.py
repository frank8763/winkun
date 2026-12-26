"""Independent forward reachable-set audit without pairwise slope formulas."""
import json,math,traceback,time
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1125_shift'
def check(g):
    a=x.read(O/'CROSS_PLAN.json')
    for k,digest in a['pins'].items():assert x.sha(x.ROOT/k)==digest
    out=x.read(O/'CROSS.json')
    assert out['plan']==x.sha(O/'CROSS_PLAN.json')
    reg=x.read(O/'REGISTRATION.json')['selected']
    samples={};cohorts={};maxerr=0.;rates={}
    for n,case in reg.items():
        g.check()
        tags=['front'] if case['group']=='front' else [case['width'],['slow','fast'][case['speed']]]
        with np.load(O/(n+'.npz'),allow_pickle=False) as data:
            tt=data['step'].tolist();rows=data['bounds_m'].tolist()
            assert all(data['valid'].tolist())
        if 'wide' in tags:
            for j,b in zip(tt,rows):samples.setdefault(j,{})[n]=b
        for tag in tags:
            cohorts.setdefault(tag,[]).append((tt,rows,tt[-1]==case['meeting']+300))
    for tag,data in cohorts.items():
        v=out['groups'][tag]
        assert v['n']==len(data) and v['complete']==sum(z for _,_,z in data) and v['steps']==sum(len(t) for t,_,_ in data)
        for k in ('forward','signed'):
            stat=v['by_mode'][k];cnt=[0,0,0,0];firsts=[];passed=common=0
            for tt,raw,_ in data:
                floor=0. if k=='forward' else -math.inf
                mi=floor;ma=math.inf;good=True;first=None
                for tick,(a0,b0,c,d) in zip(tt,raw):
                    if b0<max(a0,floor):
                        cnt[0]+=1
                        if first==None:first=tick
                    elif d>=max(c,floor):cnt[1]+=1
                    else:cnt[2]+=1
                    mi=max(mi,c);ma=min(ma,d);good=good and max(floor,c)<=d
                if first!=None:firsts.append(first)
                passed+=good;common+=mi<=ma
            assert stat==dict(counts=cnt,first_impossible_steps=sorted(firsts),impossible=len(firsts),feasible=passed,constant_feasible=common)
    for tag,size in [('overlap',6),('union',1)]:
        ts=sorted(t for t,s in samples.items() if len(s)>=size)
        z=out[tag];rates[tag]={}
        assert [ts[0],ts[-1],len(ts)]==[z['first'],z['last'],z['n']]
        for label,j in [('necessary',0),('sufficient',2)]:
            ref=z[label]
            limits=[(t,max([0.]+[v[j] for v in samples[t].values()]),min(v[j+1] for v in samples[t].values())) for t in ts]
            l=max(a for _,a,b in limits);h=min(b for _,a,b in limits)
            assert [l,h]==ref['constant'] and abs(l-h-ref['constant_deficit_m'])<1e-12
            for name,shift,target in [('lower_witness',j,l),('upper_witness',j+1,h)]:
                n,t=ref[name]
                assert samples[t][n][shift]==target and t in ts
            assert ref['pointwise_empty']==sum(a>b for _,a,b in limits)
            assert abs(min(b-a for _,a,b in limits)-ref['min_width_m'])<1e-12
            if ref['pointwise_empty']:
                assert ref['rate']==None
                continue
            rates[tag][label]={}
            for start in [400,600]:
                def admits(rate,mode):
                    L=U=0.;old=start
                    for t,a,b in limits:
                        movement=(t-old)*rate/500
                        L=a if mode=='up' else max(a,L-movement)
                        U=b if mode=='down' else min(b,U+movement)
                        if L>U:return False
                        old=t
                    return True
                vals={}
                for mode in ('up','down','peak'):
                    g.check()
                    lo=0.;hi=10.
                    assert admits(hi,mode)
                    for _ in range(55):
                        mid=(lo+hi)*.5
                        if admits(mid,mode):hi=mid
                        else:lo=mid
                    target=ref['rate'][str(start)][mode]
                    if mode!='peak':
                        left,right=target['from_step'],target['to_step']
                        v={t:(l,u) for t,l,u in limits};v[start]=(0.,0.)
                        delta=v[right][0]-v[left][1] if mode=='up' else v[left][0]-v[right][1]
                        assert abs(max(0,delta)*500/(right-left)-target['mps'])<1e-10
                        target=target['mps']
                    maxerr=max(maxerr,abs(hi-target))
                    vals[mode]=hi
                rates[tag][label][str(start)]=vals
    assert maxerr<1e-8
    x.write(O/'CROSS_INDEPENDENT.json',dict(status='PASS_FORWARD_REACHABILITY',source_sha=x.sha(O/'CROSS.json'),rates=rates,
       max_error_mps=maxerr,physics=0,static=0,resources=g.stats(),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked():
        try:
            x.write(O/'CROSS_AUDIT_START.json',x.identity())
            check(x.Guard())
        except BaseException:
            x.write(O/f'CROSS_AUDIT_FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
