"""Independent attribution from finite rectangle edges and subset weights."""
import math,json,time,traceback,gzip,statistics as st
import numpy as np
import t1091_r1_exporter as x
O=x.RUNS/'t1126_prefix';H=x.RUNS/'t1124_two'
def edge_gap(p,q,r):
    corners=[complex(a,b) for a,b in [(430,270),(-430,270),(-430,-270),(430,-270)]]
    w=complex(p,q)
    def nearest(s,e):
        v=e-s
        k=max(0,min(1,((w-s)/v).real))
        return abs(w-s-k*v)
    d=min(nearest(a,b) for a,b in zip(corners,corners[1:]+corners[:1]))
    return (-d if abs(p)<430 and abs(q)<270 else d)-r
def run(g):
    a=x.read(O/'ATTR_PLAN.json');r=x.read(O/'ATTR.json')
    for p,h in a['pins'].items():
        g.check();assert x.sha(x.ROOT/p)==h
    assert r['array_sha']==x.sha(O/'ATTR_ARRAYS.npz')
    with np.load(O/'ATTR_ARRAYS.npz',allow_pickle=False) as f:sub=f['subsets'];arr=f['columns']
    assert sub.shape==arr.shape==(1520,8)
    err=0.;times=rows=0;ids=[];resid=[];groups={0:[],1:[]}
    def close(u,v):
        nonlocal err
        assert len(u)==len(v)
        for left,right in zip(u,v):
            assert abs(left-right)<1e-8,(left,right)
            err=max(err,abs(left-right))
    cards=x.read(H/'REGISTRATION.json')['cards'];parent=x.read(H/'analysis/CASES.json')
    current=x.read(O/'CASES.json')
    for idx,n in enumerate(sorted(cards)):
        if parent[n]['B0']['hit']!=1:continue
        g.check();card=cards[n]
        assert card['mirror']==int(card['velocity'][1][1]<0)
        src=H/'physical'/('slot%d'%(idx%16))/(n+'-B0')/'ticks.jsonl.gz'
        assert src==x.ROOT/a['chosen'][n]
        with gzip.open(src,'rt') as stream:log=[json.loads(v) for v in stream]
        rows+=len(log)
        with np.load(O/(n+'.npz'),allow_pickle=False) as f:pose=f['pose'];L=f['gap_L_mm'];old=f['gap_H_mm']
        for start,tag,who in [(750,'early',1),(1275,'late',0)]:
            if len(pose)<start+75:
                assert tag=='late' and card['group']=='narrow'
                continue
            if tag=='late':groups[card['mirror']].append(n)
            ids.append([n,tag,start]);vals=[]
            for j in range(start,start+76):
                g.check()
                q=log[j-1]['qpos']
                w,b,c,d=q[3:7]
                ex=complex(w*w+b*b-c*c-d*d,2*(b*c+w*d))
                ex=ex/abs(ex)
                point=complex(*card['origin'][who])+complex(*card['velocity'][who])*j/500
                local=(point-complex(*q[:2]))*1000/ex
                dx,dy,angle=pose[j-1,:3]
                rot=complex(math.cos(math.radians(angle)),math.sin(math.radians(angle)))
                values=[]
                for s in range(8):
                    delta=complex(dx if s&1 else 0,dy if s&2 else 0)
                    z=(local-delta)/(rot if s&4 else 1)
                    values.append(edge_gap(z.real,z.imag,1000*card['radius'][who]))
                close(values,sub[times])
                contributions=[]
                for mask in [1,2,4]:
                    contributions.append(math.fsum((values[s+mask]-values[s])*(1/6 if s.bit_count()==1 else 1/3) for s in range(8) if not s&mask))
                box=values[-1]-values[0]
                h=log[j-1]['gap'][who]*1000;l=float(L[j-1,who])
                assert abs(h-old[j-1,who])<1e-8 and abs(box-sum(contributions))<1e-8
                z=[l,h,*contributions,box,l-h,l-h-box]
                close(z,arr[times]);resid.append(abs(z[-1]));vals.append(z);times+=1
            row=r['cases'][n][tag];loc=min(range(76),key=lambda k:vals[k][0])
            assert row['min_step']==start+loc
            close(row['at_min'],vals[loc]);close(row['mean'],[st.mean(v) for v in zip(*vals)])
    assert ids==r['order'] and times==r['times']==1520 and rows==r['raw_rows']==25200
    close([st.median(resid),max(resid)],r['residual_abs_mm'])
    for side,keys in groups.items():
        v=r['groups'][str(side)]
        assert keys==v['names'] and len(keys)==3
        close([st.median(t) for t in zip(*(r['cases'][n]['early']['at_min'] for n in keys))],v['early_medians'])
        for label,k in [('steps','n'),('inside','inside'),('outside','outside'),('unresolved','undecided'),('inside_but_unsafe','inside_but_actual_unsafe'),('outside_but_safe','outside_but_actual_safe')]:
            assert v[label]==sum(current[n]['projection'][k] for n in keys)
    x.write(O/'ATTR_INDEPENDENT.json',dict(status='PASS_EDGE_RECOMPUTATION',times=times,max_abs_error_mm=err,subsets=times*8,
       rows=rows,result_sha=x.sha(O/'ATTR.json'),physics=0,static=0,resources=g.stats(),**x.identity(),**x.BASE))
    print('checked',err,times)
if __name__=='__main__':
    with x.locked():
        try:
            x.write(O/'ATTR_AUDIT_START.json',x.identity())
            run(x.Guard())
        except BaseException:
            x.write(O/f'ATTR_AUDIT_FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
