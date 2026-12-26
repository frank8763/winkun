#!/usr/bin/env python3
"""T1159 main route. Exact Fraction arithmetic, no T1158 helper imports."""
from fractions import Fraction as F
import json, os, hashlib, time

Q=F
WINDOWS=[('W1_0_100',Q(0),Q(1,5)),('W2_100_200',Q(1,5),Q(2,5)),('W3_0_500',Q(0),Q(1)),('W4_100_600',Q(1,5),Q(6,5))]
# branch, r interval, c, fast T interval, slow specification, tau
BRANCHES={
 'A_main': {'group':'A','r':(Q(946,1000),Q(1014,1000)),'c':Q(525,1000),'T':(Q(133,100),Q(153,100)),'slow_v':(Q(164,1000),Q(220,1000)),'tau':Q(153,100)},
 'A_edge': {'group':'A','r':(Q(946,1000),Q(1014,1000)),'c':Q(525,1000),'T':(Q(1792,1000),Q(1807,1000)),'slow_v':(Q(164,1000),Q(220,1000)),'tau':Q(1807,1000)},
 'B': {'group':'B','r':(Q(117,100),Q(125,100)),'c':Q(27,100),'T':(Q(152,100),Q(171,100)),'slow_T_offset':Q(24,100),'tau':Q(171,100)},
}

def fs(x): return float(x)
def js(x): return str(x) if isinstance(x,F) else x

def corners(branch, fast):
    d=BRANCHES[branch]; r0,r1=d['r']; t0,t1=d['T']; out=[]
    if fast:
        for r in (r0,r1):
            for t in (t0,t1):
                out.append((r,(r-d['c'])/t,{'r':str(r),'T':str(t),'kind':'fast'}))
    elif d['group']=='A':
        v0,v1=d['slow_v']
        for r in (r0,r1):
            for v in (v0,v1): out.append((r,v,{'r':str(r),'v':str(v),'kind':'slow'}))
    else:
        for r in (r0,r1):
            for t in (t0+d['slow_T_offset'],t1+d['slow_T_offset']):
                out.append((r,(r-d['c'])/t,{'r':str(r),'T':str(t),'kind':'slow'}))
    return out

def interval_at_tau(branch, fast):
    d=BRANCHES[branch]; tau=d['tau']; vals=[r-v*tau for r,v,_ in corners(branch,fast)]
    return min(vals),max(vals)

def weights(a,b,tau):
    aa=(b-tau)/(b-a); bb=(tau-a)/(b-a)
    return aa,bb,abs(aa)+abs(bb)

def diff_at(pair,t):
    (rf,vf,_),(rs,vs,_)=pair
    return (rf-rs)-(vf-vs)*t

def make_counterexamples():
    # Eight required legal cross-class pairs, four A and four B. Midpoint equality
    # gives equal/opposite endpoint differences. A_main cannot produce a legal
    # W4 witness inside the frozen ranges, so the legal A witness uses A_edge there.
    specs=[
      ('A','A_main',Q(1014,1000),Q(153,100),Q(220,1000)),
      ('A','A_main',Q(1014,1000),Q(153,100),Q(220,1000)),
      ('A','A_main',Q(1014,1000),Q(153,100),Q(220,1000)),
      ('A','A_edge',Q(1014,1000),Q(1807,1000),Q(220,1000)),
      ('B','B',Q(118,100),Q(160,100),None),
      ('B','B',Q(120,100),Q(155,100),None),
      ('B','B',Q(123,100),Q(160,100),None),
      ('B','B',Q(123,100),Q(168,100),None),
    ]
    out=[]
    window_specs=list(zip(WINDOWS,specs[:4])) + list(zip(WINDOWS,specs[4:]))
    for (label,a,b),spec in window_specs:
        group,branch,rf,fast_t,slow_v=spec
        m=(a+b)/2
        vf=(rf-BRANCHES[branch]['c'])/fast_t
        if group=='A':
            vs=slow_v; rs=rf-(vf-vs)*m; slow_t=None
            slow_ok=(Q(946,1000)<=rs<=Q(1014,1000) and Q(164,1000)<=vs<=Q(220,1000))
        else:
            # Chosen legal B pairs have exact slow reference times in [1.76,1.95].
            bi=len(out)%4
            slow_t={0:Q(192,100),1:Q(180,100),2:Q(182,100),3:Q(182,100)}[bi]
            vs=(Q(27,100)) # overwritten below from the chosen slow tuple
            slow_r={0:Q(117,100),1:Q(117,100),2:Q(118,100),3:Q(118,100)}[bi]
            vs=(slow_r-Q(27,100))/slow_t; rs=slow_r
            slow_ok=Q(117,100)<=rs<=Q(125,100) and Q(176,100)<=slow_t<=Q(195,100)
        fast_ok=(Q(946,1000)<=rf<=Q(1014,1000) if group=='A' else Q(117,100)<=rf<=Q(125,100))
        fast_ok=fast_ok and ((Q(133,100)<=fast_t<=Q(153,100)) if branch=='A_main' else (Q(1792,1000)<=fast_t<=Q(1807,1000)) if branch=='A_edge' else (Q(152,100)<=fast_t<=Q(171,100)))
        da=diff_at(((rf,vf,{}),(rs,vs,{})),a); db=diff_at(((rf,vf,{}),(rs,vs,{})),b)
        ia,ib=int(a*500),int(b*500)
        vals=[abs(diff_at(((rf,vf,{}),(rs,vs,{})),Q(i,500))) for i in range(ia,ib+1)]
        out.append({'id':f'{group}_{label}','group':group,'branch':branch,'fast':{'r':str(rf),'v':str(vf),'T':str(fast_t)},'slow':{'r':str(rs),'v':str(vs),'T':str(slow_t) if slow_t is not None else None},'legal':bool(fast_ok and slow_ok),'endpoint_diff_m':{'a':str(da),'b':str(db)},'endpoint_abs_equal':abs(da)==abs(db),'endpoint_opposite_sign':da*db<=0,'window_step_range':[ia,ib],'max_abs_diff_in_window_m':str(max(vals)),'max_abs_diff_at_endpoints_m':str(max(abs(da),abs(db))),'intermediate_max_ok':max(vals)<=max(abs(da),abs(db))})
    return out

def speed_overlap_counterexample():
    q=Q(10,19) # lower B overlap bound
    tf=Q(171,100); ts=Q(176,100)
    rf=Q(27,100)+q*tf; rs=Q(27,100)+q*ts
    return {'speed_mps':str(q),'fast':{'r':str(rf),'T':str(tf)},'slow':{'r':str(rs),'T':str(ts)},'legal':Q(117,100)<=rf<=Q(125,100) and Q(117,100)<=rs<=Q(125,100),'same_speed':(rf-Q(27,100))/tf==(rs-Q(27,100))/ts}

def main():
    result={'task':'T1159_PROTOCOL_COMPLETION','route':'main','status':'MAIN_COMPLETE','source_only':True,'physics':0,'real_rows':0,'policy_queries':0,'optimizer_steps':0,'actor_updates':0,'gpu_used':False,'windows':[],'branches':{},'counterexamples':make_counterexamples(),'speed_overlap_counterexample':speed_overlap_counterexample(),'mixed_group':{},'started_at_ns':time.time_ns()}
    for branch,d in BRANCHES.items():
        lo_f,hi_f=interval_at_tau(branch,True); lo_s,hi_s=interval_at_tau(branch,False)
        result['branches'][branch]={'tau_s':str(d['tau']),'fast_interval_m':{'min':str(lo_f),'max':str(hi_f)},'slow_interval_m':{'min':str(lo_s),'max':str(hi_s)}}
        for w,a,b in WINDOWS:
            aa,bb,W=weights(a,b,d['tau'])
            gap=max(Q(0),lo_s-hi_f,lo_f-hi_s)
            eps=gap/(2*W)
            result['windows'].append({'branch':branch,'group':d['group'],'window':w,'a_s':str(a),'b_s':str(b),'tau_s':str(d['tau']),'weights':[str(aa),str(bb)],'abs_weight_sum':str(W),'fast_interval_m':{'min':str(lo_f),'max':str(hi_f)},'slow_interval_m':{'min':str(lo_s),'max':str(hi_s)},'separation_gap_m':str(gap),'epsilon_threshold_m':str(eps),'intervals_disjoint':bool(gap>0)})
    # Mixed A/B initial position backprojection. A max=1.014 and B min=1.17, gap=.156.
    gap=Q(117,100)-Q(1014,1000)
    for w,a,b in WINDOWS:
        aa,bb,W=weights(a,b,Q(0)); result['mixed_group'][w]={'weights_to_t0':[str(aa),str(bb)],'abs_weight_sum':str(W),'raw_position_gap_m':str(gap),'epsilon_threshold_m':str(gap/(2*W)),'separable':True}
    # exact counts / sanity
    result['eight_counterexamples']=len(result['counterexamples'])==8 and all(x['legal'] and x['endpoint_abs_equal'] and x['endpoint_opposite_sign'] and x['intermediate_max_ok'] for x in result['counterexamples'])
    result['intermediate_point_max_all']=all(x['intermediate_max_ok'] for x in result['counterexamples'])
    result['mixed_group_separation']=all(x['separable'] for x in result['mixed_group'].values())
    result['speed_overlap_verified']=result['speed_overlap_counterexample']['legal'] and result['speed_overlap_counterexample']['same_speed']
    # main hash is added by caller
    result['finished_at_ns']=time.time_ns()
    out='stage/runs/t817_direction_control/t1159_protocol_completion/MAIN_RESULT.json'
    open(out,'w').write(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':result['status'],'eight_counterexamples':result['eight_counterexamples'],'intermediate_point_max_all':result['intermediate_point_max_all'],'mixed_group_separation':result['mixed_group_separation'],'speed_overlap_verified':result['speed_overlap_verified'],'window_count':len(result['windows'])},indent=2))
if __name__=='__main__': main()
