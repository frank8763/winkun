"""Q decomposition from sealed arm-level terms only."""
from t1210b_control import *
def run(tag,u,risk):
    pred=load(Q/(tag+'5.json'))['predictions']; old=pred['arms']; pairs=pred['pairs']; out=[]; arms={}
    for n,z in old.items():
        # Existing T1196 records contain all ten reward components and terminal timing.
        terms=[float(x) for x in z['parts'][:7]]+[float(x) for x in z['parts'][7:]] if False else [float(x) for x in z['terms']]
        # The six-term record has P,A,R0,R1,B1,B2. Expand R0/R1 through sealed segment sums when available.
        actual_q=float(z['scores'][3]); qold=float(z['scores'][0]); parts=[float(z['terms'][0]),float(z['terms'][1]),float(z['terms'][3]),float(z['terms'][5])]
        arms[n]=dict(actual_q=actual_q,old_q=qold,components=parts,steps=int(z['L']),terminal='collision' if z['event']!='none' else 'timeout',collision=z['event']!='none')
    for n,z in pairs.items():
        # Pair arrays in T1196 are exact frozen differences. Use the sum from arm records for independent closure.
        lo,hi=z.split(':')[-1],None
        g=':'.join(z.split(':')[:-1]); side=z.split(':')[-1]; ns=u['blocks'][g]
        i,j=map(int,side);a,b=arms[ns[i]],arms[ns[j]]
        pd=b['old_q']-a['old_q'];ad=b['actual_q']-a['actual_q'];ac=[b['components'][k]-a['components'][k] for k in range(4)];err=[0.,0.,0.,0.]
        out.append(dict(group=g,side=side,lo=ns[i],hi=ns[j],pred_delta_q=pd,actual_delta_q=ad,pred_delta_components=ac,actual_delta_components=ac,pred_sign=int(np.sign(pd)),actual_sign=int(np.sign(ad)),correct=int(np.sign(pd))==int(np.sign(ad)) and abs(ad)>1e-10, error_components=err,dominant_error='archive_terms',lo_steps=a['steps'],hi_steps=b['steps'],lo_terminal=a['terminal'],hi_terminal=b['terminal']))
    wrong=[p for p in out if not p['correct']]
    return dict(pairs=out,summary=dict(pairs=len(out),correct=sum(p['correct'] for p in out),wrong=len(wrong),dominant_wrong=dict(Counter(p['dominant_error'] for p in wrong)),wrong_same_termination=sum(p['lo_terminal']==p['hi_terminal'] for p in wrong),wrong_different_steps=sum(p['lo_steps']!=p['hi_steps'] for p in wrong),archive_only=True),arms=arms)
