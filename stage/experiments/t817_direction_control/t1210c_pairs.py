"""Paired Q accounting from sealed T1196 arm records and frozen Q components."""
from t1210c_archive import *
def run(tag,u,risk):
    old=load(Q/('INDEPENDENT.json' if tag=='COLD' else 'MAIN.json'))['findings']; arms=old['arms']; ptab=old['pairs']; blocks=u['blocks']; out=[]
    for g,ns in sorted(blocks.items()):
        for i,j in itertools.combinations(range(4),2):
            lo,hi=ns[i],ns[j]; a,b=arms[lo],arms[hi]
            # T1196 sealed records give true component differences and predicted Q differences.
            pred=float(ptab[g+':'+str(i)+str(j)]['q'][3]); actual=float(b['G']-a['G'])
            ac=[float(b['truth'][k]-a['truth'][k]) for k in range(4)]
            err=[float(ptab[g+':'+str(i)+str(j)]['q'][k]-ac[k]) for k in range(4)]
            ps=0 if abs(pred)<=1e-10 else (1 if pred>0 else -1); ts=0 if abs(actual)<=1e-10 else (1 if actual>0 else -1)
            out.append(dict(group=g,side=f'{i}{j}',lo=lo,hi=hi,pred_delta_q=pred,actual_delta_q=actual,pred_sign=ps,actual_sign=ts,correct=ps==ts and ts!=0,error_components=err,dominant_error=['progress','heading','remainder','collision'][max(range(4),key=lambda k:abs(err[k]))],lo_steps=a['L'],hi_steps=b['L'],lo_terminal=a['event'],hi_terminal=b['event']))
    wrong=[z for z in out if not z['correct']]
    return dict(pairs=out,summary=dict(pairs=len(out),correct=sum(z['correct'] for z in out),wrong=len(wrong),dominant_wrong=dict(Counter(z['dominant_error'] for z in wrong)),wrong_same_termination=sum(z['lo_terminal']==z['hi_terminal'] for z in wrong),wrong_different_steps=sum(z['lo_steps']!=z['hi_steps'] for z in wrong),archive_only=True,source_scope='T1196 sealed arms/pairs'))
