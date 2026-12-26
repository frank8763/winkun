"""Archive-only labels, after frozen VIEW."""
from t1210b_control import *
def run(src,tag,u,x):
    # Read only DONE and the pre-sealed trajectory summaries, never re-integrate.
    names=u['order'];rows=[];cmap=defaultdict(list)
    for n,path,part in source_names(src):
        if n not in names:continue
        d=load(ROOT/path.replace('decisions.jsonl','DONE.json'))
        # DONE rows are the archive's previously sealed 100-step summaries.
        rr=d['rows']; r=next(z for z in rr if z['k']==6)
        hs=r['horizons']; h=hs[2]
        role=h['cause'] or 'none'; full=bool(h['full']); y=h['y']
        obs=load(HEAD/'INDEPENDENT.json')['findings']['pred'][n+':6']
        # Current input's sixth decision is frozen. T1210's question is the fifth decision.
        rows.append(dict(name=n,k=6,part=part,pred_cls=int(obs[5]),pred_prob=[float(v) for v in obs[3]],
            actual_role=role,y_collision=y,full_window=full,censoring_reason=h['censored'],observed_steps=h['n'],
            collision_step=h['hit_step'],first_below_steps=h['first_below_steps'],terminal_status=r['r1']['terminal_status']))
        cmap[(n,6)].append(rows[-1])
    # Grid fifth decision is already sealed by T1169 and may be used for the first-report tally.
    for n in sorted(u['forecast']):
        d=load(ROOT/src['files']['grid'][n].replace('decisions.jsonl','DONE.json')); r=next(z for z in d['rows'] if z['k']==5); h=r['horizons'][2]; obs=load(HEAD/'INDEPENDENT.json')['findings']['pred'][n+':5']
        rows.append(dict(name=n,k=5,part='grid',pred_cls=int(obs[5]),pred_prob=[float(v) for v in obs[3]],actual_role=h['cause'] or 'none',y_collision=h['y'],full_window=bool(h['full']),censoring_reason=h['censored'],observed_steps=h['n'],collision_step=h['hit_step'],first_below_steps=h['first_below_steps'],terminal_status=r['r1']['terminal_status']))
    known=[r for r in rows if r['y_collision'] is not None]; rear=[r for r in known if r['actual_role']=='rear']; cls=defaultdict(list)
    for r in rows: cls[(r['k'],r['name'])].append(r['actual_role'])
    conflicts=[dict(key=list(k),labels=sorted(set(v))) for k,v in cls.items() if len(set(v))>1 and all(z!='none' for z in v)]
    s=dict(total=len(rows),k5=sum(r['k']==5 for r in rows),k6=sum(r['k']==6 for r in rows),known=len(known),full=sum(r['full_window'] for r in rows),censored=sum(r['y_collision'] is None for r in rows),collisions=sum(r['y_collision']==1 for r in rows),rear_known=len(rear),rear_role_correct=sum(r['pred_cls']==2 for r in rear),known_role_correct=sum({0:'none',1:'front',2:'rear'}.get(r['pred_cls'],'other')==r['actual_role'] for r in known),conflict_classes=len(conflicts),conflicts=conflicts,role_counts=dict(Counter(r['actual_role'] for r in known)),censor_counts=dict(Counter(r['censoring_reason'] for r in rows if r['censoring_reason'])) ,training_authorized=False)
    return dict(rows=rows,summary=s,source='DONE_archives_only')
