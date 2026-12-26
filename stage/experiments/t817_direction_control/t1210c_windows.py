"""Independent archive windows from DONE horizon summaries only."""
from t1210c_archive import *
def run(src,tag,u,x):
    names=[n for n in u['order'] if n.split('-V')[0] in set(src['family_fold'])]
    pred=load(A/('INDEPENDENT.json' if tag=='COLD' else 'MAIN.json'))['findings']['pred']
    rows=[]
    # Each DONE row was sealed by the previous physical audit. We only read summary objects.
    for n,p,part in [(n,ROOT/src['files']['grid'][n], 'grid') for n in sorted(src['files']['grid'])]:
        done=load(ROOT/p.replace('decisions.jsonl','DONE.json'))
        rr=next(z for z in done['rows'] if z['k']==6); h=rr['horizons'][2]; z=pred[n+':6']
        rows.append(dict(name=n,k=6,role=h['cause'] or 'none',y=h['y'],full=h['full'],censor=h['censored'],n=h['n'],first=h['first_below_steps'],hit=h['hit_step'],pred=int(z[5]),terminal=rr['r1']['terminal_status']))
    # The 648 source has no T1167 grid copy, so risk archiving is limited to the documented 572-arm frozen transfer.
    known=[r for r in rows if r['y'] is not None]; rear=[r for r in known if r['role']=='rear']
    classes=defaultdict(list)
    for r in rows:classes[r['name']].append(r['role'])
    conflicts=[k for k,v in classes.items() if len(set(v))>1]
    s=dict(total=len(rows),complete=sum(r['full'] for r in rows),censored=sum(r['y'] is None for r in rows),collisions=sum(r['y']==1 for r in rows),rear=sum(r['role']=='rear' for r in rows),rear_pred=sum(r['role']=='rear' and r['pred']==2 for r in rows),conflict_classes=len(conflicts),roles=dict(Counter(r['role'] for r in known)),source_scope='572 grid archive only',training_authorized=False)
    return dict(rows=rows,summary=s,archive_only=True)
