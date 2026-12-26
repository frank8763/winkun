"""Cross-directory verification for unexecuted scoring stages only."""
from t1195_sources import *
ORIG=R/'t1195_heading_collision'
def labels(out,role):
    gate=load(out/'CHECK.json')
    assert gate['status']=='ALL_PREDICTIONS_LOCKED' and not gate['labels_read']
    if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
    else:assert role=='MAIN' and (out/'INDEPENDENT.json').exists()
    for k,h in gate['snapshot'].items():assert sha(ROOT/k)==h
    f=load(ORIG/'COLD5.json' if role=='INDEPENDENT' else out/'MAIN_COLUMN.json')
    assert not f['labels_read'] and f['wall_ns']<gate['wall_ns']<load(out/(role+'_START.json'))['wall_ns']
    # Outcome-bearing documents are loaded only below this line.
    a,b,c=[load(p/(role+'.json'))['findings'] for p in (PARENT,WHEEL,ALT)]
    return f['predictions'],gate['blocks'],a,b,c
