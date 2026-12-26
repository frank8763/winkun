"""Independent comparison and gate report. No labels, no re-fitting."""
from t1201_io import *
import numpy as np

def run():
    out=start('RESULT')
    cold=load(out/'INDEPENDENT.json'); main=load(out/'MAIN.json')
    assert set(cold['findings'])==set(main['findings']) and len(cold['findings'])==4266
    errs=[]; support=[]; rows={}
    for key in sorted(cold['findings']):
        a=cold['findings'][key]; b=main['findings'][key]
        assert a['source']==b['source'] and a['support']==b['support']
        e=float(np.max(np.abs(np.asarray(a['metric'])-np.asarray(b['metric']))))
        errs.append(e); support.append(a['support'])
        rows[key]=dict(max_error=e,metric=a['metric'],support=a['support'])
    assert max(errs)<=1e-9
    assert max(support)<=.059487946491457305
    output(out,'RESULT',rows,dict(max_error=max(errs),rows=len(rows),support_max=max(support),labels_decoded=0,optimizer_steps=0,actor_gate='NO-GO'))
if __name__=='__main__': run()
