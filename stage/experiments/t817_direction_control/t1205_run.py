"""Bounded input-only contract audit. It never reads labels or fits a model."""
from t1205_io import *
def audit():
    role=os.environ['STAGE_ROLE']; out=start(role)
    src=load(out/'REGISTRATION.json')['source']
    fit_keys=sorted(src['files']['fit']); grid_keys=sorted(src['files']['grid'])
    lo,hi=load(R/'t1097_returns/FIELD_UNIT_MAP.json')['entries'][0],None
    # Use the authoritative unit checker without reading any outcome fields.
    from t1091_r1_cold import check_units
    bounds=check_units(load(R/'t1097_returns/FIELD_UNIT_MAP.json'))
    rows=[];hashes=set()
    for j,n in enumerate(fit_keys):
        if j%80==0:health()
        p=ROOT/src['files']['fit'][n]
        h,a,key=causal(p,bounds[0],bounds[1])
        assert n not in hashes; hashes.add(n)
        rows.append([n,key,a.tolist(),float(h[:,53].mean()),float(h[:,55].mean())])
    assert len(rows)==648 and len(hashes)==648
    # Frozen grid predictions are checked by shape and digest only. No trajectory ticks are read.
    findings=load(grid/'COLD6.json'); verify(findings['arrays'])
    cold=np.load(grid/'COLD6.npy',allow_pickle=False)
    assert cold.shape==(572,301,13) and cold.dtype==np.float64
    assert sorted(findings['findings'])==grid_keys
    outdata=dict(fit_rows=rows,fit_count=len(rows),grid_count=len(grid_keys),
                 grid_array_sha=sha(grid/'COLD6.npy'),grid_shape=list(cold.shape),
                 labels_read=False,optimizer_steps=0,actor_updates=0,
                 physical_steps=0,policy_queries=0)
    put(out/(role+'_CONTRACT.json'),outdata)
    finish(out,role,'INPUT_CONTRACT_AUDIT',fit_count=648,grid_count=572,
           rows_sha=sha(out/(role+'_CONTRACT.json')),labels_read=False,
           physics=0,policy_queries=0,optimizer_steps=0,actor_updates=0)
if __name__=='__main__':audit()
