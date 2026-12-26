"""Independent byte-level input contract audit for T1205-R1. No labels or fitting."""
from t1205_r1c_io import *
from t1091_r1_cold import check_units
import re

def independent_causal(key_name, path, lo, hi):
    seq=[]
    with path.open('rb') as fp:
        next(fp)
        for k in range(1,7):
            line=next(fp)
            def val(tag, pattern):
                found=re.findall(b'"'+tag+b'":('+pattern+b')', line)
                assert len(found)==1, tag
                return json.loads(found[0])
            assert val(b'k', b'[0-9]+')==k
            frame=line.split(b'"packet":',1)[1].split(b'"query":',1)[0]
            assert int(re.findall(rb'"step":([0-9]+)', frame)[-1])==100*k
            assert abs(float(re.findall(rb'"time":([0-9.eE+-]+)', frame)[-1])-.2*k)<1e-10
            seq.append(val(b'packet',rb'\[[^\]]+\]'))
        action=val(b'a',rb'\[[^\]]+\]')
        key=[val(t,b'"[a-f0-9]{64}"') for t in (b'observation_hash',b'action_hash')]
    assert key==[digest(seq),digest(action)]
    h=np.asarray(seq); a=np.asarray(action)
    assert h.shape==(6,120) and a.shape==(2,)
    assert np.isfinite(h).all() and (h>=lo).all() and (h<=hi).all()
    assert np.isfinite(a).all() and max(map(abs,a))<=1
    return [key_name,key,a.tolist(),float(h[:,53].mean()),float(h[:,55].mean())]

def audit():
    role=os.environ['STAGE_ROLE']; out=start(role)
    reg=load(out/'REGISTRATION.json'); src=reg['source']
    fit_keys=sorted(src['files']['fit']); grid_keys=sorted(src['files']['grid'])
    bounds=check_units(load(R/'t1097_returns/FIELD_UNIT_MAP.json'))
    rows=[]
    for j,n in enumerate(fit_keys):
        if j%80==0: health()
        p=ROOT/src['files']['fit'][n]
        row=independent_causal(n,p,bounds[0],bounds[1])
        rows.append(row)
    contract=load(out/'COLD_BASE_CONTRACT.json')
    assert len(rows)==648 and len(set(x[0] for x in rows))==648
    assert digest(rows)==contract['fit_rows_digest']
    assert contract['fit_count']==648 and contract['grid_count']==572
    findings=load(R/'t1184_wheel_constraint/COLD6.json')
    verify(findings['arrays'])
    cold=np.load(R/'t1184_wheel_constraint/COLD6.npy',allow_pickle=False)
    assert cold.shape==(572,301,13) and cold.dtype==np.float64
    assert sha(R/'t1184_wheel_constraint/COLD6.npy')==contract['grid_array_sha']
    assert sorted(findings['findings'])==grid_keys
    put(out/(role+'_AUDIT.json'),dict(fit_count=len(rows),grid_count=len(grid_keys),
        fit_rows_digest=digest(rows),grid_array_sha=sha(R/'t1184_wheel_constraint/COLD6.npy'),
        labels_read=False,independent_match=True))
    finish(out,role,'INDEPENDENT_INPUT_AUDIT_PASS',fit_count=648,grid_count=572,
           independent_match=True,labels_read=False,
           audit_sha=sha(out/(role+'_AUDIT.json')))
if __name__=='__main__': audit()
