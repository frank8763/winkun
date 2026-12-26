"""Precommit joint diagnostic, pinned to an unopened holdout and frozen outputs."""
from t1162_control import R,E,D,S,ROOT,load,rel,sha,launch,verify
P=D/'T1163_JOINT_GAPS_PROTOCOL.md'
PRIOR='e464470fd88abb1ef85846472694d0293730b0bd8c283486727c8fd415269bd9'

def freeze():
    assert sha(P)=='2be01b5afbd2534a5701f22661574a5a75d4ea75f33afb7a1dc385f01b921fee'
    pins={}
    def bind(f,h=None):
        value=sha(f)
        assert h is None or h==value,f
        assert pins.setdefault(rel(f),value)==value
    def read_ledger(f):
        return {line[66:]:line[:64] for line in f.read_text().splitlines()}
    old=R/'t1162_branch_boundary'
    mask=R/'t1148_rank'
    risk=R/'t1098_readout'
    bind(old/'RECEIPT.sha256','7abe21cbf1967bf6913e3d2fbf17655ec2febb3fc8087fc83f68a6e3165dbec1')
    bind(mask/'RECEIPT.sha256','f5749db79960066f9205f3f7947be40e23e5a045e89c1ab9e3c5813df90bbb47')
    for folder in (old,mask):
        for f,v in read_ledger(folder/'RECEIPT.sha256').items():bind(ROOT/f,v)
    for f,v in read_ledger(old/'SHA256.txt').items():bind(ROOT/f,v)
    assert load(old/'LOCAL_READBACK.json')['status_after']==PRIOR
    assert load(old/'RESULT.json')['status']=='PASS_12_OF_12_REVISED_MATH_ONLY'
    bind(risk/'SHA256.txt','923f9ce5c2ed4f1150f2255cd2db5fdc04d267575c2c50cd3b53b14c637d3e04')
    a=read_ledger(risk/'SHA256.txt')
    b=read_ledger(mask/'SHA256.txt')
    for f in [risk/k for k in ('preflight/manifest.jsonl','preflight/support_contract.json','score/PREDICTIONS.json',
            'score/RESULT.json','preflight/INDEPENDENT.json','preflight/label_contract.json','INDEPENDENT.json')]+[
            R/'t1097_returns/split_manifest.json',E/'t1098_score.py',E/'t1098_fit.py',E/'t1095_gate_v2.py',
            E/'t1097_returns.py',E/'t1091_r1_exporter.py']:
        bind(f,a[rel(f)])
    for f in [R/'t1099_value_r2/dev.json',mask/'MASKS.json',mask/'INDEPENDENT.json',
              R/'t1119_action_error_audit/recovery/INDEPENDENT_RECHECK.json']:
        bind(f,b[rel(f)])
    for s in ('T1091_UNCERTAINTY_SAFE_ACTOR_PROTOCOL','T1140_REAR_REPORT','T1145_HAZARD_REPORT',
              'T1147_RETURN_DURATION_REPORT','T1091_MIN_REV1_PROTOCOL','T1113_ACTOR_DECISION','T1097_RETURNS_PROTOCOL','T1098_READOUT_PROTOCOL',
              'T1099_INTERACTION_PROTOCOL','T1099_R2','T1148_RANK_PROTOCOL','T1148_RANK_REPORT','T1155_INCIDENT_REPORT'):
        bind(D/(s+'.md'))
    bind(E/'t1163_register.py')
    assert load(mask/'INDEPENDENT.json')['full_comparison'] and load(risk/'INDEPENDENT.json')['status']=='PASS_RECOMPUTATION'
    assert load(R/'t1119_action_error_audit/recovery/INDEPENDENT_RECHECK.json')['pairs']['models']['split']['ok']==884
    ids=set(map(tuple,load(old/'REGISTRATION.json')['retired']))
    for f in [*old.glob('*.json'),risk/'INDEPENDENT.json',mask/'INDEPENDENT.json']:
        obj=load(f)
        if obj.get('ticks'):ids.add((obj['pid'],obj['ticks']))
    return pins,ids,dict(prior_task='T1162',radius=0.0618029965255788,
        split='T1091-R1-layout-split-v1',use=['TRAIN reference only','exposed DEVELOPMENT diagnosis only'],
        calibration='no sample access',raw_rollouts=0,new_models=0)

if __name__=='__main__':
    launch('T1163','t1163_joint_gaps',P,PRIOR,freeze,
        [('INDEPENDENT','t1163_cold.py'),('MAIN','t1163_joint.py'),('RESULT','t1163_compare.py')],
        dict(risk_threshold=.5,position_mm=50,grid=[256,512],conditional_grid=[8,22],
             read_rows_per_route=[2214,837],known=595,full=262,censored=242,correct_target=924,
             q_pairs=972,q_policy='T1099-R2 split',tol=1e-9,order_states_max=55296))
