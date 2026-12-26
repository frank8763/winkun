import t1178_control as ctl
from t1178_control import *
S0='85eb25e02f610aaa343811e9c7300c072f831d5c85eed8be3593e5fb727ed8b9'
P=D/'T1178_EGO_PROTOCOL.md'
def freeze():
    assert sha(P)=='e0ae6ac9e4d60297f1f478ef593e22bbb3efeb036f7fbd85a9ea9f26b4aeacea'
    p=R/'t1177_rear_projection'
    assert sha(p/'RECEIPT.sha256')=='4e8c0f827ffdfadac611ec5b5336db2f8bc4b644235e4fb66eef2494f89f40d3'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1178_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    for f in [E/(k+'.py') for k in ('t1178_engine','t1178_control','t1176_cold_continued','t1176_gpu','t1091_r1_cold','t1091_r1_exporter','t1128_guard','t1093_gru','t965_policy','t1165_compare')]+[R/'t1128_factory/patched.mjb',R.parent/'t444_paired_retention/geometry.mjb.gz',R/'t1128_factory/ASSEMBLY_CONTRACT.json',R/'t979_policy/fit/RESULT.json']:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    obs=list((C/'physical').glob('slot*/T1097*-B*/decisions.jsonl'))
    assert len(obs)==572 and all(rel(f) in pins for f in obs)
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1178','t1178_ego',P,S0,freeze,[["PREFLIGHT","t1178_preflight.py"],["COLD5","t1178_cold.py"],["MAIN5","t1178_main.py"],["CHECK5","t1178_check.py"],["COLD6","t1178_cold.py"],["MAIN6","t1178_main.py"],["CHECK6","t1178_check.py"],["RESULT","t1178_result.py"]],dict(MiB=160,physics_limit=2062800,policy_queries_limit=20628,init_forward_limit=2292,TRAIN=572,windows=[5,6],no_labels=True))
