import t1178_control as ctl
from t1178_control import *
S0='9400f265ddc571619523f380734f2beed308b06f98a27b2d14982196f4197e85'
P=D/'T1179_EGO_SCORE_PROTOCOL.md'
def freeze():
    assert sha(P)=='e43bb948c424aa164c467927f42b64c1173445895ca2b396229e41e250c7ab36'
    p=R/'t1178_ego'
    assert sha(p/'RECEIPT.sha256')=='037c8b63badf0dafcbc1121e6619be637faaad64e6d8a21d81b61d78952fc4c9'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1179_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    assert load(p/'RESULT.json')['rejected']==0
    for f in (E/'t1165_compare.py',E/'t1177_gpu.py',E/'t1134_projection.py',E/'t1134_independent.py',ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v7_curriculum/phase10_stage1a_dense_env.py'):
        assert pins.setdefault(rel(f),sha(f))==sha(f)
    paths=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(paths)==572 and all(rel(a) in pins for a in paths)
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1179','t1179_ego_score',P,S0,freeze,[["INDEPENDENT","t1179_cold.py"],["MAIN","t1179_main.py"],["RESULT","t1179_compare.py"]],dict(MiB=48,train_only=True,ticks_per_route=482808,physics=0,policy_queries=0,arms=572,windows=[5,6],pairs=858))
