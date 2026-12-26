import t1178_control as ctl
from t1178_control import *
S0='f4f083fb9832094f0dc25004f4394eb4dadd9b6f47435309a7985ea85d8ae5fa'
P=D/'T1185_WHEEL_SCORE_PROTOCOL.md'
def freeze():
    assert sha(P)=='7aa4ee15feb1b26da3d1f60f46d8c45bdb2578f42cf741fcaa6052597fb36ebd'
    p=R/'t1184_wheel_constraint'
    assert sha(p/'RECEIPT.sha256')=='8eb32a72c1922f63656d1a843ddc56a376f32b40aa4c56642386f98279b8ae54'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1185_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    assert load(p/'RESULT.json')['rejected']==0 and load(p/'RESULT.json')['identical_inputs']
    for f in (E/'t1165_compare.py',E/'t1177_gpu.py',E/'t1091_r1_exporter.py',R/'t1179_ego_score/INDEPENDENT.json',R/'t1179_ego_score/MAIN.json',R/'t1179_ego_score/RESULT.json',R/'t1180_segment_residual/RESULT.json'):
        assert rel(f) in pins and pins[rel(f)]==sha(f)
    for bank in ('t1182_visible_score/MAIN.json','t1182_visible_score/INDEPENDENT.json','t1182_visible_score/RESULT.json','t1181_visible_state/COLD5.npy','t1181_visible_state/MAIN5.npy'):
        assert rel(R/bank) in pins
    for src in ['t1182_main.py','t1182_cold.py']:assert rel(E/src) in pins
    paths=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(paths)==572 and all(rel(a) in pins for a in paths)
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1185','t1185_wheel_score',P,S0,freeze,[["INDEPENDENT","t1185_cold.py"],["MAIN","t1185_main.py"],["RESULT","t1185_compare.py"]],dict(MiB=80,decision_labels_per_route=1144,train_only=True,ticks_per_route=482808,physics=0,policy_queries=0,arms=572,windows=[5,6],pairs=858,steer=286))
