import t1178_control as ctl
from t1178_control import *
S0='0a5bf3026d680d76c4375c7674a110a801edf9a0e195eaa14c700436c3602130'
P=D/'T1182_VISIBLE_SCORE_PROTOCOL.md'
def freeze():
    assert sha(P)=='f563585026b9046749fc042f52ff30837e50bec2471ff983503eb4592e76cb70'
    p=R/'t1181_visible_state'
    assert sha(p/'RECEIPT.sha256')=='055c78537929db4d77e043d3790a5203185f8c4555ab9b070b3276224521804c'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1182_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    assert load(p/'RESULT.json')['rejected']==0 and load(p/'RESULT.json')['identical_inputs']
    for f in (E/'t1165_compare.py',E/'t1177_gpu.py',E/'t1091_r1_exporter.py',R/'t1179_ego_score/INDEPENDENT.json',R/'t1179_ego_score/MAIN.json',R/'t1179_ego_score/RESULT.json',R/'t1180_segment_residual/RESULT.json'):
        assert rel(f) in pins and pins[rel(f)]==sha(f)
    paths=list((C/'physical').glob('slot*/*/ticks.jsonl.gz'))
    assert len(paths)==572 and all(rel(a) in pins for a in paths)
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1182','t1182_visible_score',P,S0,freeze,[["INDEPENDENT","t1182_cold.py"],["MAIN","t1182_main.py"],["RESULT","t1182_compare.py"]],dict(MiB=64,train_only=True,ticks_per_route=482808,physics=0,policy_queries=0,arms=572,windows=[5,6],pairs=858,steer=286))
