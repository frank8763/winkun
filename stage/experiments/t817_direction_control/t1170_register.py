from t1168_io import *
S0='955ae9df9ae53d63b61b759d7236a65f18611c8d47a0937ea531bce649b881c4'
P=D/'T1170_STEER_BOUNDARY_PROTOCOL.md'
def freeze():
    assert sha(P)=='8f5853124beb3615ad3a4f2d83fb25aa670a669f02bd41246f38b18d1fe10720'
    p=R/'t1169_frozen_transfer'
    assert sha(p/'RECEIPT.sha256')=='8649cf38be4361feaa68371e49c4563ebd516b7c361f7b76798494ee0ea8adbb'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1170_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    assert load(p/'RESULT.json')['ranking']['steer']['correct']==195
    assert len([k for k in pins if 't1167_train_capture/physical/' in k and k.endswith('ticks.jsonl.gz')])==572
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1170','t1170_steer_boundary',P,S0,freeze,[["INDEPENDENT","t1170_cold.py"],["MAIN","t1170_components.py"],["RESULT","t1170_compare.py"]],dict(arms=572,raw_steps_per_route=514800,pairs=286,wrong=91,full_rear=5,development=0,atol=1e-9))
