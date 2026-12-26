from t1168_io import *
S0='087fca26fd3b1a5cda2c36c09b186bf7e9d616aeb8f41deed0d74ab685439a9f'
P=D/'T1173_STRICT_W_PROTOCOL.md'
def freeze():
    assert sha(P)=='e35167b4ee6e1ded50e9b1fac0b42f56c7a50553c90fc841ad40414d05262fb9'
    p=R/'t1172_train_vertex'
    assert sha(p/'RECEIPT.sha256')=='995bf247befb6d954bc5b921a75ea80d3a26d1aa940a44680c084dbb22d63562'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1173_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    assert load(p/'RESULT.json')['complete_k5']==308
    ids.update(map(tuple,load(p/'LOCAL_READBACK.json')['retired']))
    assert rel(M) in pins and rel(E/'t1168_compare.py') in pins
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1173','t1173_strict_w',P,S0,freeze,[["INDEPENDENT","t1173_cold.py"],["TRAIN","t1173_primary.py"],["FREEZE","t1173_compare.py"],["GEOM","t1173_cold.py"],["MAIN","t1173_primary.py"],["RESULT","t1173_compare.py"]],dict(arms=308,new_rows=1232,seen_dev=837,strict_ceiling=.059487946491457305,tolerance=1e-12))
