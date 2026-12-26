from t1168_io import *
S0='2f29c122bafbb2ead70424b459acb4aa348d5c3dc26f057826911c3df03a3923'
P=D/'T1171_TRAIN_TILING_PROTOCOL.md'
def freeze():
    assert sha(P)=='93b9ad62aafe9d4493af6c3e602fc34cd90cdda2391e18cddbd041a116015b18'
    p=R/'t1170_steer_boundary'
    assert sha(p/'RECEIPT.sha256')=='e46be48f8128f8791eb7c8bd863763f4befaadeef3bc37de1b6b2144588806c6'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1171_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1171','t1171_train_tiling',P,S0,freeze,[["INDEPENDENT","t1171_cold.py"],["MAIN","t1171_tiling.py"],["RESULT","t1171_compare.py"]],dict(max_new_arms=414,vertices=207,centers=176,certificate=.055,strict=.059487946491457305,read_dev=0,atol=1e-9))
