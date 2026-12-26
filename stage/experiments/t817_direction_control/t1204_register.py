from t1178_control import *
U=R/'t1203_order_witnesses'
P=D/'T1204_SHARED_RESIDUAL.md'
PRE='dea39bf7c15656693b4db50d4580ce121b5abb3bf6503322b91a2c379734e65b'
def freeze():
    assert sha(U/'RECEIPT.sha256')=='cf24644e1f5113510d8d322375fed1035851fe9e9c85a13b5e63eddcff9f7444'
    pins={rel(U/'RECEIPT.sha256'):sha(U/'RECEIPT.sha256')}
    for p in [U/'RECEIPT.sha256',U/'SHA256.txt']:
        verify(pins)
        for s in p.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    r=load(U/'REGISTRATION.json')
    ids=set(map(tuple,r['retired']))
    for p in [U/'REGISTRATION.json',U/'LOCAL_READBACK.json',U/'CLOSEOUT.json',*U.glob('*_IDENTITY.json')]:
        d=load(p);ids.add((d['pid'],d['ticks']))
    assert load(U/'LOCAL_READBACK.json')['status_after']==PRE
    for p in [P,*E.glob('t1204_*.py')]:pins[rel(p)]=sha(p)
    return pins,ids,dict(parent=rel(U),seen_train_only=True)
if __name__=='__main__':
    launch('T1204','t1204_shared_residual',P,PRE,freeze,
           [['COLD_VIEW','t1204_cold.py'],['MAIN_VIEW','t1204_gpu.py'],['CHECK','t1204_check.py'],
            ['INDEPENDENT','t1204_cold.py'],['MAIN','t1204_gpu.py'],['RESULT','t1204_check.py']],
           dict(MiB=32,views=2052,origin=780,ordered=3875,synthetic_each=6,tolerance=1e-9))
