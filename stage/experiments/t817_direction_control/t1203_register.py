from t1178_control import *
U=R/'t1202_motion_risk'
G=R/'t1168_real_support'
P=D/'T1203_ORDER_WITNESSES.md'
PRE='6a8c312939a3bb171bcb35bd6b5281e4bd1e8f75d259687b92aa9fb09c2460d4'
def freeze():
    assert sha(U/'RECEIPT.sha256')=='9eeddff30d782e2e358c0af6393fa7a64bdfcf67e845debf655bcb2fda668bd2'
    pins={rel(U/'RECEIPT.sha256'):sha(U/'RECEIPT.sha256')}
    for p in [U/'RECEIPT.sha256',U/'SHA256.txt']:
        verify(pins)
        for s in p.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    r=load(U/'REGISTRATION.json')
    ids=set(map(tuple,r['retired']))
    for p in [U/'REGISTRATION.json',U/'LOCAL_READBACK.json',U/'CLOSEOUT.json',*U.glob('*_IDENTITY.json')]:
        d=load(p);ids.add((d['pid'],d['ticks']))
    assert load(U/'LOCAL_READBACK.json')['status_after']==PRE and len(load(U/'CLOSEOUT.json')['attempts'])==12
    for p in [P,*E.glob('t1203_*.py')]:pins[rel(p)]=sha(p)
    return pins,ids,dict(parent=rel(U),previously_seen_train=True,old_fit_not_repeated=True)
if __name__=='__main__':
    launch('T1203','t1203_order_witnesses',P,PRE,freeze,
           [['COLD_VIEW','t1203_cold.py'],['MAIN_VIEW','t1203_gpu.py'],['CHECK','t1203_check.py'],
            ['INDEPENDENT','t1203_cold.py'],['MAIN','t1203_gpu.py'],['RESULT','t1203_check.py']],
           dict(MiB=40,rows=2052,full=780,positives=5,negatives=775,pairs=3875,dimensions=4,tolerance=1e-9))
