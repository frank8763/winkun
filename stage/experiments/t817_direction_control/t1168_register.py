from t1168_io import *
S0='6346ac805e19a5cecbdce7b2c0fbf5e945da4f36f22b30c40f82dd51dbd2fc53'
P=D/'T1168_REAL_SUPPORT_PROTOCOL.md'
def freeze():
    assert sha(P)=='fddc70936e17d214b4c946a511d0b14e269958d9ce27611e9ab0cf73c42fe1fd'
    assert sha(C/'RECEIPT.sha256')=='458c21934faf81baac7d0f9c21c801ca573a9d148593c0e659140c91a0b2536b'
    pins={rel(C/'RECEIPT.sha256'):sha(C/'RECEIPT.sha256')}
    for p in [C/'RECEIPT.sha256',C/'SHA256.txt']:
        ctl.verify(pins)
        for s in p.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    for name in ('t1168_io','t1168_register','t1148_audit','t1148_rank','t1148_io','t1093_gpu','t1165_compare'):
        p=E/(name+'.py')
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    p=R/'t1148_rank/MASKS.json'
    assert sha(p)=='130d1e15b41e541a46575f77574128c616f020bfa499312ceb7c32a91f42be9b'
    pins[rel(p)]=sha(p)
    assert rel(M) in pins and load(C/'RESULT.json')['status']=='PASS_CAPTURE_AND_TICK_AUDIT_ONLY'
    a=load(C/'LOCAL_READBACK.json')
    assert a['status_after']==S0 and a['all_sha256_equal']
    ids={tuple(q) for q in a['retired']}
    ids.add((a['pid'],a['ticks']))
    return pins,ids,dict(radius=RAD,calibration_samples=0,holdout_samples=0,train_first=True,
        new_train_arms=572,old_train=2214,seen_dev=837,originals_unchanged=True)
if __name__=='__main__':
    launch('T1168','t1168_real_support',P,S0,freeze,
           [('INDEPENDENT','t1168_cold.py'),('TRAIN','t1168_main.py'),('FREEZE','t1168_compare.py'),
            ('GEOM','t1168_cold.py'),('MAIN','t1168_main.py'),('RESULT','t1168_compare.py')],
           dict(radii=['N_fixed','U_fixed','U_min'],max_distance_error=1e-9,no_fit=True,prior_hash=S0))
