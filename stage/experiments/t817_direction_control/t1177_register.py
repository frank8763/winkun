from t1168_io import *
S0='6f737981a2e28e19adce2846e46f90e85870839e07cdd7f4639816a2748e4822'
P=D/'T1177_REAR_PROJECTION_PROTOCOL.md'
def freeze():
    assert sha(P)=='161aa8b3247d8029827d83a50889209c799f3872efbb706e3c159005bc20c18a'
    p=R/'t1176_goal_frame'
    assert sha(p/'RECEIPT.sha256')=='6d2c5f999ea6963a49006e96372a2c7496b87dca5a59927b596b068b90664bb3'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1177_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    assert sha(p/'CONTINUATION.json')=='f47d4b2818082fba4018f01942a4d68f5e4adbd8031f8424feccd8a30499ef0b'
    assert load(p/'CLOSEOUT.json')['attempts']==dict(INDEPENDENT=1,MAIN=1,RESULT=1)
    ref=R/'t1150_contact/SHA256.txt'
    assert sha(ref)=='c3605acad6f572885fe6115c66fd87bc41c8e9d8e56fe18597050a49d2764fbd'
    old={s[66:]:s[:64] for s in ref.read_text().splitlines()}
    for path in [R/'t1128_factory/ASSEMBLY_CONTRACT.json',E/'t1134_io.py',E/'t1134_projection.py',E/'t1134_independent.py']:
        assert sha(path)==old[rel(path)]
        assert pins.setdefault(rel(path),sha(path))==sha(path)
    pins[rel(ref)]=sha(ref)
    for tag in ('COLD','CUDA'):assert rel(p/(tag+'_FORECAST.json')) in pins
    assert not load(p/'RESULT.json')['missing']
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1177','t1177_rear_projection',P,S0,freeze,[["INDEPENDENT","t1177_cold.py"],["MAIN","t1177_gpu.py"],["RESULT","t1177_compare.py"]],dict(train=572,reference=352,steps=482808,horizon=300,atol=1e-9,calibration=0,read_dev=0))
