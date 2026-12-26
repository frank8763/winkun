from t1168_io import *
S0='92e07286e6fd9d383dc99229fcbda8117412388fda179a65f70dfbca6040f835'
P=D/'T1169_FROZEN_TRANSFER_PROTOCOL.md'
def freeze():
    assert sha(P)=='61a80901aa3dac80fe4547240627bea9283c6c54502b89f03d3aef775720709f'
    p=R/'t1168_real_support'
    assert sha(p/'RECEIPT.sha256')=='7162b3bdd8dcb87d0c5104ca4ddbbc7f47406019c744f58ed5ed90293cc389ac'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    for name in ('t1169_register','t1099_value_r2','t1098_precheck','t1098_fit','t1098_independent','t1098_score','t1098_data'):
        file=E/(name+'.py')
        assert pins.setdefault(rel(file),sha(file))==sha(file)
    for path,h in [('t1098_readout/risk/MODEL.json','62f3e34aaaef96a54a3de3604831f6fe1b7fd0ffc4e270c1140d0868c313e54d'),
        ('t1098_readout/risk/CALIBRATION.json','17f17fbd0670ddad0b1c3cf1d934b7bf3a09b076630a7d4d957181ea11dcd3a1'),
        ('t1099_value_r2/FROZEN.json','c0dfcdb3cee727f18f6d242b5d4d826085519b986d4327785b51265936ef96b3'),
        ('t1099_value_r2/model4.json','63ffb85764b6df24cc7350ca49906f862100366ac34c44d9a97ca778f3bdad72')]:
        assert pins.setdefault(rel(R/path),h)==h==sha(R/path)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    assert load(R/'t1098_readout/risk/CALIBRATION.json')['q95']==2.161338027648744
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    return pins,ids,dict(arms=572,observations=2052,labels='TRAIN_GRID',read_development=0,fit=False)
if __name__=='__main__':
    launch('T1169','t1169_frozen_transfer',P,S0,freeze,[('INDEPENDENT','t1169_cold.py'),('MAIN','t1169_forward.py'),
           ('RESULT','t1169_compare.py')],dict(ranking=.95,full=780,known=1294,compare_atol=1e-9))
