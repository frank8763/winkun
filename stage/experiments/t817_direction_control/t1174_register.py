from t1168_io import *
S0='239175fb3ba9b624f2cd0cd647e6fa8e47cf9c6ddbf7103a39a0cf88ad50f9ef'
P=D/'T1174_LINK_PROTOCOL.md'
def freeze():
    assert sha(P)=='7b1fa5d4dcec1acd75b27a0ff751d7853bfc6037ba881fe284cee32428430288'
    p=R/'t1173_strict_w'
    assert sha(p/'RECEIPT.sha256')=='547a0d2f0d71fccf996a34ce48b936e27779f2140ec21b3838e230b00f6b1eaf'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1174_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    assert load(p/'RESULT.json')['geometry_passed'] and rel(M) in pins
    assert pins[rel(R/'t1098_readout/risk/MODEL.json')]=='62f3e34aaaef96a54a3de3604831f6fe1b7fd0ffc4e270c1140d0868c313e54d'
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1174','t1174_link',P,S0,freeze,[["INDEPENDENT","t1174_cold.py"],["MAIN","t1174_gpu.py"],["RESULT","t1174_compare.py"]],dict(train=5498,atol=1e-9,threshold=.5,read_dev=0,calibration=0))
