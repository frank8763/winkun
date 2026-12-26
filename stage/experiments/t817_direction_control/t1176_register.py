from t1168_io import *
S0='e65831e1d4acfd77eea659e4c0146b6904e267e5206617771b4ce7a7e72b68eb'
P=D/'T1176_GOAL_FRAME_PROTOCOL.md'
def freeze():
    assert sha(P)=='7eca5f2586eb7a018c4d4c315149564a0b98c05c6db6bff897dd812c6503962c'
    p=R/'t1175_progress'
    assert sha(p/'RECEIPT.sha256')=='93a13b09da4759505d3c83b8fa7a459daa6c58e6b9b87b8b8a848730d1edbe8c'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1176_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    for tag in ['INDEPENDENT','TRAIN']:assert rel(R/'t1168_real_support'/(tag+'.json')) in pins
    assert rel(C/'REGISTRATION.json') in pins
    assert all(sum('/t1167_train_capture/physical/slot' in k and k.endswith(s) for k in pins)==572 for s in ['/ticks.jsonl.gz','/decisions.jsonl'])
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1176','t1176_goal_frame',P,S0,freeze,[["INDEPENDENT","t1176_cold.py"],["MAIN","t1176_gpu.py"],["RESULT","t1176_compare.py"]],dict(train=572,reference=352,frames=3432,steps=482808,horizon=300,atol=1e-9,calibration=0,read_dev=0))
