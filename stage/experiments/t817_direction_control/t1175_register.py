from t1168_io import *
S0='14771b80cb2767e530813f8df970802305ce97ab6e843266945619dd5c8c6ea4'
P=D/'T1175_PROGRESS_PROTOCOL.md'
def freeze():
    assert sha(P)=='a387c3716378cb80e291d353b8907109c4126405bd629ebbd43d39442cf183aa'
    p=R/'t1174_link'
    assert sha(p/'RECEIPT.sha256')=='cddf0e8c7db4dd59ab3016c47dbd01e37ad91b53be44f3af79d895b7625f6828'
    pins={rel(p/'RECEIPT.sha256'):sha(p/'RECEIPT.sha256')}
    for path in [p/'RECEIPT.sha256',p/'SHA256.txt']:
        ctl.verify(pins)
        for s in path.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    file=E/'t1175_register.py'
    pins[rel(file)]=sha(file)
    assert load(p/'LOCAL_READBACK.json')['status_after']==S0
    ids=set(map(tuple,load(p/'REGISTRATION.json')['retired']))
    for f in p.glob('*.json'):
        a=load(f)
        if a.get('ticks'):ids.add((a['pid'],a['ticks']))
    for tag in ['INDEPENDENT','MAIN']:
        for sub in ['t1169_frozen_transfer','t1170_steer_boundary']:assert rel(R/sub/(tag+'.json')) in pins
    for n in ['t1098_precheck.py','t1098_data.py','t1168_io.py','t1168_compare.py','t1165_compare.py']:
        pins.setdefault(rel(E/n),sha(E/n))
    for p0 in [ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v7_curriculum/phase10_stage1a_dense_env.py',ROOT/'stage/runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py']:
        pins.setdefault(rel(p0),sha(p0))
    assert all(sum('/t1167_train_capture/physical/slot' in k and k.endswith(s) for k in pins)==572 for s in ['/ticks.jsonl.gz','/decisions.jsonl'])
    return pins,ids,dict(prior=rel(p),fit=False,originals_unchanged=True)
if __name__=='__main__':
    launch('T1175','t1175_progress',P,S0,freeze,[["INDEPENDENT","t1175_cold.py"],["MAIN","t1175_gpu.py"],["RESULT","t1175_compare.py"]],dict(train=572,reference=352,pairs=858,steer=286,atol=1e-9,tie=1e-10,calibration=0,read_dev=0))
