"""Only one residual fit and geometric forecast after R2 baseline seal."""
from t1178_control import *
from t1205_r2_inputs import *
P=D/'T1205_R3_RESIDUAL_PROTOCOL.md'
PRE='22be0cc8066d1657c17d8465e7b0542eb4129ada4ccdb56fdfc6d56306bab03c'
O=R/'t1205_body_yaw_rear_tilt_r3'
def freeze():
    assert sha(P)=='0f4a4b25982e46bf2a29a065aa7bc582198c3fba039a8ae57e4c10393fcf1db1'
    parent=R/'t1205_body_yaw_rear_tilt_r2_baseline'
    assert sha(parent/'RECEIPT.sha256')=='dee6f11258db799e88de866fe9a0960d33971ba73701bec25005345ee72eefe1'
    pins={rel(parent/'RECEIPT.sha256'):sha(parent/'RECEIPT.sha256')}
    for name in ('RECEIPT.sha256','SHA256.txt'):
        f=parent/name; verify(pins)
        for line in f.read_text().splitlines(): pins.setdefault(line[66:],line[:64])
    assert load(parent/'LOCAL_READBACK.json')['status_after']==PRE==sha(S)
    for f in [P,E/'t1205_r3.py',E/'t1205_r3_register.py',E/'t1205_r2_inputs.py',E/'t1205_cold.py',E/'t1205_hot_fixed.py',E/'t1184_cold.py',E/'t1184_main.py',E/'t1184_wheel.py',E/'t1178_control.py',E/'t1165_compare.py',R/'t1097_returns/split_manifest.json',R/'t1097_returns/FIELD_UNIT_MAP.json']:
        pins.setdefault(rel(f),sha(f))
    reg=load(parent/'REGISTRATION.json');src=reg['source'];assert len(src['files']['fit'])==648 and len(src['files']['grid'])==572
    return pins,set(),src
if __name__=='__main__':
    launch('T1205-R3','t1205_body_yaw_rear_tilt_r3',P,PRE,freeze,
           [[r,'t1205_r3.py'] for r in ['COLD_INPUT','MAIN_INPUT','CHECK_BASE','COLD_FIT','MAIN_FIT','CHECK_FIT','COLD_GAP','MAIN_GAP','CHECK_GAP','INDEPENDENT','RESULT']],
           dict(MiB=160,seconds=1200,physics_limit=0,policy_queries_limit=0,optimizer_steps=0,actor_updates=0,
                arms=648,grid=572,folds=5,components=10,methods=5,labels_read=False,tolerance=1e-9))