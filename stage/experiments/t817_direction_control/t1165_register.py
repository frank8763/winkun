"""Read-only membership of TRAIN. The immutable predecessor ledger is the trust root."""
from t1162_control import E,R,D,ROOT,load,sha,rel,launch

PRIOR='b7fbb814aa7979c2c9212c773f915479f7e6ee2cab541f67747f54cfe709d255'
P=D/'T1165_ALIAS_CONNECTIVITY_PROTOCOL.md'
def freeze():
    assert sha(P)=='5331c85e88450de36e3e908330378c04824f0771c23a758e44b23bc63c4795b3'
    prev=R/'t1164_train_transfer'
    pins={}
    def bind(f,h=None):
        v=sha(f)
        assert h is None or v==h,f
        assert pins.setdefault(rel(f),v)==v
    def ledger(p):return {line[66:]:line[:64] for line in p.read_text().splitlines()}
    bind(prev/'RECEIPT.sha256','9acad6470f5add511cb4f1c31cbee90419966373a73a19bd1ec1ac266674995c')
    for p in [prev/'RECEIPT.sha256',prev/'SHA256.txt']:
        for n,h in ledger(p).items():bind(ROOT/n,h)
    assert load(prev/'LOCAL_READBACK.json')['status_after']==PRIOR
    assert load(prev/'RESULT.json')['status']=='PASS_INDEPENDENT_TRANSFER_DIAGNOSIS_ACTOR_NO_GO'
    contract=R/'t1097_returns/FIELD_UNIT_MAP.json'
    bind(contract,ledger(R/'t1098_readout/SHA256.txt')[rel(contract)])
    entries={row['channel_index']:row for row in load(contract)['entries'] if 'channel_index' in row}
    for i,what in [(53,'body_vx'),(54,'body_vy'),(55,'base_qvel_5'),(117,'prev_hold_drive'),(118,'prev_hold_steer')]:
        assert entries[i]['name']==what and entries[i]['is_input'] and not entries[i]['is_label']
    bind(E/'t1165_register.py')
    for s in ['T1133_HISTORY_REPORT','T1140_REAR_REPORT','T1148_RANK_REPORT']:bind(D/(s+'.md'))
    ids=set(tuple(p) for p in load(prev/'REGISTRATION.json')['retired'])
    for f in prev.glob('*.json'):
        z=load(f)
        if z.get('ticks'):ids.add((z['pid'],z['ticks']))
    return pins,ids,dict(cases='T1097 TRAIN only',real_rollouts_read=0,calibration_samples=0,development_samples=0,
        radius=.0618029965255788,prior_direct_segments='t1164_train_transfer',fit=False)
if __name__=='__main__':
    launch('T1165','t1165_alias_connectivity',P,PRIOR,freeze,
        [('INDEPENDENT','t1165_cold.py'),('MAIN','t1165_graph.py'),('RESULT','t1165_compare.py')],
        dict(aliases=['Y','YV','YP','YA','H','HA'],train_rows=2214,k6=648,k5_disks=360,
             graphs=33,fixed_directions=192,fixtures=8,numeric_tolerance=1e-9))
