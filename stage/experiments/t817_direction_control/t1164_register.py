"""One-shot TRAIN transfer check, metadata and fingerprints only."""
from t1162_control import E,R,D,ROOT,load,sha,rel,launch

PRIOR='aaa2f49b764bc5ae6cdb3e3d193e79967b41ff5c761a6b6d7bdd95cdb8d3d4b1'
P=D/'T1164_TRAIN_TRANSFER_PROTOCOL.md'

def freeze():
    assert sha(P)=='753f7c6ce65fe7bb5df4cfc9068c833029edac5ce973c363fb06861ddd801ef9'
    prev=R/'t1163_joint_gaps'
    tail=R/'t1149_tail'
    risk=R/'t1098_readout'
    pins={}
    def pin(p,h=None):
        v=sha(p)
        assert h is None or v==h,p
        assert pins.setdefault(rel(p),v)==v
    def book(p):
        return {s[66:]:s[:64] for s in p.read_text().splitlines()}
    for folder,h in [(prev,'eb33be09df1e08531cddf14d72ad74378ce389383b2f1509e59a05cdae1a3345'),
                     (tail,'1e1b35db583117ef459f3af3e4afe5a35cebed405422737765d64ee594dec1dc')]:
        pin(folder/'RECEIPT.sha256',h)
        for name,digest in book(folder/'RECEIPT.sha256').items():pin(ROOT/name,digest)
    for name,h in book(prev/'SHA256.txt').items():pin(ROOT/name,h)
    assert load(prev/'LOCAL_READBACK.json')['status_after']==PRIOR
    assert load(prev/'RESULT.json')['status']=='PASS_INDEPENDENT_DIAGNOSTIC_ACTOR_NO_GO'
    assert load(tail/'INDEPENDENT.json')['full_comparison'] is True
    assert load(risk/'preflight/INDEPENDENT.json')['status']=='PASS'
    r=book(risk/'SHA256.txt')
    t=book(tail/'SHA256.txt')
    for p in [E/'t1098_data.py',E/'t1098_precheck.py',R/'t1097_returns/REGISTRATION.json',
              R/'t1097_returns/cold/RESULT.json']:
        pin(p,r[rel(p)])
    for p in [E/'t1149_tail.py',tail/'VISIBLE.json',tail/'INDEPENDENT.json']:
        pin(p,t[rel(p)])
    assert load(tail/'INDEPENDENT.json')['visible']==sha(tail/'VISIBLE.json')
    for f in ('T1148_PRIOR_CORRECTION','T1144_SINGLE_REPORT','T1149_TAIL_REPORT','T1098_GATE_REPORT'):
        pin(D/(f+'.md'))
    pin(E/'t1164_register.py')
    previous=load(prev/'REGISTRATION.json')
    ids=set(map(tuple,previous['retired']))
    for f in [*prev.glob('*.json'),tail/'INDEPENDENT.json']:
        obj=load(f)
        if obj.get('ticks'):ids.add((obj['pid'],obj['ticks']))
    cells=load(R/'t1162_branch_boundary/RESULT.json')['cells']
    eps={k:v['epsilon_m'] for k,v in cells.items() if k.startswith('A_') and k[-1] in '34'}
    assert eps=={'A_main_W3':'211/10300','A_main_W4':'219/8500',
                 'A_edge_W3':'1173/261400','A_edge_W4':'391/73800'}
    return pins,ids,dict(epsilon=eps,case_group='TRAIN A only',holdout_read=False,dev_samples=0,
                         calibration_samples=0,raw_decisions=0,raw_ticks=0,geometry_radius=.0618029965255788)

if __name__=='__main__':
    launch('T1164','t1164_train_transfer',P,PRIOR,freeze,
        [('INDEPENDENT','t1164_cold.py'),('MAIN','t1164_transfer.py'),('RESULT','t1164_compare.py')],
        dict(histories_max=720,rows_train=2214,card_count=72,pts=6,q_pairs=192,disks_per_pair=360,
             strict_tol=1e-9,sign_tol=1e-10,test_sets=['A_main_W3','A_edge_W3','A_main_W4','A_edge_W4']))
