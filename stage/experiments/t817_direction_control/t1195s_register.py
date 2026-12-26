"""Supplement only. Index and retain every byte from the failed registration."""
from t1178_control import *
P=D/'T1195S_COLUMN_RECOVERY_PROTOCOL.md'
PRE='06f37499c5b00e94749e52a93bf527c6cf18be255f696d638dec81a67fd52609'
ORIG=R/'t1195_heading_collision'
def freeze():
    assert sha(P)=='bc904c3542c9c66fe18acb8bd874c667a5809788dca33ddb3a63a620e106edfe'
    assert sha(S)==PRE and sha(ORIG/'REGISTRATION.json')=='841d9c7e9b9506d3f7d72d8c787c1bd2186526a174eb544d7d38c17046163bfb'
    names={'REGISTRATION.json','FAILURE_1797753140472895578.json','COLD5.json','COLD5.npy','MAIN5.json','MAIN5.npy'}
    names.update(tag+s for tag in ['COLD5','MAIN5','CHECK'] for s in ['_START.json','_IDENTITY.json'])
    assert {p.name for p in ORIG.iterdir()}==names and bytes_used(ORIG)<16*2**20
    expected={'FAILURE_1797753140472895578.json':'dd6f21e828ae537a51ef99bb97af98f69b65e1a46dec330eaaa48fb73219bee6',
      'COLD5.json':'778a7cf44cfa69c8d143502a4c5f8613cf449a9a66f3bec39d37ff0cba54146d',
      'COLD5.npy':'43e462a9919e17fb7bfd4352ed3562ac6270b30d316e443d5d385074642c50fd',
      'MAIN5.json':'ca12ad3018aecd13c1871c170f8c9a61ee2456ae162e53613dd58a93c83886df',
      'MAIN5.npy':'792aa0886ca1dedde86f92c87d2c7e221765f96b2fd033eb99f127283d362b80'}
    assert all(sha(ORIG/k)==v for k,v in expected.items())
    r=load(ORIG/'REGISTRATION.json');pins=r['pins'].copy();verify(pins)
    ids=set(map(tuple,r['retired']))
    for p in ORIG.iterdir():
        pins[rel(p)]=sha(p)
        if p.suffix=='.json':
            x=load(p);ids.add((x['pid'],x['ticks']))
            if p.stem in ['COLD5','MAIN5']:assert not x['labels_read']
    assert load(ORIG/'FAILURE_1797753140472895578.json')['phase']=='CHECK'
    assert load(ORIG/'COLD5.json')['wall_ns']<load(ORIG/'MAIN5_START.json')['wall_ns']
    assert load(ORIG/'MAIN5.json')['wall_ns']<load(ORIG/'CHECK_START.json')['wall_ns']
    for f in [Path(__file__).resolve(),E/'t1195s_sources.py']:
        pins[rel(f)]=sha(f)
    for k in ('independent','main'):
        assert (E/('t1195s_'+k+'.py')).read_text()==(E/('t1195_'+k+'.py')).read_text().replace('from t1195_sources','from t1195s_sources')
    return pins,ids,dict(**r['source'],initial_registration=rel(ORIG/'REGISTRATION.json'),original_check='FAILED_COLUMN_INDEX',
        retained_initial_bytes=bytes_used(ORIG),initial_dispatched=['COLD5','MAIN5','CHECK'],original_score_dispatches=0)
if __name__=='__main__':
    roles=[['MAIN_COLUMN','t1195s_column.py'],['CHECK','t1195s_lock.py'],['INDEPENDENT','t1195s_independent.py'],
           ['MAIN','t1195s_main.py'],['RESULT','t1195s_reconcile.py']]
    launch('T1195S','t1195s_column_recovery',P,PRE,freeze,roles,dict(MiB=80,physics=0,policy_queries=0,
        train_only=True,decision=5,extra_feature_frames=3432,single_column=3,arms=572,blocks=143,
        pairs=858,tie=1e-10,compare=1e-9,extra_geometry=0,ticks_decoded=0))
