"""One supplemental archive audit. Never open score documents in preflight."""
from t1200s_io import *
P=D/'T1200S_ARCHIVE_PROTOCOL.md'
PRE='7717dae564286fe70d7c86488ec66c76f99050cdb3025ac3b35e9cc6a4fb87ac'
def freeze():
    assert sha(S)==PRE and sha(P)=='fc7c8d315621a483f1a63cde72b20f3df0eddd01675638b31487907730b23d69'
    pins={rel(F/'FAILURE_RECEIPT.sha256'):'bee9f27289b9d98a5c70622bfb8c0a2cc102914d3d5b51e424825ab03a404756'}
    for file in ('FAILURE_RECEIPT.sha256','FAILURE_LEDGER.sha256'):
        verify(pins)
        for x in (F/file).read_text().splitlines():
            assert pins.setdefault(x[66:],x[:64])==x[:64]
    assert len(pins)==4505 and len(list(F.iterdir()))==27 and all(rel(p) in pins for p in F.iterdir())
    assert sha(F/'REGISTRATION.json')=='cc4837f3eb958471bba2c5572f0fd9a7c63ba60b204116b51c200439bd4dfae8'
    assert not (F/'RESULT.json').exists() and not (F/'CLOSEOUT.json').exists()
    assert load(F/'FAILURE_READBACK.json')['status_after']==PRE
    assert load(F/'FAILURE_1797758990072712962.json')['phase']=='RESULT'
    r=load(F/'REGISTRATION.json')
    assert r['details']['max_new_projections']==228800
    ids=set(map(tuple,r['retired']))
    for p in [F/'REGISTRATION.json',F/'INCIDENT.json',F/'FAILURE_READBACK.json',*F.glob('*_IDENTITY.json'),*F.glob('*_START.json'),*F.glob('FAILURE_[0-9]*.json')]:
        meta=load(p);ids.add((meta['pid'],meta['ticks']))
    assert len(ids)==536
    for p in [Path(__file__).resolve(),E/'t1200s_io.py',E/'t1192s_register.py',E/'t1165_compare.py',
              D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',D/'T1199_TAIL_YAW_PROTOCOL.md',D/'T1200_GAP_CHANNELS_PROTOCOL.md']:
        assert pins.setdefault(rel(p),sha(p))==sha(p)
    for p in [G/'RESULT.json',H/'RESULT.json',Y/'RESULT.json',F/'INDEPENDENT.json',F/'MAIN.json',F/'CHECK.json']:
        assert rel(p) in pins
    split={k:r['source'][k] for k in ('fold','heads','families','histories')}
    assert len(split['fold'])==572 and split['histories']==72 and split['families']==32
    assert synthetic()==6
    return pins,ids,dict(**split,parent=rel(F),parent_receipt=pins[rel(F/'FAILURE_RECEIPT.sha256')],
       invalid_original=True,synthetic_rejections=6,original_attempts_preserved=True)
if __name__=='__main__':
    roles=[['COLD5','t1200s_cold.py'],['MAIN5','t1200s_gpu.py'],['CHECK','t1200s_check.py'],
           ['INDEPENDENT','t1200s_independent.py'],['MAIN','t1200s_main.py'],['RESULT','t1200s_reconcile.py']]
    launch('T1200S','t1200s_archive',P,PRE,freeze,roles,BOUNDS)
