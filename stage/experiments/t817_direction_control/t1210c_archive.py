"""Resume only the uncomputed archive comparisons after T1210B VIEW."""
from t1178_control import *
from t1165_compare import match
import numpy as np
import math,itertools
from collections import Counter,defaultdict
PRE='4060083382c624068ccdfc59c0e1fa3102c12f0c26138d67a45c9994c09372e9'
DOC=D/'T1210C_REMAINING_ROLES.md'
PAR=R/'t1210b_missing_evidence'
OUT=R/'t1210c_archive'
A=R/'t1169_frozen_transfer'
B=R/'t1170_steer_boundary'
Q=R/'t1196_remainder_event'
Y=R/'t1199_tail_yaw'
ROLES='COLD_RISK MAIN_RISK RISK_CHECK COLD_Q MAIN_Q RESULT'.split()
def freeze():
    assert sha(DOC)=='8b55937e95954abaf57800f08dd7e587d09c37d6149e6e54de8b63b627abdf9c'
    assert sha(PAR/'REGISTRATION.json')=='88143ec41b0a7b4ec21690cb4a83fb555e3e77b210d5f792f780d31c30ddc337'
    assert sha(PAR/'CHECK.json')=='9663c2949c524f8ffb6e96a97a6541f48db2981478fb4d864319a5649f478416'
    assert sha(PAR/'FAILURE_1797827200693505793.json')=='bcfda78840d0167d93445f307536e7e6725d0615dbc05db60d814a5e48f3100c'
    reg=load(PAR/'REGISTRATION.json');pins=reg['pins'].copy();ids=set(map(tuple,reg['retired']))
    assert reg['prior_status']==PRE and bytes_used(PAR)<40*2**20
    check=load(PAR/'CHECK.json');verify(check['snapshot'])
    assert check['status']=='SEALED' and not check['labels_read'] and not (PAR/'COLD_RISK.json').exists()
    assert 'source_names' in load(PAR/'COLD_RISK_TRACE.json')['trace']
    for p in [*PAR.iterdir(),DOC,D/'T1210C_ARCHIVE_RECONCILIATION.md',*E.glob('t1210c_*.py')]:
        assert pins.setdefault(rel(p),sha(p))==sha(p)
        if p.parent==PAR and (p.name.endswith(('_IDENTITY.json','_TRACE.json')) or p.name.startswith(('REGISTRATION','FAILURE'))):
            a=load(p);ids.add((a['pid'],a['ticks']))
    verify(pins);retire(ids)
    return pins,ids,reg['source']
def get(k):return load(OUT/(k+'.json'))
def compare(part):
    a,b=[get(k+'_'+part) for k in ['COLD','MAIN']]
    assert a['wall_ns']<get('MAIN_'+part+'_START')['wall_ns'] and not a['read_other'] and not b['read_other']
    st=dict(exact=0,numeric=0,max_error=0.)
    match(a['data'],b['data'],st)
    snap={rel(OUT/(v['role']+'.json')):sha(OUT/(v['role']+'.json')) for v in (a,b)}
    return a['data']['summary'],st,snap
def execute(role):
    assert start(role)==OUT
    src=get('REGISTRATION')['source'];i=ROLES.index(role)
    if i:assert get(ROLES[i-1])['wall_ns']<get(role+'_START')['wall_ns']
    if i<5:assert not (OUT/(ROLES[i+1]+'_START.json')).exists()
    gate=load(PAR/'CHECK.json');verify(gate['snapshot']);assert gate['wall_ns']<get('REGISTRATION')['wall_ns']
    if role=='RISK_CHECK':
        s,c,p=compare('RISK')
        return finish(OUT,role,'RISK_MATCH',summary=s,comparison=c,snapshot=p)
    if role=='RESULT':
        s,c,p=compare('Q');rc=get('RISK_CHECK');verify(rc['snapshot'])
        return finish(OUT,role,'RETROSPECTIVE_ONLY',risk=rc['summary'],value=s,view_compare=gate['comparison'],
             risk_compare=rc['comparison'],q_compare=c,snapshot=p,training_authorized=False,
             prior_protocol_validation=False,tick_decodes=0,development_rows=0,calibration_rows=0,unseen_layouts='NOT_TESTED',
             gradients='NOT_TESTED',direction='UNRESOLVED',physical_steps=0)
    tag,part=role.split('_')
    u=load(PAR/(tag+'_VIEW.json'))['data']
    if part=='RISK':
        from t1210c_windows import run
        data=run(src,tag,u,np.load(PAR/(tag+'_VIEW.npy'),allow_pickle=False))
    else:
        rc=get('RISK_CHECK');assert rc['status']=='RISK_MATCH';verify(rc['snapshot'])
        from t1210c_pairs import run
        data=run(tag,u,get(tag+'_RISK')['data'])
    finish(OUT,role,'ARCHIVE_ONLY',data=data,labels_read=True,read_other=False,device='cpu' if tag=='COLD' else 'cuda:0')
if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        try:execute(os.environ['STAGE_ROLE'])
        except BaseException:
            put(OUT/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**who(),trace=traceback.format_exc(),**BASE))
            raise
    else:launch('T1210C',OUT.name,DOC,PRE,freeze,[[k,'t1210c_archive.py'] for k in ROLES],
          dict(MiB=88,seconds=900,roles=ROLES,windows=4266,DONE_per_risk=1220,contrasts=858,interactions=143,
               masks=16,versions=3,physics=0,training_authorized=False,tolerance=1e-9,decision_reads=0,tick_decodes=0))
