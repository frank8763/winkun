"""T1158-R1. Verify preserved sources without dispatching legacy entry points."""
from t1162_control import D,E,R,S,ROOT,load,sha,rel,ticks,launch
import hashlib

P=D/'T1158_R1_BOUNDARY_PROTOCOL.md'
PRIOR='c1f904657354748679650fd5f2d4a0a760ced41acd95e761d525bf9fc7e2a332'
LEDGERS={
 't1158_source_bounds':'45c50c1766c10b492497b3118578cefda309f2aa164811782c12b2cad3b91a44',
 't1159_protocol_completion':'a8c97ff4de39c786c2039b0135a41c49cb0bb780edae21fa4a33790fd0d3064b',
 't1160_union_audit':'b12fee3443c79e099de5542738e01037bb557750b79a0447516c9007644329b7',
 't1161_semantic_audit':'6a7027ee5be0074a725a85db936fece6aed1b3ab00e4f5e4a7f48acca25d7417'}
def protection():
    manual=[D/'TIER3_BACKUP_POINTER_20261219.md',D/'STAGE_METHOD_REVISION_20261215.md',
            D/'PAPER_COMPLETION_PLAN_20261215.md',D/'auro_20261216/Reviewer_assessment_CN.md',
            *D.glob('*.docx')]
    return {rel(p):sha(p) for p in manual}

def freeze():
    assert sha(P)=='55e1c30333fa117e3b0744ae95fba27723e4b5c6d973ffe0b33102a5c787e50a'
    old=R/'t1158_source_bounds'
    reg=load(old/'REGISTRATION.json')
    pins=dict(reg['pins'])
    assert len(pins)==93 and len(reg['entries'])==10
    pairs=set(map(tuple,reg['retired_predecessors']))
    no_ticks=set()
    legacy=load(old/'PROTOCOL_AUDIT.json')
    assert legacy['status']=='INCOMPLETE_PROTOCOL_AUDIT'
    assert sha(D/'T1158_SOURCE_BOUNDS_PROTOCOL.md')==legacy['protocol_sha256']=='445ca3e3897d039163a2c27c7acb65b8e08b80d33371f56f9102aa2f96a3bed7'
    assert sha(old/'RESULT.json')==legacy['canonical_result_sha256']
    assert sha(old/'INDEPENDENT.json')==legacy['canonical_independent_sha256']
    sub=load(old/'RESULT.json')['summary']
    assert sub['entries']==load(old/'INDEPENDENT.json')['entries']==10
    assert sub['all_fixed_velocity'] and sub['all_stepwise'] and sub['post_decision_unknown']
    for key in reg['entries']:
        assert pins[rel(E/(key+'.py'))]==sub['source_hashes'][key]
    data=S.read_bytes()
    offsets={}
    for folder,h in LEDGERS.items():
        f=R/folder/'SHA256.txt'
        assert sha(f)==h
        for row in f.read_text().splitlines():
            path,val=row[66:],row[:64]
            if path==rel(S):
                n=next(i for i in range(min(len(data),12000)) if data[i:i+11]==b'2026-12-19 ' and
                       hashlib.sha256(data[i:]).hexdigest()==val)
                offsets[folder]=n
            else:
                assert pins.setdefault(path,val)==val,path
    assert len(offsets)==4
    files=[p for n in [*LEDGERS,'t1158_source_bounds_failures'] for p in (R/n).iterdir() if p.is_file()]
    files.extend(D.glob('T1158_FAIL_*.json'))
    for f in files:
        assert pins.setdefault(rel(f),sha(f))==sha(f)
        if f.suffix=='.json':
            obj=load(f)
            if 'pid' in obj:
                t=obj.get('ticks',obj.get('startticks',obj.get('pid_startticks')))
                if t: pairs.add((int(obj['pid']),int(t)))
                else:no_ticks.add(int(obj['pid']))
    for pid in no_ticks:
        assert ticks(pid) is None
    pins.update(protection())
    pins[rel(E/'t1162_register.py')]=sha(E/'t1162_register.py')
    return pins,pairs,dict(legacy_status_byte_offsets=offsets,missing_startticks_pid_absent=sorted(no_ticks),
        inherited_sources=reg['entries'],inherited_only=True,predecessor_files=len(files),
        old_audit=legacy['status'],original_failures_unchanged=True,
        old_main_attempts_missing=[1,2],old_main_attempts_reported=3)

if __name__=='__main__':
    launch('T1162','t1162_branch_boundary',P,PRIOR,freeze,
        [('INDEPENDENT','t1162_hull.py'),('MAIN','t1162_boundary.py'),('RESULT','t1162_compare.py')],
        dict(protocol='T1158-R1',source_only=True,real_rows=0,branches=['A_main','A_edge','B'],
             windows_steps=[[0,100],[100,200],[0,100,200,300,400,500],[100,200,300,400,500,600]],
             max_position_rows=36,hulls=12,corner_differences_per_hull=16,pairs_per_route=12,tolerance=1e-9))
