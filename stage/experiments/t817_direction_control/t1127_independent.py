"""Scalar reconstruction of support from the frozen TRAIN manifest. No producer imports."""
from collections import defaultdict,Counter
from pathlib import Path
import traceback,json,hashlib,struct,math
import t1091_r1_exporter as x
O=x.RUNS/'t1127_mirror'
S=x.RUNS/'t1098_readout/preflight'
def verify(g):
    reg=x.read(O/'REGISTRATION.json')
    for k,h in reg['pins'].items():assert hashlib.sha256((x.ROOT/k).read_bytes()).hexdigest()==h
    source=defaultdict(list)
    total=train=full=0
    with (S/'manifest.jsonl').open() as f:
        for line in f:
            g.check()
            r=json.loads(line)
            total+=1
            assert r['split'] in ('TRAIN','DEVELOPMENT','CALIBRATION')
            if r['split']!='TRAIN':continue
            train+=1
            fam=r['layout_family_id']
            h=hashlib.sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest()
            assert int(h,16)%100<60
            ok=r['label']['observed_steps']==300
            assert r['eligible_regression']==r['label']['full']==ok
            if not ok:continue
            full+=1
            a=tuple(r['action_normalized'])
            assert all(map(math.isfinite,a)) and len(a)==2
            source[a].append([fam,r['start_id'],r['decision_index'],r['branch'],r['row_hash']])
    pts=sorted(source)
    assert total==4437 and len(pts)==677
    contract=x.read(S/'support_contract.json')
    assert [list(a) for a in pts]==contract['train_actions']
    err=[]
    radius=.0618029965255788
    mins=[]
    b={k:[0,0] for k in ('negative','zero','positive')}
    for u in pts:
        g.check()
        mins.append(min(math.dist(u,v) for v in pts if v!=u))
        k='positive' if u[1]>0 else ('negative' if u[1]<0 else 'zero')
        b[k][1]+=1
        b[k][0]+=int(any(math.dist((u[0],-u[1]),v)<=radius for v in pts))
    rank=(95*len(pts)+99)//100
    q=sorted(mins)[rank-1]
    err.append(abs(q-radius))
    records=[]
    for turn in [-.9,.9]:
        u=struct.unpack('<ff',struct.pack('<ff',.76,turn))
        distances=[math.hypot(s-u[0],t-u[1]) for s,t in pts]
        index=distances.index(min(distances))
        ids=[j for j,d in enumerate(distances) if d<=radius]
        membership=[row for j in ids for row in source[pts[j]]]
        records.append(dict(action=list(u),nearest_index=index,nearest=list(pts[index]),nearest_sources=source[pts[index]],
            distance=distances[index],headroom=radius-distances[index],count=len(ids),inside_ids=ids,passed=len(ids)>0,
            families=sorted({m[0] for m in membership}),near_rows=len(membership),near_by_decision=dict(Counter(m[2] for m in membership))))
    result=x.read(O/'RESULT.json')
    assert result['reg_sha']==x.sha(O/'REGISTRATION.json') and result['rank']==rank and result['threshold']==radius
    assert result['reflected_by_original_sign']==b and len(result['arms'])==2
    err.append(abs(q-result['loo_radius']))
    for a,c in zip(records,result['arms']):
        for key in ['action','nearest_index','nearest','count','inside_ids','passed']:assert a[key]==c[key]
        for key in ['distance','headroom']:err.append(abs(a[key]-c[key]))
    passed=all(a['passed'] for a in records)
    assert result['all_supported']==passed and max(err)<=1e-12
    out=dict(status='PASS_INDEPENDENT_RECONSTRUCTION',support_gate='PASS' if passed else 'FAIL',unique=len(pts),train_rows=train,
             complete_train_rows=full,rank=rank,radius=q,arms=records,reflected_by_original_sign=b,
             joint_families=sorted(set(records[0]['families'])&set(records[1]['families'])),max_error=max(err),
             rows=total,physics=0,result_sha=x.sha(O/'RESULT.json'),resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'INDEPENDENT.json',out)
    print(out)
if __name__=='__main__':
    with x.locked():
        g=x.Guard()
        x.write(O/'AUDIT_START.json',dict(result_sha=x.sha(O/'RESULT.json'),**x.identity()))
        try:verify(g)
        except BaseException:
            x.write(O/'FAILED_AUDIT.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
