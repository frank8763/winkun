"""Independent scalar readback of the signed timing effect. No simulation or fitting."""
from pathlib import Path
import hashlib,json,math,fcntl,os
from statistics import mean,median
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'stage/runs/t817_direction_control'
A=R/'t990_evidence'
F=R/'t991_memory'
O=R/'t990_timing'
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def near(a,b):assert math.isclose(a,b,abs_tol=1.e-12,rel_tol=1.e-12),(a,b)
def check():
    x=read(A/'MECHANISM.json')
    y=read(O/'score/RESULT.json')
    assert x['source']==sha(O/'score/RESULT.json')==read(O/'audit/RESULT.json')['score_sha']
    by={(r['key'],r['arm']):r for r in y['rows']}
    def point(i):
        a,b=[by[f'L{i:02d}',v] for v in ('drive_a','drive_b')]
        assert a['prefix_min']==b['prefix_min']>=.05
        gap=lambda r:max(0.,min(.1,r['future_min']))
        value=(gap(b)-gap(a))*10
        near(value,x['samples'][i]['delta'])
        return value
    def flag(i,arm):
        r=by[f'L{i:02d}',arm]
        return r['outcome']=='arrival' and min(r['gap'])>=.05
    z=list(map(point,range(96)))
    tied=[abs(v)<.01 for v in z]
    opposite=[i for i in range(48) if not any(tied[2*i:2*i+2]) and z[2*i]*z[2*i+1]<0]
    assert opposite==x['reverse']
    switched=[i for i in range(96) if flag(i,'drive_a')!=flag(i,'drive_b')]
    assert len(switched)==x['groups']['all']['switches']
    mis=[]
    for i in range(48):
        a,b=z[2*i:2*i+2]
        if a>=.01 or b<=-.01:mis.append(i)
    out=dict(labels=96,opposite=opposite,counterexample_layouts=mis,changed_keys=switched,
             source=x['source'],signed_delta_slow=mean(z[::2]),signed_delta_fast=mean(z[1::2]),
             safe_by_group={arm:[sum(flag(j,arm) for j in range(k,96,2)) for k in (0,1)]
                  for arm in ('center','drive_a','drive_b')},parameter_changes=0)
    if not x['eligible']:
        assert not F.exists()
        return out
    pred=read(F/'estimate/RESULT.json');audit=read(F/'audit/RESULT.json')
    assert audit['sha']==sha(F/'estimate/RESULT.json') and audit['state']=='AUDIT_PASS'
    assert audit['coverage']['reverse_families']==opposite
    assert all(all(j//2%6==row['fold'] for j in row['test']) for row in pred['folds'])
    p=pred['prediction']
    check={}
    for k,(name,v) in enumerate(zip(pred['arms'],p,strict=True)):
        q=x['decomposition']['metrics'][name]
        if k>1:
            for t,(l,h) in enumerate(pred['endpoints'][k-2]):near(l-h,v[t])
        err=[u-t for u,t in zip(v,z,strict=True)]
        common=mean(((u+w)/2)**2 for u,w in zip(err[::2],err[1::2]))
        timing=mean(((u-w)/2)**2 for u,w in zip(err[::2],err[1::2]))
        near(common,q['mse_common']);near(timing,q['mse_timing'])
        m=audit['metrics'][name]
        near(math.sqrt(common+timing),m['rmse'])
        hit=lambda i: (abs(v[i])>1.e-12 and v[i]*z[i]>0)
        both=sum(hit(2*j) and hit(2*j+1) for j in opposite)
        assert m['reverse']['correct']==both==q['double_correct']
        assert m['direction']['correct']==sum(hit(i) and not tied[i] for i in range(96))
        assert q['changed_hits']==sum(hit(i) for i in switched)
        # Check whether each predicted sign survives the shared offset.
        same_sign=sum(v[2*j]*v[2*j+1]>0 for j in opposite)
        assert same_sign==q['reverse_same_sign']
        check[name]=dict(rmse=m['rmse'],double_correct=both,same_sign=same_sign,
            delta_slow=mean(v[::2]),delta_fast=mean(v[1::2]),changed_hits=q['changed_hits'])
    return dict(**out,prediction=check,passed=audit['passed'],estimate_sha=audit['sha'])
if __name__=='__main__':
    assert os.sched_getaffinity(0)=={14}
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        value=check()
        out=A/'SCALAR.json'
        if not out.exists():
            assert not (A/'LOCAL_READBACK.json').exists()
            with out.open('x') as stream:json.dump(value,stream,indent=2)
        assert read(out)==value
        print(json.dumps(value,ensure_ascii=False))
