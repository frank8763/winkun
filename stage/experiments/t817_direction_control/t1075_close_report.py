"""Read back published S7, check linked artifacts and reconcile printed counts."""
import re, zipfile, hashlib, tempfile, subprocess, sys, time, fcntl
from pathlib import Path
from t1075_report import (P,E,D,H,V,R,FIG,ZIP,verify,read,t,guard,_sha,extract,
                           repro,reconcile,CASES,np,json)
HERE=Path(__file__).resolve()
RESULTS=[D/'T1074_SEPARATE_RESULTS.md',D/'T1075_MOTION_RESULTS.md',D/'T1075_MANUSCRIPT_ADDENDUM.md']
SEAL=P/'LOCAL_READBACK.json'

def links(after):
    found=[]
    for f in RESULTS:
        for path in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            p=(f.parent/path).resolve()
            assert p.is_relative_to(R.parents[2])
            assert (p==SEAL and not after) or (p.is_file() and p.stat().st_size),p
            found.append(p)
    return len(found)

def reconcile_text(a,b,data,out):
    ch,me,en=[p.read_text() for p in RESULTS]
    for k in ('old','direct','paired','B','S','I','J'):
        m=a['metrics']['all']['table'][k]
        fields=[*(f'{m[u]:.4f}' for u in ('absolute','change','amplitude')),str(m['sign']),
                f"{m['median']:.3f} / {m['p90']:.3f}",f"{m['front_mae']:.4f}"]
        assert '|'+'|'.join(fields)+'|' in ch.replace('**',''),(k,fields)
        fields=[*(f'{m[u]:.3f}' for u in ('absolute','change','amplitude')),
                str(m['sign'])]
        assert '|'+'|'.join(fields)+'|' in en,(k,fields)
    for name in ('1048','1051','1054'):
        row=a['metrics'][name];m=row['table']
        vals=[row['zero'],m['old']['change'],m['I']['change'],m['I']['absolute']]
        assert '|T'+name+'|'+''.join(f'{x:.3f}|' for x in vals)+str(m['I']['sign'])+'/384|否|' in ch
    for k in CASES:
        u,v=[z['arms'][k] for z in out['retrospective'].values()]
        line=f"|{u['kept'][0]} / {u['false'][0]}|{len(u['caught'])} / {len(u['fake'])}|{v['kept'][0]} / {v['false'][0]}|{len(v['fake'])}|"
        assert line in me,(k,line)
    p=data['panels']['T1071']
    for i in [3,9,11,36,38]:
        vals=[p['measured'][i][0]]+[p['lower'][k][i][0] for k in ['I','mean','difference','both','late']]
        assert '|'+''.join(f'{x*1000:.3f}|' for x in vals) in me,i
    for k,pan in b['panels'].items():
        y=pan['I'];x=y['tables']['calibrated'];rank=y['ranks']['joint']
        assert not rank['ties'] and not y['ties'] and not y['missing']
        assert all(y['truth']==g['truth'] and x['kept'][1]==g['tables']['calibrated']['kept'][1]==32
                   and g['tables']['calibrated']['false'][1]==0 for g in pan.values())
        yes=y['safe'][0];ss=len(y['swap'])
        line=f"|{k}|{x['kept'][0]}/{yes}|{x['false'][0]}/{64-yes}|{len(x['exact'])}/64|"
        line+=''.join(f'{len(rank[q])}/{len(y[q])}|' for q in ('reverse','same'))
        line+=(f"{len(x['swap'])}/{ss}" if ss else 'No positives')+f"|{y['events']['swap']['false']}|"
        assert line in en,line
    assert all(q['old']['calibrated']==q['I']['calibrated'] for q in read(H/'solve/RESULT.json')['rows'])
    for tag,k in [('T1071','t1071_cross'),('T1073','t1073_cross')]:
        old=read(R/k/'FORECAST.json')['rows']
        old=[w if tag=='T1071' else w['frozen'] for w in old]
        panel=data['panels'][tag]
        for i,z in enumerate(old):
            assert all(panel['lower'][method][i][1]==z['adjusted'][1] for method in CASES)

def main():
    guard()
    a,b,receipts=verify()
    q=read(P/'NUMERICAL_CHECK.json')
    assert q['originals']==receipts and q['zip_sha256']==_sha(ZIP) and q['fig_sha256']==_sha(FIG)
    d=extract(a,b)
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        assert z.read('reproduce.py')==(E/'t1075_reproduce.py').read_bytes()
        assert json.loads(z.read('motion.json'))==d and json.loads(z.read('expected.json'))==q['verified']
        with tempfile.TemporaryDirectory(dir=P) as tmp:
            z.extractall(tmp)
            guard()
            pr=subprocess.run([sys.executable,'-B','reproduce.py'],cwd=tmp,capture_output=True,timeout=120)
            assert pr.returncode==0 and pr.stdout==(P/'S7_READBACK.txt').read_bytes()
    out=repro.summary(d)
    repro.same(out,q['verified'])
    assert reconcile(a,b,d,out)==q['matched']==[15,4,10,3]
    reconcile_text(a,b,d,out)
    assert links(False)>20
    files=[HERE,E/'t1075_reproduce.py',E/'t1075_report.py',H/'LOCAL_READBACK.json',V/'LOCAL_READBACK.json',
           *RESULTS,ZIP,FIG,P/'NUMERICAL_CHECK.json',P/'S7_READBACK.txt']
    assert sum(f.stat().st_size for f in files)<15*2**20
    guard()
    if sys.argv[1]=='seal':
        assert not SEAL.exists()
        t.receipt(files,SEAL)
    if SEAL.exists():
        t.check_receipt(SEAL)
        seal=read(SEAL)
        assert seal['bytes']+SEAL.stat().st_size<16*2**20
        print('SHA256',_sha(SEAL),len(seal['members']),seal['bytes'],links(True))
    print('PASS',q['matched'],pr.stdout.splitlines()[-1])
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('check','seal')
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
