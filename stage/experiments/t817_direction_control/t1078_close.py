"""Check tables against the cold path before sealing the local S8 record."""
import fcntl,sys,zipfile,re,time,subprocess,tempfile,json
from pathlib import Path
from t1078_verify import P,F,G,W,OLD,R,E,D,guard,check,t,read,_sha
from t1078_paper import ZIP,FIG,assemble,reconcile
CN=D/'T1076_RESIDUAL_RESULTS.md'
EN=D/'T1078_MANUSCRIPT_ADDENDUM.md'
SEAL=P/'LOCAL_READBACK.json'

def links(after):
    count=0
    for f in [CN,EN]:
        for q in re.findall(r'\]\(([^)]+)\)',f.read_text()):
            if q.startswith('https://'):continue
            p=(f.parent/q).resolve()
            assert p.is_relative_to(R.parents[2])
            assert (not after and p==SEAL) or (p.is_file() and p.stat().st_size),p
            count+=1
    return count

def tables():
    cn=CN.read_text();en=EN.read_text()
    a=read(F/'audit/RESULT.json')
    assert sum(not x for x in a['gates'].values())==9 and len(a['gates'])==15
    def line(values):
        return '|'+''.join((format(z,'.3f') if isinstance(z,float) else str(z))+'|' for z in values)
    for k,v in a['metrics']['all']['table'].items():
        per=v['periods']
        tail=[per[x]['err'] for x in ('full','late','within')]+[per[x]['direction'] for x in ('late','within')]
        assert line([v['point'],v['mean'],*tail]) in cn and line([v['point'],*tail]) in en,k
    b=read(G/'audit/RESULT.json')['results']
    for k,v in b.items():
        d=v['results']['P']['delta']
        assert line([d[x] for x in ('inherited','added','cross','total')]) in cn
    for k,v in a['retrospective'].items():
        tab=v['P']['tables']['calibrated']
        assert all(tab==v[j]['tables']['calibrated'] for j in ('R','T'))
        assert not v['P']['missing'] and not v['P']['ties'] and not v['P']['ranks']['joint']['ties']
    p=read(G/'prefixqr/RESULT.json')['T1071']
    obs=read(R/'t1071_cross/read/RESULT.json')
    for i in (3,11,36,38):
        q=obs[i]['arms'][3]
        assert line([f'L{i:02d}',1000*min(*q['gap'],q['third']),*[1000*p[i]['cases'][k]['adjusted'][0] for k in ('P','early','late','both')]]) in cn
    c=read(W/'audit/RESULT.json')['results']
    for k,v in c.items():
        assert line([v['n'],*[v['late'][j]['same'] for j in ('pastC','pastX','C','W')]]) in cn,k
    for v in c['T1071']['pairs']:
        if v['low'] in (1,9,36):
            vals=[f'{w:+.3f}'.replace('-','−') for row in v['windows'][1:] for w in row[:3]]
            assert line(vals) in cn,vals
    for i,z in enumerate(read(F/'solveqr/RESULT.json')['rows']):
        assert z['i']==i and z['P']['adjusted'][1]==z['old']['adjusted'][1]
    rev=read(F/'revisitqr/RESULT.json');pri=read(OLD/'revisitqr/RESULT.json')
    for tag,v in rev.items():
        for x,y in zip(v['rows'],pri[tag]['rows'],strict=True):
            assert x['P']['adjusted'][1]==y['I']['adjusted'][1]
    return links(False)
def main():
    guard()
    rec=check();v=read(P/'VERIFY_END.json')
    assert rec==v['originals'] and v['gpu']['enabled'] and v['gpu']['knots']==18432
    assert sum(u['samples'] for u in rec.values())==226 and not any(u['overlap'] for u in rec.values())
    assert sum(u['starts'] for u in rec.values())==120
    q=read(P/'NUMERICAL_CHECK.json')
    assert q['archive_sha']==_sha(ZIP) and q['figure_sha']==_sha(FIG)
    assert q['receipts']==rec
    reconcile(q['verified'])
    count=tables()
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        assert z.read('reproduce.py')==(E/'t1078_reproduce.py').read_bytes()
        assert json.loads(z.read('inputs.json'))==assemble() and json.loads(z.read('expected.json'))==q['verified']
        with tempfile.TemporaryDirectory(dir=P) as tmp:
            z.extractall(tmp)
            guard()
            r=subprocess.run([sys.executable,'-B','reproduce.py'],cwd=tmp,capture_output=True,timeout=90)
            assert r.returncode==0 and r.stdout==(P/'S8_READBACK.txt').read_bytes()
    files=[Path(__file__).resolve(),E/'t1078_reproduce.py',E/'t1078_paper.py',E/'t1078_verify.py',
           CN,EN,ZIP,FIG,*[h/'LOCAL_READBACK.json' for h in (F,G,W)],
           *sorted(f for f in P.iterdir() if f!=SEAL)]
    assert sum(f.stat().st_size for f in files)<15*2**20
    guard()
    if sys.argv[1]=='seal':
        assert not SEAL.exists()
        assert time.time_ns()-read(P/'VERIFY_START.json')['start']<900*10**9
        t.receipt(files,SEAL)
    if SEAL.exists():
        t.check_receipt(SEAL)
        seal=read(SEAL)
        assert len(files)==len(seal['members']) and seal['bytes']+SEAL.stat().st_size<16*2**20
        assert links(True)==count
        print('READBACK',_sha(SEAL),len(files),seal['bytes'])
    print('TABLES PASS',count,'links',r.stdout.splitlines()[-1])
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert __debug__ and sys.argv[1] in ('check','seal')
        main()
