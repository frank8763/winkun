"""Create S6 verification archive without exporting raw simulator logs or control weights."""
import hashlib
import io
import json
import sys
import fcntl
import subprocess
import tempfile
from pathlib import Path
import zipfile

from t1073_analysis import OLD, NEW, DEV, PAPER, D, R, guard, read, assemble, _sha
from t1073_analysis import records_from, original_receipt

E=Path(__file__).resolve().parent
OUT=D/'T1073_Supplement_S6.zip'

README="""S6    Longitudinal response to rear-pedestrian speed

Use Python 3.10+ with NumPy. Extract the archive and run
    python -B reproduce.py
The script checks the manifest, predicts each prefix independently, verifies the two
panels against sealed values and recomputes threshold and paired comparisons.
The readout is frozen. No simulation, optimizer, refit or action selection occurs.
The original models used 270-degree lidar and relative goal / proprioceptive data.
Each prefix has 19 rows. Columns 0-55 and 117-118 of the original observation
are retained, in that order. Every other coordinate is zero-filled on replay.
The frozen file contains only readout parameters, without the navigation policy.

retrospective = T1071 (previously examined cases)
independent = T1073 (new test, no model or threshold selection)
The four geometries in each panel are repeated under two front speed levels,
two frozen controllers, two rear speeds and two reflections. Use zero-based
row IDs. For a slow row i with i mod 4 < 2 its fast counterpart is i + 2.
The geometry index is floor(i/8) mod 4. Treat the 32 pairs as repeated measures.
Arms in the outcome files are C, B, A, U. Reported decision arrays use U, A.
U restores drive at 3.6 s, A reduces it until 6 s. The point and paired losses
replace U alone. The shadow readout replaces both. Truth requires arrival with
minimum clearance >=0.05 m. The readout requires a lower value >0.05+1e-12 m.
An exact swap requires the full correct action sets at both ends of the pair.
Targets contain the first 12 relative poses in metres and radians for U and A.
The longitudinal metric is the RMSE of fast-minus-slow displacement in mm.
The source data are controlled simulator summaries, not independent field trials.
This archive reproduces forecast and scoring only, not physical acquisition,
development fits or prior decisions about the experimental design.
"""

def main():
    guard()
    final=read(PAPER/'NUMERICAL_CHECK.json')
    parts={}
    def add(k,z):
        parts[k]=json.dumps(z,allow_nan=False,separators=(',',':')).encode()
    def src(name):return (E/(name+'.py')).read_text()
    for name in ('t1005_beams','t1057_risk','t1065_margin','t1067_motion','t1069_align'):
        parts[name+'.py']=(E/'paper_t1068/tmp/S5'/(name+'.py')).read_bytes()
    x=src('t1072_residual')
    parts['t1072_residual.py']=(x[:x.index('def fit(')]+x[x.index('def estimate('):x.index('def synthetic(')]).encode()
    parts['reproduce.py']=src('t1073_reproduce').encode()
    parts['README.txt']=README.encode()
    add('frozen.json',dict(old=read(R/'t1057_split/vector.json')['output']['folds']['3']['model'],
      history=read(R/'t1065_cal/BUFFER.json')['q'],pose=read(R/'t1067_pose/FROZEN.json')['main']['model'],
      margins=read(R/'t1069_align/calibrate/RESULT.json')['main']['motion'],new=read(DEV/'FROZEN.json')['main']))
    for tag,root in [('retrospective',OLD),('independent',NEW)]:
        guard()
        assert final['receipts'][root.name]['sha256']==_sha(original_receipt(root))
        rows=records_from(root)
        add(tag+'_prefix.json',[v['prefix'] for v in rows])
        add(tag+'_outcomes.json',[dict(arms=v['arms'],target=v['target']) for v in rows])
        p=read(root/'FORECAST.json')['rows']
        extra=read(DEV/'revisit/RESULT.json')['rows'] if root==OLD else p
        expected={}
        for name in ('frozen','direct','paired','shadow'):
            if name=='frozen':pred=p if root==OLD else [v['frozen'] for v in p]
            elif name=='paired' and root==NEW:pred=p
            else:pred=[v[name] for v in extra]
            panel=final[tag]
            model=panel['methods'][name]
            rear=model['contrasts']['rear']
            expected[name]=dict(bounds=[v['adjusted'] for v in pred],points=[v['joint'] for v in pred],
                counts=dict(positive=panel['safe'],kept=model['kept'],false=model['false'],exact=model['exact'],
                 swaps=rear['swap'],caught=rear['caught'],fake=rear['fake'],rev_hit=rear['rev_hit'],same_hit=rear['same_hit']))
            if name!='shadow':
                expected[name]['response_rmse_mm']=panel['U']['methods'][name]['rmse']
        add(tag+'_expected.json',expected)
    for name,b in parts.items():
        assert all(t not in b for t in (b'/home/',b'http://',b'https://',b'@gmail',b'@gznu'))
    parts['SHA256SUMS.txt']=''.join(hashlib.sha256(b).hexdigest()+'  '+name+'\n' for name,b in sorted(parts.items())).encode()
    total=sum(map(len,parts.values()))
    assert total < 8*2**20
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for name,b in sorted(parts.items()):
            z.writestr(zipfile.ZipInfo(name,date_time=(2026,12,17,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED)
    with tempfile.TemporaryDirectory(dir=PAPER) as tmp:
        with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as z:
            assert z.testzip() is None and set(z.namelist())==parts.keys()
            z.extractall(tmp)
        proc=subprocess.run([sys.executable,'-B','reproduce.py'],cwd=tmp,timeout=180,
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        assert proc.returncode==0,proc.stderr.decode()
        assert proc.stdout.splitlines()[-1].startswith(b'PASS: 128')
        for name,body in parts.items():assert (Path(tmp)/name).read_bytes()==body
    for f,data in [(OUT,stream.getvalue()),(PAPER/'S6_READBACK.txt',proc.stdout)]:
        if f.exists():assert f.read_bytes()==data
        else:
            with f.open('xb') as out:out.write(data)
        assert f.read_bytes()==data
    print(len(parts),total,OUT.stat().st_size,_sha(OUT),proc.stdout.splitlines()[-1])

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

