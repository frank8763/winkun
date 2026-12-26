"""Fetch selected MIT RVO sources by exact tree and blob identity. Build outside site-packages."""
import os,sys,hashlib,json,subprocess,zipfile,sysconfig,fcntl,traceback,time,shutil
from pathlib import Path
import t906_author as a
import t905_panel as t
from t905_panel import fixed,leases,read,write,base
ROOT=fixed.RUNS/'t911_rvo_build'
DOC=base.DOC/'T911_RVO_PROTOCOL.md'
HERE=Path(__file__).resolve()
TREE='903564097509e3fbdbbb850a3a89729a28377b81'
SUB='56b245132ea104ee8a621ddf65b8a3dd85028ed2'
POL='gym_collision_avoidance/envs/policies/'
def check():
    a.guard()
    assert sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())<128*2**20
def get(url):
    check()
    return subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','18',url])
def tree(repo,sha):
    obj=json.loads(get(f'https://api.github.com/repos/mit-acl/{repo}/git/trees/{sha}?recursive=1'))
    assert obj['sha']==sha and not obj['truncated']
    return {v['path']:v['sha'] for v in obj['tree']}
def blob(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
def build():
    check()
    a.checked_source()
    ROOT.mkdir()
    write(ROOT/'START.json',dict(pid=os.getpid(),startticks=fixed.base.service.startticks(os.getpid()),source=fixed.sha(HERE),protocol=fixed.sha(DOC)))
    primary=tree('gym-collision-avoidance',TREE)
    assert primary[POL+'Python-RVO2']==SUB
    with zipfile.ZipFile(a.WHL) as z:assert blob(z.read(POL+'RVOPolicy.py'))==primary[POL+'RVOPolicy.py']
    src=tree('Python-RVO2',SUB)
    files=[]
    for name,digest in src.items():
        if not (name=='LICENSE' or name.startswith('src/') and name.endswith(('.h','.cpp','.pyx'))):continue
        data=get(f'https://raw.githubusercontent.com/mit-acl/Python-RVO2/{SUB}/{name}')
        assert blob(data)==digest
        p=ROOT/Path(name).name
        with p.open('xb') as f:f.write(data)
        files.append(p)
    write(ROOT/'SOURCES.json',dict(tree=TREE,submodule=SUB,policy=primary[POL+'RVOPolicy.py'],blobs=src))
    tmp=ROOT/'tmp'
    tmp.mkdir()
    os.environ.update(TMPDIR=str(tmp),PYTHONPATH=str(ROOT/'tools'),PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_CACHE_DIR='1')
    def run(cmd):
        check()
        with (ROOT/'build.log').open('ab') as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=f)
            try:
                while proc.poll() is None:
                    if 14 not in leases.resource_sample()[0]:
                        proc.terminate()
                        raise InterruptedError('CPU overlap stopped build')
                    assert time.monotonic()-a.START<295
                    time.sleep(.2)
                assert proc.returncode==0,cmd
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
    run([sys.executable,'-B','-m','pip','install','--only-binary=:all:','--no-deps','--no-compile','--target','tools','Cython==0.29.37'])
    run([sys.executable,'-B','-m','cython','--cplus','-3','rvo2.pyx'])
    binary=ROOT/('rvo2'+sysconfig.get_config_var('EXT_SUFFIX'))
    run(['g++','-O2','-fPIC','-shared','-std=c++14','-I'+sysconfig.get_path('include'),'-I.',*sorted(p.name for p in ROOT.glob('*.cpp')),'-o',binary.name])
    check()
    write(ROOT/'END.json',dict(state='BUILT',binary=base.pin(binary),physics=0,seconds=time.monotonic()-a.START))
    t.receipt([HERE,DOC,a.WHL,*files,ROOT/'SOURCES.json',ROOT/'rvo2.cpp',binary,ROOT/'START.json',ROOT/'END.json',ROOT/'build.log'],ROOT/'LOCAL_READBACK.json')
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not ROOT.exists()
        try:build()
        except BaseException:
            if ROOT.exists():write(ROOT/'FAILED.json',dict(error=traceback.format_exc(),physics=0))
            raise
