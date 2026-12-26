"""Continue only the unentered computation of the one T1176 registration."""
from t1168_io import *
from t1162_control import locked,who,put,verify,retire,signal,timeout,sys,subprocess,traceback,bytes_used,S,DEVICE,BASE
O=R/'t1176_goal_frame'
RH='8c67ecdc35d3aa08ad04db88a0474ef3bf3ea3c542f0b946f0b96a4c0839048e'
FAIL='FAILURE_1797738392852043710.json'
OLD={'REGISTRATION.json':RH,FAIL:'d5b6005a0bdef882e91fdae1dc88abe6b0bac6e87611a4bbe7ca426dd43caad4',
     'INDEPENDENT_START.json':'9ea285571baf519ce24a3434340bf81e4bdbb1bf698db0c064e7021962c1cb5a'}
def check():
    verify({rel(O/k):h for k,h in OLD.items()})
    assert {p.name for p in O.glob('FAILURE*')}=={FAIL} and not (O/'STOP').exists()
    assert sha(S)==load(O/'REGISTRATION.json')['prior_status']
def mark(role):
    return O/('INDEPENDENT_RESUME_START.json' if role=='INDEPENDENT' else role+'_START.json')
def admit(role):
    signal.signal(signal.SIGALRM,timeout);signal.alarm(145)
    check()
    assert os.environ['STAGE_ROLE']==role and os.environ['STAGE_REG_HASH']==RH
    assert sha(O/'CONTINUATION.json')==os.environ['STAGE_RESUME']
    assert not (O/(role+'.json')).exists() and load(mark(role))['registration']==RH
    put(O/(role+'_IDENTITY.json'),dict(**health(),role=role))
    return O
def main():
    with locked():
        signal.signal(signal.SIGALRM,timeout);signal.alarm(150)
        check()
        assert {p.name for p in O.iterdir()}==set(OLD)
        r=load(O/'REGISTRATION.json')
        retire(r['retired']+[(r['pid'],r['ticks'])]);verify(r['pins'])
        raw=(E/'t1176_cold.py').read_text()
        assert (E/'t1176_cold_continued.py').read_text()==raw.replace('start,axis=car','origin,axis=car').replace('1.2*w-start','1.2*w-origin')
        extra={rel(p):sha(p) for p in [E/'t1176_resume.py',E/'t1176_cold_continued.py',D/'T1176_ZERO_HANDOFF.md']}
        put(O/'CONTINUATION.json',dict(**health(),original=OLD,extra=extra,entered_before=0,registration=RH))
        ch=sha(O/'CONTINUATION.json')
        done={}
        try:
            for role,fn in r['roles']:
                check(); verify(r['pins']);verify(extra);verify(done)
                if role=='INDEPENDENT':fn='t1176_cold_continued.py'
                put(mark(role),dict(**health(),registration=RH,code_sha256=sha(E/fn),continuation=ch))
                signal.alarm(0)
                env=dict(os.environ,STAGE_REG_HASH=RH,STAGE_RESUME=ch,STAGE_ROLE=role,CUDA_CACHE_DISABLE='1',
                         TORCH_DEVICE_BACKEND_AUTOLOAD='0',CUDA_VISIBLE_DEVICES=DEVICE if role=='MAIN' else '')
                with (O/(role+'_CONTINUED.log')).open('xb') as log:
                    subprocess.run([sys.executable,'-B',__file__,fn],env=env,timeout=149 if role=='INDEPENDENT' else 150,
                                   check=True,stdout=log,stderr=subprocess.STDOUT)
                signal.alarm(150)
                dst=O/(role+'.json');raw=load(dst)
                retire([(raw['pid'],raw['ticks'])])
                assert raw['cpu']==[14] and raw['registration']==RH and raw['role']==role
                assert all(raw[k]==v for k,v in BASE.items())
                done[rel(dst)]=sha(dst)
                print(role,raw['status'],sha(dst),flush=True)
                assert bytes_used(O)<12*2**20
            check();verify(done);verify(extra);verify(r['pins'])
            assert sha(O/'CONTINUATION.json')==ch
            put(O/'CLOSEOUT.json',dict(**BASE,**health(),registration=RH,continuation=ch,completed=done,
                 attempts=dict(INDEPENDENT=1,MAIN=1,RESULT=1),process_attempts=dict(INDEPENDENT=2,MAIN=1,RESULT=1)))
        except BaseException:
            put(O/('FAILURE_'+str(time.time_ns())+'.json'),dict(**BASE,**who(),phase=role,trace=traceback.format_exc()))
            raise
        finally:signal.alarm(0)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:
        import importlib
        fn=sys.argv[1]
        assert sha(E/fn)==load(mark(os.environ['STAGE_ROLE']))['code_sha256']
        task=importlib.import_module(fn[:-3])
        task.start=admit
        task.run()
