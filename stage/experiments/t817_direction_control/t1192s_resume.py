"""Complete only two unentered roles under the same locks and frozen registration."""
from t1178_control import *
import importlib
OUT=R/'t1192s_missing_terms'
RH='52120ddc3ff70c9143509283b0aca5f76fb4be43fe9d6b4498aadda7dcff8c55'
FAIL=OUT/'FAILURE_1797750300196983207.json'
def guard():
    assert sha(OUT/'REGISTRATION.json')==RH and list(OUT.glob('FAILURE*'))==[FAIL]
    assert sha(FAIL)=='736361287323106dd167b51423072c62c4dd66d00515dfcb90261800891b679e' and load(FAIL)['phase']=='MAIN'
    assert not (OUT/'STOP').exists() and sha(S)==load(OUT/'REGISTRATION.json')['prior_status']
    assert (E/'t1192s_batch_entry.py').read_text()==(E/'t1192s_batch.py').read_text().replace('start=ss*Q','base_margin=ss*Q').replace('=start+t.where','=base_margin+t.where').replace('upper,start,post','upper,base_margin,post')
def entry(role):
    signal.signal(signal.SIGALRM,timeout);signal.alarm(145)
    guard()
    assert role==os.environ['STAGE_ROLE'] and os.environ['STAGE_REG_HASH']==RH
    assert os.environ['STAGE_EVIDENCE_DIR']==str(OUT) and (OUT/(role+'_START.json')).is_file()
    assert not (OUT/(role+'.json')).exists() and not (OUT/(role+'_IDENTITY.json')).exists()
    assert sha(OUT/'RESUME.json')==os.environ['STAGE_RESUME_HASH']
    put(OUT/(role+'_IDENTITY.json'),dict(**health(),role=role,resume=os.environ['STAGE_RESUME_HASH']))
    return OUT
def run():
    with locked():
        guard()
        reg=load(OUT/'REGISTRATION.json')
        assert not (OUT/'MAIN_IDENTITY.json').exists() and not (OUT/'RESULT_START.json').exists()
        assert not (OUT/'RESUME.json').exists() and not (OUT/'MAIN.json').exists()
        verify(reg['pins']);retire(reg['retired']+[[reg['pid'],reg['ticks']]])
        earlier={'COLD5':'c233c872beca904bb088588e8540398b7cf625bdb5c6f413e9c2f23136cd5cc6',
                 'MAIN5':'c5ca66ffe07382cd1c0f6837f3693388b4366e317a8efa9a6477922c04bd9e67',
                 'CHECK':'e0bb1bcfcf8f42bddb156d1bf828212872b658b5b006e3934684a025eeeda860',
                 'INDEPENDENT':'5e03e3ddeccdf74e47b5491eaaeec47a37f53f21445654cd3b6a17493a02f3c5'}
        done={}
        for key,h in earlier.items():
            f=OUT/(key+'.json');assert sha(f)==h
            d=load(f);retire([(d['pid'],d['ticks'])]);done[rel(f)]=h;done.update(d.get('arrays',{}))
        verify(done)
        files=[Path(__file__).resolve(),E/'t1192s_batch_entry.py',D/'T1192S_ENTRY_INCIDENT.md',*OUT.iterdir()]
        pins={rel(p):sha(p) for p in files}
        put(OUT/'RESUME.json',dict(**BASE,**health(),prior=RH,pins=pins,attempted_before_entry=1,
             allowed=['MAIN','RESULT'],failure=rel(FAIL),same_budget=True))
        reshash=sha(OUT/'RESUME.json')
        try:
            for role,mod in [('MAIN','t1192s_batch_entry'),('RESULT','t1192s_summary')]:
                guard();verify(pins);verify(reg['pins']);verify(done)
                suffix='_RESUME_START.json' if role=='MAIN' else '_START.json'
                put(OUT/(role+suffix),dict(**health(),registration=RH,resume=reshash,code_sha256=sha(E/(mod+'.py'))))
                env=dict(os.environ,STAGE_EVIDENCE_DIR=str(OUT),STAGE_ROLE=role,STAGE_REG_HASH=RH,STAGE_RESUME_HASH=reshash,
                    CUDA_VISIBLE_DEVICES=DEVICE if role=='MAIN' else '',CUDA_CACHE_DISABLE='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
                subprocess.run([sys.executable,'-B',__file__,mod],env=env,timeout=150,check=True)
                p=OUT/(role+'.json');d=load(p);retire([(d['pid'],d['ticks'])])
                assert d['role']==role and d['cpu']==[14] and d['registration']==RH and all(d[k]==v for k,v in BASE.items())
                done[rel(p)]=sha(p);print(role,sha(p),d['status'],flush=True)
                assert bytes_used(OUT)<92*2**20
            guard();verify(pins);verify(done);verify(reg['pins'])
            put(OUT/'CLOSEOUT.json',dict(**BASE,**health(),registration=RH,resume=reshash,completed=done,
                failures_before_identity=1,dispatches=dict(COLD5=1,MAIN5=1,CHECK=1,INDEPENDENT=1,MAIN=2,RESULT=1),
                attempts={k:1 for k,_ in reg['roles']},attempt_definition='entered_scientific_body',bytes_before_close=bytes_used(OUT)))
        except BaseException:
            put(OUT/('FAILURE_'+str(time.time_ns())+'.json'),dict(phase=role,trace=traceback.format_exc(),**BASE,**who()))
            raise
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:
        assert sys.argv[1]=={'MAIN':'t1192s_batch_entry','RESULT':'t1192s_summary'}[os.environ['STAGE_ROLE']]
        job=importlib.import_module(sys.argv[1]);job.start=entry;job.main()
