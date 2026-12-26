"""Continue only the unstarted physical blocks after EGL admission failed, same hard deadline."""
from t1178_control import *
import t1233_control as c
base=c.O
with locked():
    adm=health()
    own=load(base/'OWNER.json')
    assert sha(base/'REGISTRATION.json')==own['registration']=='3d249532eef3a76466bd955654c32828c5728e97b2bd96f069495f80f7af7d8c'
    assert sha(base/'FAILED.json')=='1042efc0b73e8e0e132e7b347d65856e7bf47015424b60f7102a6240950b6201'
    assert load(base/'FAILED.json')['steps_written']==0
    assert not any(base.rglob('steps.u8')) and not any(base.rglob('decisions.jsonl')) and not (base/'CAL/AUDIT_RESET/RESULT.json').exists()
    assert 'llvmpipe' in (base/'CAL/AUDIT_RESET_14.log').read_text()
    assert load(base/'SYNTH/INDEP.json')==load(base/'SYNTH/PRIMARY.json')
    prior=[(own['pid'],own['ticks'])]
    for f in base.rglob('*_START.json'):prior.extend([(a,b) for a,b,d in load(f)['workers']])
    retire(prior)
    c.until=own['until'];c.regsha=own['registration']
    registration=load(base/'REGISTRATION.json')
    c.src=registration['pins'];verify(c.src)
    c.CODE=E/'t1233_resume_worker.py'
    original=(E/'t1233_worker.py').read_text()
    assert c.CODE.read_text()==original.replace("O=R/'t1233_visible_boundary'","O=R/'t1233_visible_boundary'/'CONTINUE'").replace("O/'REGISTRATION.json'","O.parent/'REGISTRATION.json'").replace("not (O/'STOP').exists()","not (O/'STOP').exists() and not (O.parent/'STOP').exists()")
    c.src.update(c.pinfiles([*base.rglob('*'),c.CODE,Path(__file__).resolve(),D/'T1233_EGL_CONTINUATION.md',E/'t1167_continue.py']))
    os.environ.update(STAGE_SERVICE_PID=str(os.getpid()),NUMEXPR_NUM_THREADS='1',PYOPENGL_PLATFORM='egl',MUJOCO_GL='egl',
        LIBGL_ALWAYS_SOFTWARE='1',__EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
        EGL_PLATFORM='surfaceless',GALLIUM_DRIVER='llvmpipe',LP_NUM_THREADS='1',MESA_SHADER_CACHE_DISABLE='true')
    out=c.O=base/'CONTINUE'
    assert not (base/'STOP').exists() and time.monotonic()<c.until
    out.mkdir()
    try:
        put(out/'OWNER.json',dict(**who(),until=c.until,registration=c.regsha,admission=adm,pins=c.src,retired=prior))
        seen=set()
        cal=c.stage_run('CAL',84,seen)
        put(out/'Q95.json',dict(q=cal['q'],rank=cal['rank'],maxima=cal['maxima'],check=sha(out/'CAL/COMPARE.json'),**who()))
        c.qsha=sha(out/'Q95.json')
        if cal['q'] is None:
            put(out/'RESULT.json',dict(reason='INSUFFICIENT_CALIBRATION',steps=cal['steps'],training_authorized=False))
        else:
            dev=c.stage_run('DEV',192,seen)
            assert sha(out/'Q95.json')==c.qsha
            put(out/'RESULT.json',dict(**c.summarize(dev),steps=cal['steps']+dev['steps'],q=cal['q'],
                  dev_comparison=sha(out/'DEV/COMPARE.json'),actor_updates=0,critic_updates=0,optimizer_steps=0))
        put(out/'CLOSEOUT.json',dict(registration=c.regsha,end=c.check(),seconds=time.monotonic()-c.until+1200,**who()))
    except BaseException:
        put(out/'FAILED.json',dict(error=traceback.format_exc(),steps_written=sum(p.stat().st_size for p in out.rglob('steps.u8')),**who()))
        raise
