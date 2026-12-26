"""Post-seal T1206 continuation. No launch of the prior program."""
from t1206_transfer import *
import inspect
PRO=D/'T1206A_LABEL_RECOVERY.md'
OUT=R/'t1206a_label_recovery'
def corrected(src,tag):
    guard(O)
    oof=array(O/(('COLD_READ' if tag=='COLD' else 'MAIN_READ')+'_original.npy'))
    pred=array(B/(tag+'_FIT_prediction.npy'))[:,:,CH]
    lengths=array(B/(tag+'_FIT_lengths.npy'))
    residual=array(B/(tag+'_FIT_residual.npy'))[:,:,CH]
    expected=load(A/('SUP_'+tag+'.json'))['data']
    assert residual.shape==oof.shape==(648,300,4) and pred.shape==(572,300,4)
    return oof,pred,lengths,residual,expected

def check_source():
    a=inspect.getsource(post)
    assert a.replace("def post(","def corrected(").replace("array(O/('COLD_READ'", "array(O/(('COLD_READ'").replace("+'_original.npy')","+'_original.npy'))")==inspect.getsource(corrected)
    assert all((O/(tag+'_READ_original.npy')).is_file() for tag in ['COLD','MAIN'])
def register():
    check_source()
    assert sha(PRO)=='db8853677c04a46b78a467cf3e4f3f83f26b6d2648a0e3912f9f8e48ac01001d'
    assert sha(O/'REGISTRATION.json')=='b65db1470cba026b8ced88e675b0ca7913506203f25e3cd13fdc25e7f66b6969'
    assert sha(O/'CHECK_SEAL.json')=='93dd4e5ae7eeeb8da64de342b167ac0702e83fb9757834acd3bab0accb487631'
    assert sha(O/'INDEPENDENT_TRACE.json')=='72f075838545408f8fb133d672f7b4f206a16b2cb73322fee53d837d07b9ebd2'
    assert sha(O/'FAILURE_1797776722268845174.json')=='ba20f5b2a482a59e6aadf9f1128f1afbb9fea36b7a4136d05766bfb07d164867'
    assert len(list(O.iterdir()))==16 and not any((O/s).exists() for s in ('INDEPENDENT.json','MAIN_START.json','RESULT.json','STOP'))
    r=load(O/'REGISTRATION.json');guard(O)
    pairs=set(map(tuple,r['retired']))
    pins=r['pins'].copy()
    for p in O.iterdir():
        pins[rel(p)]=sha(p)
        if p.suffix=='.json':
            x=load(p)
            pairs.add((x['pid'],x['ticks']))
    assert bytes_used(O)<32*2**20
    pins[rel(PRO)]=sha(PRO)
    pins[rel(Path(__file__).resolve())]=sha(Path(__file__).resolve())
    return pins,pairs,r['source']
def proceed():
    role=os.environ['STAGE_ROLE']
    out=start(role)
    assert out==OUT
    guard(O);check_source()
    assert load(O/'CHECK_SEAL.json')['wall_ns']<load(out/'REGISTRATION.json')['wall_ns']
    if role=='RESULT':
        x,y=[load(out/(k+'.json')) for k in ('COLD_ATTRIB','MAIN_ATTRIB')]
        assert x['wall_ns']<load(out/'MAIN_ATTRIB_START.json')['wall_ns'] and not x['read_other'] and not y['read_other']
        st=stat()
        match(x['findings'],y['findings'],st)
        f=x['findings']
        finish(out,role,'MATCH_DIAGNOSTIC_ONLY',comparison=st,summary=score_summary(f),
               distribution=f['distribution'],cases=f['cases'],order_mm=f['order_mm'],
               registration_gate=False,training_authorized=False,physics=0,policy_queries=0)
    else:
        if role=='COLD_ATTRIB':
            assert not (out/'MAIN_ATTRIB_START.json').exists()
            import t1206_reference as calc
        else:
            assert role=='MAIN_ATTRIB'
            import t1206_vector as calc
        assert calc.post is post
        calc.post=corrected
        data,prior=calc.analyze(load(out/'REGISTRATION.json')['source'])
        finish(out,role,'DIAGNOSTIC',findings=data,read_other=False,prior=prior,
               grid_label_rows=482808,labels_read=True,physics=0,policy_queries=0)
if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        try:proceed()
        except BaseException:
            put(OUT/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**BASE,**who(),trace=traceback.format_exc()))
            raise
    else:
        launch('T1206A',OUT.name,PRO,PRIOR,register,[[k,'t1206a_resume.py'] for k in ('COLD_ATTRIB','MAIN_ATTRIB','RESULT')],
               dict(MiB=64,seconds=450,physics_limit=0,policy_queries_limit=0,optimizer_steps=0,actor_updates=0,
                    grid_labels_per_route=482808,new_forecasts=0,tolerance=1e-9,training_authorized=False))
