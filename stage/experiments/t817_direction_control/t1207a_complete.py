"""Recover the unavailable label buffer, score once, compare with sealed T1207."""
from t1207_six import *
import inspect
import re

OLD=OUT
NEW=R/'t1207a_sealed_completion'
DOC=D/'T1207A_SEALED_COMPLETION.md'
ANCHORS={
 'REGISTRATION.json':'2371af5d9cc7d49bf512c959aac84671982ee59942741e39d6b8a57dcc8c4dee',
 'CHECK_SEAL.json':'f728481ebe972148a1210bddeb132b458f46ba4439caa75762173bedaac50b5e',
 'INDEPENDENT.json':'de18d9791279f2e939784a3aca3bc586be823552d1cadc593b9cec95e40f3166',
 'MAIN_TRACE.json':'96b6c7d8d8b53203bad4f90d69805231cbdbab3d56c2c062dc9a38d034e6e5ca',
 'FAILURE_1797777261195022953.json':'2e73f6a6e4d01af926da5f04fa6f4a7ccabf25d13dfc563472aca9c806d0a55c'}
def corrected_reference(tag,tgt,l,keys,stats):
    prior=load(PRE/('COLD_ATTRIB.json' if tag=='COLD' else 'MAIN_ATTRIB.json'))['findings']
    ref=load(A/('SUP_'+tag+'.json'))['data']['rows']
    st=stat()
    for i,n in enumerate(keys[1],648):
        assert int(l[i])==ref[n]['length']
        match(float(-tgt[i,l[i]-1]),ref[n]['end_signed'][0][1],st)
    for key in ('original','grid'):
        for m in ['prefix','terminal','steps_1_100','steps_101_200','steps_201_300']+['fold_'+str(i) for i in range(5)]:
            a=prior[key][m]
            b=stats[key][m]
            assert a['n']==b['n']
            match(b['errors'][:2],[[a['yaw_mrad'][v+'_'+q] for q in ['mae','rmse']] for v in ['base','joint']],st)
    return st

def guard():
    assert len(list(OLD.iterdir()))==35 and not any((OLD/f).exists() for f in
        ['MAIN.json','RESULT_START.json','RESULT.json','CLOSEOUT.json','STOP'])
    assert all(sha(OLD/f)==h for f,h in ANCHORS.items())
    assert 'Other research line overlaps Stage physical cores' in load(OLD/'MAIN_TRACE.json')['trace']
    assert inspect.getsource(check_reference).replace('def check_reference(', 'def corrected_reference(').replace(
        "'MAIN.json'","'MAIN_ATTRIB.json'")==inspect.getsource(corrected_reference)
    assert (PRE/'MAIN_ATTRIB.json').is_file() and not (PRE/'MAIN.json').exists()
    fence()

def register():
    guard()
    assert sha(DOC)=='fc68c5642d7111904e0eb84ab36e5ad4bc896bb601b1a4d0ea607cf7b38324ab'
    r=load(OLD/'REGISTRATION.json')
    pins=r['pins'].copy()
    ids=set(map(tuple,r['retired']))
    for p in OLD.iterdir():
        pins[rel(p)]=sha(p)
        if p.suffix=='.json' and p.name!='INDEPENDENT.json':
            a=load(p)
            ids.add((a['pid'],a['ticks']))
    assert len(ids)==37 and bytes_used(OLD)<64*2**20
    assert sha(PRO)==pins[rel(PRO)] and rel(PRE/'MAIN_ATTRIB.json') in pins
    return pins,ids,r['source']

def restore(src):
    keys=sorted(src['files']['grid'])
    assert len(keys)==572
    digests={};lengths=[]
    for i,k in enumerate(keys):
        if i%40==0:health()
        path=(ROOT/src['files']['grid'][k]).with_name('ticks.jsonl.gz')
        prev=None
        seq=[]
        with gzip.open(path) as f:
            for step,row in enumerate(f,1):
                if step<600:continue
                assert 600<=step<=900 and int(re.search(rb'"step":(\d+)',row)[1])==step
                assert abs(float(re.search(rb'"time":([-+0-9.eE]+)',row)[1])-step/500)<1e-10
                if prev is not None:
                    a=prev.partition(b'"qpos":[')[2].partition(b']')[0]
                    q=np.fromstring(a,sep=',',count=7)[3:7]
                    assert q.shape==(4,) and abs(q@q-1)<1e-8
                    seq.append(q)
                prev=row
        assert 0<len(seq)==step-600
        lengths.append(len(seq))
        digests.update(save(NEW,'Q',k,np.stack(seq)))
    assert len(digests)==572 and sum(lengths)==139608 and lengths.count(300)==384
    verify(digests)
    return digests,lengths

def restored_targets(keys,src):
    from t1207_cuda import dev,t
    memo=load(NEW/'RESTORE_Q.json')
    verify(memo['arrays'])
    assert keys==sorted(src['files']['grid'])
    quat=np.zeros((572,300,4));quat[:,:,0]=1.
    counts=np.array(memo['lengths'],dtype=np.int64)
    for i,k in enumerate(keys):
        f=NEW/('Q_'+k+'.npy')
        assert sha(f)==memo['arrays'][rel(f)]
        v=array(f)
        assert v.shape==(counts[i],4)
        quat[i,:counts[i]]=v
    def angles(a):
        w,x,y,z=dev(a).unbind(2)
        X=1-2*(y**2+z**2);Y=2*(x*y+w*z)
        return t.atan2(Y*X[:,:1]-X*Y[:,:1],X*X[:,:1]+Y*Y[:,:1])
    assert int((counts+600).sum())==482808 and int((counts==300).sum())==384
    return (1000*(angles(quat)-angles(array(G/'MAIN6.npy')[:,:300,3:7]))).cpu().numpy(),counts

def proceed(role):
    out=start(role)
    assert out==NEW
    guard()
    reg=load(out/'REGISTRATION.json')
    assert load(OLD/'MAIN_TRACE.json')['wall_ns']<reg['wall_ns']
    src=reg['source']
    if role=='RESTORE_Q':
        assert not (out/'MAIN_COMPARE_START.json').exists()
        records,lens=restore(src)
        finish(out,role,'LABEL_CACHE_ONLY',arrays=records,lengths=lens,grid_files=572,
               grid_lines=482808,observed_poses=sum(lens),read_other=False,previous_partial_files=[0,540])
    elif role=='MAIN_COMPARE':
        import t1207_cuda as calc
        assert calc.check_reference is check_reference
        assert inspect.getsource(calc.targets).split('    def angles(a):')[1]==inspect.getsource(restored_targets).split('    def angles(a):')[1]
        assert load(out/'RESTORE_Q.json')['wall_ns']<load(out/'MAIN_COMPARE_START.json')['wall_ns']
        calc.targets=restored_targets
        calc.check_reference=corrected_reference
        data,ref=calc.audit(src)
        finish(out,role,'FIRST_VECTOR_SCORE',findings=data,prior=ref,read_other=False,labels_read=True,
               new_forecasts=0,raw_log_decodes_this_role=0)
    else:
        assert role=='RESULT'
        a=load(OLD/'INDEPENDENT.json');b=load(out/'MAIN_COMPARE.json')
        assert not a['read_other'] and not b['read_other']
        assert a['wall_ns']<load(OLD/'MAIN_START.json')['wall_ns']<reg['wall_ns']<b['wall_ns']
        st=stat()
        d=a['findings']
        match(d,b['findings'],st)
        assert len(d['per_arm'])==1220 and sum(len(z['lost_steps']) for z in d['per_arm'].values())==d['groups']['all']['prefix']['transitions'][2]
        changes={'lost':[],'fixed':[]}
        for n,v in d['per_arm'].items():
            y,p,q=v['signs']
            if (p==y)!=(q==y):
                changes['lost' if p==y else 'fixed'].append(n)
        trans=d['groups']['all']['endpoint']['transitions']
        assert list(map(len,changes.values()))==[trans[2],trans[1]]
        finish(out,role,'MATCH_DIAGNOSTIC_ONLY',comparison=st,gates=finish_result(d),
               snapshots={rel(p):sha(p) for p in [OLD/'INDEPENDENT.json',out/'MAIN_COMPARE.json']},
               groups=d['groups'],focus=d['focus'],order=d['order'],conflicts=d['conflicts'],
               by_arm=d['by_arm'],endpoint_change=changes,training_authorized=False,physics=0,policy_queries=0)
if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        try:proceed(os.environ['STAGE_ROLE'])
        except BaseException:
            put(NEW/(os.environ['STAGE_ROLE']+'_TRACE.json'),dict(**BASE,**who(),trace=traceback.format_exc()))
            raise
    else:
        launch('T1207A',NEW.name,DOC,PRIOR,register,[[k,'t1207a_complete.py'] for k in ('RESTORE_Q','MAIN_COMPARE','RESULT')],
               dict(MiB=64,seconds=450,physics_limit=0,policy_queries_limit=0,optimizer_steps=0,actor_updates=0,
                    new_forecasts=0,grid_files_permitted=572,grid_lines=482808,previous_partial_files=[0,540],
                    training_authorized=False,tolerance=1e-9,sign_zero=EPS))
