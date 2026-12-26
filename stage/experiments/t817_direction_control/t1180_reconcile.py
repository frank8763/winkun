"""T1180 only: repair the channel reduction at the failed comparison, never re-enter a route."""
from t1178_control import *
from t1165_compare import match
import numpy as np, math
O=R/'t1180_segment_residual'
OLD={"FAILURE_1797740032215467976.json":"742d1a94c0c5030098ba722391c40b2d4839b2d20fd1ea7f45ace8860822aaad","INDEPENDENT.json":"f6db21140354aa874e3cc5f6deff4250a810b7bf8bda18aabaf121c219e69843","INDEPENDENT_IDENTITY.json":"efbf3ea61ccb9dab15779f59fe5d3783c67dca2a31f6a68b707f4f3c54adf5f3","INDEPENDENT_START.json":"15417f840e51ba7548eee528a4024cfb749b15370f6ec8bc57fa3e8e8bc27f7d","MAIN.json":"a4c7d4bb37e1b4c68efe051f8b701f4e4061dbdd4d2976f29869360b20a599ff","MAIN_IDENTITY.json":"c5eba1bf2b741416f2eb2081fcd5bbc7db708c0b9a5e2ca02414ee2103365d76","MAIN_START.json":"b61542530e3d10563fd303737b0c31aae3110f5dc50d4e2504f1475dfc78c2b6","REGISTRATION.json":"fe78ea01351e1fcb9be6ee662eda6cb399c879aebfb515f399bc62a710ae2abd","RESULT_IDENTITY.json":"ddbf733f53539f1efa31544a8755ed8cd88246aaa06666110b8f5fce86fbb3bf","RESULT_START.json":"b90bcf050e94ed4431846d4a5094d54679c156168248f4f2e4744268772a80fa"}
RH=OLD['REGISTRATION.json']
HAND=D/'T1180_COLUMN_HANDOFF.md'
def check():
    verify({rel(O/k):h for k,h in OLD.items()})
    assert sha(HAND)=='bdb328c91ae5d2b273f4c0f2f84b8503a951e8ed710caea20a502cbed7bbe1ad'
    assert sha(S)==load(O/'REGISTRATION.json')['prior_status']
    assert {p.name for p in O.glob('FAILURE*')}=={'FAILURE_1797740032215467976.json'}
    assert not (O/'STOP').exists()

def sign(v):return int(v>1.e-10)-int(v< -1.e-10)
def remaining(out,f,stat):
    pairs,inter,arms=[f[k] for k in ('pairs','inter','arms')]
    def metrics(rows):
        v=np.array(rows);e=v[:,6:]
        assert np.max(abs(e.sum(1)+v[:,0]-v[:,1]))<=1.e-9
        winners=np.bincount(np.argmax(abs(e),axis=1),minlength=3)
        def correct(i,j):return sum(sign(row[i])*sign(row[j])>0 for row in rows)
        return dict(n=len(rows),mae=abs(e).mean(0).tolist(),rmse=np.sqrt((e**2).mean(0)).tolist(),
                    largest=winners.tolist(),H_correct=correct(2,3),C_correct=correct(4,5),
                    reinforce=sum(sign(x)*sign(y)>0 for x,y,z in e.tolist()),
                    cancel=sum(sign(x)*sign(y)<0 for x,y,z in e.tolist()))
    def ok(v):return sign(v[0])*sign(v[1])>0
    flips=[];false=[];fail=[]
    for group in inter:
        lo,hi=[pairs[group+':'+i] for i in ('01','23')]
        if sign(lo[0])!=sign(hi[0]):
            flips.append(group)
            if not (ok(lo) and ok(hi)):fail.append(group)
        elif sign(lo[1])*sign(hi[1])<0:false.append(group)
    assert [len(flips),len(false),len(fail)]==[23,15,17]
    no=[k for k,z in pairs.items() if not ok(z)];assert len(no)==47
    q=dict(all=metrics(list(pairs.values())),wrong=metrics([pairs[k] for k in no]),
           correct=metrics([z for z in pairs.values() if ok(z)]),all_interactions=metrics(list(inter.values())),
           reversal=metrics([inter[k] for k in flips]),failed_reversal=metrics([inter[k] for k in fail]),
           false_reversal=metrics([inter[k] for k in false]))
    motion={}
    for k in ['5','6']:
        rows=[v[1][k] for v in arms.values()]
        pick=[r for r in rows if r[0]>100]
        u,v=[np.array([row[i] for row in pick]) for i in (1,2)]
        motion[k]=dict(n=len(pick),at100=sum(j[0]==100 for j in rows),before100=sum(j[0]<100 for j in rows),
            mean100=u.mean(0).tolist(),meanpre=v.mean(0).tolist(),increased=(v>u).sum(0).tolist(),
            max100=u.max(0).tolist(),positive100=(u>1.e-9).sum(0).tolist())
    tails={n:v for n,v in arms.items() if v[3]=='rear' and v[1]['6'][0]==300}
    failed={n:v for n,v in arms.items() if v[4]!=(v[1]['6'][0] if v[3]=='rear' else 0)}
    assert len(tails)==5 and len(failed)==13
    assert all(abs(p-z-err-dy)<1e-9 for _,_,(p,y,z,err,dy),_,_ in arms.values())
    finish(out,'RESULT','COLUMN_PATCH_AUDITED_NO_GO',comparison=stat,original_comparison='FAILED',patch_sha=sha(out/'CHANNEL_PATCH.json'),physics=0,policy_queries=0,
        max_handoff=max(v[0] for v in arms.values()),motion=motion,segments=q,tail=tails,failed_rear=failed,
        wrong=no,failed_reversal=fail,false_reversal=false,original_models_unchanged=True,
        development_decoded=0,training_authorized=False,direction='UNRESOLVED',posthoc_only=True)

def patch():
    import torch as t
    raw=load(O/'MAIN.json')['findings']
    rows=load(R/'t1179_ego_score/MAIN.json')['findings']['rows']
    keys=[];vectors=[]
    for n,(_,_,w) in rows.items():
        for k,v in w.items():
            for ix,step in [(1,'100'),(2,'pre')]:
                if step in v['nodes']:
                    keys.append((n,k,ix));vectors.append(v['nodes'][step])
    assert 0<len(vectors)<=2288
    a=t.tensor(vectors,dtype=t.float64,device='cuda')
    assert a.shape==(len(keys),8)
    labels=['position','yaw','steer','spin','steer','spin','spin','spin']
    v=t.stack([a[:,[i for i,u in enumerate(labels) if u==kind]].amax(1) for kind in ('steer','spin')],1)
    assert v.is_cuda and t.isfinite(v).all()
    patch=[];changed=[0,0]
    for (n,k,ix),values in zip(keys,v.cpu().tolist(),strict=True):
        slot=raw['arms'][n][1][k][ix]
        assert len(slot)==4
        prev=slot[2:]
        for j in (0,1):changed[j]+=int(prev[j]!=values[j])
        if values!=prev:patch.append([n,k,ix,prev,values])
        slot[2:]=values
    put(O/'CHANNEL_PATCH.json',dict(scanned=len(keys),changed=changed,rows=patch,original=OLD['MAIN.json'],
          source=sha(R/'t1179_ego_score/MAIN.json'),device=t.cuda.get_device_name(),**who()))
    return raw
def main():
    signal.signal(signal.SIGALRM,timeout);signal.alarm(140)
    with locked():
        check();assert set(p.name for p in O.iterdir())==set(OLD)
        r=load(O/'REGISTRATION.json')
        verify(r['pins'])
        identities=[load(O/n) for n in OLD]
        retire(r['retired']+[(w['pid'],w['ticks']) for w in identities])
        original=(E/'t1180_compare.py').read_text()
        source=Path(__file__).read_text()
        code=original[original.index('    def metrics'):original.index('if __name__')]
        assert code.replace("'PHASE_ERRORS_AUDITED_NO_GO',comparison=stat","'COLUMN_PATCH_AUDITED_NO_GO',comparison=stat,original_comparison='FAILED',patch_sha=sha(out/'CHANNEL_PATCH.json')") in source
        extra={rel(p):sha(p) for p in [HAND,E/'t1180_reconcile.py',E/'t1180_seal.py']}
        put(O/'CONTINUATION.json',dict(**health(),extra=extra,original=OLD,registration=RH,allowed='compare_columns_only'))
        os.environ['STAGE_REG_HASH']=RH
        try:
            a=load(O/'INDEPENDENT.json')
            assert not a['read_main'] and a['wall_ns']<load(O/'MAIN_START.json')['wall_ns']
            f=patch()
            stat=dict(exact=0,numeric=0,max_error=0.,independent=OLD['INDEPENDENT.json'],main_original=OLD['MAIN.json'])
            match(a['findings'],f,stat);health()
            remaining(O,f,stat)
            check();verify(extra);verify(r['pins'])
            done={rel(O/n):sha(O/n) for n in ['MAIN.json','INDEPENDENT.json','CHANNEL_PATCH.json','RESULT.json']}
            verify(done)
            assert bytes_used(O)<20*2**20
            put(O/'CLOSEOUT.json',dict(**BASE,**health(),registration=RH,continuation=sha(O/'CONTINUATION.json'),
                completed=done,attempts=dict(INDEPENDENT=1,MAIN=1,RESULT=2),original_compare='FAILED',
                supplemental_column_repair=1,summary_calls=1))
            print('CONTINUED',sha(O/'RESULT.json'),sha(O/'CONTINUATION.json'),stat)
        except BaseException:
            put(O/('FAILURE_'+str(time.time_ns())+'.json'),dict(**who(),phase='RECONCILE',trace=traceback.format_exc()))
            raise
        finally:signal.alarm(0)
if __name__=='__main__':main()
