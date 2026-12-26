"""Continue T1183 after a list-order failure. The two data-producing jobs have exited."""
from t1178_control import *
from t1165_compare import match
import math
O=R/'t1183_horizon_residual'
OLD={"FAILURE_1797741178267381311.json":"9fd9d099243126696647c45bf47302cc6bb0703896584766b158e9b6d3ebd565","INDEPENDENT.json":"6e8cc26f35c5f702c11639345e834c48ab9a97e71653ac5998b61cc400e68d7f","INDEPENDENT_IDENTITY.json":"e9fde05113d20474dcf1120e75b42340ebdb5bfa6baca2face7e335ad4752fa8","INDEPENDENT_START.json":"1f0feba7cb337491fbfc00b527e01f702be9c44bf4f3f0b8c5119f803b9406e4","MAIN.json":"3b278257a259e069d63642bf5cb3836fce2cedcca21ae914285f22e2850c5b6b","MAIN_IDENTITY.json":"5db0fbb8c6a5c5f51a004c2403cad20a9d42e3e414e3b214e0958c75b4a108b5","MAIN_START.json":"8358cb79e47a84ac41d6d5650039cc287683da297a8e329f078953b2b9d2ea2c","REGISTRATION.json":"d626b794835d1d288b3ce0c08838999fac247877c0f6afb7bd9323481c2b50ac","RESULT_IDENTITY.json":"ab93d7390abbc556ac07018c5de39350cdde17d433e6dd505bbaa33461dcc3cb","RESULT_START.json":"a7a87041d563310d5255b34f7f5af65c6319ca1ef5df785aa5cb4817f2f273e8"}
RH=OLD['REGISTRATION.json']
HAND=D/'T1183_ORDER_HANDOFF.md'
def check():
    verify({rel(O/k):h for k,h in OLD.items()})
    assert sha(HAND)=='8ad6a05dc1f1b0834a2cabcdc29d8b674058f34daee7355916fa3ee254128c6d'
    assert sha(S)==load(O/'REGISTRATION.json')['prior_status']
    assert {p.name for p in O.glob('FAILURE*')}=={'FAILURE_1797741178267381311.json'}
    assert not (O/'STOP').exists()

def remaining(out,a,b,stat):
    data=b['findings'];prior=load(R/'t1182_visible_score/RESULT.json')
    assert prior['eligibility']['Q'] is False
    old=data['old'];new=data['new']
    assert sorted(new['arms'])==sorted(old['arms']) and new['true']==old['true']
    assert set(new['wrong'])-set(old['wrong'])==set(prior['transition']['Q']['lost'])
    assert set(old['wrong'])-set(new['wrong'])==set(prior['transition']['Q']['recovered'])
    assert len(new['wrong'])==39 and len(old['wrong'])==47 and len(new['false'])==18
    assert len(new['miss'])==13 and len(new['true'])==23
    summary={}
    for k,v in data.items():
        sig='after' if k=='new' else 'before'
        assert abs(v['sets']['all'][2][0]-prior['transition']['C'][sig]['rmse'])<1e-9
        assert len(v['arms'])==572 and len(v['pairs'])==286 and len(v['inter'])==143
        for item in [*v['pairs'].values(),*v['inter'].values()]:
            y,z,h,c,d,o,e=item
            assert abs(c+d-e)<1e-9 and abs(z-y-h-c-d-o)<1e-9
        for i,j in [('both_exact','either_off'),('exact','timing')]:
            x,y,z=[v['sets'][name] for name in (i,j,'all')]
            assert x[0]+y[0]==z[0] and all(abs(t+u-w)<1e-9 for t,u,w in zip(x[1],y[1],z[1]))
        summary[k]={s:v[s] for s in ('blocks','sets','wrong','shift','miss','false','true')}
    def tops(f):
        def change(k):
            v=f['old']['pairs'][k];w=f['new']['pairs'][k]
            return w[6]*w[6]-v[6]*v[6]
        ks=sorted(f['new']['pairs'],key=lambda k:(change(k),k))
        return dict(largest_increase=[[k,change(k)] for k in ks[-5:][::-1]],
                    largest_decrease=[[k,change(k)] for k in ks[:5]])
    rank=tops(data)
    check=tops(a['findings'])
    assert all([k for k,_ in rank[t]]==[k for k,_ in check[t]] for t in rank)
    rear={}
    for n,b1 in new['arms'].items():
        b0=old['arms'][n]
        assert b1[0]==b0[0] and b1[10]==b0[10] and b1[6:8]==b0[6:8]
        if (b1[0]==400 and b1[10]=='rear') or (b1[10]=='none' and (b0[-1] or b1[-1])):
            rear[n]=[b0[5],b1[5],b1[6],b1[7],b0[8],b1[8],b1[9],b0[11],b1[11]]
    assert len(rear)==7
    change={k:[x-y for x,y in zip(new['sets'][k][1],old['sets'][k][1])] for k in ('both_exact','either_off','all')}
    finish(out,'RESULT','POSTHOC_DECOMPOSITION_ACTOR_NO_GO',comparison=stat,summary=summary,rear=rear,
           changes=change,extremes=rank,physics=0,policy_queries=0,train_only=True,training_authorized=False,
           new_forecasts=0,original_score_unchanged=True,development_decoded=0)

def main():
    signal.signal(signal.SIGALRM,timeout);signal.alarm(140)
    with locked():
        check();assert set(p.name for p in O.iterdir())==set(OLD)
        r=load(O/'REGISTRATION.json');verify(r['pins'])
        identities=[load(O/n) for n in OLD]
        retire(r['retired']+[(w['pid'],w['ticks']) for w in identities])
        original=(E/'t1183_compare.py').read_text()
        code=original[original.index("    data=b['findings']"):original.index('if __name__')]
        assert code in Path(__file__).read_text()
        extra={rel(p):sha(p) for p in [HAND,E/'t1183_reconcile.py',E/'t1183_seal.py']}
        put(O/'CONTINUATION.json',dict(**health(),extra=extra,original=OLD,registration=RH,
            allowed='new.wrong list ordering only',error='AssertionError: findings/new/wrong/18'))
        os.environ['STAGE_REG_HASH']=RH
        try:
            a=load(O/'INDEPENDENT.json');b=load(O/'MAIN.json')
            assert not a['read_main'] and a['wall_ns']<load(O/'MAIN_START.json')['wall_ns']
            values=b['findings']['new']['wrong'];ordered=sorted(values)
            assert len(values)==len(set(values))==39 and ordered==a['findings']['new']['wrong']
            order=[values.index(k) for k in ordered]
            assert [i for i,j in enumerate(order) if i!=j]==[18,19,20]
            assert order[18:21]==[19,20,18]
            assert sorted(order)==list(range(39)) and [ordered[order.index(i)] for i in range(39)]==values
            assert ordered[18:21]==['T1097-F0036-V0:'+x for x in ('16:01','16:23','1:01')]
            put(O/'ORDER_MAP.json',dict(**who(),original=OLD['MAIN.json'],path='findings/new/wrong',
                original_keys=values,aligned_keys=ordered,new_to_original=order))
            b['findings']['new']['wrong']=ordered
            stat=dict(exact=0,numeric=0,max_error=0.,independent=OLD['INDEPENDENT.json'],main=OLD['MAIN.json'],
                      primary_compare='FAILED',order_map=sha(O/'ORDER_MAP.json'))
            match(a['findings'],b['findings'],stat);health()
            remaining(O,a,b,stat)
            check();verify(extra);verify(r['pins'])
            done={rel(O/n):sha(O/n) for n in ['MAIN.json','INDEPENDENT.json','ORDER_MAP.json','RESULT.json']}
            verify(done)
            assert bytes_used(O)<20*2**20
            put(O/'CLOSEOUT.json',dict(**BASE,**health(),registration=RH,continuation=sha(O/'CONTINUATION.json'),
                completed=done,attempts=dict(INDEPENDENT=1,MAIN=1,RESULT=2),original_compare='FAILED',
                supplemental_order_alignment=1,summary_calls=1))
            print('CONTINUED',sha(O/'RESULT.json'),sha(O/'CONTINUATION.json'),stat)
        except BaseException:
            put(O/('FAILURE_'+str(time.time_ns())+'.json'),dict(**who(),phase='RECONCILE',trace=traceback.format_exc()))
            raise
        finally:signal.alarm(0)
if __name__=='__main__':main()
