"""Independent-first readback and audit of both tracks. No live forecasts."""
from t1190_inputs import *
from t1165_compare import match
import math

def check(a,b):
    stat=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,stat)
    return stat

def sign(x):
    return 1 if x>1e-10 else -1 if x< -1e-10 else 0

def audit_group(bank,keys):
    rows=[bank[k] for k in keys]
    def moments(col):
        return [math.fsum(col)/len(col),math.sqrt(math.fsum(x*x for x in col)/len(col))]
    motion=[]
    for j in range(5):
        v=[x[1][j] for x in rows if x[1][j]]
        if not v:motion.append(None);continue
        mean,rms=zip(*(moments(list(c)) for c in zip(*v)))
        cancel=[sum(sign(r[a])*sign(r[b])<0 for r in v) for a,b in ((32,33),(34,35),(2,4))]
        motion.append(dict(n=len(v),mean=list(mean),rms=list(rms),opposing=cancel))
    controls=[]
    for i in range(2):
        seen=[x for x in rows if len(x[2])>i]
        if not seen:controls.append(None);continue
        data=[]
        for c,col in [(0,0),(1,6)]:
            u=[r[2][i][c] for r in seen]
            net=[math.fsum(w[col] for w in r[1][2*i:2*i+2] if w) for r in seen]
            codes=[sign(x)*sign(y) for x,y in zip(u,net)]
            data.append([*moments(u),max(map(abs,u)),u.count(0.),*[codes.count(j) for j in [1,-1,0]]])
        controls.append(dict(n=len(seen),both_equal=sum(r[2][i]==[0.,0.] for r in seen),channels=data))
    return dict(n=len(rows),whole=sum(r[0]==200 for r in rows),motion=motion,controls=controls)

def main_group(bank,keys):
    rows=[bank[k] for k in keys]
    def polarity(x):return np.sign(x)*(abs(x)>1e-10)
    motion=[]
    for j in range(5):
        v=np.array([b[j] for m,b,d in rows if m>[0,50,100,150,0][j]])
        if not len(v):motion.append(None);continue
        assert v.shape[1]==40 and np.isfinite(v).all()
        for a,b,c in [(0,2,4),(1,3,5),(0,32,33),(6,34,35)]:
            assert abs(v[:,a]-v[:,b]-v[:,c]).max()<=1e-9
        assert abs(v[:,8:12]-v[:,12:16]-v[:,16:20]).max()<=1e-9
        opposite=polarity(v[:,[32,34,2]])*polarity(v[:,[33,35,4]])<0
        motion.append(dict(n=len(v),mean=v.mean(0).tolist(),rms=np.sqrt(np.mean(v*v,0)).tolist(),
                           opposing=opposite.sum(0).tolist()))
    controls=[]
    for i in (0,1):
        seen=[r for r in rows if r[0]>i*100]
        if not seen:controls.append(None);continue
        u=np.array([r[2][i] for r in seen])
        p=np.array([[w or [0.]*40 for w in r[1][2*i:2*i+2]] for r in seen]).sum(1)[:,[0,6]]
        relation=polarity(p)*polarity(u)
        data=[[float(v.mean()),float(np.sqrt((v**2).mean())),float(abs(v).max()),int((v==0).sum()),
               *[int((s==j).sum()) for j in (1,-1,0)]] for s,v in zip(relation.T,u.T)]
        controls.append(dict(n=len(seen),both_equal=int((u==0).all(1).sum()),channels=data))
    return dict(n=len(rows),whole=sum(r[0]==200 for r in rows),motion=motion,controls=controls)

def aggregate(f,groups,blocks,method):
    r=f['records'];e=f['ends']
    return dict(arms=method(r['arms'],sorted(e)),pairs={k:method(r['pairs'],v) for k,v in groups.items()},
        inter={k:method(r['inter'],v) for k,v in blocks.items()},
        timing=dict(before700=sum(v[0]<700 for v in e.values()),at700=sum(v[0]==700 for v in e.values()),
           unobserved=sum(v[3] for v in e.values()),yaw_reversal=sum(v[11] is not None for v in e.values()),
           time_sign=[sum(sign(v[7])==j for v in e.values()) for j in (-1,0,1)],
           equal_time_wrong_event=sorted(n for n,v in e.items() if v[7]==0 and
              {i for i,h in enumerate(v[6]) if h and h==v[0]-600}!={'none':set(),'front':{0},'rear':{1}}[v[1]])))

def run():
    out=start('RESULT')
    roles=['COLD_TAIL','MAIN_TAIL','INDEPENDENT','MAIN']
    obj={r:load(out/(r+'.json')) for r in roles}
    for r,u in zip(roles,roles[1:]+['RESULT']):
        assert obj[r]['wall_ns']<load(out/(u+'_START.json'))['wall_ns']
    x,y=[obj[r] for r in roles[:2]]
    assert x['names']==y['names'] and obj['INDEPENDENT']['read_main'] is False
    poses=[]
    for item in (x,y):
        assert not item['labels_read'] and not item['read_other']
        verify(item['arrays'])
        poses.append(np.load(ROOT/next(iter(item['arrays'])),allow_pickle=False))
    d=abs(poses[0]-poses[1])
    assert d.shape==(572,201,13) and d.max()<=1e-9
    actions=check(x['commands'],y['commands'])
    a,b=[obj[r]['findings'] for r in roles[2:]]
    stat=check(a,b)
    prior=load(T89/'RESULT.json')
    groups=prior['groups'];blocks=prior['blocks']
    assert [len(groups[k]) for k in ('all','current_wrong','correct','focus','focus_persistent','lost','fixed')]==[286,48,238,19,9,29,20]
    assert len(blocks['true'])==23 and sorted(blocks['all'])==sorted(b['records']['inter'])
    assert sorted(groups['all'])==sorted(b['records']['pairs'])
    assert len(b['ends'])==572 and b['log_rows']==482808 and b['decoded']==83602
    for kind,unit in b['records'].items():
        for k,(m,parts,ds) in unit.items():
            assert 0<=m<=200 and len(ds)==(m+99)//100
            assert list(map(bool,parts))==[m>j for j in (0,50,100,150,0)]
            if kind=='arms':assert m==max(0,b['ends'][k][0]-700)
            if not m:continue
            z=np.zeros(40)
            for row in parts[:4]:
                if not row:continue
                z+=row;z[7]=z[6]
                assert abs(z[7]-row[7])<=1e-9
            assert abs(z-parts[4]).max()<=1e-9
    s1=aggregate(a,groups,blocks,audit_group)
    s2=aggregate(b,groups,blocks,main_group)
    summary_check=check(s1,s2)
    assert s2['arms']['motion'][4]['n']==512 and sum(r[0] for r in b['records']['arms'].values())==83083
    rear=sorted(n for n,v in b['ends'].items() if v[5][1]!=(v[0]-600 if v[1]=='rear' else 0))
    assert rear==sorted(load(T87/'RESULT.json')['summary']['risk']['rear']['failures'][2]) and len(rear)==5
    focus=set(rear)|{'T1097-F0062-V1-B1128','T1097-F0023-V1-B1021','T1097-F0023-V1-B1172',
                      'T1097-F0062-V1-B1107','T1097-F0023-V1-B1151','T1097-F0014-V1-B1035'}
    cases={n:dict(end=b['ends'][n],tail=b['records']['arms'][n],
            pair=prior['cases'][n]['pair'],prior_Q=prior['cases'][n]['q'][0]) for n in sorted(focus)}
    finish(out,'RESULT','AUDITED_PREFIX_DIAGNOSTIC_ACTOR_NO_GO',train_only=True,training_authorized=False,
        original_score_unchanged=True,development_decoded=0,whole_run_50mm='NOT_PASSED',direction='UNRESOLVED',
        unseen_layouts='NOT_TESTED',pose=[int(d.size),float(d.max())],actions=actions,comparison=stat,
        summary_check=summary_check,records_hash={r:sha(out/(r+'.json')) for r in roles},groups=groups,blocks=blocks,
        rear_failures=rear,cases=cases,stats=s2,prior_eligibility=prior['prior_eligibility'],
        closure=[a['identity_max'],b['identity_max']],endpoints=[a['endpoint_max'],b['endpoint_max']],
        log_rows=b['log_rows'],decoded=b['decoded'],increments=83083,pre_registration_preview=True)
if __name__=='__main__':run()
