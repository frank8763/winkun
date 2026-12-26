"""T1254 immutable receipt arbitration after RESULT failed. No simulation or fresh scoring."""
from t1178_control import *
from t1240_response import compare,resource
import numpy as np,math
a=R/'t1254_yaw_joint'
names=['role','exact','front50','rear50','safe']
def cold(rows,arr):
    raw={}
    for j,(n,r) in enumerate(rows.items()):
        if not r['valid']:continue
        if j%60==0:resource(a)
        gap=arr[r['start']:r['start']+r['L']].min(2)
        def tick(col,warning):
            return next((i for i,x in enumerate(col,1) if (x<50. if warning else x<=0.)),0)
        f,b=[tick(col,False) for col in gap.T]
        t=min((x for x in [f,b] if x),default=0)
        role='none' if not t else 'both' if f==b else 'front' if t==f else 'rear'
        warn=[tick(col,True) for col in gap.T]
        assert [role,t]==r['events'][2] and warn==r['first50'][2]
        assert max(abs(min(col)-v) for col,v in zip(gap.T,r['minima'][2]))<=1.e-9
        assert r['safe'][2]==(not t and not any(warn))
        flags=[]
        for ev,ww,ok in zip(r['events'],r['first50'],r['safe']):
            flags.append([ev[0],ev,bool(ww[0]),bool(ww[1]),ok])
        raw[n]=[[x==y for x,y in zip(row,flags[3])] for row in flags[:3]]
    assert len(raw)==610
    subsets=dict(all=sorted(raw),six=[],other=[],lost=[],missed=[])
    for n,b in raw.items():
        r=rows[n];wrong=r['full_pred']!=r['actual']
        subsets['six' if wrong else 'other'].append(n)
        if b[0][0] and not b[1][0]:subsets['lost'].append(n)
        if wrong and not b[1][0]:subsets['missed'].append(n)
    result={}
    for key,ns in subsets.items():
        g=result[key]=dict(n=len(ns))
        for i,metric in enumerate(names):
            good=[{n for n in ns if raw[n][k][i]} for k in range(3)]
            g[metric]=dict(correct=list(map(len,good)),lost=[sorted(h-good[2]) for h in good[:2]],
                 fixed=[sorted(good[2]-h) for h in good[:2]],remaining=sorted(set(ns)-good[2]))
        g['permit']=[sorted(n for n in ns if rows[n]['safe'][k] and not rows[n]['safe'][3]) for k in range(3)]
        g['switch_anchor']=sum(rows[n]['anchor_switch'] for n in ns)
        g['switch_first']=sum(rows[n].get('first_switch',False) for n in ns)
        g['joint_hit']=sum(bool(rows[n]['events'][2][1]) for n in ns)
        g['wheel_first']=sum(rows[n].get('first_part',0)>0 for n in ns)
        g['body_diff']=[sum(rows[n]['body_event'][i][0]!=rows[n]['events'][j][0] for n in ns) for i,j in [(0,0),(1,2)]]
        g['wheel_anchor']=[sum(rows[n]['wheel_decides'][i] for n in ns) for i in [0,1,3,7]]
        pts=[(rows[n]['points'][str(rows[n]['anchor'])],rows[n]['role']) for n in ns]
        g['opposed']=sum(p['opposed'][i] for p,i in pts)
        g['mae']={f:math.fsum(abs(p[f][i]) for p,i in pts)/len(ns) for f in ['x','yaw','interaction','residual']}
    result['keys']={k:sorted(v) for k,v in subsets.items() if k in ('six','lost','missed')}
    return result
def vector(rows,arr):
    ns=sorted(k for k,r in rows.items() if r['valid']);v=[rows[n] for n in ns]
    idx=np.asarray([r['start'] for r in v]);assert np.array_equal(idx,np.cumsum([0]+[r['L'] for r in v[:-1]]))
    m=arr.min(2);g=np.minimum.reduceat(m,idx,axis=0)
    assert np.max(abs(g-np.array([r['minima'][2] for r in v])))<1e-9
    event=np.array([[z[0] for z in r['events']] for r in v]);time=np.array([[z[1] for z in r['events']] for r in v])
    w=np.asarray([r['first50'] for r in v]);safe=(time==0)&~(w>0).any(2)
    assert np.array_equal(safe,np.array([r['safe'] for r in v]))
    q=np.arange(1,len(m)+1)[:,None]
    def clock(mask):
        t=np.minimum.reduceat(np.where(mask,q,len(q)+1),idx,axis=0)
        return np.where(t<=len(m),t-idx[:,None],0)
    assert np.array_equal(clock(m<50.),w[:,2])
    t=clock(m<=0.)
    f=np.where(t==0,10**7,t).min(1)
    assert np.array_equal(time[:,2],np.where(f==10**7,0,f))
    assert np.array_equal(event[:,2],np.array(['none','front','rear','both'])[(t==f[:,None]).astype(int)@np.array([1,2])])
    role=event[:,:3]==event[:,3:4];exact=role&(time[:,:3]==time[:,3:4])
    warnings=(w[:,:3]>0)==(w[:,3:4]>0)
    wrong=np.array([r['full_error'] for r in v]);out={};keys={}
    def select(mask):return [ns[i] for i in np.flatnonzero(mask)]
    for k,pool in dict(all=np.ones(len(ns),bool),six=wrong,other=~wrong,lost=role[:,0]&~role[:,1],missed=wrong&~role[:,1]).items():
        z=out[k]=dict(n=int(pool.sum()))
        if k in ('six','lost','missed'):keys[k]=select(pool)
        for col,b in zip(names,[role,exact,warnings[:,:,0],warnings[:,:,1],safe[:,:3]==safe[:,3:4]]):
            z[col]=dict(correct=b[pool].sum(0).tolist(),lost=[select(pool&b[:,i]&~b[:,2]) for i in (0,1)],
                fixed=[select(pool&~b[:,i]&b[:,2]) for i in (0,1)],remaining=select(pool&~b[:,2]))
        z['permit']=[select(pool&safe[:,i]&~safe[:,3]) for i in (0,1,2)]
        z['joint_hit']=int(np.count_nonzero(time[pool,2]))
        z['wheel_first']=z['switch_anchor']=z['switch_first']=0
        z['wheel_anchor']=[0]*4;z['body_diff']=[0]*2;nums=[]
        for i in np.flatnonzero(pool):
            r=v[i];who=r['role'];p=r['points'][str(r['anchor'])]
            z['switch_anchor']+=int(p['nearest'][0][who]!=p['nearest'][3][who])
            if time[i,2]:
                sub=r['points'][str(time[i,2])];j=int(event[i,2]=='rear')
                z['wheel_first']+=int(sub['nearest'][3][j]!=0)
                z['switch_first']+=int(sub['nearest'][0][j]!=sub['nearest'][3][j])
            for j,s in enumerate([0,1,3,7]):z['wheel_anchor'][j]+=int(p['parts_mm'][s][who][0]>0.>=min(p['parts_mm'][s][who]))
            for j,s in enumerate([0,2]):z['body_diff'][j]+=int(r['body_event'][j][0]!=event[i,s])
            P,X,Y,J,*_,R0=np.array(p['minimum'])[:,who]
            nums.append([P-X,P-Y,P+J-X-Y,J-R0])
        u=np.array(nums)
        z['mae']=dict(zip(['x','yaw','interaction','residual'],abs(u).mean(0).tolist()))
        z['opposed']=int(((np.sign(u[:,0])!=np.sign(u[:,1]))&(abs(u[:,:2]).min(1)>1e-10)).sum())
    return dict(**out,keys=keys)
def run():
    signal.signal(signal.SIGALRM,timeout);signal.alarm(75)
    with locked():
        h=health();initial=bytes_used(a)
        assert not list(a.glob('*READBACK*')) and not (a/'RESULT.json').exists() and not (a/'RECEIPT.sha256').exists()
        assert not (a/'STOP').exists() and time.time()<1798156800
        reg=load(a/'REGISTRATION.json');assert sha(S)==reg['prior_status']
        pins={rel(p):sha(p) for p in a.iterdir() if p.is_file()}
        for key,expected in [('REGISTRATION.json','1a32a8d0bd864730b90a25ee3b88c605b605a67cc5270aad02435ecd4945fa0a'),
           ('INDEPENDENT.json','aa759fdf4746a83553caaec1623f4aaf8d86a925b084dc56811b328f3e0bffd6'),
           ('MAIN.json','75c4f7c1290db005af1015abf921d057d79c0e3fde97818cee73635d9239d503'),
           ('SEAL.json','8e5a8f0313f95fc3f73a6f72c63eb00c3103595cccbaf9eef5ef331c333f3d0c'),
           ('FAILURE_1798150990183034123.json','a2d5b8dcd1b7bb2beb269c851e2e63c5baec701aa4f4a83687eb5440b18274f1'),
           ('RESULT_EXCEPTION.json','e733971878922fb3238930e96071ab81fdcd4bbaa760180749b5ec596079ff24')]:
            assert pins[rel(a/key)]==expected
        pins[rel(D/'T1254_READBACK.md')]='84d1440949fd7827aaaaf5f487c8f374f59c441f940a91d56ce31be54fce973b'
        pins[rel(Path(__file__).resolve())]=sha(Path(__file__).resolve())
        verify(pins);verify(reg['pins'])
        ids=set(map(tuple,reg['retired']))
        for p in a.glob('*.json'):
            z=load(p)
            if 'pid' in z:ids.add((z['pid'],z['ticks']))
        retire(ids)
        put(a/'READBACK_REGISTRATION.json',dict(**BASE,**h,task='T1254',retired=sorted(ids),pins=pins,
             max_seconds=75,max_added=8*2**20,original_failed=True,stage_relaunches=0,prior_status=sha(S)))
        seal=load(a/'SEAL.json');verify(seal['files'])
        assert seal['wall_ns']<load(a/'INDEPENDENT_START.json')['wall_ns']
        def route(role):
            r=load(a/(role+'.json'));verify(r['arrays'])
            assert r['seal']==sha(a/'SEAL.json') and r['registration']==sha(a/'REGISTRATION.json')
            z=np.load(a/(role+'_JOINT.npy'),mmap_mode='r',allow_pickle=False)
            assert z.shape==(545173,2,5) and r['data']['steps']==545173
            return r['data'],z
        d,x=route('INDEPENDENT')
        s=cold(d['arms'],x)
        put(a/'INDEPENDENT_READBACK.json',dict(**BASE,**who(),read_only=True,summary=s))
        e,y=route('MAIN');t=vector(e['arms'],y);health()
        st=compare(d,e);st2=compare(s,t)
        err=max(float(np.max(abs(x[i:i+30000]-y[i:i+30000]))) for i in range(0,len(x),30000))
        assert err<=1.e-9 and d['ticks']==907121 and d['probes']<=610*7
        refs=d['reference'];ref2=e['reference']
        differences=[]
        def trace(l,r,key):
            if isinstance(l,dict):
                for k in l:trace(l[k],r[k],key+'/'+k)
            elif isinstance(l,list):
                for i,n in enumerate(l):trace(n,r[i],key+'/'+str(i))
            elif l!=r:
                assert type(l)==type(r)==float and abs(l-r)<=1.e-9
                differences.append([key,l,r,abs(l-r)])
        trace(refs,ref2,'ref');assert len(differences)==10
        assert [s[j]['n'] for j in ('all','six','other','lost','missed')]==[610,6,604,4,1]
        z=s['all'];assert z['role']['correct'][:2]==[426,591] and z['exact']['correct'][:2]==[426,565]
        assert len(d['arms'])==672 and len(refs['protected'])==4 and sum(r['conflict'] for r in refs['protected'].values())==3
        assert s['six']['role']['correct'][:2]==[0,5] and s['six']['exact']['correct'][:2]==[0,3]
        gates=dict(restore_one=s['missed']['role']['correct'][2]==1,restore_four=s['lost']['role']['correct'][2]==4,
            original_six=s['six']['role']['correct'][2]==6,hold_role=not any(z['role']['lost']),hold_time=not any(z['exact']['lost']),
            hold50=not any(z['front50']['lost']+z['rear50']['lost']),zero_permit=not z['permit'][2])
        prot={}
        for k,v in refs['protected'].items():
            pair=[d['arms'][n] for n in v['names']]
            prot[k]=dict(**v,J_safe=[p['safe'][2] for p in pair],J_mm=[p['minima'][2] for p in pair],J_event=[p['events'][2] for p in pair])
        verify(pins);verify(reg['pins']);assert sha(S)==reg['prior_status']
        put(a/'RECOVERED_AUDIT.json',dict(**BASE,**who(),original_failed=True,stage_relaunches=0,actor_authorized=False,
           registration=sha(a/'READBACK_REGISTRATION.json'),audit=sha(a/'INDEPENDENT_READBACK.json'),compare=st,summary_compare=st2,
           array_error=err,reference_differences=differences,summary=dict(**t,gates=gates,hypothesis=all(gates.values()),protected=prot,reference=ref2)))
        assert bytes_used(a)-initial<8*2**20 and bytes_used(a)<reg['max_bytes']
        print('READBACK_COMPLETE',sha(a/'RECOVERED_AUDIT.json'),st,st2,err,gates,flush=True)
    signal.alarm(0)
if __name__=='__main__':run()
