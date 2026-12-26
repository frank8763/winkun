"""One-sided uncertainty floor under an archived baseline action. No training."""
from t1178_control import *
from t1165_compare import match
from fractions import Fraction as F
from collections import Counter
import math
D39=R/'t1239_scale_compatibility'
D38=R/'t1238_risk_factors'
D36=R/'t1236_handoff_feasibility'
P=D/'T1239A_ANCHOR_FLOOR.md'
PRIOR='f322eaf075130f0333d929335599a6e73e1dce4f9587f0b820f8c4c2ad99b833'
Q=1.9238976427636034; EPS=F(1,10**10)
def freeze():
    assert sha(P)=='0781bdb85d0644cd784cc4b3476ea9955a0737eaf29510584db0de002c9bf60f'
    ack=D39/'RECEIPT.sha256'
    assert sha(ack)=='dc7fbf9a7cfa36b2580399b12f8c24382bfc18e6e90684b4137b668df755edf8'
    pins={rel(ack):sha(ack)}
    for book in (ack,D39/'SHA256.txt'):
        verify(pins)
        for s in book.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    verify(pins)
    r=load(D39/'REGISTRATION.json');ids=set(map(tuple,r['retired']))
    for p in [D39/'REGISTRATION.json',D39/'LOCAL_READBACK.json',D39/'CLOSEOUT.json',*D39.glob('*_IDENTITY.json')]:
        z=load(p);ids.add((z['pid'],z['ticks']))
    assert load(D39/'LOCAL_READBACK.json')['status_after']==PRIOR
    for p in [D36/'RESULT.json',D38/'INDEPENDENT.json',D38/'MAIN.json',D39/'INDEPENDENT.json',D39/'MAIN.json']:
        assert rel(p) in pins
    return pins,ids,r['source']
def compare(a,b):
    s=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,s);return s
def rational(a,b):
    def calc(mu,s):
        low=[F(v)-F(Q)*F(t) for v,t in zip(mu,s)]
        price=max(F(0),50-min(low))**2/250
        who=0 if low[0]==low[1] else (1 if low[0]<low[1] else 2)
        return low,price,who
    high=[max(x,y) for x,y in zip(a[1],b[1])]
    base=calc(a[0],a[1]);alt=calc(b[0],b[1]);new=calc(b[0],high)
    assert all(x<=y for x,y in zip(new[0],alt[0])) and new[1]>=alt[1]
    extra=new[1]-alt[1];prob=5*(F(a[2])-F(b[2]))
    old=base[1]-alt[1]+prob
    records=[base,alt,new]
    return dict(lower=[list(map(float,z[0])) for z in records],price=[float(z[1]) for z in records],
        who=[z[2] for z in records],extra=float(extra),collision=float(prob),old=float(old),new=float(old-extra)),[str(old),str(old-extra)]
def batch(rows):
    import torch as t
    def gpu(a):return t.as_tensor(a,dtype=t.float64,device='cuda')
    t.set_num_threads(1)
    ms=gpu([[a[0],b[0],b[0]] for a,b in rows])
    sd=gpu([[a[1],b[1]] for a,b in rows])
    sig=t.cat([sd,sd.amax(dim=1,keepdim=True)],dim=1)
    low=ms-Q*sig
    lower,active=low.min(dim=2)
    who=t.where(low[:,:,0]==low[:,:,1],0,active+1)
    p=10*t.relu((50-lower)/50).square()
    assert (low[:,2]<=low[:,1]).all() and (p[:,2]>=p[:,1]).all()
    pc=gpu([[a[2],b[2]] for a,b in rows])
    c=5*(pc[:,0]-pc[:,1])
    u=p[:,0,None]-p[:,1:]+c[:,None]
    cols=[low,p,who,p[:,2]-p[:,1],c,u[:,0],u[:,1]]
    keys=['lower','price','who','extra','collision','old','new']
    return [dict(zip(keys,v)) for v in zip(*(t0.tolist() for t0 in cols))]
def run_before(src,ind):
    samples=[([[80.,90.],[2.,1.],0.,0],[[80.,90.],[3.,1.],0.,0]),
        ([[66.,90.],[10.,1.],0.,0],[[60.,95.],[1.,1.],0.,0]),
        ([[70.,90.],[1.,20.],0.,0],[[40.,55.],[1.,1.],0.,0]),
        ([[50.,50.],[0.,0.],0.,0],[[50.,50.],[0.,0.],0.,0])]
    check=[rational(*z)[0] for z in samples] if ind else batch(samples)
    assert check[0]['extra']==0 and check[1]['extra']>0 and check[2]['who'][1:]==[1,2] and check[3]['price']==[0.,0.,0.]
    pred=load(ROOT/src['forecast'])['forecasts'];valid={};info={};exact={}
    for n,(a,b) in src['pairs'].items():
        x,y=pred[a],pred[b]
        assert x[0][0]==y[0][0] and x[0][1]!=y[0][1]
        assert (x[2] is None)==(y[2] is None)
        info[n]=None
        if x[2] is not None:valid[n]=(x[2],y[2])
    assert len(valid)==406
    if ind:
        for n,v in valid.items():info[n],exact[n]=rational(*v)
    else:info.update(zip(valid,batch(list(valid.values()))))
    return info,exact
def side(v):
    return int(v>EPS)-int(v< -EPS)
def score(out,ind):
    before=load(out/('COLD_MARGIN.json' if ind else 'MAIN_MARGIN.json'))
    src=load(D38/('INDEPENDENT.json' if ind else 'MAIN.json'))['data']['pairs']
    common=load(D38/'MAIN.json')['data']['pairs']
    geo=load(D36/'RESULT.json')['labels']
    bound=load(D39/('INDEPENDENT.json' if ind else 'MAIN.json'))['analysis']['pairs']
    table={};min_boundary=1e6
    for name,m in before['data'].items():
        prior=src[name];h=prior['h']
        assert prior['safer'] in (-1,0,1) and (m is None)==(prior['old'] is None)
        row=table[name]=dict(kind=prior['kind'],s=prior['safer'],full=prior['full'],h=h,valid=m is not None,
              same_line=geo[name]['same_line'],eligible=geo[name]['eligible'])
        if m is None:continue
        base=F(common[name]['base'])
        if ind:
            uv=[base+F(x) for x in before['exact'][name]]
            assert uv[0]>=uv[1]
        else:
            uv=[float(base)+v for v in (m['old'],m['new'])]
            min_boundary=min(min_boundary,*(abs(abs(v)-1e-10) for v in uv))
        old,new=map(float,uv);sign=prior['safer']
        assert abs(old-prior['old'])<=1e-9 and abs(new-old+m['extra'])<=1e-9
        if sign:assert sign*new<=bound[name]['box_best']+1e-9
        row.update(old=old,new=new,old_sign=side(uv[0]),new_sign=side(uv[1]),extra=m['extra'],
              roles=m['who'][1:],actual_mm=prior['actual_difference'],mu_mm=prior['mean_difference'])
    return table,min_boundary
def analyze(rows):
    res={}
    for kind in ('gain','loss','collision','full_collision','all'):
        items={n:x for n,x in rows.items() if x['kind']==kind or kind=='all' or (kind=='full_collision' and x['kind']=='collision' and x['full'])}
        ok={n:x for n,x in items.items() if x['valid']}
        changed=[n for n,x in ok.items() if x['old_sign']!=x['new_sign']]
        assert all(ok[n]['old_sign']>ok[n]['new_sign'] for n in changed)
        v=res[kind]=dict(n=len(items),estimated=len(ok),changed=len(changed),
             raised=sum(x['extra']>0 for x in ok.values()),
             switches=sum(x['roles'][0]!=x['roles'][1] for x in ok.values()),
             changed_roles=dict(Counter(str(ok[n]['roles']) for n in changed)))
        if kind=='all':continue
        wins={n for n,x in ok.items() if x['old_sign']==x['s']}
        next_wins={n for n,x in ok.items() if x['new_sign']==x['s']}
        v.update(old=len(wins),new=len(next_wins),kept=len(wins&next_wins),
              corrected=sorted(next_wins-wins),regressed=sorted(wins-next_wins),
              new_same_action_support=sum(ok[n]['same_line'] for n in next_wins),
              new_eligible=sum(ok[n]['eligible'] for n in next_wins))
    return res
def work(role):
    out=start(role)
    try:
        src=load(out/'REGISTRATION.json')['source']
        if role in ('COLD_MARGIN','MAIN_MARGIN'):
            assert not (out/'INDEPENDENT_START.json').exists()
            rows,exact=run_before(src,role=='COLD_MARGIN')
            finish(out,role,'FLOOR_ONLY',data=rows,exact=exact,fixtures=4,labels_read=False)
        elif role=='SEAL':
            files=[out/(s+'_MARGIN.json') for s in ('COLD','MAIN')]
            stat=compare(*(load(f)['data'] for f in files))
            finish(out,role,'MATCHED_BEFORE_SCORING',files={rel(p):sha(p) for p in files},compare=stat)
        elif role in ('INDEPENDENT','MAIN'):
            verify(load(out/'SEAL.json')['files']);ind=role=='INDEPENDENT'
            data,margin=score(out,ind)
            finish(out,role,'OFFLINE_ONLY',data=data,prior=sha(out/'SEAL.json'),minimum_boundary_distance=None if ind else margin)
        else:
            assert role=='RESULT'
            a,b=[load(out/(name+'.json')) for name in ('INDEPENDENT','MAIN')]
            stat=compare(a['data'],b['data'])
            r=analyze(a['data'])
            assert [r[k]['n'] for k in ('gain','loss','collision','full_collision','all')]==[10,5,47,18,448]
            for kind in ('gain','loss','collision'):
                good=[z for z in b['data'].values() if z['valid'] and z['kind']==kind]
                assert sum(z['new']*z['s']>1e-10 for z in good)==r[kind]['new']
                assert sum(min(z['new']*z['s'],z['old']*z['s'])>1e-10 for z in good)==r[kind]['kept']
            retained=r['gain']['kept']+r['collision']['kept']
            finish(out,role,'MECHANISM_TEST_ONLY',groups=r,kept32=retained,necessary_met=retained==32 and r['loss']['new']==4,
                 compare=stat,before=load(out/'SEAL.json')['compare'],min_boundary=b['minimum_boundary_distance'],
                 audit=sha(out/'INDEPENDENT.json'),primary=sha(out/'MAIN.json'))
    except BaseException:
        put(out/(role+'_EXCEPTION.json'),dict(trace=traceback.format_exc(),**who()));raise
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1239A','t1239a_anchor_floor',P,PRIOR,freeze,[[r,Path(__file__).name] for r in
         ('COLD_MARGIN','MAIN_MARGIN','SEAL','INDEPENDENT','MAIN','RESULT')],dict(MiB=64,pairs=448,new_policy_queries=0))
