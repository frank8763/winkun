"""One-pass scalar audit. Archived wheel angles and true rewards are labels only."""
from t1178_control import *
import gzip, math, cmath
from collections import defaultdict
import numpy as np

def sign(v):
    return int(v>1e-10)-int(v< -1e-10)

def budget(err):
    if not len(err):return []
    e=np.asarray(err)
    m=np.mean(e**2)
    mu=np.mean(e,axis=0)
    b=np.mean(mu**2)
    j=np.mean((e-mu)**2)
    assert abs(m-b-j)<1e-9
    return [float(m),float(b),float(j)]

def scalar4(values):return [math.fsum(x*x for x in values)/4]

def distance(q,item):
    a,b,c,d=map(float,q[0,3:7])
    inv=cmath.rect(1.,-math.atan2(2*(a*d+b*c),1-2*(c*c+d*d)))
    origin=complex(*q[0,:2])
    goal=complex(*item['goal'])
    z=[(complex(*v)-origin)*inv for v in q[:,:2]]
    assert max(abs(a-b) for a,b in zip(z,z[1:]))<.02
    ds=[abs(goal-v) for v in z]
    return [80*(a-b) for a,b in zip(ds,ds[1:])]

def omega(q):
    u=np.asarray(q)[:,[8,10,11,12]]
    return (u[1:]-u[:-1])/.002

def summary(rows):
    # y, q, H, C, O, K, F, A, D, c
    def pos(a,i):return sign(a[9])*sign(a[9]+a[i])>0
    sums=[math.fsum(v[i]**2 for v in rows) for i in [2,3,4,5,6,7,8]]
    sums.extend(math.fsum(2*v[i]*v[j] for v in rows) for i,j in [(6,7),(6,8),(7,8)])
    assert abs(sums[1]-math.fsum(sums[4:]))<=1e-9
    counts=[sum(sign(v[0])!=sign(v[1]) for v in rows),sum(abs(v[6])<abs(v[5]) for v in rows)]
    counts.extend(sum(pos(v,i) for v in rows) for i in (5,6))
    counts.extend(sum(max([2,3,4], key=lambda j:abs(v[j]))==i for v in rows) for i in [2,3,4])
    return [len(rows),counts,sums]

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    meta=[];p=[]
    for directory in ['t1181_visible_state','t1184_wheel_constraint']:
        m={};bank={}
        for k in [5,6]:
            a=load(R/directory/f'COLD{k}.json');verify(a['arrays'])
            m[k]=a['findings'];bank[k]=np.load(R/directory/f'COLD{k}.npy',allow_pickle=False)
            assert bank[k].shape==(572,901-100*k,13)
        p.append(bank);meta.append(m)
    ns=sorted(meta[0][5])
    assert all(sorted(m[k])==ns for m in meta for k in [5,6])
    for k in (5,6):
        assert np.array_equal(p[0][k][:,0],p[1][k][:,0])
        for n in ns:
            u,w=[z[k][n] for z in meta]
            assert u['input']==w['input'] and u['actions'][0]==w['actions'][0] and u['goal']==w['goal']
    scores=[load(R/t/'INDEPENDENT.json')['findings'] for t in ('t1182_visible_score','t1185_wheel_score')]
    last=scores[-1];w=last['wheels']
    files={f.parent.name:f for f in (C/'physical').glob('slot*/T1097*-B*/ticks.jsonl.gz')}
    assert sorted(files)==ns==sorted(w)
    rows={};hs=defaultdict(list);count=0
    for i,n in enumerate(ns):
        if i%32==0:health()
        assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60
        with gzip.open(files[n]) as fh:
            tt=[]
            for j,line in enumerate(fh,1):
                if j>=500:
                    rec=json.loads(line)
                    assert rec['step']==j
                    tt.append(rec)
        count+=j
        T=j-500
        event='none' if not tt[-1]['contact'] else {'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[tt[-1]['contact'][0]]
        assert 100<T<=400 and len(tt)==T+1
        actual=omega([v['qpos'][:13] for v in tt])
        assert max(abs(actual[99]-w[n]['next'][0]))<1e-9
        target=[math.fsum(z['terms'][0] for z in u) for u in [tt[1:101],tt[101:]]]
        hist=w[n]['5'][0];hs[hist].append(n)
        assert all(meta[1][k][n]['input'][0]==w[n][str(k)][0] for k in (5,6))
        series=[]
        for a,f in enumerate(scores):
            assert f['rows'][n][:2]==[j,event]
            x,y=[p[a][k][i] for k in [5,6]]
            e=omega(x[:T+1])-actual
            ef=omega(y[:T-99])-actual[100:]
            assert max(abs(e[99]-(np.asarray(w[n]['next'][a+1])-actual[99])))<1e-9
            def current(k):
                label=w[n][k]
                return scalar4(s-t for s,t in zip(label[2+a][0],label[1][0]))
            segments=[current('5'),budget(e[:100]),budget(e[90:100]),scalar4(e[99]),current('6'),budget(e[100:-1]),budget(ef[:-1])]
            d=distance(x,meta[a][5][n]);fresh=distance(y,meta[a][6][n])
            L,_,terms,H=f['plans'][n]
            assert 100<L<=400
            gains=[math.fsum(z) for z in [d[:100],d[100:L],d[100:T],fresh[:T-100]]]
            assert abs(gains[0]-H)<1e-9 and abs(sum(gains[:2])-terms[0])<1e-9
            risk=f['rows'][n][2]['6']
            series.append(dict(L=L,energy=segments,end=e[99].tolist(),gains=gains,rear=[risk['first'][1],risk['last'][1]]))
        rows[n]=dict(hist=hist,event=event,T=T,actual=target,version=series)
    assert count==482808 and len(hs)==72
    rank=sorted(ns,key=lambda n:(-rows[n]['version'][1]['energy'][3][0],n))
    tail=rank[:58]
    pairs={};by_hist=defaultdict(list)
    for key,(v,sg) in last['segments'].items():
        x,y=last['pairs'][key][0]
        u,r=rows[x],rows[y]
        assert u['hist']==r['hist'] and [sign(t) for t in v]==sg
        by_hist[u['hist']].append(key)
        h,c=[b-a for a,b in zip(u['actual'],r['actual'])]
        assert abs(h-v[0])<1e-9 and abs(c-v[1])<1e-9
        values=[];ends=[];late=False
        for a,score in enumerate(scores):
            pk=score['pairs'][key];q=pk[1]
            assert pk[0]==[x,y] and q[0]==v[6] and q[7]==v[7+a]
            i,j=[z['version'][a] for z in (u,r)]
            H,Cp,t,f=[b-z for b,z in zip(j['gains'],i['gains'])]
            H-=h;K=t-c;F=f-c;A=t-f;D=Cp-t;er=Cp-c
            O=(q[7]-q[6])-(q[0]-q[3])
            assert max(abs(q[7]-q[0]-H-er-O),abs(er-F-A-D),abs(Cp-pk[3][1]))<=1e-9
            values.append([q[0],q[7],H,er,O,K,F,A,D,c])
            ends.append(i['energy'][3][0]+j['energy'][3][0])
            late|=(i['L']!=u['T'] or j['L']!=r['T'])
        pairs[key]=dict(arms=[x,y],hist=u['hist'],endpoint=ends,tail=x in tail or y in tail,late=late,version=values)
    assert len(pairs)==286 and len({n for d in pairs.values() for n in d['arms']})==572
    mix={}
    for k,v in pairs.items():
        if k.endswith(':01'):
            high=pairs[k[:-2]+'23']
            assert high['hist']==v['hist']
            mix[k[:-3]]=[[b-a for a,b in zip(lo,hi)] for lo,hi in zip(v['version'],high['version'])]
    hist={}
    for h,names in hs.items():
        keys=sorted(by_hist[h]);cols=np.asarray([[w[n]['5'][j][0] for j in (1,2,3)] for n in names])
        spread=np.ptp(cols,axis=0)
        assert spread.max()<1e-9
        hist[h]=dict(arms=sorted(names),pairs=keys,spread=spread.tolist(),tail=sorted(set(names)&set(tail)),
              stats=[[summary([pairs[k]['version'][a] for k in keys if pairs[k]['tail']==flag]) for a in range(2)] for flag in (False,True)])
    assert len(mix)==143
    finish(out,'INDEPENDENT','CPU_WHEEL_ATTRIBUTION',read_main=False,physics=0,policy_queries=0,
        findings=dict(ticks=count,arms=rows,pairs=pairs,inter=mix,history=hist,rank=rank,
            stats=[summary([d['version'][a] for d in pairs.values()]) for a in range(2)]))
if __name__=='__main__':run()
