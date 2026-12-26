"""CPU independent route. Reconstruct from the signed T1149 fit and TRAIN cards."""
from fractions import Fraction as F
from math import sqrt,dist,isfinite
from itertools import combinations
import json,hashlib
from t1162_control import R,start,load,finish,isolation

RADIUS=.0618029965255788
def arcs(p,q,cloud,r):
    # Intervals in u, with a(u)=p+u*(q-p), 0 <= u <= 1.
    dx=q[0]-p[0]
    dy=q[1]-p[1]
    a=dx*dx+dy*dy
    for x,y,f in cloud:
        zx=p[0]-x
        zy=p[1]-y
        b=2*(zx*dx+zy*dy)
        c=zx*zx+zy*zy-r*r
        l=dist(p,(x,y))<=r
        h=dist(q,(x,y))<=r
        if not a:
            yield f,l,h,(0.,1.) if l else None
            continue
        discriminant=b*b-4*a*c
        if discriminant<0:
            yield f,l,h,None
            continue
        t=sqrt(discriminant)
        yield f,l,h,((-b-t)/(2*a),(-b+t)/(2*a))

def test(intervals,remove=None):
    left=right=False
    choices=[]
    for f,x,y,t in intervals:
        if f==remove:continue
        left|=x
        right|=y
        if t:choices.append(t)
    end=0.
    if left and right:
        while end<1:
            reach=max([end]+[b for a,b in choices if a<=end])
            if reach<=end:break
            end=reach
    return [left,right,end>=1.]
def fixtures():
    for q,cloud,want in [((2,0),[(0,0,1),(2,0,2)],[True]*3),
                         ((3,0),[(0,0,1),(3,0,2)],[True,True,False]),
                         ((0,0),[(1,0,1)],[True]*3),
                         ((2,0),[(0,0,1)],[True,False,False]),
                         ((0,0),[(2,0,1)],[False]*3)]:
        assert test(list(arcs((0,0),q,cloud,1)))==want

def read_cards(allowed):
    cards={}
    key=None
    with (R/'t1097_returns/REGISTRATION.json').open('rb') as f:
        for raw in f:
            if key is None:
                if not raw.startswith(b'    "T1097-F') or not raw.endswith(b'": {\n'):continue
                name=raw.split(b'"')[1].decode()
                if name not in allowed:continue
                key=name
                buf=[b'{']
            else:
                if raw.rstrip() in (b'    },',b'    }'):
                    assert key not in cards
                    cards[key]=json.loads(b''.join(buf)+b'}')
                    key=None
                else:buf.append(raw)
    assert set(cards)==allowed and len(cards)==72
    return cards

def sg(d):return int(d>0)-int(d<0)
def sign_g(x):return 1 if x>1e-10 else -1 if x< -1e-10 else 0
def predict(row,tr):
    f=row['feature']
    assert len(f)==28 and row['feature_version']=='six-scan-chord-v1'
    k=row['decision_index']
    assert row['sensor_steps']==list(range((k-5)*100,100*k+1,100))
    assert all(abs(a-i/500)<1e-10 for a,i in zip(row['sensor_times_s'],row['sensor_steps'],strict=True))
    assert tr['obs']==row['observation_hash'] and tr['action']==row['action_hash']
    out=dict(n=tr['count'],lag=tr['lag'],y=None,w=None,position=[None,None],speed=[None,None])
    p=tr['fit']
    if p is None:return out
    y,w=f[14]*p[1],-f[14]*p[3]
    if not (tr['count']>=2 and abs(f[15]*6-tr['count'])<1e-9 and abs(f[14])==1
            and abs(y-f[11])<=1e-9 and abs(w-f[13])<=1e-9):return out
    out.update(y=y,w=w)
    for j,tau in enumerate((F(153,100),F(1807,1000))):
        low=F(525,1000)
        target=tau
        if k==6 and not j:
            low=F(5359,8500)
            target=F(6,5)
        high=F(473,500)-target*F(11,50)
        out['position'][j]=sg((high+low)/2-(F(y)-F(w)*(target-F(k,5))))
        out['speed'][j]=sg(F(w)-(F(11,50)+F(421,1000)/tau)/2)
    return out

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    fixtures()
    feed=load(R/'t1149_tail/VISIBLE.json')
    data={}
    starts={}
    cloud=[]
    seen=set()
    splits=load(R/'t1097_returns/split_manifest.json')['TRAIN']
    with (R/'t1098_readout/preflight/manifest.jsonl').open('rb') as f:
        for i,b in enumerate(f,1):
            if b'"split":"TRAIN"' not in b:continue
            if len(seen)%380==0:isolation.require_available()
            row=json.loads(b)
            k=row['decision_index']
            key=row['episode_id']+':'+str(k)
            assert key not in seen and row['layout_family_id'] in splits and row['split']=='TRAIN'
            seen.add(key)
            h=row.pop('row_hash')
            assert hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()==h
            if k not in (5,6):continue
            if k==5:
                st=row['start_id']
                starts.setdefault(st,{})[row['branch']]=row
                if row['label']['full']:cloud.append((*row['action_normalized'],row['layout_family_id']))
                if row['branch']!=0:continue
            data[key]=(row,predict(row,feed[key]))
    assert i==4437 and seen==set(feed) and len(seen)==2214 and len(cloud)==360
    assert len(starts)==72 and len(data)<=720
    for st,items in starts.items():
        assert sorted(items)==list(range(9)) and len({v['observation_hash'] for v in items.values()})==1
        assert all(v['feature']==items[0]['feature'] for v in items.values())
        for j in range(9):
            assert (st+'-B'+str(j)+':6' in data)==(items[j]['label']['end_step']>600)
    cards=read_cards(set(starts))
    rows={}
    groups={}
    for key,(row,v) in data.items():
        k=row['decision_index']
        c=cards[row['start_id']]
        assert c['split']=='TRAIN' and c['layout']==row['layout_family_id'] and c['speed']==row['speed_variant_id']
        j=int(c['edge'])
        role='edge' if j else 'main'
        fast=c['speed']==1
        b=k/5
        y0=c['origin'][1][1]-c['pose'][1]
        speed=c['velocity'][1][1]
        assert y0*speed<0 and .946<=abs(y0)<=1.014
        if fast:
            time=(abs(y0)-.525)/abs(speed)
            assert (1.792<=time<=1.807) if j else (1.33<=time<=1.53)
        else:assert .164<=abs(speed)<=.220
        full=v['y'] is not None and v['n']==6 and v['lag']==0 and row['feature'][14]==sg(y0)
        e=None
        if v['y'] is not None:
            e=max(abs(v['y']+v['w']*(b-t)-abs(y0+speed*t)) for t in [b-1,b])
        cert=full and e<float({(5,0):F(211,10300),(5,1):F(1173,261400),
                               (6,0):F(219,8500),(6,1):F(391,73800)}[k,j])
        want=1 if fast else -1
        right=v['position'][j]==want
        assert not cert or right
        label=row['label']
        tail=label['hit_step'] if k==6 and label['cause']=='rear' and label['hit_step'] in [299,300] else None
        v.update(k=k,role=role,fast=fast,six=full,error=e,strict=cert,tail=tail)
        rows[key]=v
        group=role+str(k)
        agg=groups.setdefault(group,[0]*9)
        for i,val in enumerate((True,e is not None,full,cert,right,v['speed'][j]==want,
              v['position'][0]==want and v['position'][1]==want,
              v['position'][0]!=v['position'][1],tail is not None)):
            agg[i]+=int(val)
    results={}
    for family in sorted(splits):
        zero=starts[family+'-V0']
        one=starts[family+'-V1']
        for i in range(1,5):assert zero[i]['action_normalized']==one[i]['action_normalized']
        for i,j in combinations([1,2,3,4],2):
            changes=[sign_g(pool[i]['label']['rtg']-pool[j]['label']['rtg']) for pool in [zero,one]]
            ints=list(arcs(zero[i]['action_normalized'],zero[j]['action_normalized'],cloud,RADIUS))
            full=test(ints)
            leave=test(ints,family)
            clean=all(rows[family+'-V'+str(a)+'-B0:5']['strict'] for a in (0,1))
            results[family+':'+str(i)+str(j)]=[changes,full,leave,clean]
    assert len(results)==192
    finish(out,'INDEPENDENT','TRAIN_COLD_COMPLETE',findings=dict(history=rows,counts=groups,pairs=results),
           train_rows=len(seen),cards=len(cards),fixtures=5,read_main=False,score_after_predictions=True)
if __name__=='__main__':run()
