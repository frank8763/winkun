"""Independent labels from no-step physical reconstruction, closed disks by quadratic roots."""
from t1168_io import *
from collections import defaultdict
from itertools import combinations
import math
def train(out):
    from hashlib import sha256
    pts=[]
    wide={}
    used=set()
    for v in read('TRAIN'):
        p=v['layout_family_id']
        assert int(sha256(('T1091-R1-layout-split-v1|'+p).encode()).hexdigest(),16)%100<60
        k=v['decision_index']
        z=v['action_normalized']
        used.add((v['observation_hash'],*z))
        if v['label']['full']:pts.append([p,k,*z])
        if k==5 and v['speed_variant_id']==0 and 1<=v['branch']<=4:wide[p+str(v['branch'])]=z
    assert len(used)==2214 and len(pts)==709 and len(wide)==128
    allrows={}
    goals=defaultdict(dict)
    new=[]
    for path in sorted((C/'cold').glob('slot*/RESULT.json')):
        for ep,z in load(path)['cases'].items():
            fam=z['name'].split('-V')[0]
            assert int(sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest(),16)%100<60
            i,j=divmod(z['cell'],22)
            tile=11*(i//2)+j//2
            goals[z['name']+':'+str(tile)][2*(i%2)+j%2]=(z['rows'][0]['G'],z['safe50'],z['terminal'])
            for v in z['rows']:
                h=v['h']
                k=v['k']
                a=v['act']
                unique=(h,*a)
                assert unique not in used
                used.add(unique)
                w=v['win']
                label=w['cause'] if w['y']==1 else 'none' if w['y']==0 else 'censored'
                if w['n']==300:new.append([fam,k,*a])
                allrows[ep+':'+str(k)]=[h,a,w['n'],label,v['mm'],v['G'],z['terminal'],z['end_step'],z['safe50']]
    def compute(arr):
        xy=sorted(set((u,v) for name,k,u,v in arr))
        d=sorted(min(math.dist(p,q) for q in xy if p!=q) for p in xy)
        return [len(xy),d[math.ceil(.95*len(d))-1]]
    pairs={}
    contrast={}
    for key,a in goals.items():
        assert set(a)==set(range(4))
        def sign(d):return 0 if abs(d)<=1e-10 else (1 if d>0 else -1)
        for i,j in combinations(range(4),2):
            p,q=a[i],a[j]
            pairs[key+':'+str(i)+str(j)]=[sign(q[0]-p[0]),int(q[1])-int(p[1]),int(p[2]=='collision')-int(q[2]=='collision')]
        d0=a[2][0]-a[0][0];d1=a[3][0]-a[1][0]
        s0=a[1][0]-a[0][0];s1=a[3][0]-a[2][0]
        contrast[key]=[d1-d0,sign(d0)*sign(d1)<0,sign(s0)*sign(s1)<0]
    finish(out,'INDEPENDENT','COLD_TRAIN_ONLY',read_main=False,findings=dict(rows=allrows,wide=wide,pairs=pairs,
      contrast=contrast,old=sorted(pts),new=sorted(new),N=compute(new),U=compute(pts+new)))
def geo(out):
    from t1148_audit import disks
    for target,ok in [(2,True),(2.01,False)]:
        assert disks([0,0],[target,0],[[0,0],[target,0]],1)[1]==ok
    for u in (0,2):assert disks([u,0],[u,0],[[0,0]],1)[1]==(u==0)
    pre=load(out/'FREEZE.json')
    assert pre['status']=='TRAIN_SEALED_BEFORE_DEV'
    f=load(out/'INDEPENDENT.json')['findings']
    dev=list(read('DEVELOPMENT'))
    starts={v['start_id']:v['action_normalized'] for v in dev if v['decision_index']==5 and v['branch']==0}
    assert len(starts)==27 and len(dev)==837
    output={}
    for case in ('N','U','strict'):
        health()
        ref=f['new']+([] if case=='N' else f['old'])
        r=RAD if case!='strict' else min(RAD,f['U'][1])
        allpts=set((x,y) for _,_,x,y in ref)
        same=set((x,y) for _,k,x,y in ref if k==5)
        table={}
        for row in dev:
            act=row['action_normalized']
            d=min(math.dist(act,c) for c in allpts)
            q=min(math.dist(row['query'],c) for c in allpts)
            marks=[d,d<=r,q,q<=r]
            if row['decision_index']==5:
                b,ok=disks(starts[row['start_id']],act,same,r)
                marks.extend([b,b<=r,ok])
            table[row['row_hash']]=marks
        audit={}
        for family in sorted({n[:-1] for n in f['wide']}):
            subset={(x,y) for n,k,x,y in ref if n!=family and k==5}
            for j,k in combinations('1234',2):
                a,b=f['wide'][family+j],f['wide'][family+k]
                row=[]
                for pts in [same,subset]:
                    d,ok=disks(a,b,pts,r)
                    row.append([min(math.dist(a,c) for c in pts)<=r,d<=r,ok])
                audit[family+':'+j+k]=row
        output[case]=dict(rows=table,lines=audit)
    finish(out,'GEOM','COLD_SUPPORT',read_main=False,findings=output)
if __name__=='__main__':
    role=os.environ['STAGE_ROLE']
    (train if role=='INDEPENDENT' else geo)(start(role))
