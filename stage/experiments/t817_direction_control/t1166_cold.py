"""Derive the four-cell blocks from exact rational intervals, never read the producer."""
from fractions import Fraction as F
from hashlib import sha256
import struct,math,json,itertools
from collections import defaultdict
from t1162_control import start,finish,load,R,isolation
def pack(q):return struct.unpack('>f',struct.pack('>f',float(q)))[0]
def hashit(q):return sha256(json.dumps(q,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def run():
    out=start('INDEPENDENT')
    raw=R/'t1097_returns'
    split=load(raw/'split_manifest.json')
    families=sorted(split['TRAIN'])
    assert len(families)==32 and len(set().union(*split.values()))==72
    for fam in families:
        assert int(sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest(),16)%100<60
    known=set()
    hashes=set()
    arms=defaultdict(list)
    cloud=[]
    with (R/'t1098_readout/preflight/manifest.jsonl').open('rb') as f:
        for line in f:
            if b'"split":"TRAIN"' not in line:continue
            x=json.loads(line)
            code=x.pop('row_hash')
            assert code==hashit(x) and code not in hashes and x['layout_family_id'] in families
            hashes.add(code)
            assert x['action_hash']==hashit(x['action_normalized']) and x['label_hash']==hashit(x['label'])
            known.add((x['observation_hash'],x['action_hash']))
            if x['decision_index']==5:
                arms[x['start_id']].append((x['branch'],x['observation_hash']))
                if x['label']['full']:cloud.append((x['layout_family_id'],*x['action_normalized']))
    assert len(hashes)==len(known)==2214 and len(cloud)==360 and len(arms)==72
    hist={}
    for name,a in arms.items():
        assert sorted(k for k,h in a)==list(range(9)) and len(set(h for k,h in a))==1
        hist[name]=a[0][1]
    eps=F(1,2**24)
    radius=F('0.0618029965255788')
    table={}
    det={}
    for t in range(44):
        if t%11==0:isolation.require_available()
        p=t%32
        f=families[p]
        second=families[(p-17)%32]
        names=sorted([name for name in hist if name.startswith(f+'-')]+[second+'-V0'])
        assert len(names) in [3,4] and p%2!=families.index(second)%2
        block=[]
        for i,j in itertools.product(range(2*(t//11),2*(t//11)+2),range(2*(t%11),2*(t%11)+2)):
            u=F(2,25)+F(17,200)*i
            v=F(-24,25)+F(24,275)*j
            a=[pack(u+F(17,400)),pack(v+F(12,275))]
            block.append(a)
            width=F(17,400)+eps
            height=F(12,275)+eps
            dx=abs(F(a[0])-u-F(17,400))+width
            dy=abs(F(a[1])-v-F(12,275))+height
            assert dx*dx+dy*dy<radius**2
            cx,cy=float(u+F(17,400)),float(v+F(12,275))
            owners=sorted({fam for fam,x,y in cloud if (abs(x-cx)+float(width))**2+(abs(y-cy)+float(height))**2<=float(radius)**2})
            for name in names:assert (hist[name],hashit(a)) not in known
            table[str(22*i+j)]=dict(a=a,t=t,starts=names,worst=math.sqrt(dx*dx+dy*dy),old=owners)
        x,y=block[0]
        z,w=block[3]
        det[str(t)]=float((F(z)-F(x))**2*(F(w)-F(y))**2)
    finish(out,'INDEPENDENT','COLD_DESIGN_ONLY',read_main=False,findings=dict(table=table,det=det,hist=hist))
if __name__=='__main__':run()
