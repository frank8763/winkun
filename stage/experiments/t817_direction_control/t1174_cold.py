"""Scalar risk, no fitting. Read the independent features and captured commands."""
from t1168_io import *
from t1098_precheck import cold_features
from t1098_independent import risk
from t1091_r1_cold import hash_obj
import math
def link(mu,sd):
    a,b=[-x/y for x,y in zip(mu,sd)]
    p=math.erfc(-max(a,b)/math.sqrt(2))/2
    q=p/(1+math.exp(min(700,b-a)))
    return [1-p,q,p-q]
def run():
    out=start('INDEPENDENT')
    model=load(R/'t1098_readout/risk/MODEL.json')
    results={}
    for mu,expected in [([0.,0.],1),([.1,-.1],2),([.5,.2],0),([-1.,-1.],1)]:
        a,b,c=link(mu,[1.,1.]);assert (0 if a>.5 else 2 if c>b else 1)==expected
    def put(tag,name,n,y,mm,arr):
        mu,sd,pr,base=[list(map(float,v)) for v in arr[:4]]
        g=link(mu,sd)
        def cls(p):return 0 if 1-p[0]<.5 else 2 if p[2]>p[1] else 1
        assert cls(g)>0 if min(mu)<=0 else cls(g)==0
        assert name not in results
        results[name]=[tag,n,y,mm,mu,sd,base,pr,g,cls(pr),cls(g)]
    for i,r in enumerate(read('TRAIN')):
        if i%400==0:health()
        h=r.pop('row_hash');assert h==hash_obj(r)
        z=r['label'];y=z['cause'] or ('none' if z['full'] else 'censored')
        put('original',r['episode_id']+':'+str(r['decision_index']),z['observed_steps'],y,
            [z['front_mm'],z['rear_mm']],risk(r,model))
    gr=load(R/'t1168_real_support/INDEPENDENT.json')['findings']['rows']
    cached=load(R/'t1169_frozen_transfer/INDEPENDENT.json')['findings']['pred']
    for name,z in gr.items():
        put('grid',name,*z[2:5],cached[name][1:5])
    refs=load(R/'t1173_strict_w/INDEPENDENT.json')['findings']['rows']
    for j,p in enumerate(sorted((R/'t1172_train_vertex/physical').glob('slot*/T1097*/decisions.jsonl'))):
        if j%80==0:health()
        seq=[]
        for k,line in enumerate(p.open()):
            v=json.loads(line)
            assert k==v['k'] and v['frame']['step']==100*k and abs(v['frame']['time']-k/5)<1e-10
            seq.append(v['frame']['packet'])
            if k<5:continue
            key=p.parent.name+':'+str(k);ref=refs[key]
            assert ref[0]==v['observation_hash']==hash_obj(seq[-6:]) and v['command']['a']==ref[1]
            put('vertex',key,*ref[2:5],risk(dict(feature=cold_features(seq[-6:]),action_normalized=ref[1]),model))
    assert len(results)==5498
    finish(out,'INDEPENDENT','COLD_LINK',read_main=False,findings=results)
if __name__=='__main__':run()
