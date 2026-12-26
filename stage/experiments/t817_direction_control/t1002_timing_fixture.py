"""Exercise the two readouts on disjoint procedural inputs before using real labels."""
import numpy as np
import t986_memory as memory
import t999_head as frozen
import t1002_probe as p


def exercise(folder,write,read,guard):
    rng=np.random.default_rng(1602)
    state={k:rng.normal(0.,.1,size=v) for k,v in zip(memory.KEYS,memory.SHAPES,strict=True)}
    weights=memory._initial(state)
    flat=np.concatenate([w.flatten() for w in weights]).tolist()
    def sample():
        out=[]
        for i in range(192):
            f=i//4
            front=i%4//2
            rear=i%2
            raw=rng.uniform(-.28,.76,(6,120))
            raw[-1,:48]=0.
            raw[-1,0]=float(front)
            raw[-1,1]=float(rear)
            target=(-.08,.10,.07,-.09)[i%4] if f%3 else (.03,.05,.07,.13)[i%4]
            out.append(dict(x=raw,key=f'L{i:02d}',crossing=[5.-.2*front,6.-.3*rear],
                actions=[[-.25,.16],[.25,.16]],prefix=.1,
                cost=[.5+target/2,.5-target/2],safe=[target<0,target>0]))
        return out
    old,new=sample(),sample()
    data=dict(models=list(p.MODES),final=[flat]*12,folds=[
        dict(fold=f,test=[i for i in range(192) if i//4%6==f],
             train=[i for i in range(192) if i//4%6!=f]) for f in range(6)])
    x,u=p.arrays(old)
    data['endpoints']=[frozen.scalar(weights,x,u,n,'cpu')[0].tolist() for n in p.MODES]
    write(folder/'FIXTURE_WEIGHTS.json',data)
    data=read(folder/'FIXTURE_WEIGHTS.json')
    a=p.run(old,new,data,state,False,guard)
    b=p.run(old,new,data,state,True,guard)
    write(folder/'FIXTURE_RESULT.json',a)
    maximum=p.compare(read(folder/'FIXTURE_RESULT.json'),b)
    for side,n in (('front',0),('rear',1)):
        c=a['coverage'][side]
        assert len(c['timing'])==len(c['risk'])==96 and len(c['reverse'])==64 and len(c['same'])==32
        primary=a['summary'][side]['timing']['scan_now']
        assert primary['passed'] and primary['correct']==96
        assert abs(primary['rmse']-(.2 if n==0 else .3)/11)<1.e-12
        assert primary['mse_difference_95']['timing_mean'][0]>0.
    x=np.eye(3,dtype=np.float64)
    y=np.array([-1.,1.,2.])
    for cold in (True,False):
        score,beta=p.ridge(x,y,x,cold)
        np.testing.assert_allclose(score,y/1.1,atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(score,beta,atol=1.e-12,rtol=0.)
    return dict(synthetic_pass=True,solves=a['solves'],maximum=maximum,per_side_timing=96,
                per_side_valid_risk=96,per_side_reverse=64,per_side_same=32,actor_updates=0)
