"""Compare sealed forecasts with no outcome access."""
from t1199_sources import *
from t1165_compare import match
import torch as t
def run():
    out=start('CHECK')
    assert not (out/'INDEPENDENT_START.json').exists()
    docs=[];mat=[];pins={}
    for k in ['COLD5','MAIN5']:
        f=out/(k+'.json');doc=load(f);docs.append(doc)
        assert not doc['labels_read'] and not doc['read_other']
        assert doc['status']=='TAIL_CORRECTION_SEALED'
        pins[rel(f)]=sha(f);pins.update(doc['arrays'])
        mat.append(t.as_tensor(np.load(out/(k+'.npy'),allow_pickle=False),device='cuda'))
    verify(pins)
    a,b=docs;assert a['wall_ns']<load(out/'MAIN5_START.json')['wall_ns']
    stat=dict(exact=0,numeric=0,max_error=0.)
    for k in ['order','arms','pairs','inter','columns','terms']:match(a[k],b[k],stat)
    x,y=mat
    err=(x-y).abs().amax(dim=(0,1)).tolist()
    assert max(err)<=1e-9 and t.equal(x[:,1:,8:]<=0,y[:,1:,8:]<=0)
    blocks=load(P/'CHECK.json')['blocks']
    for doc in docs:
        for k,ns in blocks.items():
            for side in SIDES:
                i,j=map(int,side)
                r=doc['pairs'][k+':'+side]
                for field,idx in [('old',4),('new',9)]:
                    assert abs(doc['arms'][ns[j]][field][4]-doc['arms'][ns[i]][field][4]-r[idx])<1e-9
                assert abs(r[9]-r[4]-sum(r[l+5]-r[l] for l in [0,1,3]))<1e-9
    finish(out,'CHECK','LOCKED_BEFORE_LABELS',snapshot=pins,blocks=blocks,labels_read=False,columns_max=err,
        comparison=stat,values=x.numel(),gap_signs=572*400*2)
if __name__=='__main__':run()
