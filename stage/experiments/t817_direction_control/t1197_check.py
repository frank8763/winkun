"""Pre-outcome barrier for every step, both gap series, 858 scores and input hashes."""
from t1197_sources import *
from t1165_compare import match
import torch as t
def run():
    out=start('CHECK')
    assert not (out/'INDEPENDENT_START.json').exists()
    docs=[];snapshot={};arrays=[]
    for tag in ['COLD5','MAIN5']:
        p=out/(tag+'.json');doc=load(p);docs.append(doc)
        assert not doc['labels_read'] and not doc['read_other']
        snapshot[rel(p)]=sha(p);snapshot.update(doc['arrays'])
        qs=[]
        for path in [out/(tag+'.npy'),ORIG/(tag+'.npy')]:
            snapshot[rel(path)]=sha(path)
            qs.append(t.as_tensor(np.load(path,allow_pickle=False),device='cuda'))
        arrays.append(qs)
    verify(snapshot)
    a,b=docs
    assert a['wall_ns']<load(out/'MAIN5_START.json')['wall_ns']
    stat=dict(numeric=0,exact=0,max_error=0.)
    for field in ['arms','order','pairs']:match(a[field],b[field],stat)
    diff=[(x-y).abs().max().item() for x,y in zip(*arrays)]
    assert max(diff)<=1e-9 and (arrays[0][1]<=0).equal(arrays[1][1]<=0)
    assert len(a['order'])==572 and len(a['pairs'])==858
    for doc,(q,d) in zip(docs,arrays):
        assert q.shape==(572,400,13) and q[:,0,:2].abs().max().item()<1e-12
        assert (q[:,:,3:7].square().sum(2)-1).abs().max().item()<1e-10
        starts=t.where(d<=0,t.arange(1,401,device='cuda')[None,:,None],401).amin(1)
        for n,first in zip(doc['order'],starts.masked_fill(starts==401,0).tolist(),strict=True):
            assert first==doc['arms'][n]['first']
    finish(out,'CHECK','ENDPOINT_PREDICTIONS_LOCKED',comparison=stat,pose_gap_max=diff,labels_read=False,
           snapshot=snapshot,parts=PART,factors=FACT,pose_values=572*400*13,person_steps=572*400*2)
if __name__=='__main__':run()
