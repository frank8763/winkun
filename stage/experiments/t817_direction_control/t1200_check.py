"""Freeze every forecast and source hash before reading the first event label."""
from t1200_sources import *
from t1165_compare import match
import torch as t
def run():
    out=start('CHECK')
    assert not (out/'INDEPENDENT_START.json').exists()
    docs=[];mats=[];pins={}
    for tag in ['COLD5','MAIN5']:
        p=out/(tag+'.json');f=load(p)
        assert f['status']=='CHANNELS_LOCKED' and not f['labels_read'] and not f['read_other']
        assert f['projections']==N*199*2*6 and f['bounds']==N*200*2
        pins[rel(p)]=sha(p);pins.update(f['sources']);pins.update(f['arrays'])
        docs.append(f)
        mats.append(t.as_tensor(np.load(out/(tag+'.npy'),allow_pickle=False),device='cuda'))
    verify(pins);a,b=docs
    assert a['wall_ns']<load(out/'MAIN5_START.json')['wall_ns']
    stats=dict(numeric=0,exact=0,max_error=0.)
    for key in ['columns','order','arms','fields','channels']:match(a[key],b[key],stats)
    x,y=mats;diff=(x-y).abs().amax(dim=(0,1,2)).tolist()
    assert max(diff)<=1e-9 and t.equal(x<=0,y<=0)
    blocks=load(P/'CHECK.json')['blocks']
    assert len(blocks)==143 and sorted(k for names in blocks.values() for k in names)==a['order']
    finish(out,'CHECK','SEALED_BEFORE_LABELS',snapshot=pins,labels_read=False,comparison=stats,
           blocks=blocks,values=x.numel(),columns_max=diff)
if __name__=='__main__':run()
