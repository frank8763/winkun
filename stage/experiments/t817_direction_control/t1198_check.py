"""Audit pre-label seals and every predicted quantity on both routes."""
from t1198_sources import *
from t1165_compare import match
import torch as t
def run():
    out=start('CHECK');assert not (out/'INDEPENDENT_START.json').exists()
    docs=[];pins={};arrays=[]
    for tag in ['COLD5','MAIN5']:
        p=out/(tag+'.json');d=load(p);docs.append(d)
        assert d['status']=='BEAT_INPUTS_SEALED' and not d['read_other'] and not d['labels_read']
        pins[rel(p)]=sha(p);pins.update(d['sources']);pins.update(d['arrays'])
        arrays.append(t.as_tensor(np.load(out/(tag+'.npy'),allow_pickle=False),device='cuda'))
    verify(pins)
    a,b=docs;assert a['wall_ns']<load(out/'MAIN5_START.json')['wall_ns']
    stat=dict(exact=0,numeric=0,max_error=0.)
    for k in ['order','arms','pairs','columns']:match(a[k],b[k],stat)
    diff=(arrays[0]-arrays[1]).abs().amax(dim=(0,1)).tolist()
    assert max(diff)<=1e-9
    blocks=load(Q/'CHECK.json')['blocks']
    assert len(blocks)==143 and sorted(n for ns in blocks.values() for n in ns)==a['order']
    for k,ns in blocks.items():
        assert len({(a['arms'][n]['input'][0],a['arms'][n]['fold']) for n in ns})==1
        for side in SIDES:
            i,j=map(int,side)
            assert abs(a['pairs'][k+':'+side]-a['arms'][ns[j]]['Q']+a['arms'][ns[i]]['Q'])<=1e-9
    finish(out,'CHECK','ALL_FORECASTS_LOCKED',labels_read=False,comparison=stat,columns_max=diff,
        snapshot=pins,blocks=blocks,values=arrays[0].numel())
if __name__=='__main__':run()
