from t1193_sources import *
from t1165_compare import match
import torch
def run():
    out=start('CHECK')
    assert not (out/'INDEPENDENT_START.json').exists()
    files={k:out/(k+'.json') for k in ['COLD5','MAIN5']}
    a,b=[load(f) for f in files.values()]
    assert a['wall_ns']<load(out/'MAIN5_START.json')['wall_ns'] and not a['labels_read'] and not b['labels_read']
    stat=dict(max_error=0.,numeric=0,exact=0)
    match(a['data'],b['data'],stat)
    sets={}
    for n,p in a['data'].items():
        base,number=n.rsplit('-B',1)
        i,j=divmod(int(number)-1000,22)
        key=base+':'+str(i//2*11+j//2)
        sets.setdefault(key,{})[2*(i%2)+j%2]=n
    assert len(sets)==143
    blocks={}
    for key,items in sets.items():
        ns=[items[k] for k in range(4)]
        arms=[a['data'][n] for n in ns]
        assert len({p['input'][0] for p in arms})==len({p['fold'] for p in arms})==1
        assert len({tuple(p['x'][:10]) for p in arms})==1
        d,s=zip(*(p['x'][-2:] for p in arms))
        assert d[0]==d[1]<d[2]==d[3] and s[0]==s[2]<s[1]==s[3]
        blocks[key]=ns
    X=torch.tensor([[b['data'][n]['signal'][:5] for n in ns] for ns in blocks.values()],dtype=torch.float64,device='cuda')
    cross=torch.tensor([1.,-1.,-1.,1.],device='cuda',dtype=torch.float64)@X
    assert (cross[:,:2].sum(1)-cross[:,4]).abs().max().item()<1e-12 and (cross[:,2:4].sum(1)-cross[:,4]).abs().max().item()<1e-12
    finish(out,'CHECK','PRE_LABEL_MATCH',comparison=stat,forecasts={k:sha(f) for k,f in files.items()},
           blocks=blocks,saturated=[n for n,v in a['data'].items() if v['sat']],labels_read=False,
           device=torch.cuda.get_device_name(),history_crossings=0,family_crossings=0)
if __name__=='__main__':run()
