from t1194_sources import *
from t1165_compare import match
import torch as t
def run():
    out=start('CHECK')
    assert not (out/'INDEPENDENT_START.json').exists()
    paths={k:out/(k+'.json') for k in ['COLD5','MAIN5']}
    stat=dict(max_error=0.,numeric=0,exact=0)
    a,b=map(load,paths.values())
    assert a['wall_ns']<load(out/'MAIN5_START.json')['wall_ns']
    assert all(not x['labels_read'] and not x['read_other'] for x in [a,b])
    match(a['data'],b['data'],stat)
    for x in (a,b):verify(x['arrays'])
    z,w=[t.as_tensor(np.load(out/(k+'.npy'),allow_pickle=False),device='cuda') for k in paths]
    assert z.shape==w.shape==(572,400,2) and z.dtype==w.dtype==t.float64
    diff=(z-w).abs();assert diff.max().item()<=1e-9
    cumulative=(z.cumsum(1)-w.cumsum(1)).abs().max().item();assert cumulative<=1e-9
    blocks=load(PARENT/'CHECK.json')['blocks']
    assert len(blocks)==143 and sorted(n for ns in blocks.values() for n in ns)==sorted(a['data'])
    for ns in blocks.values():
        assert len(ns)==4 and len({(a['data'][n]['input'][0],a['data'][n]['fold']) for n in ns})==1
    finish(out,'CHECK','PRE_LABEL_MATCH',snapshots={k:sha(f) for k,f in paths.items()},blocks=blocks,
          labels_read=False,history_crossings=0,family_crossings=0,comparison=stat,increments=z.numel(),
          max_increment_error=diff.max().item(),max_cumulative_error=cumulative,device=t.cuda.get_device_name())
if __name__=='__main__':run()
