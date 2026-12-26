from t1192s_io import *
from t1165_compare import match
import torch
def main():
    out=start('CHECK')
    assert not (out/'INDEPENDENT_START.json').exists()
    files={r:out/(r+'.json') for r in ['COLD5','MAIN5']}
    a,b=[load(p) for p in files.values()]
    assert a['wall_ns']<load(out/'MAIN5_START.json')['wall_ns'] and not a['labels_read'] and not b['labels_read']
    stat=dict(exact=0,numeric=0,max_error=0.)
    match(a['data'],b['data'],stat)
    arrays=[]
    reg=load(out/'REGISTRATION.json')['source']
    heads=reg['heads']
    for item in (a,b):
        verify(item['arrays'])
        val=np.load(ROOT/next(iter(item['arrays'])),allow_pickle=False)
        arrays.append(torch.as_tensor(val,device='cuda'))
        chunks={}
        for n,p in item['data'].items():
            h=p['input'][0];chunks.setdefault(h,set()).add(n.split('-V')[0])
            assert sum(x[2] for x in p['segments'])==p['stop']
            assert abs(sum(p['delta'][:2])-p['delta'][2])<1e-9
        cs=[set(x) for x in chunks.values()]
        while True:
            pair=next(((i,j) for i in range(len(cs)) for j in range(i) if cs[i]&cs[j]),None)
            if pair is None:break
            i,j=pair;cs[j].update(cs.pop(i))
        ordered=sorted(cs,key=lambda comp:hashlib.sha256(('T1192-fold-v1|'+min(comp)).encode()).digest())
        assert heads==list(map(min,ordered))
        m={f:i%5 for i,c in enumerate(ordered) for f in c}
        assert all(m[n.split('-V')[0]]==reg['fold'][n]==v['fold'] for n,v in item['data'].items())
    diff=(arrays[0]-arrays[1]).abs()
    assert diff.isfinite().all() and diff.max().item()<=1e-9
    finish(out,'CHECK','SEALED_BEFORE_LABELS',snapshot={r:sha(p) for r,p in files.items()},comparison=stat,
           array_max=diff.max().item(),elements=diff.numel(),components=len(heads),histories=len(chunks),
           family_crossings=0,history_crossings=0,labels_read=False,device=torch.cuda.get_device_name())
if __name__=='__main__':main()
