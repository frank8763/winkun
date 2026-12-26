"""All four forecasts, not just their inputs, must reconcile before any outcome decoding."""
from t1196_sources import *
from t1165_compare import match
import torch as t
def run():
    out=start('CHECK')
    assert not (out/'INDEPENDENT_START.json').exists()
    files=[out/(tag+suffix) for tag in ['COLD5','MAIN5'] for suffix in ['.json']]
    a,b=[load(f) for f in files]
    assert a['wall_ns']<load(out/'MAIN5_START.json')['wall_ns']
    for v in (a,b):
        assert v['status']=='FOUR_CELLS_SEALED' and not v['labels_read'] and not v['read_other']

    stat=dict(numeric=0,exact=0,max_error=0.)
    match(a['predictions'],b['predictions'],stat)
    for doc in (a,b):
        u=doc['predictions']
        rows=t.as_tensor([r['terms']+r['scores']+r['parts'] for r in u['arms'].values()]+list(u['pairs'].values())+list(u['inter'].values()),dtype=t.float64,device='cuda')
        assert rows.shape==(1573,17)
        p0,h,r0,r1,b1,b2=rows[:,:6].unbind(1)
        comp=t.stack([p0+h+r+c for c in [b1,b2] for r in [r0,r1]],1)
        assert (comp-rows[:,6:10]).abs().max().item()<=1e-9
        assert (r1-rows[:,10:].sum(1)).abs().max().item()<=1e-9
    p=a['predictions'];arms=p['arms'];blocks={}
    for n,r in arms.items():
        base,num=n.split('-B')
        i,j=divmod(int(num)-1000,22)
        k=base+':'+str(i//2*11+j//2)
        blocks.setdefault(k,[None]*4)[2*(i%2)+j%2]=n
        assert max(abs(sum(v)-w) for v,w in zip(zip(*r['segment']),r['parts'],strict=True))<=1e-9
        assert (r['terms'][5]==-12.)==(r['event']!='none')==(r['step']!=0)==(min(r['minimum'])<=0)
        assert abs(r['parts'][1]+.005*r['L'])<=1e-9
        assert r['P']==r['terms'][0]
    assert len(blocks)==143 and blocks==load(PARENT/'CHECK.json')['blocks']
    for k,ns in blocks.items():
        assert len({(arms[n]['fold'],arms[n]['input'][0]) for n in ns})==1
        x,y=zip(*(arms[n]['a'] for n in ns))
        assert x[0]==x[1]<x[2]==x[3] and y[0]==y[2]<y[1]==y[3]
        for side in SIDES:
            lo,hi=[arms[ns[int(j)]] for j in side]
            g=p['pairs'][k+':'+side]
            assert max(abs(z-v+u) for z,u,v in zip(g,lo['terms']+lo['scores']+lo['parts'],hi['terms']+hi['scores']+hi['parts'],strict=True))<=1e-9
            assert abs(g[9]-g[8]-g[7]+g[6])<=1e-9
        assert max(abs(r-q+v) for r,q,v in zip(p['inter'][k],p['pairs'][k+':23'],p['pairs'][k+':01'],strict=True))<=1e-9
    finish(out,'CHECK','ALL_PREDICTIONS_LOCKED',comparison=stat,blocks=blocks,labels_read=False,
        snapshot={f.name:sha(f) for f in files},checked_vectors=1573,components=PARTS,
        first_mask_exact=True,history_crossings=0,family_crossings=0,cells=CELLS)
if __name__=='__main__':run()
