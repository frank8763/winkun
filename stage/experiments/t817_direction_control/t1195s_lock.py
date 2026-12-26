"""All four forecasts, not just their inputs, must reconcile before any outcome decoding."""
from t1195s_sources import *
from t1165_compare import match
import torch as t
def run():
    out=start('CHECK')
    assert not (out/'INDEPENDENT_START.json').exists()
    files=[ORIG/'COLD5.json',ORIG/'COLD5.npy',out/'MAIN_COLUMN.json',ORIG/'MAIN5.npy']
    a,b=[load(f) for f in files[::2]]
    old=load(ORIG/'MAIN5.json')
    assert a['wall_ns']<load(ORIG/'MAIN5_START.json')['wall_ns']<b['wall_ns']
    for v in (a,old):
        assert v['status']=='FOUR_CELLS_SEALED' and not v['labels_read'] and not v['read_other']
        verify(v['arrays'])
    assert b['status']=='MISSING_REST_COLUMN_SEALED' and not b['labels_read'] and not b['read_other']
    for n,x in old['predictions']['arms'].items():
        y=b['predictions']['arms'][n]
        assert x['terms'][3]==y['terms'][1] and all(x['terms'][i]==y['terms'][i] for i in [0,2,4,5])
        assert all(v==y[k] for k,v in x.items() if k not in ['terms','scores'])
    stat=dict(numeric=0,exact=0,max_error=0.)
    match(a['predictions'],b['predictions'],stat)
    d,e=[t.as_tensor(np.load(f,allow_pickle=False),device='cuda') for f in files[1::2]]
    diff=(d-e).abs().max().item()
    assert diff<=1e-9 and (d<=0).equal(e<=0)
    p=a['predictions'];arms=p['arms'];blocks={}
    for n,r in arms.items():
        base,num=n.split('-B')
        i,j=divmod(int(num)-1000,22)
        k=base+':'+str(i//2*11+j//2)
        blocks.setdefault(k,[None]*4)[2*(i%2)+j%2]=n
        assert abs(sum(r['heading'])-r['terms'][2])<=1e-9
        assert r['P']==r['terms'][0]
    assert len(blocks)==143 and blocks==load(PARENT/'CHECK.json')['blocks']
    for k,ns in blocks.items():
        assert len({(arms[n]['fold'],arms[n]['input'][0]) for n in ns})==1
        x,y=zip(*(arms[n]['a'] for n in ns))
        assert x[0]==x[1]<x[2]==x[3] and y[0]==y[2]<y[1]==y[3]
        for side in SIDES:
            lo,hi=[arms[ns[int(j)]] for j in side]
            g=p['pairs'][k+':'+side]
            assert max(abs(z-v+u) for z,u,v in zip(g,lo['terms']+lo['scores'],hi['terms']+hi['scores'],strict=True))<=1e-9
            assert abs(g[-1]-g[-2]-g[-3]+g[-4])<=1e-9
        assert max(abs(r-q+v) for r,q,v in zip(p['inter'][k],p['pairs'][k+':23'],p['pairs'][k+':01'],strict=True))<=1e-9
    finish(out,'CHECK','ALL_PREDICTIONS_LOCKED',comparison=stat,blocks=blocks,labels_read=False,
        snapshot={rel(f):sha(f) for f in files},gap_max=diff,geometry_elements=d.numel(),
        first_mask_exact=True,history_crossings=0,family_crossings=0,cells=CELLS)
if __name__=='__main__':run()
