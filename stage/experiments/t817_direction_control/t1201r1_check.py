from t1201r1_io import *
def run():
    out=start('RESULT')
    a,b=[load(out/(n+'.json')) for n in ['INDEPENDENT','MAIN']]
    assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    x,y=a['rows'],b['rows']
    assert x.keys()==y.keys() and len(x)==4266
    err=[]; miss=[]; unsupported=[]
    def close(u,v):
        assert np.shape(u)==np.shape(v)
        z=np.max(np.abs(np.asarray(u)-np.asarray(v)))
        assert np.isfinite(z) and z<=1e-9,z
        err.append(float(z))
    close(a['gradient'],b['gradient'])
    assert min(map(abs,a['gradient']))>0 and min(map(abs,b['gradient']))>0
    for k,q in x.items():
        r=y[k]
        assert q[:3]==r[:3] and len(q[3])==len(r[3]) and len(q[3]) in (0,2)
        if not q[3]:
            miss.append(k)
            assert q[4]==r[4]==[]
        else:
            close(q[3],r[3]);close(q[4],r[4])
        close(q[5],r[5])
        assert (q[5]<=.059487946491457305)==(r[5]<=.059487946491457305)
        if q[5]>.059487946491457305:unsupported.append(k)
    ok=not miss and not unsupported
    finish(out,'RESULT','PASS_INPUT_ONLY' if ok else 'REJECT_INPUT',cold_first=True,
           rows=len(x),missing=miss,unsupported=unsupported,max_distance=max(q[5] for q in x.values()),
           max_delta=max(err),checks=len(err),gradient=a['gradient'],diagnostic_ready=ok,labels_decoded=0)
if __name__=='__main__':run()
