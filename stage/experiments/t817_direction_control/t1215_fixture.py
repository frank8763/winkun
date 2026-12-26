"""One synthetic admission. No TRAIN outcomes, histories, or actions."""
from t1215_predict import *
from t1165_compare import match
import io
def test():
    signal.signal(signal.SIGALRM,timeout);signal.alarm(90)
    with locked():
        sample=health()
        assert not list(R.glob('t1215*'))
        model,lim=vehicle();assembly=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
        stat=dict(exact=0,numeric=0,max_error=0.)
        def same(a,b):match(json.loads(json.dumps(a)),json.loads(json.dumps(b)),stat)
        for ix in range(10):
            z=[[0,300]]*ix+[[0,301]]*(9-ix)
            a,b=[ballot(z,300,flag) for flag in [True,False]]
            same(a,b);assert (a['event']=='rear')==(ix>=5)
        for z in [[[100,100]]*9,[[30,0]]*3+[[0,40]]*3+[[0,0]]*3,[[0,0]]*9]:
            same(ballot(z,300,True),ballot(z,300,False))
        cores=set()
        for k in (5,6):
            seq=[[0.]*120 for i in range(6)]
            for j,x in enumerate(seq):x[112]=1-(k-5+j)/9
            body=b'UNSEEN\n'*(k-5)+b''.join((json.dumps(dict(frame=dict(packet=x,qvel='POISON'),command=dict(a=[.5,-.2])),separators=(',',':'))+'\n').encode() for x in seq)+b'UNREAD\n'
            for ind in (True,False):
                stream=io.BytesIO(body);v,a,key=extract(stream,k,ind)
                assert v==seq and a==[.5,-.2] and next(stream)==b'UNREAD\n'
            r=dict(people=[[.55,.78,0.,-.2],[-.21,-.637,0.,.23]],previous=[0.,0.],goal=[1.7,0.],input=key,
                   actions=[np.asarray(a,'f4').tolist()]*(9-k),wheel=dict(q=[0.,0.,.224,1.,0.,0.,0.]+[0.]*6,v=[0.]*12))
            results=[]
            for ind in (True,False):
                with ThreadPoolExecutor(1,initializer=init,initargs=(iter(WORK),model)) as pool:
                    raw,c=pool.submit(integrate,r,lim,ind).result()
                cores.add(c)
                if ind:ref=raw.copy()
                else:assert np.array_equal(raw,ref)
                gaps=project(raw[None],[r],assembly,None if ind else hot.Device())[0]
                item=describe(raw,gaps,r,ind)
                if k==5:
                    m={str(i):dict(item,Q=item['Q']+i) for i in range(4)}
                    item.update(contrasts(m,{'b':list(m)},ind))
                results.append(item)
            same(*results)
        put(D/'T1215_SYNTHETIC.json',dict(**sample,**dict(end=health(),status='SYNTHETIC_ONLY',real_rows=0,steps=12600,
            tests=13,agreement=stat,cores=sorted(cores),sources={rel(p):sha(p) for p in [E/'t1215_predict.py',Path(__file__).resolve(),D/'T1215_TRANSLATION_PROTOCOL.md']})))
        print('SYNTHETIC',stat,flush=True)
if __name__=='__main__':test()
