"""One registered synthetic fixture, no TRAIN row or label."""
from t1217_forecast import *
from t1165_compare import match
import io
DOC=D/'T1217_HISTORY_PROTOCOL.md'
TEST=D/'T1217_SYNTHETIC.json'
def fixture():
    signal.signal(signal.SIGALRM,timeout);signal.alarm(90)
    with locked():
        a=health()
        assert not list(R.glob('t1217*')) and not list(D.glob('T1217*FAIL*')) and not TEST.exists()
        assert sha(DOC)=='614cfa4eff50752b506e9b7374fb793a8d91d28f976775ea19842ea652807a1b'
        sources={rel(p):sha(p) for p in [DOC,E/'t1217_forecast.py',Path(__file__).resolve(),E/'t1215_predict.py',
          E/'t1184_wheel.py',E/'t1184_cold.py',E/'t1184_main.py',E/'t1181_cold.py',E/'t1181_main.py',E/'t1181_state.py',
          E/'t1176_gpu.py',E/'t1176_cold_continued.py',E/'t1093_gru.py',R/'t1097_returns/FIELD_UNIT_MAP.json']}
        put(D/'T1217_FIXTURE_START.json',dict(**a,sources=sources,steps_cap=32400,TRAIN=0))
        steps=0
        try:
            model,lim=vehicle();wheel_contract(model)
            assembly=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
            stat=dict(exact=0,numeric=0,max_error=0.)
            for k in (5,6):
                seq=np.zeros((6,120));seq[:,112]=1-np.arange(k-5,k+1)/9
                seq[:,117:119]=[.12,-.08];seq[:,53]=np.arange(6)*.04
                seq[:,55]=np.arange(6)*.002;seq[:,113:115]=.01
                if k==5:seq[0,113:119]=0
                fake=b'SKIP\n'*(k-5)+b''.join((json.dumps(dict(frame=dict(packet=x,qvel='POISON'),
                    command=dict(a=[.32,-.24])),separators=(',',':'))+'\n').encode() for x in seq.tolist())+b'UNREAD\n'
                for ind in (True,False):
                    stream=io.BytesIO(fake);rows,act,key=extract(stream,k,ind)
                    assert rows==seq.tolist() and act==[.32,-.24] and next(stream)==b'UNREAD\n'
                    r=dict(input=key,goal=[1.8,.08],people=[[.55,.8,0.,-.2],[-.21,-.637,0.,.23]],
                        actions=[np.asarray(act,'f4').tolist()]*(9-k),previous=rows[-1][117:119])
                    with ThreadPoolExecutor(1,initializer=init,initargs=(iter(WORK),model)) as pool:
                        bank,c,h=pool.submit(bootstrap,seq,k,lim,ind).result();steps+=h
                        assert np.any(bank[:,-model.nv:]!=0)
                        raw,c,s=pool.submit(continue_nodes,bank,r['actions'],lim,ind).result();steps+=s
                    q=local(raw,ind)
                    gap=project(q[None],[r],assembly,None if ind else hot.Device())[0]
                    item=describe(q,gap,r,ind)
                    if k==5:
                        arms={str(i):dict(item,Q=item['Q']+i) for i in range(4)}
                        item.update(contrasts(arms,{'block':list(arms)},ind))
                    tests=[]
                    for count in range(10):
                        v=ballot([[0,300]]*count+[[0,301]]*(9-count),300,ind)
                        assert (v['event']=='rear')==(count>=5);tests.append(v)
                    if ind:ref=(bank,raw,q,item,tests)
                    else:
                        assert np.array_equal(bank,ref[0]) and np.array_equal(raw,ref[1])
                        assert np.max(abs(q-ref[2]))<=1e-9
                        match(ref[3],item,stat);match(ref[4],tests,stat)
            assert steps==32400
            verify(sources)
            put(TEST,dict(**a,steps=steps,real_rows=0,sources=sources,agreement=stat,end=health()))
            print(steps,stat,sha(TEST))
        except BaseException:
            put(D/'T1217_FIXTURE_FAIL.json',dict(**who(),trace=traceback.format_exc(),completed_steps=steps))
            raise
if __name__=='__main__':fixture()
