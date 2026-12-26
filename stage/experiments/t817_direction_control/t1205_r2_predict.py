"""Two processes, independent causal projections. No trajectory labels."""
from t1205_r2_inputs import *
from t1178_engine import vehicle,weights
from t1184_wheel import wheel_contract

def run():
    role=os.environ['STAGE_ROLE']
    out=start(role)
    cold=role=='COLD_BASE'
    if cold:
        assert not (out/'MAIN_BASE_START.json').exists()
        from t1184_cold import predict
        import t1205_cold as calc
    else:
        assert role=='MAIN_BASE' and (out/'COLD_BASE.json').exists()
        from t1184_main import predict
        import t1205_hot_fixed as calc
    reg=load(out/'REGISTRATION.json')
    src=reg['source']; files=src['files']['fit']
    fixed=load(preflight/'COLD_BASE_CONTRACT.json')['fit_rows']
    assert len(files)==len(fixed)==648
    bounds=check_units(load(orig/'FIELD_UNIT_MAP.json'))
    model,lim=vehicle();wheel_contract(model); state=weights()
    q=np.empty((648,301,13));X=np.empty((648,73)); rows={}; hist={}
    for i,n in enumerate(sorted(files)):
        if i%24==0:
            health()
            assert not (out/'STOP').exists()
        p=ROOT/files[n]
        assert p.parent.name==n and orig in p.parents
        a,u,key=read_input(p,bounds,cold)
        assert decision(a)==6 and fixed[i][:3]==[n,key,u.tolist()]
        fold=src['family_fold'][n.partition('-V')[0]]
        assert hist.setdefault(key[0],fold)==fold
        path,info=predict(a,u,state,model,lim)
        assert path.shape==(301,13) and info['steps']==900 and info['calls']==9
        assert len(info['corrections'])==6 and len(info['actions'])==3 and info['actions'][0]==u.astype('f4').tolist()
        assert info['wheel']['q']==path[0].tolist()
        q[i]=path;X[i]=calc.features(a,u,info)
        rows[n]=[key,u.tolist(),fold,info['actions'],len(info['people'])]
    M=calc.channels(q,load(MODEL))
    assert M.shape==(648,301,10) and np.abs(M[:,0,:2]).max()<1e-9
    pins={}
    for tag,v in [('pose',q),('channels',M),('features',X)]:put_array(out,role,tag,v,pins)
    finish(out,role,'PREDICTED',arrays=pins,read_other=False,labels_read=False,rows=rows,
           histories=len(hist),physics=583200,policy_queries=5832,init_forward=648,
           observable_updates=3888,wheel_updates=648,frames=3888,columns=cols)
if __name__=='__main__':run()
