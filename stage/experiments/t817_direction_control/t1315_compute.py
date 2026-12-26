"""Independent numerical certificate first, then CUDA shadow and two isolated updates."""
from t1178_control import *
from t1315_algebra import *
import t965_policy as net
import numpy as np

def synthetic():
    from t1093_gru import step
    from t1091_r1_cold import check_units
    check_units(load(R/'t1097_returns/FIELD_UNIT_MAP.json'))
    z=base()
    designs=cards()
    for card in designs.values():tracks(card)
    assert len({tuple(x['pose']) for x in designs.values()})==24
    assert set(k for k,_ in jobs('TRAIN')).isdisjoint(k for k,_ in jobs('EVAL'))
    assert len(set(jobs('TRAIN')))==64 and len(set(jobs('EVAL')))==48
    for i in range(4):
        assert len({net.digest(shift(z,np.eye(4)[i]*v)) for v in [-EPS,0.,EPS]})==3
    g=np.array([[1.,.5,0.,0.],[1.,0.,0.,0.],[-.2,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.],[0.,0.,0.,0.]])
    b,c=cold_direction(g);check(g,b,c)
    bad=g.copy();bad[2]=-bad[1];bad[3:]=0;bad[0]=bad[1]
    assert np.linalg.norm(cold_direction(bad)[1])<1e-10
    r=dict(G=2.,gap=[.05,.049,.5],outcome='arrival',safe=False,steps=200)
    assert costs(r)[1]==0 and costs(r)[2]>0
    fake={k+'_'+a:dict(r,safe=a!='C',gap=[.06,.06,.5] if a!='C' else r['gap']) for k,a in jobs('EVAL')}
    assert not score(fake,{'A':[],'B':[]})['gates']['A_protected']
    assert net.digest(z)==HASH
    from t1315_cold import packet
    from t1091_r1_cold import same
    import torch as t
    assert t.cuda.is_available()
    bg,cg=gpu_direction(t.tensor(g,device='cuda',dtype=t.float64))
    same(b,bg,1e-10);same(c,cg,1e-10)
    assert np.linalg.norm(gpu_direction(t.tensor(bad,device='cuda',dtype=t.float64))[1])<1e-10
    h=np.zeros(24);q=net.Policy(t,z,None,84)
    for x in np.random.default_rng(1315).random((84,120)):
        h,u=step(z,h,x);same(q.step(x),u.astype('f4'),1e-7)
    m=net.make(t,z).cuda()
    with t.no_grad():
        m.head.bias.add_(.01);assert net.digest(net.export(m.cpu()))!=HASH
        m.load_state_dict({k:t.tensor(a,dtype=t.float64) for k,a in z.items()})
        assert net.digest(net.export(m))==HASH
    return dict(synthetic=True,episodes=0,physics=0,updates=0,projection=c.tolist(),rejected_conflict=True,
                protected_rejection=True,rollback=HASH,gru_steps=84,cuda=t.cuda.get_device_name(0))

def read_primary(group):
    import torch as t
    ret={};seq={};batch={};dev='cuda'
    seal=load(O/group/'SEAL.json')
    for i,(k,a) in enumerate(jobs(group)):
        tag=k+'_'+a
        path=O/group/('slot%02d'%(i%16))/tag
        verify(seal['episodes'][tag]['payload'])
        ret[tag]=as_primary(path)
        with np.load(path/'TRACE.npz',allow_pickle=False) as z:
            seq[tag]=z['actions']
        obs=np.array([f['packet'] for f in load(path/'FRAMES.json')['frames']])
        batch.setdefault(a,[]).append((obs,seq[tag]))
    # Full recurrent policy replay at saved inputs. No simulated transitions.
    err=0.
    for a,w in states(group).items():
        items=batch[a]
        steps=max(len(x) for x,y in items)
        x=np.zeros((steps,len(items),120));y=np.zeros((steps,len(items),2));valid=np.zeros((steps,len(items)),bool)
        for j,(obs,act) in enumerate(items):
            x[:len(obs),j]=obs;y[:len(obs),j]=act;valid[:len(obs),j]=True
        with t.no_grad():
            m=net.make(t,w).to(dev)
            res=t.tanh(net.forward(t,m,t.tensor(x,device=dev))).cpu().numpy()
            err=max(err,float(np.max(abs(res[valid]-y[valid]))))
    assert err<=1.e-7,err
    return ret,seq,err

def optimize(g,b,c):
    import torch as t
    z=base();hashes={};files={}
    for name,d in zip('BC',(b,c)):
        expected=shift(z,d*ETA)
        m=net.make(t,z).cuda()
        m.requires_grad_(False);m.head.requires_grad_(True)
        opt=t.optim.SGD(m.head.parameters(),lr=ETA,foreach=False)
        opt.zero_grad(set_to_none=True)
        row=m.head.weight.detach()
        axis=row/t.linalg.vector_norm(row,dim=1,keepdim=True)
        move=t.tensor(d,device='cuda',dtype=t.float64)
        loss=-move[:2]@m.head.bias-(move[2:]*(axis*m.head.weight).sum(dim=1)).sum()
        loss.backward()
        gn=float(t.sqrt(sum(u.grad.square().sum() for u in m.head.parameters())))
        assert abs(gn-1.)<1e-10 and all(u.grad is None for u in [*m.encoder.parameters(),*m.memory.parameters()])
        put(O/(name+'_INTENT.json'),dict(name=name,base=HASH,unit=d.tolist(),expected_step=ETA,**who()))
        opt.step()
        state=net.export(m.cpu())
        put(O/(name+'_STEP.json'),dict(actor=net.digest(state),step=1,**who()))
        compare(expected,state,1e-9)
        assert all(z[k]==state[k] for k in z if not k.startswith('head.'))
        hashes[name]=net.digest(state)
        p=O/(name+'.json')
        put(p,dict(state=state,parent=HASH,actor=hashes[name],optimizer='SGD',step=1,norm=gn,lr=ETA,subspace=d.tolist()))
        assert net.digest(load(p)['state'])==hashes[name]
        files[name]=sha(p)
    assert len(set([HASH,*hashes.values()]))==3 and net.digest(base())==HASH
    put(O/'POLICY_SEAL.json',dict(A=HASH,**hashes,files=files,steps=2,train=sha(O/'TRAIN'/'SEAL.json'),
             cold=sha(O/'COLD_DIRECTION.json'),main=sha(O/'MAIN_DIRECTION.json'),**who()))

def cold_verdict(rows):
    # Direct set differences, independent of the paired score implementation.
    from itertools import product
    universe=set(range(8,24))
    def at(i,a):return rows[f'F{i:02d}_{a}']
    def pick(a,test):return {i for i in universe if test(at(i,a))}
    safe=lambda a:pick(a,lambda x:x['outcome']=='arrival' and all(1000*v>=50 for v in x['gap']))
    out=lambda a,v:pick(a,lambda x:x['outcome']==v)
    bad=lambda a,j:pick(a,lambda x:x['gap'][j]<.05)
    gates=dict(old_present=bool(set(range(8,16))&safe('A')),C_no_collision=not out('C','collision'),
           C_no_unsafe_arrival=not (out('C','arrival')-safe('C')))
    moves={}
    for a in 'AB':
        gains=safe('C')-safe(a)
        gates[a+'_stress_gain']=bool(gains&set(range(16,24)))
        diff=(safe(a)-safe('C'))|(out(a,'arrival')-out('C','arrival'))
        for j in range(3):diff |=bad('C',j)-bad(a,j)
        for v in ['collision','timeout','offroad']:diff |=out('C',v)-out(a,v)
        gates[a+'_protected']=not diff
        moves[a]=[]
        for i in sorted(universe):
            def cmds(role):
                tag=('F%02d_'%i)+role
                slot=jobs('EVAL').index(('F%02d'%i,role))%16
                with np.load(O/'EVAL'/('slot%02d'%slot)/tag/'TRACE.npz',allow_pickle=False) as z:return z['actions'].tolist()
            if any(abs(x-y)>1e-7 for u,v in zip(cmds(a),cmds('C')) for x,y in zip(u,v)):moves[a].append('F%02d'%i)
        gates[a+'_changes']=len(moves[a])>=2
    return dict(gates=gates,moves=moves,passed=all(gates.values()))

def act(role):
    if role=='FIXTURE':return synthetic()
    group='TRAIN' if role.endswith('TRAIN') else 'EVAL'
    rows=load(O/(group+'_AUDIT')/'SEAL.json')['episodes']
    assert all(r['gap'][2]>.15 for r in rows.values())
    if role.startswith('COLD_'):
        if group=='TRAIN':
            g=cold_grad(rows)
            put(O/'COLD_GRADIENT.json',dict(gradients=g.tolist(),order=['G','front','rear','collision','nonarrival','ordinary_failure']))
            b,c=cold_direction(g)
            rec=check(g,b,c);put(O/'COLD_DIRECTION.json',rec)
            return rec
        return cold_verdict(rows)
    import torch as t
    main,actions,err=read_primary(group)
    compare(rows,main)
    put(O/(group+'_PRIMARY.json'),dict(rows=main,cuda_replay_max_err=err))
    if group=='TRAIN':
        g=gpu_grad(main);b,c=gpu_direction(g)
        rec=check(g.cpu().numpy(),b,c)
        compare(load(O/'COLD_DIRECTION.json'),rec,1e-9)
        put(O/'MAIN_DIRECTION.json',rec)
        return dict(direction=rec,err=err)
    changed={}
    for a in 'AB':
        changed[a]=[]
        for i in range(8,24):
            k='F%02d'%i
            x,y=actions[k+'_'+a],actions[k+'_C'];n=min(len(x),len(y))
            if np.max(abs(x[:n].astype(float)-y[:n]))>1.e-7:changed[a].append(k)
    r=score(main,changed);cold=load(O/'COLD_EVAL.json')['data']
    assert cold==dict(gates=r['gates'],passed=r['passed'],moves=changed)
    return r

def entry():
    role=sys.argv[1]
    assert role in ('FIXTURE','COLD_TRAIN','MAIN_TRAIN','UPDATE','COLD_EVAL','MAIN_EVAL')
    assert sha(O/'REGISTRATION.json')==os.environ['T1315_REG']
    start=load(O/(role+'_START.json'))
    assert os.getppid()==start['pid'] and ticks(start['pid'])==start['ticks'] and not (O/'STOP').exists()
    meta=health()
    if role=='UPDATE':
        assert not (O/'EVAL').exists()
        x=load(O/'MAIN_DIRECTION.json')
        compare(load(O/'COLD_DIRECTION.json'),x,1e-9)
        check(np.array(x['gradient']),np.array(x['B']),np.array(x['C']))
        optimize(np.asarray(x['gradient']),np.array(x['B']),np.array(x['C']))
        data=load(O/'POLICY_SEAL.json')
    else:data=act(role)
    put(O/(role+'.json'),dict(role=role,data=data,admission=meta,end=health(),**who()))

if __name__=='__main__':entry()
