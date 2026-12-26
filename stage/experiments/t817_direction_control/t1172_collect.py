"""One fixed counterfactual arm per assignment. No policy update or optimizer."""
from pathlib import Path
import os,sys,time,json
from unittest.mock import patch
from t1162_control import R,load,sha,put,who,ticks,bytes_used
O=R/'t1172_train_vertex'
class Guard:
    def __init__(self,cpu,meta):
        self.cpu=cpu
        self.meta=meta
        self.last=0.
    def check(self,force=False):
        now=time.monotonic()
        if force or now-self.last>.08:
            self.last=now
            assert os.sched_getaffinity(0)=={self.cpu} and not (O/'STOP').exists()
            assert os.getppid()==self.meta['pid'] and ticks(os.getppid())==self.meta['ticks']
            assert now<self.meta['until']
def run(role,i,cpu,path,r,guard):
    import t1097_returns as g
    import numpy as np
    model=g.state()
    cards=r['cards']
    def design():return cards
    with patch.object(g,'design',design),patch.object(g.x,'design',design),g.native(path,guard,role!='physical',cpu) as engine:
        if role!='physical':
            records={}
            for name in sorted(cards):
                guard.check(True)
                sub=path/name
                sub.mkdir()
                with g.n.session(engine,sub,name,guard) as (s,lim):
                    ids=[s.env.model.geom(z).id for z in engine[1].NAMES]
                    f=g.n.frame(s,[g.n.raw(s,engine[3],ids)]*4,lim)
                    g.cold.packet(f)
                    q=g.actor(model)
                    a=q.step(np.array(f['packet'])).tolist()
                    assert g.net.digest(g.net.export(q.net))==r['actor_sha']==g.HASH
                    records[name]=dict(initial=g.x.digest(f),scene=s.scene,limits=lim,action=a)
                    assert records[name]==r['initial'][name] and s.steps==0
            return dict(cards=records,physics=0,policy_queries=len(records))
        assert load(O/'zero/RESULT.json')==load(O/'verify/RESULT.json')
        counts={}
        total_frames=0
        with (path/'steps.u8').open('xb',buffering=0) as ledger:
            for name,k in r['jobs'][i::16]:
                guard.check(True)
                b=1000+k
                dest=path/f'{name}-B{b}'
                cell=r['table'][str(k)]
                assert name in cell['starts'] and not dest.exists()
                def grid(c,branch,prev):
                    assert c==cards[name] and branch==b
                    return dict(a=cell['a'],source='TRAIN_VERTEX',cell=k)
                with patch.object(g,'draw',grid):
                    steps=g.capture(engine,dest,name,b,guard,ledger,r['initial'][name],model)
                assert 500<steps<=900 and bytes_used(dest)<=2**20
                counts[dest.name]=steps
                total_frames+=(steps+99)//100
            assert sum(counts.values())==ledger.tell()<=18000
        return dict(steps=sum(counts.values()),episodes=len(counts),policy_queries=total_frames,costs=counts)
if __name__=='__main__':
    role=sys.argv[1]
    i=int(sys.argv[2])
    assert role in ('zero','verify','physical','cold') and 0<=i<16
    auth=O/'REGISTRATION.json'
    r=load(auth)
    p=O/role
    parent=load(p/'START.json')
    assert parent['auth']==sha(auth)==os.environ['STAGE_T1172_AUTH']
    cpu=r['cpus'][i] if role in ('physical','cold') else 14
    os.environ['STAGE_PROCESS_CPU']=str(cpu)
    g=Guard(cpu,parent)
    g.check(True)
    if role in ('physical','cold'):
        p=p/f'slot{i}'
        p.mkdir()
    put(p/'IDENTITY.json',dict(**who(),role=role,auth=parent['auth']))
    if role=='cold':
        from t1172_cold import audit
        data=audit(O,i,g)
    else:data=run(role,i,cpu,p,r,g)
    g.check(True)
    put(p/'RESULT.json',data)
