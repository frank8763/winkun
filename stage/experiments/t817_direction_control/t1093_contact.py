"""Offline split of mj_step contact time and the independent post-integration surface."""
from pathlib import Path
import os,sys,time
from unittest.mock import patch
import t1093_review as r
from t1093_review import c,p,x,w,O
D=O/'contact_review'
class Exact(r.Replay):
    def contacts(self):
        hit={tuple(sorted((int(a.geom1),int(a.geom2)))) for a in self.d.contact}
        return sorted(self.m.geom(i).name for i in self.g if any(tuple(sorted((i,j))) in hit for j in self.parts))
    def check_frame(self,f):
        super().check_frame(f)
        if not f['step']:self.reset_pos=f['qpos']
    def check_tick(self,z):
        first=z['step']==1
        if first:self.prev=self.reset_pos
        self.position(self.prev,z['step'],True)
        actual=self.contacts()
        assert actual==z['contact'],(z['step'],actual,z['contact'])
        # Re-evaluate surface without imposing any terminal contact overrides.
        super().check_tick(dict(z,contact=[],gap=z['surface'][:2]))
        if actual and self.contacts()!=actual:self.mismatch+=1
        for j in (0,1):
            assert z['gap'][j]==(0. if self.m.geom(self.g[j]).name in actual else z['surface'][j])
        self.prev=z['qpos']
    mismatch=0
    def __init__(self):
        super().__init__()
        instances.append(self)
instances=[]
def job(i):
    role=D/'audit'
    root=role/f'slot{i}'
    root.mkdir()
    cpu=w.CPUS[i]
    parent=x.read(role/'START.json')
    assert x.sha(D/'AUTH.json')==parent['auth']
    x.write(root/'START.json',dict(**x.identity(),auth=parent['auth']))
    with patch.object(p,'O',D),patch.object(c,'World',Exact):
        g=p.Guard(cpu,parent)
        g.check(True)
        result=c.audit(i,root,g)
        g.check(True)
        assert len(instances)==1
        x.write(root/'RESULT.json',dict(**result,post_only_mismatch=instances[0].mismatch))
def manager():
    assert x.read(p.AUTH)['sources']==p.sources()
    assert (O/'review/STOP').exists() and not (O/'review/audit/END.json').exists()
    D.mkdir()
    x.write(D/'AUTH.json',dict(reason='mj_step returns contacts from pre-integration vehicle pose with the current moving fixture. Test this on every step. Recheck stored surfaces at post-integration pose separately.',
        previous=x.sha(O/'review/AUTH.json'),initial_failure=x.sha(O/'review/audit/role7.log'),physics=0,seconds=1780,
        source=x.sha(Path(__file__)),review=x.sha(Path(r.__file__)),cold=x.sha(Path(c.__file__)),support=x.sha(O/'SUPPORT.json'),
        dense=x.sha(x.V7/'phase10_stage1a_dense_env.py'),original=x.sha(p.AUTH)))
    w.pilot.OUT=D
    w.pilot.AUTH=D/'AUTH.json'
    w.pilot.start=time.monotonic()
    def end(folder):
        if folder in ('zero','verify'):return x.read(O/folder/'RESULT.json')
        a=x.read(D/folder/'START.json')
        assert w.fixed.base.service.startticks(a['pid'])!=str(a['ticks']) and a['auth']==x.sha(w.pilot.AUTH)
        return x.read(D/folder/'RESULT.json')
    def check():
        assert os.sched_getaffinity(0)=={14} and not (D/'STOP').exists() and time.monotonic()-w.pilot.start<1780
    w.end=end
    w.guard=check
    role=D/'audit'
    role.mkdir()
    x.write(role/'START.json',dict(**x.identity(),auth=x.sha(w.pilot.AUTH),start=w.pilot.start))
    res=w.supervise(role,{},'audit',Path(__file__).resolve())
    stats={k:(max if 'error' in k else sum)(r[k] for r in res) for k in res[0]}
    assert stats['episodes']==288 and stats['steps']==x.read(O/'physical/END.json')['steps']
    assert x.read(p.AUTH)['sources']==p.sources()
    x.write(D/'RESULT.json',dict(**stats,physics_added=0,**x.BASE))
    print(stats)
if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1:3]==['worker','audit']
        job(int(sys.argv[3]))
    else:
        with x.locked():manager()
