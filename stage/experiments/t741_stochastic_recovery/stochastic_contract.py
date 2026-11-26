"""Zero-native checks for seeded full-prefix inspector and sampling dispatch."""
from pathlib import Path
import importlib.util,sys,time,gzip,json,types
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t741_stochastic_contract_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import acquisition_native as RN

def main():
    begin=time.time();deadline=begin+150;p=C.read(C.OUT/'prepared.json');RN.Base.G._real_affinity(0,{15});C.A.torch.set_num_threads(1)
    import mujoco
    def forbidden(*a,**k):raise AssertionError('No stochastic-contract native/gradient/optimizer')
    mujoco.mj_step=forbidden;C.A.torch.Tensor.backward=forbidden;C.A.torch.optim.Adam.step=forbidden;C.A.torch.autograd.grad=forbidden
    captured=[];original_step=RN.F.FieldSession.step
    try:
        RN.F.FieldSession.step=lambda self,forced=None,owner=0,actor_active=True:captured.append((forced,owner,actor_active,bool(self.q.sample)))
        for item in p['stochastic_recovery_assignment']:
            assert time.time()<deadline;job=item['job'];x=RN.Session.__new__(RN.Session);x.first=job['recovery_first'];x.source=RN.Base.C.E.N.S.arrays(job['source_path']);x.prefix_actions=[];x.suffix_sample=True;x.q=types.SimpleNamespace(sample=True)
            x.rows=[None]*(x.first-1);x.step();assert captured[-1][1:]==(1,True,False)
            assert C.A.np.array_equal(captured[-1][0],x.source['actions'][x.first-1])
            x.rows=[None]*x.first;x.step();assert captured[-1]==(None,0,True,True)
    finally:RN.F.FieldSession.step=original_step
    checks=[]
    for panel in ['MC','T727']:
        folder=C.ROOT/'stage/runs/t728_frozen_sampling_gap'/panel
        if not folder.exists():continue
        assert C.read(folder/'audit.json')['state']=='PASS'
        rr=[json.loads(x) for x in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
        row=next(r for r in rr if not r.get('exact'));assert C.sha(row['path'])==row['sha256']
        a=RN.Base.C.E.N.S.arrays(row['path']);RN.inspect(p,a,row);checks.append(dict(panel=panel,positive_seeded_full_payload=True))
    # At least one actual historical stochastic inspector fixture is mandatory.
    assert checks, 'Missing historical stochastic fixture'
    C.save(C.DOC/'STOCHASTIC_CONTRACT.json',dict(state='PASS',seeded_suffix_dispatch_all4=True,forced_prefix_stochastic_false=True,fixtures=checks,new_native=0,new_gradients=0,new_optimizer=0,actual_seconds=time.time()-begin))
if __name__=='__main__':main()
