"""Zero-update equivalence/cost check within the original preparation deadline."""
from pathlib import Path
import importlib.util,time,sys,json,traceback
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t735_cost_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE))
import t735_learning as L
import sparse_basis as Fast
from prepare_remaining import demo_data

def main():
    C.unit_stopped('stage-t735-preflight-remaining.service')
    deadline=C.read(C.DOC/'PREPARATION_PID.json')['deadline']
    assert not (C.DOC/'READOUT_BENCHMARK.json').exists()
    p=C.read(C.OUT/'prepared.json');RN=L.B.Parent
    def guard():
        assert time.time()<deadline-5
        C.C.resources()
    guard();L.torch.set_num_threads(1);C.M.N.N.G._real_affinity(0,{15})
    demos,_=demo_data(p,guard,False);q=L.make(p)[0];original=RN.basis
    gen=L.torch.Generator().manual_seed(20261126735)
    x=L.torch.randn((32,184),generator=gen,dtype=L.torch.float64)
    c=L.torch.randn((21,184),generator=gen,dtype=L.torch.float64)
    radius=L.torch.full((21,),20.,dtype=L.torch.float64)
    # Include exact centers, exact support boundary and all-outside rows.
    x[:4]=c[:4];x[4]=c[4];x[4,0]+=20.;x[-1]*=1000
    assert L.torch.equal(original(x,c,radius),Fast.basis(x,c,radius))
    costs=[];grads=[];locations=[]
    for implementation in [original,Fast.basis]:
        guard();RN.basis=implementation;q.zero_grad(set_to_none=True);started=time.time();locs=[]
        for g in demos:
            guard();loc,_=L.sequence(q,g['x']);locs.append(loc.detach().clone())
            (L.action_loss(loc,g['y']).mean()/12).backward()
        costs.append(time.time()-started)
        grads.append(L.torch.cat([v.grad.flatten() for v in q.parameters()]).clone());locations.append(locs)
    RN.basis=original
    equal=all(L.torch.equal(a,b) for a,b in zip(*locations))
    error=float((grads[0]-grads[1]).abs().max());scale=float(grads[0].abs().max())
    assert equal and error<=1e-10+1e-10*scale,(equal,error,scale)
    C.save(C.DOC/'READOUT_BENCHMARK.json',dict(state='PASS_EXACT_FORWARD_TOLERANCED_GRADIENT',
        original_seconds=costs[0],sparse_seconds=costs[1],speedup=costs[0]/costs[1],
        all12_forward_tensors_exact=equal,gradient_max_error=error,gradient_scale=scale,
        additional_gradient_backwards=24,new_optimizer=0,new_native=0,original_deadline_unchanged=True,epoch=time.time()))
    ledger=C.read(C.C.WEEKEND/'LEDGER.json');entry=next(x for x in ledger['new_thursday_experiments'] if x['id']=='T735_PREPARATION')
    entry['readout_benchmark_gradient_backwards']=24;entry['additional_science_charge']=0
    C.save(C.C.WEEKEND/'LEDGER.json',ledger)
    print(json.dumps(C.read(C.DOC/'READOUT_BENCHMARK.json')),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.DOC/'READOUT_BENCHMARK_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),new_optimizer=0,new_native=0))
        raise
