"""Targeted import, geometry, schema and budget checks without native physics."""
import importlib.util
from pathlib import Path
import numpy as np
import torch
import stage1130_support as C
import stage1130_model as M
import stage1130_native
import stage1130_native_run as native_run
import stage1130_offline as offline
import stage1130_driver as driver


def main():
    for name in ('CACHE','sha','used','exited','resources','guard','protocol'):
        assert hasattr(C,name),name
    for number,row in driver.source_records().items():
        data=M.read_npz(row['path'])
        assert len(data['states'])==len(data['actions'])
        assert len(data['native_counts'])==len(data['states'])
        assert row['job']['case']['step_cap'] in (23334,64112)
        assert driver.sha(Path(row['path']))==row['sha256']
        assert len(data['states'])==(139 if number==17 else 642)
    torch.set_num_threads(1)
    points=torch.tensor([[0.,0.],[1.,0.],[2.,0.]],dtype=torch.float64)
    targets=torch.tensor([[.5,0.],[1.,0.]],dtype=torch.float64)
    # Set only a synthetic deadline. No Stage model is constructed.
    import os,time
    os.environ['STAGE_NIGHT_ACTION_STOP']=str(time.time()+10)
    d1,i1=M.nearest(targets,points,2)
    d2,i2=M.nearest(targets,points,3)
    assert torch.equal(d1,d2) and torch.equal(i1,i2)
    assert d1.tolist()==[.5,0.] and i1.tolist()==[0,1]
    assert not M.kernel(torch.tensor([0.,1.],dtype=torch.float64),torch.tensor(0.,dtype=torch.float64)).any()
    assert driver.used(C.ROOT/'stage/runs')+40*2**20+128*2**20<C.read(C.NIGHT/'AUTHORIZATION.json')['admission_bytes']
    assert 5*23334+3*23334+11*64112<=2308032
    assert 3+24+16+24<=120
    print('Imports, compact schemas, nearest-neighbor ties, zero radius and storage budgets PASS. Native0, model loads0, fits0.')


if __name__=='__main__':
    main()
