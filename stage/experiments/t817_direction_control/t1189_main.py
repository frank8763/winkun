"""CUDA double precision T1189 prediction sealing."""
from t1189_io import *
import torch as t
def gpu(q):
    assert t.cuda.is_available()
    z=t.as_tensor(q,dtype=t.float64,device='cuda').clone()
    return z.cpu().numpy()
if __name__=='__main__':
    seal_prediction('MAIN',int(os.environ['STAGE_ROLE'][-1]),gpu)
