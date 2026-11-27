"""Existing frozen loaders only; shared deployment forbids old weight reads."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t760_exact_shared_backbone'))
import t760_actor as Shared
np,torch,digest=Shared.np,Shared.torch,Shared.digest
Base,Parent=Shared.Base,Shared.Parent

def frozen(p,path):
    if str(path)==p['models']['latched']['path']:
        old={str(ROOT/'stage/runs/t743_coupled_support/fit/model.pt.gz'),
             str(ROOT/'stage/runs/t751_committed_recovery_rl/learn/model_16.pt.gz'),
             str(ROOT/'stage/runs/t753_unexecuted_helper_recovery/live_geometry.npz')}
        original=Path.read_bytes
        def restricted(self):
            assert str(self) not in old,'SHARED_DEPLOYMENT_READ_OLD_WEIGHTS_OR_GEOMETRY'
            return original(self)
        Path.read_bytes=restricted
        try:return Shared.frozen(p,path)
        finally:Path.read_bytes=original
    assert str(path)==p['models']['normal']['path']
    return Parent._SINGLE_FROZEN(p,path)
