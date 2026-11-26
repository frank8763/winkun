"""Restore each immutable model's original sigma identity; no weight conversion.

Original teachers use sigma .05 metadata, BC/students sigma .2. Deployment in
this study is deterministic for both. The sigma distinction still affects saved
policy hash and audit tape density and must never be silently overwritten.
"""
from pathlib import Path
import sys,copy
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t703_projected_local'))
import t703_actor as Original

def __getattr__(name):return getattr(Original,name)
def frozen(p,path):
    config=dict(p)
    if str(path) in config.get('frozen_teacher_model_paths',[]):config['raw_sigma']=[.05,.05]
    return Original.frozen(config,path)
