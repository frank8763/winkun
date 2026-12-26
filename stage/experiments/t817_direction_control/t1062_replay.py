"""T1062. Four arms only. No auxiliary physical steps."""
import os
from unittest.mock import patch
import numpy as np
from t952_trial import guard,fixed
import t948_sensor as sensor
CENTER=None
def measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj):
    if preview:return sensor.measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    guard()
    root=fixed.RUNS/'t1062_minimal'
    # A fresh episode uses <4.5 MiB even before lossless packing. Reserve space for 16 writers and receipts.
    size=0
    for base,_,_ in os.walk(root):
        with os.scandir(base) as fs:
            for f in fs:
                try:
                    if f.is_file():size+=f.stat().st_size
                except FileNotFoundError:pass
    assert size<135*2**20,size
    step=s.native.step_checked;controls=[];init=[]
    def hook(e,u):
        result=step(e,u)
        if s.steps%100==0 and s.steps<3000:controls.append(e.data.ctrl[:4].copy())
        return result
    with patch.object(s.native,'step_checked',hook):
        row=sensor.measured(folder,s,arm,L,model,cal,c,h,centers,preview,mj)
    with (folder/'control.npy').open('xb') as fp:np.save(fp,np.array(controls))
    extra=[]
    if arm=='base':
        with (folder/'means.npy').open('xb') as fp:np.save(fp,CENTER)
        extra.append('means.npy')
    for f in ['control.npy',*extra]:row['hashes'][f]=fixed.sha(folder/f)
    return row
