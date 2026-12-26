"""Independent arc and slip forecast. Use complex phases for angular coordinates."""
from t1198_sources import *
def features(q):
    w,x,y,z=q[:,3:7].T
    yaw=np.angle((1-2*(y*y+z*z))+2j*(w*z+x*y))
    roll=np.angle((1-2*(x*x+y*y))+2j*(w*x+y*z))
    pitch=np.arcsin(2*(w*y-z*x))
    assert max(np.abs(np.stack([yaw,roll,pitch])).ravel())<1.5
    d=np.diff(q[:,0]+1j*q[:,1])*np.exp(-1j*yaw[:-1])
    spin=.12*np.diff(q[:,11:13],axis=0)
    assert np.abs(spin).max()<.12*math.pi
    slip=spin-d.real[:,None]+np.diff(yaw)[:,None]*[.27,-.27]
    cum=np.vstack((np.zeros(4),np.cumsum(np.column_stack([spin,slip]),axis=0)))
    assert max(abs(cum@np.array([-1,1,1,-1])/.54-(yaw-yaw[0])))<=1e-9
    return np.column_stack((cum,yaw,roll,pitch))
def run():
    out=start('COLD5');ns,q,progress,f=forecast(out,'COLD5')
    z=np.stack([features(v) for v in q])
    save(out,'COLD5',np.concatenate((z,progress[:,:,None]),2),f,'CPU complex phase')
if __name__=='__main__':run()
