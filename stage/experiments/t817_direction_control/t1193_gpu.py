"""GPU polynomial coefficients, planar projections by normal outer product."""
from t1193_sources import *
import torch as t,math
def gpu(x):return t.as_tensor(x,dtype=t.float64,device='cuda')
def evaluate(x):
    z=t.tan(x[:,11:12]*(math.pi*25/180));side=gpu([1.,-1.])
    steer=t.atan(z/(1-.45*z*side)).clamp(-.5235987756,.5235987756)
    w=1.25*(x[:,10:11]+1).square()
    rear=(w*(1-.9*z*side)).clamp(-20.,20.)
    vstar=rear@gpu([[.06,0.,-.12/.54],[.06,0.,.12/.54]])
    a=x[:,3:8];b=t.cat([vstar,steer],1);d=t.cat([x[:,3:6]-x[:,:3],x[:,8:10]*.2],1)
    coeff=t.stack([a,d,3*(b-a)-2*d,2*(a-b)+d],1)
    time=(t.arange(100,device='cuda',dtype=t.float64)+.5)*.01
    y=t.stack([time**j for j in (0,1,2,3)],1)@coeff
    phi=y[:,:,3:];normal=t.stack([-phi.sin(),phi.cos()],3)
    mat=normal.unsqueeze(-1)@normal.unsqueeze(-2)
    neg=-normal
    assert (mat-neg.unsqueeze(-1)@neg.unsqueeze(-2)).abs().max().item()<1e-14
    vel=y[:,:,:2].unsqueeze(2)+y[:,:,2,None,None]*gpu([[-.27,.30],[.27,.30]])
    loss=(mat@vel.unsqueeze(-1))[...,0,0]*.001
    halves=loss.reshape(len(x),2,50,2).sum((2,3))
    return t.cat([loss.sum(1),halves,loss.sum((1,2))[:,None],steer,rear],1)
def run():
    out=start('MAIN5')
    a=gpu([[.21,.04,-.14,.23,.05,-.13,.12,.15,.06,-.02,.39,.43],
           [.1,.1,.1,.1,.1,.1,.1,.1,0.,0.,0.,0.]])
    reflect=a[:,[0,1,2,3,4,5,7,6,9,8,10,11]]*gpu([1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,-1])
    ex=gpu([[0.]*10+[-1.,0.],[.3,0.,0.]*2+[0.]*4+[.3,0.]])
    test=evaluate(t.cat([a,reflect,ex]))
    assert (test[:2,:2]-test[2:4,:2].flip(1)).abs().max().item()<1e-12
    assert test[4:,4].abs().max().item()==0.
    refs,x=windows(out,'MAIN5')
    save(out,'MAIN5',refs,evaluate(gpu(x)).tolist(),t.cuda.get_device_name())
if __name__=='__main__':run()
