"""GPU audit: construct from target and sealed q, guarded sign tests and indicator reductions."""
from t1209f_control import *
import torch as t
def dev(a):return t.as_tensor(a,device='cuda',dtype=t.float64)
def sg(z):return t.where(z.abs()<=EPS,0.,t.sign(z)).long()
def audit(names,fold,p,q,x,code,r,cl,v):
    valid=t.as_tensor(v,device='cuda')
    arm,step=valid.nonzero(as_tuple=True)
    j=step+1
    Y,A,B=[dev(data)[valid] for data in [r,p,q]]
    truth,old,new=map(sg,[Y,A,B])
    flag=2*(truth==old).long()+(truth==new).long()
    signprod=truth*new
    actual=Y.abs();amp=B.abs()
    over=amp>actual+EPS
    twice=amp>actual*2+EPS
    klass=t.where(signprod==0,0,t.where(signprod<0,1,t.where(twice,2,t.where(over,3,4))))
    cross=t.where(signprod==0,6,3*(signprod<0).long()+over.long()+twice.long())
    keys=t.stack([flag,klass,cross],1).to(t.int8)
    gap=(amp-actual).abs()
    err=t.stack([actual,(A-Y).abs(),(B-Y).abs()],1)
    allcost=t.stack([err,err.square()],2).flatten(1)
    extra=t.stack([gap,err[:,2]-gap,gap.square(),allcost[:,5]-gap.square()],1)
    loss=t.cat((allcost,extra),1)
    delta=allcost[:,4:6].repeat(1,2)-allcost[:,:4]
    def indicators(cat,levels):
        return (cat[:,None]==t.arange(levels,device='cuda')).double()
    tab=t.cat((indicators(klass,5),indicators(cross,7),indicators(flag,4)),1)
    weight=indicators((amp>actual).long(),2)
    L=valid.long().sum(1);F=dev(fold)[arm]
    def calc(pick):
        ix=t.where(pick)[0];n=len(ix)
        if not n:return dict(n=0,arms=0)
        mean=loss[ix].mean(0)
        c=tab[ix]
        totals=(weight[ix].T@extra[ix][:,[0,2]]/n).tolist()
        freq=c.sum(0).long().tolist()
        contr=(c.T@delta[ix]/n).tolist()
        val=mean[0:6].reshape(3,2).clone()
        val[:,1]=val[:,1].sqrt()
        return dict(n=n,arms=int(t.unique_consecutive(arm[ix]).numel()),trans=freq[12:],counts=freq[:5],joint=freq[5:12],
               errors=val.tolist(),loss=mean.tolist(),under_over=totals,vs_zero_old=contr[:5],
               joint_delta=contr[5:12],moves=contr[12:])
    rows={}
    for key,mask in [('all',arm>=0),('grid',arm>=648),('original',arm<=647)]:
        wait_clear()
        def add(label,pick):rows[key+'/'+label]=calc(pick&mask)
        add('prefix',mask);add('terminal',j==300);add('endpoint',j==L[arm])
        for a in range(5):
            add(f'fold_{a}',F==a)
            for b in range(3):
                part=(j>b*100)&(j<=b*100+100)
                add(f'fold_{a}_segment_{b}',(F==a)&part)
                if a==0:
                    add(f'steps_{b*100+1}_{b*100+100}',part)
                    add(f'complete_{b}',part&(L[arm]==300))
        if key=='grid':
            add('f2_late',(F==2)&(j>200));add('f2_early',(F==2)&(j<=200))
            add('others_late',(F!=2)&(j>200));add('others_early',(F!=2)&(j<=200))
    end={};peers={}
    s=dev(x)
    signs=t.cat((sg(s),sg(dev(p))[:,:,None]),2)
    assert t.equal(signs,dev(code).long())
    for name in CASES:
        i=names.index(name)
        rows[name+'/prefix']=calc(arm==i)
        rows[name+'/terminal']=calc((arm==i)&(j==300))
        for k in range(3):rows[name+'/seg'+str(k)]=calc((arm==i)&((j-1)//100==k))
        end[name]=t.stack([Y,A,B],1)[(arm==i)&(j==300)][0].tolist()
        if name in CASES[2:4]:
            group=(j==300)&(signs[arm,step]==signs[i,-1]).all(1)
            peers[name]={names[k]:a for k,a in zip(arm[group].tolist(),t.stack([truth,old,new],1)[group].tolist())}
    select=(arm>=648)&(F==2)&(j>200)
    neg=select&(signprod<0)
    pos=select&(signprod>0)&over
    intervals={}
    for key,col in [('abs_s',s[arm,step,-1].abs()),('abs_q',amp)]:
        D=col[neg];O=col[pos]
        intervals[key]=[float(val) for val in [D.amin(),D.amax(),O.amin(),O.amax(),D.amin()-O.amax(),O.amin()-D.amax()]]
    sel=t.where(neg|pos)[0]
    pattern=((signs[arm[sel],step[sel]]+1)*t.tensor([1,3,9,27,81,243],device='cuda')).sum(1)
    mixing={}
    for clock in [0,1]:
        u,inv=t.unique(pattern+clock*j[sel]*729,return_inverse=True)
        bins=t.bincount(2*inv+pos[sel].long(),minlength=2*len(u)).view(-1,2)
        shared=bins.amin(1)>0
        examples=[]
        if shared.any():
            left=(neg[sel]&shared[inv]).nonzero()[0,0]
            right=(pos[sel]&(inv==inv[left])).nonzero()[0,0]
            for k in [int(sel[left]),int(sel[right])]:
                examples.append([names[int(arm[k])],int(j[k]),float(Y[k]),float(B[k])])
        mixing[str(clock)]=dict(bins=len(u),mixed=int(shared.sum()),affected=int(bins[shared].sum()),
              floor=int(bins.amin(1).sum()),witness=examples)
    return rows,dict(end=end,peers=peers,intervals=intervals,mixing=mixing),loss.cpu().numpy(),keys.cpu().numpy()
