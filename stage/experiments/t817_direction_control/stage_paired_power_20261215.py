"""Planning arithmetic, not an experiment. No trajectories, policy or random numbers."""
import math

SIZES=(32,96,192,256,384,768)
# Examples of discordance and marginal safety improvement in percentage points.
ASSUMPTIONS=((20,5),(20,10),(20,15),(30,10))
def thresholds(n):
    out=[]
    for m in range(n+1):
        tail=0;k=-1;term=1
        # For the symmetric null, the two-sided exact p-value is twice its smaller tail.
        while 40*(tail+term)<=1<<m:
            k+=1
            tail+=term
            term=term*(m-k)//(k+1)
        out.append(k)
    return out
def pmf(n,p):
    vals=[1.]
    for k in range(1,n+1):
        vals=[v*(1-p)+w*p for v,w in zip(vals+[0.],[0.]+vals)]
    return vals
def power_table(q,d,critical):
    assert 0<=d<q<1
    p=.5*(1+d/q)
    conditional=[1.]
    rejection=[]
    for m,k in enumerate(critical):
        if m:conditional=[v*(1-p)+w*p for v,w in zip(conditional+[0.],[0.]+conditional)]
        rejection.append(math.fsum(conditional[:k+1]+conditional[m-k:]))
    return [math.fsum(x*y for x,y in zip(pmf(n,q),rejection)) for n in SIZES]
def independent(n,q,d,critical):
    # Recompute conditional power with exact rational numerators, including both tails.
    p=q+d;r=q-d
    parts=[]
    for m in range(n+1):
        k=critical[m]
        if k<0:continue
        weight=math.comb(n,m)*q**m*(100-q)**(n-m)/100**n
        rejection=sum(math.comb(m,j)*(p**j*r**(m-j)+r**j*p**(m-j)) for j in range(k+1))/(2*q)**m
        parts.append(weight*rejection)
    return math.fsum(parts)
def planning():
    critical=thresholds(max(SIZES))
    assert critical[:6]==[-1]*6 and critical[6]==0
    summary=[]
    for q,d in ASSUMPTIONS:
        values=power_table(q/100.,d/100.,critical)
        for n,v in zip(SIZES,values):
            if n in (32,96,192,256):
                assert abs(v-independent(n,q,d,critical))<1.e-12
        assert all(0<=p<=.05+1.e-12 for p in power_table(q/100.,0,critical))
        summary.append(dict(discordant_pp=q,net_pp=d,power=values))
    return dict(N=list(SIZES),planning_only=True,alpha=.05,two_sided=True,rows=summary,physical_steps=0,optimizer_steps=0)
if __name__=='__main__':
    for q in planning()['rows']:print(q['discordant_pp'],q['net_pp'],*[round(100*v,2) for v in q['power']])
