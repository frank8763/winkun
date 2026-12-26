"""Independent rational inequalities, using cumulated windows and T1137 endpoint totals."""
from fractions import Fraction as Q
from t1138_io import x,O,H,get,verify,retired,run,BASE
def audit(g,stack):
    plan=get('BOUND_PLAN');verify(plan['pins'],g)
    retired(get('BOUNDS'))
    x.write(O/'BOUND_AUDIT_START.json',dict(plan=x.sha(O/'BOUND_PLAN.json'),source=x.sha(O/'BOUNDS.json'),**x.identity(),**BASE))
    eps=Q(1,10**8);early=get('CASES');old=x.read(H/'analysis/CASES.json')
    need_up=[];need_down=[];phases={};pvals={};lo=[];hi=[]
    for k,r in old.items():
        pre,post=r['original'],r['hold']
        contact=bool(pre['contact'])!=bool(post['contact'])
        safe=pre['full']!=post['full']
        if not safe and not contact:continue
        assert not (contact and safe) and min(pre['steps'],post['steps'])>900
        if safe:
            good,bad=(post,pre) if post['full'] else (pre,post)
            assert good['steps']==bad['steps']==1800 and not (good['contact'] or bad['contact'])
            P=Q(good['terms'][6])-Q(bad['terms'][6]);S=Q(good['G'])-Q(bad['G'])-P
            assert abs(P)>eps
            pvals[k]=(S,P)
            (hi if P<0 else lo).append(k)
        (need_up if post['full'] else need_down).append(k)
        A=Q(early[k]['spans']['pulse']['G']);AB=Q(early[k]['spans']['window']['G'])
        phases[k]=(A,AB-A,Q(post['G'])-Q(pre['G'])-AB)
    assert (len(pvals),len(need_up),len(need_down))==(6,4,11)
    contradictions=[];inversions=[];flags={}
    for i in lo:
        for j in hi:
            s,p=pvals[i];t,q=pvals[j]
            # Positive weighted sum cancels the coefficient under the most generous bounds.
            if (s+eps)*(-q-eps)+(t+eps)*(p+eps)<=0:contradictions.append([i,j])
    for i in need_up:
        for j in need_down:
            a=phases[i];b=phases[j]
            def bound(lhs,rhs):
                return max(u*v for u in [lhs-eps,lhs+eps] for v in [rhs-eps,rhs+eps])
            ok=min(a[0],b[0])>eps and all(bound(a[h],b[0])+bound(-b[h],a[0])<=0 for h in (1,2))
            flags[(i,j)]=ok
            if ok:inversions.append([i,j])
    ref=get('BOUNDS');diff=0.
    assert len(flags)==len(ref['checks'])==44 and flags=={(v['i'],v['j']):v['proved'] for v in ref['checks']}
    for k,(s,p) in pvals.items():
        v=ref['terms'][k];assert v['kind']==('upper' if k in hi else 'lower')
        for a,b in zip((s,p,-s/p,-(s+eps)/(p+eps)),[v['other'],v['prox'],v['limit'],v['outer']]):diff=max(diff,abs(float(a)-b))
    for k,values in phases.items():
        diff=max(diff,*(abs(float(a)-b) for a,b in zip(values,ref['phases'][k])))
    assert diff<=1e-8 and sorted(contradictions)==ref['conflicts'] and sorted(inversions)==ref['dominance']
    assert (ref['coefficient']=='IMPOSSIBLE')==bool(contradictions) and (ref['temporal']=='IMPOSSIBLE')==bool(inversions)
    x.write(O/'BOUND_INDEPENDENT.json',dict(status='PASS_RATIONAL_RECONSTRUCTION',error=diff,coefficient=sorted(contradictions),temporal=sorted(inversions),
        comparisons=len(flags),source=x.sha(O/'BOUNDS.json'),start=x.sha(O/'BOUND_AUDIT_START.json'),resources=g.stats(),**x.identity(),**BASE))
    print('verified',diff,'single multiplier',sorted(contradictions),'time weights',sorted(inversions))
if __name__=='__main__':run(audit)
