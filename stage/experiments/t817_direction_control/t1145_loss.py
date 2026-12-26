"""Single-window competing risks. Targets and tensor algebra only, no fitted state."""
def encode(n,status,cause,prior,below):
    """n includes the terminal sample. A final missing marker has zero exposure."""
    if cause in ('both','other') or (status=='collision')!=(cause in ('front','rear')):
        raise ValueError('ambiguous or inconsistent cause')
    if status not in ('collision','arrival','timeout','offroad','missing','window_complete') or not 1<=n<=300:
        raise ValueError('invalid window')
    if (cause is not None and status!='collision') or (n<300 and status=='window_complete'):raise ValueError('invalid terminal')
    assert len(prior)==len(below)==2 and all(q is None or 1<=q<=n for q in below)
    full=n==300 and status!='missing'
    parts=[]
    for offset in range(0,n,100):
        length=min(n-offset,100);last=offset+length==n
        if last and cause:code=cause[0].upper()
        elif length==100 and not (last and status=='missing'):code='S'
        else:code='?'
        exposure=length-int(last and status=='missing')
        parts.append([length,code,exposure])
    return dict(parts=parts,status=status,prior=prior,below=below,
        first=[-1 if past else q if q is not None else 0 if full else -2 for past,q in zip(prior,below)],
        brier=full,regression=full)
def project(row,j):
    """Restore the cumulative j-th endpoint and a conditional hazard label."""
    chunk=row['parts'][:j];n=sum(p[0] for p in chunk);last=chunk[-1][1]
    cause={'F':'front','R':'rear'}.get(last)
    full=n==j*100 and last!='?'
    y=1 if cause else 0 if full else None
    return dict(h=j*100,n=n,y=y,cause=cause,full=full,hit_step=n if cause else None,
        first_below_steps=[v if v is not None and v<=n else None for v in row['below']],prior_below=row['prior'],
        hazard=y if len(chunk)==j else None,censored=row['status'] if y is None else None)
def likelihood(logits,targets):
    """Three segments, conditional event intensity and given-event front log odds.

    Returns unaggregated losses (interval, physical step), cumulative mass and
    an independent per-step summation. Only the caller supplies model inputs.
    """
    import torch as t
    assert logits.shape==(len(targets),3,2) and logits.is_floating_point()
    e=logits.new_tensor([[[int(code=='S'),int(code=='F'),int(code=='R'),exposure] for n,code,exposure in r['parts']]
                         +[[0,0,0,0]]*(3-len(r['parts'])) for r in targets])
    survived,front,rear,duration=e.unbind(-1);hit=front+rear
    z,w=logits.unbind(-1);A=t.nn.functional.softplus(z)
    assert t.isfinite(A).all() and (A>0).all() and t.isfinite(w).all()
    role=front*t.nn.functional.softplus(-w)+rear*t.nn.functional.softplus(w)
    coarse=survived*A-hit*t.log(-t.expm1(-A))+role
    fine=(duration-hit)*(A/100)-hit*t.log(-t.expm1(-A/100))+role
    s=(-A.cumsum(1)).exp();start=t.cat([t.ones_like(s[:,:1]),s[:,:-1]],1)
    weight=t.stack((w.sigmoid(),(-w).sigmoid()),-1)
    cif=(start.unsqueeze(-1)*(-t.expm1(-A)).unsqueeze(-1)*weight).cumsum(1)
    grid=t.arange(100,dtype=A.dtype,device=A.device)
    increments=(-(A/100).unsqueeze(-1)*grid).exp()*(-t.expm1(-A/100)).unsqueeze(-1)
    by_step=((increments.sum(-1)*start).unsqueeze(-1)*weight).cumsum(1)
    return coarse.sum(1),fine.sum(1),t.cat((s.unsqueeze(-1),cif),-1),by_step
