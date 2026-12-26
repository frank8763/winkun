from t1091_r1_cold import geometric, same, np, math
def packet(f):
    # Reconstruct the 112+1+4+3 packet using instantaneous SI witnesses, not the recorded packet.
    q=f['inner'][-1]
    def scan(t):
        assert len(t['ray_m'])==48 and min(t['ray_m'])>=0 and max(t['ray_m'])<=6
        return [float(np.float32(r/6)) for r in t['ray_m']]
    rays=scan(q)
    az=np.linspace(-135,135,48)
    sectors=[min(rays)]+[min(d for d,a in zip(rays,az) if pred(a)) for pred in
            (lambda a:abs(a)<=22.5,lambda a:22.5<a<=110,lambda a:-110<=a<-22.5)]
    vals=rays+geometric(q)[0]+q['prev']+sectors+[sum(rays)/48]
    assert len(f['inner'])==4
    for i,m in enumerate(f['inner']):
        assert m['step']==max(0,f['step']-3+i)
        assert abs(m['time']-.002*m['step'])<1e-10 and m['time']<=f['time']
        v=scan(m)
        vals.extend(sum(v[j:j+6])/6 for j in range(0,48,6))
        feat,angle=geometric(m)
        vals.extend([feat[0],angle/math.pi,*m['prev']])
    assert q['time']==f['time']
    vals.extend([1-f['step']/1800,*np.clip(np.array(f['front_steer'])/[.5,.5,3.,3.],-3,3),
                 *f['previous'],f['previous_count']/100])
    same(q['prev'],f['previous'])
    same(f['packet'],vals,3.e-7)
    assert f['mask']==[r<6 for r in q['ray_m']] and all(f['valid']) and len(f['valid'])==48
    assert all((gid<0 or mask) for gid,mask in zip(f['role_ids'],f['mask'],strict=True))
    return float(np.max(np.abs(np.array(f['packet'])-vals)))


