"""Post-audit check of full-window retention. No simulation, fitting or threshold selection."""
from t969_report import q, R,D,raw,out,read,fcntl,Path,np,names
from collections import Counter

def audit():
    auth=read(D/'T969_SCALE_AUTHORIZATION.json')
    loc={j:(slot,i) for slot,seq in enumerate(auth['slots']) for i,j in enumerate(seq)}
    pr=read(raw/'review/RESULT.json');r=read(out/'CHECK.json')
    gains=[];limits=[];eligible=[];counts=Counter();unsafe=[];valid=[]
    for i,w in enumerate(r['cases']):
        before=[];actions=[]
        for j,arm in enumerate(names):
            slot,no=loc[192+i+256*j]
            folder=raw/'measure'/f'slot{slot}'/str(no)
            row=read(folder/'DONE.json')
            assert (row['key'],row['arm'])==(w['key'],arm)
            f=folder/'geometry.npy';assert q.fixed.sha(f)==row['hashes']['geometry.npy']
            a=np.load(f,allow_pickle=False)
            before.append(float(a[:1001,20:23].min()))
            good=not row['contacts'] and a[1000:,20:23].min()>=.05
            complete=not row['contacts'] and row['steps']==3200 and float(a[:,20:23].min())>=.05
            assert good==(w['measured_cm'][j]>=5)
            assert complete==(good and before[-1]>=.05)
            m=pr['details']['raw']['pred'][i][j];s=pr['scales'][i][j]
            if not good:
                unsafe.append((m-.05,s,w['key'],arm))
            actions.append((bool(complete),bool(good),m-.05,s))
        assert len(set(before))==1 and before[0]*100==w['prefix_cm']
        if w['key'] in r['change']['gained']:
            gains.append(dict(key=w['key'],layout=w['layout'],demand=w['demand'],prefix_cm=before[0]*100))
        if any(v[0] for v in actions):
            eligible.append(w['key'])
            for mode in ['fixed','adaptive']:
                kept=any(v[0] and pr['details'][mode]['pred'][i][j]>=.05 for j,v in enumerate(actions))
                counts[mode]+=int(kept)
        if any(v[1] for v in actions):valid.append((w,[(m,s) for _,ok,m,s in actions if ok]))
    # Independent check using scalar cross multiplication instead of divisions.
    for mode in ['fixed','adaptive']:
        size=lambda s:1. if mode=='fixed' else s
        possible=[w for w,arms in valid if any(m>=0 and all(m*size(ns)>n*size(s) for n,ns,*_ in unsafe) for m,s in arms)]
        for label in ['all','brake','drive']:
            assert sum(label=='all' or w['demand']==label for w in possible)==r['tests'][mode]['strata'][label]['bound']
    for n,ns,key,arm in unsafe:
        if n>=0:
            conflict=[w['key'] for w,arms in valid if all(m*ns<=n*s for m,s in arms)]
            limits.append(dict(key=key,arm=arm,conflict=conflict))
    return dict(post_hoc=True,audited_branches=256,prefix_and_suffix_safe_roots=eligible,kept_by_method=dict(counts),
        gains=gains,unsafe_raw_ranking_conflicts=limits,independent_bounds=True,test_based_cutoff_used=False)

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);q.cal.resource()
        s=audit();q.write(out/'PREFIX_AUDIT.json',s);print(s)
