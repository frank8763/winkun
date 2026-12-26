"""Read-only post-audit checks for early intervention. No policy or simulator."""
from t952_trial import read,write,t,base,fixed,cal,leases
from pathlib import Path
from collections import Counter
import fcntl,os,math,numpy as np
R=fixed.RUNS;D=base.DOC;E=Path(__file__).resolve().parent
raw=R/'t970_early';out=R/'t970_report';authfile=D/'T970_EARLY_AUTHORIZATION.json'
arms=['brake_minus','brake_plus','drive_minus','drive_plus']
def label(vec):
    possible={i//2 for i,v in enumerate(vec) if v}
    return 'both' if len(possible)==2 else 'neither' if not possible else 'drive' if 1 in possible else 'brake'

def verify():
    assert fixed.base.service.startticks(898522)!='36414954'
    assert fixed.sha(authfile)=='4778bb3720afdf6d5f4b1d44d0d69946a169fd57bf838e732c1017195aeec1fb'
    t.check_receipt(raw/'LOCAL_READBACK.json')
    cfg=read(authfile);leases.verify_inputs(cfg)
    starts=[read(f) for f in raw.rglob('START.json')]
    assert len(starts)==22 and not list(raw.rglob('FAIL*'))
    for x in starts:
        assert fixed.base.service.startticks(x['pid'])!=x['ticks'] and x['auth']==fixed.sha(authfile)
    assert read(raw/'zero/RESULT.json')==read(raw/'verify/RESULT.json')
    audit=read(raw/'audit/RESULT.json');score=read(raw/'score/RESULT.json');c=read(raw/'confirm/RESULT.json')
    assert c['state']=='RAW_CHECK_PASS' and audit['state']=='AUDIT_PASS'
    assert audit['score_sha']==fixed.sha(raw/'score/RESULT.json')
    loc={j:(slot,k) for slot,jobs in enumerate(cfg['slots']) for k,j in enumerate(jobs)}
    assert sorted(loc)==list(range(512))
    slots=[read(raw/f'measure/slot{i}/END.json') for i in range(16)]
    counts=Counter();labels={};pkeys=[];rows=[];hits=[]
    for idx in range(128):
        key=f'P{idx//2:03d}'+'ab'[idx%2];card=cfg['cards'][key]
        flags=[];force=[];suffix=[];stops=[];low=[];minimums=[];encounter=[];first=[]
        for j,arm in enumerate(arms):
            sl,h=loc[128*j+idx];ep=raw/'measure'/f'slot{sl}'/str(h)
            row=read(ep/'DONE.json');assert (row['key'],row['arm'])==(key,arm)
            pos=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
            n=len(pos);assert row['steps']==n and n>200 and n<=2400
            geo=np.load(ep/'geometry.npy',allow_pickle=False)
            assert len(geo)==n+1
            gap=np.minimum.reduce(geo[:,20:23],axis=1)
            touch=bool(pos[-1,3]);assert not pos[:,4].any() and not pos[:,6].any()
            assert n==2400 or touch
            stopped=bool(touch and n>500 and math.dist(pos[-1,:2],pos[-501,:2])<.025)
            assert stopped==row['stopped_hit']
            low.append(float(min(gap[:201])));minimums.append(float(min(gap)))
            flags.append(bool(not touch and n==2400 and min(gap)>=.05))
            force.append(bool(n>=1100 and not(touch and n<=1100) and min(gap[:1101])>=.05))
            suffix.append(bool(not touch and n==2400 and min(gap[200:])>=.05))
            first.append(None if flags[-1] else (float(np.flatnonzero(gap<.05)[0])*.002 if (gap<.05).any() else n*.002))
            stops.append(stopped)
            counts.update(dict(steps=n,decisions=(n+99)//100,contacts=int(touch),censored=int(not touch),
                stopped=int(stopped),clear=int(flags[-1]),eligible_after=int(suffix[-1]),early_hits=int(touch and n<=1100),
                hold_clear=int(force[-1]),safe_at_first_control=int(gap[200]>=.05),prefix_clear=int(low[-1]>=.05)))
            if touch:hits.append(dict(key=key,arm=arm,n=n,people=row['contacts'],stopped=stopped))
            if j==0:
                with np.load(ep/'trace.npz',allow_pickle=False) as tr:
                    last=tr['states'][2,np.r_[0:57,117:119]].copy()
                    earlier=tr['states'][:2,:48].copy()
                    start_seen=(tr['ids'][:2]==0).any(1).tolist()
                    visible=bool((tr['ids'][2]==0).any())
        assert len(set(low))==1 and c['records'][idx]['full_min_m']==minimums
        rescue=[a for a in (0,1) if stops[a] and flags[a+2]]
        assert c['records'][idx]['key']==key and c['records'][idx]['label']==label(flags)
        lab=score['analysis']['labels'][key]
        assert (label(flags),label(force),label(suffix),rescue)==(lab['category'],lab['hold'],lab['post'],lab['rescue'])
        if idx%2:
            same=last.tobytes()==other.tobytes()
            differences=int(np.count_nonzero(previous!=earlier))
            pre=rows[-1]
            assert same==score['analysis']['pairs'][key[:4]]['checks']['last']
            assert bool(differences)==score['analysis']['pairs'][key[:4]]['checks']['history']
            opp={label(flags),pre['category']}=={'brake','drive'}
            during={label(force),pre['during']}=={'brake','drive'}
            common=any(x and y for x,y in zip(pre['safe'],flags))
            pkeys.append(dict(pair=key[:4],layout=card['layout'],opposite=opp,during=during,
                common=common,both_feasible=any(pre['safe']) and any(flags),same=same,ray_changes=differences))
        else:other=last;previous=earlier
        rows.append(dict(key=key,layout=card['layout'],parked=card['parked'],category=label(flags),during=label(force),
               safe=flags,stopped=stops,rescue=rescue,prefix_m=low[0],min_m=minimums,first_bad_s=first,
               seen_early=start_seen,visible=visible))
    g=audit['groups']['all']
    assert counts['steps']==audit['physics'] and counts['decisions']==audit['decisions']
    assert c['frames']==counts['steps']+512 and counts['contacts']+counts['censored']==512
    assert sum(x['opposite'] for x in pkeys)==g['opposite']==c['pairs']
    assert sum(x['during'] for x in pkeys)==g['during']
    assert sum(bool(x['rescue']) for x in rows)==g['rescues']
    assert sum(x['prefix_m']<.05 for x in rows)==g['prefix_below']
    assert sum(x['stopped'] for x in hits)==counts['stopped']
    common=sum(x['common'] for x in pkeys)
    ceiling=dict(feasible=sum(any(x['safe']) for x in rows),same_last_pairs=sum(x['same'] for x in pkeys),
        common_arm_pairs=common,zero_miss_last_only=2*common if all(x['same'] for x in pkeys) else None,
        disjoint=sum(x['both_feasible'] and not x['common'] for x in pkeys))
    stages={i:read(raw/i/'END.json')['seconds'] for i in cfg['roles'][:-1]}
    return dict(counts=dict(counts),gates=audit['gate'],passed=audit['passed'],groups=audit['groups'],arms=audit['arms'],
        frames=audit['geometry_rechecked'],full_frames=c['frames'],gpu=c['gpu'],rows=rows,pairs=pkeys,hits=hits,
        ceiling=ceiling,sampling=read(raw/'measure/SAMPLING.json'),worker_wait_s=sum(x['wait'] for x in slots),
        stages=stages,starts=len(starts),receipts=len(read(raw/'LOCAL_READBACK.json')['members']))

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource()
        result=verify()
        out.mkdir();write(out/'CHECK.json',result)
        for k,v in result.items():
            if k not in ['pairs','rows','hits']:print(k,v)
