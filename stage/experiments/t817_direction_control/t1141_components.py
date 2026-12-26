"""Post hoc T1141 arithmetic. No re-reading physical data."""
from t1141_io import x,D,E,O,H,BASE,REG,get,rel,retired,run,check,verify
import time,sys,statistics
from collections import Counter,defaultdict
PLAN=O/'COMPONENT_PLAN.json'
def hold(g):
    g.check(True);check(g);assert time.monotonic()-g.start<120
def plan(g,stack):
    assert not PLAN.exists()
    hashes={'REGISTRATION':'722323628b0c2930cd506654159fdf7f9b6f5843eb0cb9ecf4983f5f58735e34',
        'CASES':'565417d5d422f7a7d398c029890fc4634e151a1c828641a1b7a4bc2f570dabcd',
        'INDEPENDENT':'42a69a13fb6bb416b19dacf3d7497e7875b3110a5fdfcac76f00e159ccfcb313',
        'RESULT':'09d4d30e444075cfdbf5720fa345ffec57e2e1371161ad849c354faf6612c26c',
        'START':'7b3171b5802fe22286f0faf9d9e2f0b540e1265c2bce3f15484c8530b9934d4e',
        'AUDIT_START':'d5008d6f353cb266e6314e9f6e6414880813896602a8639316d4dfbab41fcebf'}
    pins={rel(O/(k+'.json')):h for k,h in hashes.items()}
    assert get('INDEPENDENT')['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and get('INDEPENDENT')['summary']==get('RESULT')['summary']
    for k in hashes:
        if k!='CASES':retired(get(k))
    pins[rel(D/'T1141_COMPONENT_NOTE.md')]='a5d41ddd6a778b0ca73c099908e2dbead219f6ad2853526ee5a68f796ca04239'
    for n in ['t1141_components','t1141_verify_components']:
        p=E/(n+'.py');pins[rel(p)]=x.sha(p)
    verify(pins,g);hold(g)
    x.write(PLAN,dict(pins=pins,seconds=120,rows=128,cards=64,raw_decodes=0,**BASE,**x.identity()))
    print('supplement registered',x.sha(PLAN))
def sg(y):return int(y>1e-10)-int(y< -1e-10)
def triple(v):
    return [float(min(v)),float(statistics.median(v)),float(max(v))] if v else []
def main(g,stack):
    retired(get('COMPONENT_PLAN'));verify(get('COMPONENT_PLAN')['pins'],g);hold(g)
    x.write(O/'COMPONENT_START.json',dict(plan=x.sha(PLAN),**BASE,**x.identity()))
    xref=x.read(H/'analysis/CASES.json');cards=get('CASES');out={};margins={};profiles=defaultdict(Counter);box=defaultdict(list)
    for n,z in cards.items():
        c=z['four'];a=z['arms'];f=c['F']
        earliest=min((j for r in a.values() for j in r['first'] if j is not None),default=None)
        sub=z['width']+'_'+('rear' if z['N']=='rear' else 'other')
        margins[n]={'at':f['at'],'F':f['first'],'J':c['J']['first'],'earliest':earliest,'end':c['end'],'mm':f['need_mm'],'stratum':sub}
        if f['first']:
            for label in ('all',z['width'],sub):box[label].append(margins[n])
        for arm in 'LR':
            b,h=a[arm+'B'],a[arm+'H'];q=z[arm];y=q['full'] or q['clear'];assert not(q['full'] and q['clear'])
            if q['clear']:tag='contact'
            elif q['full']:tag='pass'
            elif b['contact']:tag='both_contact'
            elif b['full']:tag='both_pass'
            else:tag='both_breach'
            rec=q['bins']['recovered'][2];extra=q['tail'][2];raw=q['G'];D0=raw-rec-extra
            order=None
            if not y and not b['contact'] and not h['contact']:
                assert b['end']==h['end']==1800
                # Full-episode minimum must include the closed initial prefix.
                old=xref[n+':'+arm]
                order=sg(min(old['hold']['mm'])-min(old['original']['mm']))
            out[n+':'+arm]=dict(tag=tag,direction=y,G=raw,recovered=rec,extra=extra,D=D0,margin=order)
            for group in ['all',tag,'event' if y else 'control',n[-1],'V'+str(z['speed']),n.split('-')[1]]:
                u=profiles[group];u['n']+=1
                if y:
                    u['event']+=1
                    for k,t in [('G',raw),('D',D0)]:u[k+str(sg(t*y))]+=1
                else:
                    u['control']+=1
                    u['flip' if sg(raw)!=sg(D0) else 'kept']+=1
                if order is not None:
                    u['equal_length']+=1
                    if order:
                        for k,t in [('G',raw),('D',D0)]:u['margin_'+k+str(sg(t*order))]+=1
                    else:u['tied_margin']+=1
    assert len(cards)==64 and len(out)==128 and profiles['event']['event']==15 and profiles['control']['control']==113
    stats={label:{k:triple([r[k] for r in rows]) for k in ('mm','F','earliest','end')} for label,rows in box.items()}
    stable=[n for n,z in cards.items() if not z['passes'] and z['four']['J']['first'] is None]
    complete=sum(cards[n]['four']['end']==1800 for n in stable)
    low={k:min(r['direction']*r[k] for r in out.values() if r['direction']) for k in ('G','D')}
    ok=profiles['event']['D1']==15
    summary=dict(profiles={k:dict(v) for k,v in profiles.items()},ranges=stats,complete_no_J=complete,
        no_J_no_pass=len(stable),low=low,explanation=ok,preserves=ok and profiles['control']['kept']==113)
    hold(g);x.write(O/'COMPONENTS.json',dict(rows=out,margins=margins,summary=summary,start=x.sha(O/'COMPONENT_START.json'),resources=g.stats(),**x.identity(),**BASE))
    print('post hoc',low,summary['explanation'],summary['preserves'])
if __name__=='__main__':run({'plan':plan,'main':main}[sys.argv[1]])
