"""T1242. All end states and event clocks are decoded only after seal."""
from t1178_control import *
import numpy as np, math
X=R/'t1241_separate_constraint'
B=R/'t1236_handoff_feasibility'
def sg(v):
    return int(v>1e-10)-int(v< -1.e-10)
def score(src,fc,cold):
    name='INDEPENDENT.json' if cold else 'MAIN.json'
    raw=load(B/name)['findings']
    old=load(X/name)['rows']
    arms={};pairs={}
    for key,(k,path) in src['tasks'].items():
        ref=raw['arms'][path];z=fc['predictions'][key]['readout']
        g=ref['end'] if ref['end'] in ('rear','front') else 'none'
        off=100*k
        if cold:
            actual=min([p-off for p in ref['first'] if p is not None],default=None)
        else:
            v=np.asarray([1801 if a is None else a for a in ref['first']])
            actual=None if v.min()==1801 else int(v.min()-off)
        prior=actual is not None and actual<=0
        t=ref['steps']-off if g!='none' else None
        assert g=='none' or actual is not None
        r=arms[key]=dict(event=g,first=actual,contact=t,prior=prior,valid=z is not None)
        if z is None:continue
        if cold:
            f=min([x for x in z['first'] if x],default=None)
            h=min([x for x in z['hit'] if x],default=None)
            pred='both' if all(z['hit']) else 'front' if z['hit'][0] else 'rear' if h else 'none'
        else:
            def earliest(u):
                a=np.asarray(u);return int(a[a>0].min()) if a.any() else None
            f=earliest(z['first']);h=earliest(z['hit'])
            pred=['none','front','rear','both'][int(z['hit'][0]>0)+2*int(z['hit'][1]>0)]
        assert (h is None and z['stop']==1800-off) or h==z['stop']
        assert (z['D']==0.)==(f is None)
        r.update(pred_event=pred,pred_first=f,pred_contact=h,D=z['D'],
              first_error=None if prior or actual is None or f is None else f-actual,
              hit_error=None if not t or pred!=g else h-t,
              failed_contact=g!=pred,failed_clear=None if prior else (actual is None)!=(f is None))
    for key,(l,r) in src['pairs'].items():
        a,b=arms[l],arms[r];ref=old[key];v=fc['directions'][key]
        assert (v is not None)==ref['valid']==(a['valid'] and b['valid'])
        t=raw['table'][key]
        if cold:
            s=int(t['safe1'])-int(t['safe0'])+int(a['event']!='none')-int(b['event']!='none')
        else:
            x,y=[raw['arms'][src['tasks'][j][1]] for j in (l,r)]
            s=(1 if y['safe'] else -1) if x['safe']!=y['safe'] else int(x['end'] in ('rear','front'))-int(y['end'] in ('rear','front'))
        assert ref['s']==s
        p=pairs[key]=dict(valid=ref['valid'],kind=ref['kind'],s=s,supported=ref['supported'],complete=ref['full'])
        if s:
            worse=a if s==1 else b
            time=worse['contact'] if ref['kind']=='collision' else worse['first']
            assert time==ref['time']
            p.update(time=time,window=ref['window'])
        if v is None:continue
        assert abs(v-(a['D']-b['D']))<=1.e-9
        p.update(C=v,prior=ref['C'],change=sg(v)!=sg(ref['C']),events=[a['pred_event'],b['pred_event']],
                 firsts=[a['pred_first'],b['pred_first']],contacts=[a['pred_contact'],b['pred_contact']])
        if s:
            p.update(correct=sg(v)==s,old=ref['correct'],R1=ref['kept'],tie=sg(v)==0,
                     safe_cross=(int(b['D']==0.)-int(a['D']==0.))==s)
    return dict(arms=arms,pairs=pairs)
def collect(data):
    a,p=data['arms'],data['pairs']
    hit={}
    for who in ('front','rear','none'):
        cases={n:v for n,v in a.items() if v['event']==who}
        hit[who]=dict(n=len(cases),valid=sum(v['valid'] for v in cases.values()),
            predictions={t:sum(v.get('pred_event')==t for v in cases.values()) for t in ('front','rear','both','none')},
            errors=sorted(n for n,v in cases.items() if v.get('failed_contact')))
    z={n:v for n,v in a.items() if v['valid'] and not v['prior']}
    def timing(key):
        xs=[v[key] for v in a.values() if v['valid'] and v[key] is not None]
        return dict(n=len(xs),mae=sum(map(abs,xs))/len(xs) if xs else None,
             exact=xs.count(0),late=sum(x>0 for x in xs),early=sum(x<0 for x in xs))
    def clear(z):
        return dict(n=len(z),unsafe=sum(v['first'] is not None for v in z.values()),
            permit_error=sorted(n for n,v in z.items() if v['failed_clear'] and v['first'] is not None),
            reject_error=sorted(n for n,v in z.items() if v['failed_clear'] and v['first'] is None))
    safety=clear(z);both_clean=clear({n:v for n,v in z.items() if v['event']==v['pred_event']=='none'})
    sub={}
    for tag in ('all','gain','loss','collision','full_collision','inside','after'):
        grp={n:v for n,v in p.items() if v['s'] and (tag=='all' or v['kind']==tag or v['window']==tag or
             (tag=='full_collision' and v['kind']=='collision' and v['complete']))}
        good={n:v for n,v in grp.items() if v['valid']}
        ids=lambda k:{n for n,v in good.items() if v[k]}
        old=ids('old');new=ids('correct');first=ids('R1')
        sub[tag]=dict(total=len(grp),valid=len(good),old=len(old),new=len(new),kept=len(old&new),
                fixed=sorted(new-old),lost=sorted(old-new),wrong=sorted(good.keys()-new-ids('tie')),ties=sorted(ids('tie')),
                missing=sorted(grp.keys()-good.keys()),kept_R1=len(new&first),lost_R1=sorted(first-new),
                support=len(ids('supported')),correct_supported=len(ids('supported')&new),cross=len(ids('safe_cross')))
    g=sub['all'];i=sub['inside'];o=sub['after']
    ok=i['kept']==38 and o['new']>10 and o['kept']==10 and sub['gain']['new']==9 and sub['loss']['new']==4 and g['kept_R1']==35
    return dict(hit=hit,comparable=safety,both_clean=both_clean,first_time=timing('first_error'),hit_time=timing('hit_error'),
             missing=sum(not v['valid'] for v in a.values()),prior_valid=sum(v['prior'] and v['valid'] for v in a.values()),
             unranked=sum(not v['s'] for v in p.values()),unranked_changed=sum(not v['s'] and v.get('change',False) for v in p.values()),
             directions=sub,criterion_met=ok)
def audit(data,summ):
    p=data['pairs'];s=summ['directions']
    assert len(p)==448 and len(data['arms'])==672 and summ['missing']==62
    assert [(s[k]['total'],s[k]['valid'],s[k]['old']) for k in ('all','gain','loss','collision','inside','after')]==[
        (62,58,48),(10,9,6),(5,4,3),(47,45,39),(s['inside']['total'],38,38),(s['after']['total'],20,10)]
    for g in s:
        z=[v for v in p.values() if v['s'] and v['valid'] and (g in ['all',v['kind'],v['window']] or
                     (g=='full_collision' and v['complete'] and v['kind']=='collision'))]
        a=np.array([[v['s']*v['C'],v['s']*v['prior']] for v in z])
        right=a>1.e-10
        assert [int(right[:,0].sum()),int(right.all(1).sum()),int((~right[:,0]&right[:,1]).sum())]==[
             s[g]['new'],s[g]['kept'],len(s[g]['lost'])]
    assert s['all']['valid']==s['all']['new']+len(s['all']['ties'])+len(s['all']['wrong'])
