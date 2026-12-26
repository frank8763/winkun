"""Score the single D forecast; attribute I only on common observations after sealing."""
from t1178_control import *
from t1240_response import M
from t1259_score import score as compare_to_P,T
from t1260_chord import P,I,B
from t1260_decompose import annotate

def against_I(current,old,cold):
    result={}
    for group,field in [('metrics','remaining'),('rank','wrong'),('risk','unresolved')]:
        tab=result[group]={}
        for key,a in current[group].items():
            if key.startswith('common'):continue # I and D may have different observed prefixes.
            b=old[group][key]
            if cold:
                fixed=sorted(set(b[field])-set(a[field]));lost=sorted(set(a[field])-set(b[field]))
            else:
                fixed=sorted(t for t in b[field] if t not in a[field])
                lost=sorted(t for t in a[field] if t not in b[field])
            count='right' if group=='risk' else 'correct'
            assert b[count][1]+len(fixed)-len(lost)==a[count][1]
            tab[key]=dict(correct=[b[count][1],a[count][1]],fixed=fixed,lost=lost)
    return result

def score(src,out,role,parallel):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    prior=load(I/(role+'.json'))['summary']
    p=load(P/(tag+'.json'))['records']
    z=load(I/(tag+'.json'))['records']
    d=load(out/(tag+'.json'))['records']
    people=load(B/(tag+'.json'))['predictions']
    index=load(T/(role+'.json'))['data']['arms']
    attr={}
    def pool(target,name,is_cold,jobs,scoring):
        assert scoring and is_cold==cold and name==role and target==out
        specs=[]
        for job in jobs:
            i,n=job[:2]
            assert p[n]['i']==z[n]['i']==d[n]['i']==i
            ends=[v[n]['case']['stop'] for v in (p,z,d)]
            specs.append((job,z[n]['start'],d[n]['start'],index[n]['start'],people[n]['people'],ends))
        combined={n:x for part in parallel(out,name,cold,specs,True) for n,x in part.items()}
        if not cold:
            from t1179_main import Device
            annotate(combined,load(M),Device(),out)
        assert len(combined)==610 and all(len(v)==2 for v in combined.values())
        attr.update({n:v[1] for n,v in combined.items()})
        return [{n:v[0] for n,v in combined.items()}]
    data,s=compare_to_P(src,out,role,pool)
    data.update(versions=['P','D','R'],decomposition=attr,common_order=['P','I','R','D_cut'],
         factors=['x','y','yaw','tilt_z','steer_L','steer_R','spin','person'])
    assert len(attr)==610
    L=sum(a['common'] for a in attr.values())
    assert L==544408
    count=sum(len(b['points']) for a in attr.values() for b in a['sides'])
    assert 1220<=count<=3660
    focus={}
    for n in prior['harm']['reject'][1]:
        row=attr[n];v=row['sides'][0];r=data['arms'][n]
        t=row['first'][1][0];assert t in (745,799)
        assert r['safe'][0] and r['safe'][2] and not z[n]['case']['safe']
        selected=[pt for pt in v['points'] if pt['step'] in (t,v['min_step'][1])]
        assert len(selected)==len({t,v['min_step'][1]})
        focus[str(t)]=dict(name=n,first=row['first'],front=v,rear_min=row['sides'][1]['minimum'],
                           original_and_D=r['mm'],D_safe=r['safe'][1],planar=all(pt['dominant'] for pt in selected))
    assert set(focus)=={'745','799'}
    local=dict(both_recovered=all(v['D_safe'] for v in focus.values()),old4=s['risk']['loss']['right'][1]==4,
               gain9=s['risk']['gain']['right'][1]==9,no_permit=s['gates']['no_permit'],
               no_conversion=s['gates']['no_conversion'],classification=not s['metrics']['safe']['lost'])
    s.update(common_PIR=L,observations=count,combinations=count*256,original_reject=focus,vs_I=against_I(s,prior,cold),
      planar_hypothesis=all(v['planar'] for v in focus.values()),local_repair=all(local.values()),local_conditions=local,
      agree_all_inherited=bool(s['hypothesis'] and all(s['prior_gates'].values()) and all(local.values())))
    return data,s
