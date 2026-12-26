"""Independent scalar checks of the descriptive tables. No torch or fitting."""
from collections import Counter
from statistics import median
from math import isclose,fsum
import fcntl
from t986_errors import HERE,OUT,R,s,src,read,write,fixed
def check():
    e=read(HERE/'ERRORS.json');desc=read(HERE/'DESCRIPTION.json')
    t=read(src.OUT/'score/RESULT.json')['rows']
    b=read(OUT/'estimate/RESULT.json')
    assert len(t)==480 and len(e['events'])==len(b['order'])==192
    assert e['source_sha256']==[fixed.sha(p/'RESULT.json') for p in [OUT/'estimate',src.OUT/'score']]
    lookup={(z['key'],z['arm']):z for z in t}
    assert len(lookup)==480
    errors={n:[] for n in ('both_zero','both_one','small','active')}
    cross={};occupied=Counter();roots=set();flipped=set();cases=[]
    for j,(key,time,side) in enumerate(b['order']):
        u,w=[lookup[key,time+'_'+a] for a in 'ab']
        assert u['prefix']==w['prefix']==lookup[key,'center']['prefix'][time]
        assert min(u['prefix_min'],w['prefix_min'])>.1
        q=[min(1.,max(0.,1.-min(z['gap'])/.1)) for z in (u,w)]
        assert q==[u['cost'],w['cost']]
        for z in (u,w):
            left,right=[n<.1 for n in z['gap'][:2]]
            occupied[side+'_'+('both' if left and right else 'front' if left else 'rear' if right else 'none')]+=1
            if left and right:cases.append([key,z['arm'],z['gap'][:2]])
        obs=q[0]-q[1]
        event=e['events'][j]
        assert [event[k] for k in ('key','time','side','observed')]==[key,time,side,obs]
        label='active' if abs(obs)>=.01 else 'both_one' if q==[1.,1.] else 'both_zero' if q==[0.,0.] else 'small'
        if label=='active':roots.add(key)
        change=u['clear']!=w['clear']
        assert change==event['switch']
        if change:flipped.add(key)
        drive=int(u['action'][0]<w['action'][0])
        assert u['action'][0]!=w['action'][0] and u['action'][1]!=w['action'][1]
        p={name:b['prediction'][i][j] for i,name in enumerate(b['arms'])}
        diff=(p['history']-obs)**2-obs**2
        errors[label].append(diff)
        for h in (side,'all'):
            for m in (time,'both'):
                g=cross.setdefault(h+'_'+m,Counter())
                g['sse_delta']+=diff
                g['sse_delta_active' if label=='active' else 'sse_delta_small']+=diff
                if label=='active':
                    g['larger_drive_lower']+=int(q[drive]<q[1-drive])
                    g['active']+=1
                if change:g['switches']+=1
                for method,y in p.items():
                    g[method+'_sse']+=(y-obs)**2
                    if abs(y)<=1e-12: continue
                    pick=int(y>0)
                    if change:g[method+'_switch_right']+=int((u,w)[pick]['clear'])
                    if label=='active':
                        g[method+'_active_right']+=int(q[pick]<q[1-pick])
                        g[method+'_predicts_greater_drive_safer']+=int(pick==drive)
    for name,g in cross.items():
        row=e['groups'][name]
        for stat in ('active','switches','larger_drive_lower','sse_delta','sse_delta_active','sse_delta_small'):
            assert isclose(g[stat],row[stat],abs_tol=1.e-12)
        for method,value in row['scores'].items():
            for stat,v in value.items():
                assert isclose(g[method+'_'+stat],v,abs_tol=1.e-12)
    for side in ('front','rear'):
        rows=desc['clock'][side]
        for term,key in [('breach','lead_to_5_frames'),('band','lead_to_10_frames')]:
            x=[z[key] for z in rows['rows'] if z[key] is not None]
            assert isclose(median(x)/500,rows[term]['median_s'])
        assert len(rows['rows'])==48
    groups={k:dict(n=len(v),sse_delta=fsum(v)) for k,v in errors.items()}
    net=fsum(v['sse_delta'] for v in groups.values())
    assert isclose(net,e['groups']['all_both']['sse_delta'])
    assert len(roots)==63 and len(flipped)==16 and sum(occupied.values())==384
    return dict(state='DESCRIPTIVE_RECOUNT_PASS',groups=groups,net=net,active_roots=len(roots),
       overlap_by_trajectory=dict(occupied),both_entered_band=cases,switch_roots=len(flipped),
       small_share=1-groups['active']['sse_delta']/net,method='scalar recount from full-trajectory gap, action and prediction',
       actor_updates=0,physical=0,optimizer_steps=0)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not s.cal.resource()['overlap'] and not (HERE/'LOCAL_READBACK.json').exists()
        path=HERE/'RECOUNT.json'
        assert not path.exists()
        q=check();write(path,q);print(q)
