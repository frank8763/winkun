"""Identity by membership, lower bounds by label, component separation by pair."""
import math
from t1162_control import start,load,finish,sha

def match(x,y,stat,path='findings'):
    assert type(x) is type(y),(path,type(x),type(y))
    if isinstance(x,dict):
        assert x.keys()==y.keys(),(path,x.keys()^y.keys())
        for k in x:match(x[k],y[k],stat,path+'/'+k)
    elif isinstance(x,list):
        assert len(x)==len(y),path
        for i,v in enumerate(x):match(v,y[i],stat,path+'/'+str(i))
    elif isinstance(x,float):
        assert math.isfinite(x) and math.isfinite(y) and abs(x-y)<=1e-9,(path,x,y)
        stat['numeric']+=1
        stat['max_error']=max(stat['max_error'],abs(x-y))
    else:
        assert x==y,path
        stat['exact']+=1

def run():
    out=start('RESULT')
    b=load(out/'INDEPENDENT.json')
    a=load(out/'MAIN.json')
    assert b['wall_ns']<load(out/'MAIN_START.json')['wall_ns'] and b['read_main'] is False
    assert b['status']=='COLD_COMPLETE' and a['status']=='CONNECTIVITY_COMPLETE'
    assert a['fixtures']==b['fixtures']==8 and a['pid']!=b['pid']
    stat=dict(numeric=0,exact=0,max_error=0.,cold_first=True,
              independent=sha(out/'INDEPENDENT.json'),main=sha(out/'MAIN.json'))
    f=a['findings']
    match(f,b['findings'],stat)
    kinds=['role','exact_time','one_step_early_or_exact']
    summary={}
    related={}
    for key,groups in f['groups'].items():
        assert sum(v[0] for v in groups.values())==648
        assert all(0<=e[0]<=e[2]<=e[1]<n for n,e,g,s in groups.values())
        cells={}
        for i,tag in enumerate(kinds):
            rows=[t for t in groups.values() if t[1][i]]
            cells[tag]=dict(conflict_groups=len(rows),affected=sum(t[0] for t in rows),
                            min_errors=sum(t[1][i] for t in rows))
        summary[key]=dict(groups=len(groups),non_singleton=sum(v[0]>1 for v in groups.values()),
                    largest=max(v[0] for v in groups.values()),errors=cells,
                    max_abs_G_error_lower=max(v[2] for v in groups.values())/2 if key.startswith('Y') else None)
        tail={h:t for h,t in groups.items() if any(s[0] in f['tail'] for s in t[-1])}
        assert sorted(z[0] for t in tail.values() for z in t[-1] if z[0] in f['tail'])==f['tail']
        related[key]=tail
    assert len(summary)==6 and len(f['components'])==33
    assert len(f['pairs'])==192
    for key in ('YV','YP','YA'):
        for tag in kinds:
            assert summary[key]['errors'][tag]['min_errors']<=summary['Y']['errors'][tag]['min_errors']
    def classify(v,graph):
        (x,y),line=v
        for c in [x,y]:assert c is None or c in graph
        if not (x and y):
            assert not line
            return 'missing_endpoint'
        if x!=y:
            assert not line and graph[x][1]>0 and graph[y][1]>0
            return 'separate'
        return 'straight' if line else 'connected_not_straight'
    pairs={}
    rev={}
    for pid,(d,u,v) in f['pairs'].items():
        family=pid.split(':')[0]
        graphs=[f['components'][i] for i in ('all',family)]
        statuses=[classify(z,g) for z,g in zip((u,v),graphs,strict=True)]
        assert not (statuses[0]=='separate' and statuses[1] in ('straight','connected_not_straight'))
        for name in ['all',{-1:'reverse',0:'tie',1:'same'}[d]]:
            cell=pairs.setdefault(name,dict(n=0,all_train={},outside_family={}))
            cell['n']+=1
            for tag,state in zip(('all_train','outside_family'),statuses,strict=True):
                bucket=cell[tag]
                bucket[state]=bucket.get(state,0)+1
        if d==-1:
            rev[pid]=[dict(status=st,component_size_gap=[g[c] if c else None for c in z[0]])
                 for g,z,st in zip(graphs,[u,v],statuses,strict=True)]
    assert len(rev)==4 and pairs['all']['all_train']['straight']==29
    assert pairs['all']['outside_family']['straight']==14 and pairs['all']['outside_family']['missing_endpoint']==88
    comp={g:dict(components=len(x),max_size=max(z[0] for z in x.values()),
          kept=sum(z[0] for z in x.values())) for g,x in f['components'].items()}
    assert comp['all']['kept']==360
    finish(out,'RESULT','PASS_INDEPENDENT_DIAGNOSIS_ACTOR_NO_GO',comparison=stat,aliases=summary,
           full_groups_touching_tail=related,connectivity=pairs,reverse=rev,component_counts=comp,
           k6_previous_action_max_error=f['max_previous_error'],train_k6=648,development_samples=0,
           calibration_samples=0,raw_log_reads=0,training_authorized=False,all_behavior_gate='FAILED_UNCHANGED',
           q_score='UNCHANGED',risk_score='UNCHANGED',return_direction='UNRESOLVED',whole_run_50mm='NOT_PASSED')
if __name__=='__main__':run()
