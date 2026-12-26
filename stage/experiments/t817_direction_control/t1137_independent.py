"""Rebuild T1137 with scalar math and independent slot assignment, before reading the primary counts."""
import json,gzip,math,statistics
from collections import defaultdict
from t1137_io import x,R,O,A,S,get,old,run
def check(g,stack):
    old(x.read(A/'START.json'))
    assert not (A/'AUDIT_START.json').exists()
    x.write(A/'AUDIT_START.json',dict(plan=x.sha(A/'PLAN.json'),result=x.sha(A/'RESULT.json'),cases=x.sha(A/'CASES.json'),**x.identity(),**x.BASE))
    cards=x.read(R/'t1129_entry/REGISTRATION.json')['cards'];prior=x.read(R/'t1130_turn/analysis/CASES.json')
    files=x.read(R/'t1135_velocity/REGISTRATION.json')['decisions']
    train=x.read(S)['train_actions'];assert len(train)==677
    def rebuild(path):
        g.check()
        with gzip.open(path/'ticks.jsonl.gz') as f:rows=list(map(json.loads,f))
        m=len(rows);status=rows[-1]['status'];ids=rows[-1]['contact']
        last=status
        if status=='collision':
            last='other'
            if ids==['real_circle_obs_0']:last='front'
            if ids==['real_circle_obs_1']:last='rear'
            if len(ids)==2 and set(ids)=={'real_circle_obs_0','real_circle_obs_1'}:last='both'
        ok=m==1800 and status in ('arrival','timeout') and not ids
        below=[];gap=[]
        for i in range(2):
            gap.append(min(r['gap'][i] for r in rows)*1000)
            below.append(next((r['step'] for r in rows if r['gap'][i]<.05),None))
        fwd=None
        if m>=700:
            u=rows[599]['qpos'];v=rows[699]['qpos']
            w,a,b,c=u[3:7];vx=w*w+a*a-b*b-c*c;vy=2*(a*b+w*c)
            fwd=1000*(vx*(v[0]-u[0])+vy*(v[1]-u[1]))/math.hypot(vx,vy)
        r=rows[600:];val=math.fsum(q['reward'] for q in r)
        assert abs(val-x.read(path/'DONE.json')['rows'][5]['rtg'])<1e-8
        return dict(steps=m,end=last,contact=ids,mm=gap,first=below,full=ok and not any(below),complete_clean=ok,forward_mm=fwd,
            censored=[m<1800 and v==None for v in below],G=val,terms=[math.fsum(q['terms'][j] for q in r) for j in range(10)]),r
    out={};dmax=[0.,0.];size=0;steps=0
    names=sorted(k for k in cards if k.endswith('_O'))
    for name in sorted(cards):
        c=cards[name];n=prior[name]['N']
        assert c['split']=='TRAIN' and name[-1] in 'OM'
        slot=names.index(name[:-1]+'O')%16
        for arm,b in [('R',2),('L',1)]:
            key=name+':'+arm;folder=O/'physical'/f'slot{slot}'/(name+'-B'+str(b))
            h,u=rebuild(folder);base,v=rebuild((x.ROOT/files[key]).parent)
            m=min(len(u),len(v));steps+=len(u)+600
            def diff(a,b,j=None):
                def acc(seq):return math.fsum(r['reward'] if j==None else r['terms'][j] for r in seq)
                return acc(a)-acc(b)
            delta=dict(common_steps=m,extra_steps=len(u)-len(v),G=diff(u,v),common=diff(u[:m],v[:m]),tail=diff(u[m:],v[m:]),
                common_terms=[diff(u[:m],v[:m],j) for j in range(10)],tail_terms=[diff(u[m:],v[m:],j) for j in range(10)],
                forward_mm=None if m<100 else h['forward_mm']-base['forward_mm'])
            assert abs(delta['G']-delta['common']-delta['tail'])<1e-8
            supp=[]
            for line in (folder/'decisions.jsonl').read_text().splitlines():
                z=json.loads(line);vals=[]
                for i,(a1,a2) in enumerate([z['command']['a'],z['query']]):
                    d=min(math.hypot(a1-x1,a2-x2) for x1,x2 in train)
                    assert d<=.0618029965255788
                    dmax[i]=max(dmax[i],d);vals.append(d)
                supp.append(vals);size+=1
            out[key]=dict(natural={k:n[k] for k in ['end','steps','mm','contact','full','first']},original=base,hold=h,delta=delta,
                side=name[-1],arm=arm,width=c['group'],speed=c['speed'],support=supp)
    assert len(out)==128 and size==get('cold/RESULT')['frames'] and steps==get('physical/END')['steps']
    def stats(keys):
        tally=defaultdict(int);fwd=[]
        for key in keys:
            obj=out[key];base=obj['original'];h=obj['hold'];d=obj['delta']
            for source,code in [('hold','new'),('natural','natural'),('original','old')]:
                z=obj[source];label=code+'_'
                tally[label+z['end']]+=1
                tally[label+'full']+=z['full'];tally[label+'short']+=z['steps']!=1800
                for j,t in enumerate(z['first']):
                    if t:tally[label+'below'+str(j)]+=1
                    elif z['steps']!=1800:tally[label+'censored'+str(j)]+=1
                if source=='hold':continue
                tally[label+'rear_to_front']+=z['end']=='rear' and 'real_circle_obs_0' in h['contact']
                tally[label+'rear_saved']+=z['end']=='rear' and h['full']
                tally[label+'lost']+=z['full']>h['full']
                tally[label+'gained']+=h['full']>z['full']
                tally[label+'added']+=bool(h['contact'])>bool(z['contact'])
            tally['removed']+=bool(base['contact'])>bool(h['contact'])
            tally['new_rear_breach']+=base['steps']==1800 and not base['first'][1] and bool(h['first'][1])
            tally['removed_rear_breach']+=h['steps']==1800 and not h['first'][1] and bool(base['first'][1])
            val=d['forward_mm']
            if val!=None:
                fwd.append(val);tally['forward_'+('0' if abs(val)<=1e-10 else ('1' if val>0 else '-1'))]+=1
            for typ in ('contact','full','equal_clean'):
                if typ=='equal_clean' and not (base['complete_clean'] and h['complete_clean']):continue
                wins=[not r['contact'] if typ=='contact' else r['full'] for r in (base,h)]
                if wins[0]==wins[1]:continue
                tally[typ+'_pairs']+=1
                for kind,delta in [('G',d['G']),('common',d['common']),('without_tail_proximity',d['G']-d['tail_terms'][6])]:
                    if abs(delta)<=1e-10:tally[typ+'_'+kind+'_tie']+=1
                    elif (delta>0)!=wins[1]:tally[typ+'_'+kind+'_wrong']+=1
        ok=all(out[k]['hold']['end'] in ('timeout','arrival','front') and all(
            (not out[k][s]['full'] or out[k]['hold']['full']) and (not out[k]['hold']['contact'] or bool(out[k][s]['contact'])) and
            not (out[k][s]['end']=='rear' and out[k]['hold']['end']=='front') for s in ['original','natural']) for k in keys)
        return dict(n=len(keys),counts={k:v for k,v in tally.items() if v},engineering=ok and tally['natural_rear_saved']>=1,
            observed_200ms=len(fwd),forward_median_mm=statistics.median(fwd) if fwd else None)
    groups={'all':list(out)}
    for label in ['O','M','L','R','OL','OR','ML','MR','narrow','wide','V0','V1']:
        if label in ('narrow','wide','V0','V1'):
            ids=[k for k in out if label in (out[k]['width'],'V'+str(out[k]['speed']))]
            for sub in ['OL','OR','ML','MR']:groups[sub+'_'+label]=[k for k in ids if k[-3::2]==sub]
        else:ids=[k for k in out if label in k[-3::2]]
        groups[label]=ids
    summaries={k:stats(v) for k,v in groups.items()}
    decisions={a:summaries['O'+a]['engineering'] and summaries['M'+a]['engineering'] for a in 'LR'}
    def compare(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys(),(set(a)^set(b))
            return max((compare(a[k],b[k]) for k in a),default=0.)
        if isinstance(a,list):
            assert len(a)==len(b)
            return max((compare(i,j) for i,j in zip(a,b)),default=0.)
        if isinstance(a,float):
            assert math.isfinite(b) and abs(a-b)<1e-8,(a,b)
            return abs(a-b)
        assert type(a)==type(b) and a==b,(a,b)
        return 0.
    primary=get('analysis/RESULT');assert primary['cases']==x.sha(A/'CASES.json')
    case_error=compare(out,get('analysis/CASES'));group_error=compare(summaries,primary['profiles'])
    compare(decisions,primary['engineering']);compare(dmax,primary['support_max'])
    x.write(A/'INDEPENDENT.json',dict(status='PASS_RECONSTRUCTION',profiles=summaries,engineering=decisions,case_error=case_error,
        group_error=group_error,steps=steps,frames=size,support_max=dmax,source=x.sha(A/'AUDIT_START.json'),resources=g.stats(),physics_added=0,**x.identity(),**x.BASE))
    print('audit',decisions,case_error,group_error,dmax)
if __name__=='__main__':run(check)
