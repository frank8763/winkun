"""Independent CPU route: scalar measurements, exact tuple classes, and a separate label join."""
import hashlib,json,fcntl,math,time,traceback,subprocess
from pathlib import Path
from collections import defaultdict,Counter
import t1091_r1_exporter as x
R=x.RUNS;B=R/'t1132_pose_error_recovery';H=R/'t1130_turn';T=R/'t1131_clearance';O=R/'t1133_history'
BASE=dict(physics=0,policy_queries=0,actor_gate='NO-GO',**x.BASE)
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(z):return hashlib.sha256(json.dumps(z,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()
errors=[];exact=0
def equal(a,b):
    global exact
    assert type(a)==type(b),(type(a),type(b))
    if isinstance(a,dict):
        assert a.keys()==b.keys(),a.keys()^b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,list):
        for y,z in zip(a,b,strict=True):equal(y,z)
    elif isinstance(a,float):
        assert abs(a-b)<=1e-10,(a,b)
        errors.append(abs(a-b))
    else:
        assert a==b,(a,b)
        exact+=1
def sign(z):return int(z>0)-int(z<0)
def compute(g):
    s=load(O/'RESULT.json');reg=load(O/'REGISTRATION.json')
    assert s['reg']==sha(O/'REGISTRATION.json') and s['start']==sha(O/'START.json')
    assert s['signals']==sha(O/'SIGNALS.json') and s['cases']==sha(O/'CASES.json')
    assert s['resources']['device']=='cuda' and s['resources']['peak_bytes']>0
    path=Path('/proc',str(s['pid']),'stat')
    assert not path.exists() or int(path.read_text().rsplit(')',1)[1].split()[19])!=s['ticks']
    for k,h in reg['pins'].items():g.check();assert sha(x.ROOT/k)==h,k
    x.write(O/'AUDIT_START.json',dict(reg=s['reg'],result=sha(O/'RESULT.json'),**BASE,**x.identity()))
    # Recover each path from the physical capture structure, independently of the supplied mapping.
    paths={}
    for filename in reg['pins']:
        if not filename.endswith('/decisions.jsonl'):continue
        p=x.ROOT/filename;name,branch=p.parent.name.rsplit('-B',1)
        if p.parents[3].name=='t1130_turn':key=name+':'+'NLR'[int(branch)]
        else:
            assert branch=='0'
            key=name+'_O:'+{'t1111_early':'N','t1109_fork':'L'}[p.parents[3].name]
        assert key not in paths;paths[key]=filename
    assert len(paths)==192 and paths==reg['paths']
    from t1102_packet import packet
    ref=0.;ts=0.;decoded={};commands={};queries={};uniques=defaultdict(dict);features={}
    rear=[u for u in range(48) if abs(u*270/47-135)>110]
    assert rear==[0,1,2,3,4,43,44,45,46,47]
    def nearest(t):
        pos=min(t[i] for i in rear if i>23);neg=min(t[i] for i in rear if i<24)
        return min(pos,neg)*6,sign(neg-pos)
    for key in sorted(paths):
        g.check();assert not (O/'STOP').exists()
        raw=[];z=[];queries[key]=[];commands[key]=[]
        with (x.ROOT/paths[key]).open('rt') as f:
            for t in range(7):
                d=json.loads(next(f));fr=d['frame'];v=fr['packet']
                assert t==d['k'] and fr['step']==100*t and len(v)==120
                ts=max(ts,abs(fr['time']-t/5));ref=max(ref,packet(fr))
                raw.append(v)
                if t:
                    assert digest(raw[-6:])==d['observation_hash'] and commands[key][-1]==fr['previous'] and fr['previous_count']==100
                z.append(tuple(1-v[j] if j<48 else v[j] for j in [*range(57),117,118]))
                queries[key].append(d['query']);commands[key].append(d['command']['a'])
        assert commands[key][-1]==queries[key][-1]
        assert all(len(v)==59 and all(math.isfinite(i) for i in v) for v in z)
        decoded[key]=z
        group={}
        for name,val in [('one',(z[-1],)),('two',tuple(z[-2:])),('six',tuple(z[-6:])),('prefix',tuple(z)),
                     ('without_beams',tuple(r[48:] for r in z)),('one_action',(z[6],tuple(commands[key][6])))]:
            group[name]=uniques[name].setdefault(val,key)
        a,_=nearest(raw[0]);b,side=nearest(raw[1]);c,_=nearest(raw[6]);turn=sign(raw[6][118])
        features[key]=dict(d_m=[a,b,c],closing_m_s=(a-b)/.2,side=side,steer=turn,direction=turn*side,group=group)
    assert ts<=1e-10 and ref<=3e-7
    equal(features,load(O/'SIGNALS.json'))
    cards=load(H/'REGISTRATION.json')['cards'];a=load(T/'CASES.json');b=load(B/'CASES.json');d=load(H/'analysis/CASES.json')
    rows={};tags=defaultdict(list);pairs={};mirrors={}
    for k,z in decoded.items():
        n,h=k.split(':');c=cards[n]
        assert c['split']=='TRAIN' and int(hashlib.sha256(('T1091-R1-layout-split-v1|'+c['layout']).encode()).hexdigest(),16)%100<60
        event=a[k]['first'][1];lab=a[k]['prediction'][1]['label'];joint=a[k]['prediction'][2]['label']
        v=b[k+':1']['values'];y=None;e=None;residual=None;xm=xf=False
        if lab=='censored':assert v is None
        else:
            e=int(event!=None and event<=900)
            assert e==int(lab in ('TP','FN'))
            residual=v['coalitions'][7]-v['coalitions'][1];y=int(residual>1e-10)-int(residual< -1e-10)
            xm=lab=='FN' and v['coalitions'][1]>=.05;xf=lab=='TN' and v['coalitions'][1]<.05
            for group in ['all',lab,h,n[-1],n[-1]+h]:tags[group].append(k)
            if joint=='FN':tags['joint_FN'].append(k)
            if xm:tags['x_miss'].append(k)
            if xf:tags['x_false'].append(k)
        dest=d[n][h];full=int(dest['complete_clean'] and min(dest['mm'])>=50)
        rows[k]=dict(label=lab,joint=joint,full=full,speed=int('-V1_' in n),rear=e,direction=y,residual_m=residual,x_miss=xm,x_false=xf)
        assert rows[k]['speed']==c['speed']
    for k in decoded:
        n,h=k.split(':')
        if rows[k]['speed']==1:
            slow=k.replace('-V1_','-V0_');a1=cards[slow.split(':')[0]];a2=cards[n]
            assert all(a1[i]==a2[i] for i in a1 if i not in ('velocity','speed'))
            assert all(s==f for j,(s,f) in enumerate(zip(a1['velocity'],a2['velocity'])) if j!=1)
            vs,vf=a1['velocity'][1],a2['velocity'][1]
            assert vs[0]==vf[0]==0 and 0<vs[1]/vf[1]<1
            z,y=decoded[slow],decoded[k];s0,s1,s6=features[slow]['d_m'];f0,f1,f6=features[k]['d_m']
            pairs[slow]=dict(fast=k,beam=[s[:48]!=v[:48] for s,v in zip(z,y)],other=[s[48:]!=v[48:] for s,v in zip(z,y)],
                frame=[s!=v for s,v in zip(z,y)],query=[s!=v for s,v in zip(queries[slow],queries[k])],
                executed=[s!=v for s,v in zip(commands[slow],commands[k])],
                query_delta=[abs(s-v) for s,v in zip(queries[slow][-1],queries[k][-1])],
                early_valid=all(m<6 for m in [s0,s1,f0,f1]),late_valid=s6<6 and f6<6,
                early_delta=((f0-f1)-(s0-s1))/.2,late_delta=s6-f6)
        if n.endswith('_M'):
            orig=n[:-1]+'O:'+'NRL'['NLR'.index(h)]
            first=cards[orig.split(':')[0]];mirror=cards[n]
            assert first['layout']==mirror['layout'] and first['pose']==mirror['pose']
            for v,w in zip(first['origin']+[first['goal']],mirror['origin']+[mirror['goal']]):
                assert abs(v[0]-w[0])<=1e-12 and abs(v[1]+w[1]-2*first['pose'][1])<=1e-12
            assert all(u[0]==v[0] and u[1]==-v[1] for u,v in zip(first['velocity'],mirror['velocity']))
            p,q=features[orig],features[k];f=rows[orig]['direction'];m=rows[k]['direction']
            mirrors[orig]=dict(other=k,side_flip=p['side']*q['side']==-1,steer_flip=p['steer']*q['steer']==-1,
                equal=p['direction']*q['direction']==1,truth_equal=(f==m if None not in [f,m] else None))
    assert len(mirrors)==len(pairs)==96
    floors={}
    for mode,ids in uniques.items():
        floors[mode]={}
        for name in (['rear'] if mode=='one_action' else ['speed','rear','full','direction']):
            labs=defaultdict(dict);worst=0
            for k,v in rows.items():
                if v[name]!=None:labs[features[k]['group'][mode]][k]=v[name]
            bad={}
            for group,values in labs.items():
                counts=Counter(values.values())
                worst+=sum(counts.values())-counts.most_common(1)[0][1]
                if len(counts)>1:bad[group]=values
            floors[mode][name]=dict(classes=len(labs),errors=worst,n=sum(len(r) for r in labs.values()),conflicts=len(bad),
                                    involved=sum(len(r) for r in bad.values()),members=bad)
    equal(dict(rows=rows,pairs=pairs,mirrors=mirrors,floors=floors),load(O/'CASES.json'))
    stats={}
    for t,v in tags.items():
        labels=Counter(rows[k]['direction'] for k in v)
        stats[t]=dict(n=len(v),positive=labels[1],negative=labels[-1],zero=labels[0],
          correct=sum(rows[k]['direction']*features[k]['direction']==1 for k in v),steer=sum(rows[k]['direction']*features[k]['steer']==1 for k in v))
    equal(stats,s['direction']);counts={}
    for k,p in pairs.items():
        h=k[-3]+k[-1]
        if h not in counts:counts[h]={j:[0]*7 for j in ['beam','other','frame','query','executed']}
        for j in ['beam','other','frame','query','executed']:
            for i,flag in enumerate(p[j]):counts[h][j][i]+=int(flag)
        for j in ('early','late'):
            u=counts[h].setdefault(j,dict(valid=0,correct=0,tie=0))
            u['valid']+=p[j+'_valid'];u['correct']+=int(p[j+'_valid'] and p[j+'_delta']>0);u['tie']+=int(p[j+'_delta']==0)
        assert decoded[k][:2]==decoded[k[:-1]+'N'][:2] and decoded[p['fast']][:2]==decoded[p['fast'][:-1]+'N'][:2]
    equal(counts,s['performance'])
    both=Counter(k.split('_')[0] for k,p in pairs.items() if k.endswith(':L') and p['early_valid'] and p['early_delta']>0)
    dual=sum(n==2 for n in both.values());assert dual==s['dual']
    gates=dict(history=all(floors['prefix'][n]['conflicts']==0 for n in ['rear','direction']),order=dual==16,
               direction=all(stats[k]['correct']==stats[k]['n'] for k in ['TP','FN','TN']))
    equal(gates,s['gates'])
    assert len(rows)==192 and sum(len(z) for z in decoded.values())==s['frames']==1344
    assert all(s[k]==v for k,v in BASE.items()) and sha(O/'RESULT.json')==load(O/'AUDIT_START.json')['result']
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECONSTRUCTION',reg=sha(O/'REGISTRATION.json'),result=sha(O/'RESULT.json'),
        cases=sha(O/'CASES.json'),signals=sha(O/'SIGNALS.json'),start=sha(O/'AUDIT_START.json'),
        numeric_checks=len(errors),max_numeric=max(errors),exact_checks=exact,packet_error=ref,clock_error=ts,
        dual=dual,gates=gates,counts=counts,direction=stats,slow_fast=len(pairs),mirrors=len(mirrors),
        floors={m:{n:[v['conflicts'],v['errors']] for n,v in group.items()} for m,group in floors.items()},
        resources=g.stats(),**x.identity(),**BASE))
    print('PASS',len(errors),max(errors),exact,gates)
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        assert not (O/'AUDIT_START.json').exists() and not any(O.glob('*FAIL*'))
        try:compute(x.Guard())
        except BaseException:
            x.write(O/f'AUDIT_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**BASE));raise
