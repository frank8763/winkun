"""T1149 second process. Scalar beam, pose, contact and timing reconstruction."""
import json,math,cmath,struct,hashlib,gzip
from collections import Counter
from t1149_io import x,O,H,S,BASE,REG,get,retired,check,run
def h(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def f32(a):return struct.unpack('f',struct.pack('f',a))[0]
BEAMS=[cmath.rect(1.,f32((i/47.-.5)*1.5*math.pi)) for i in range(48)]
def line(data):
    # Pairwise differences give the least-squares slope without centering.
    a=sum((u[0]-v[0])*(u[1]-v[1]) for i,u in enumerate(data) for v in data[:i])
    b=sum((u[0]-v[0])**2 for i,u in enumerate(data) for v in data[:i])
    drift=a/b
    pos=sum(z-s*drift for s,z in data)/len(data)
    return [pos.real,pos.imag,drift.real,drift.imag]
def measure(p):
    assert len(p)==6 and all(len(a)==51 for a in p)
    raw=[];aligned=[];indices=set();signs=set()
    heading=1+0j;origin=0j
    for k in range(5,-1,-1):
        if k<5:
            nxt=heading;heading*=cmath.rect(1,-(p[k][50]+p[k+1][50])/5)
            origin-=(nxt*complex(*p[k+1][48:50])+heading*complex(*p[k][48:50]))/10
        for side,ids in [(-1,range(24)),(1,range(24,48))]:
            rays=[6*p[k][i]*BEAMS[i] for i in ids if 0<p[k][i]<.25]
            if len(rays)<2:continue
            a,b=rays[0],rays[-1];ch=b-a;w=abs(ch)
            if w<=.000001 or w>.44001:continue
            mid=(a+b)/2;off=1j*ch*math.sqrt(max(0,.0484-w*w/4))/w
            z=.48+(mid+off if abs(mid+off)>abs(mid-off) else mid-off)
            if z.real>=.15:continue
            indices.add(k);signs.add(side)
            raw.append(((k-5)/5,z));aligned.append(((k-5)/5,origin+heading*z))
    fit=None
    if len(raw)>1 and len(signs)==1 and len(indices)==len(raw):fit=line(raw)+line(aligned)
    return dict(ego=[p[5][48],p[5][49],2*p[5][50]],fit=fit,count=len(indices),lag=5-max(indices) if indices else None)
def packet_check(reg,g):
    vis={};count=0;clk=0.;lengths={}
    for en,path in reg['paths'].items():
        check(g);past=[]
        with (x.ROOT/path/'decisions.jsonl').open('rb') as stream:
            for b in stream:
                q=json.loads(b);f=q['frame'];index=len(past);count+=1
                assert f['step']==index*100 and q['k']==index
                clk=max(clk,abs(f['time']-index/5))
                past.append(f['packet']);cmd=q['command']
                if index<5:continue
                hist=past[index-5:index+1];a=h(hist);b=h(cmd['a'])
                assert a==q['observation_hash'] and b==q['action_hash']
                if index!=5 or en.endswith('B0'):assert cmd=={'a':q['query'],'source':'frozen'}
                else:assert cmd['key'][2]==int(en[-1])
                reduced=[[v[i] for i in (*range(48),53,54,55)] for v in hist]
                vis[f'{en}:{index}']=dict(obs=a,action=b,**measure(reduced))
        lengths[en]=len(past)
    assert count==5454 and len(vis)==2214 and clk<1e-10
    return vis,lengths,count,clk

def pose(q):
    w,a,b,c=q[3:7]
    f=complex(1-2*(b*b+c*c),2*(w*c+a*b))
    assert abs(f)>.5
    return complex(*q[:2]),f/abs(f)
def gap(z):
    # Point to clamped body and filled wheel rectangles in quadrant I.
    u,v=abs(z.real),abs(z.imag)
    body=abs(complex(u-min(u,.43),v-min(v,.27)))
    wheel=abs(complex(u-min(.42,max(.18,u)),v-min(v,.305)))
    return min(body,wheel)-.22
def compute(v,car,card,t,n):
    ref,axis=car[t]
    initial=complex(*card['origin'][1])
    dp=complex(*card['velocity'][1])/500
    w=v['ego'][2];vel=complex(*v['ego'][:2])
    pars=v['fit']
    if pars:
        a=complex(*pars[:2]);d=complex(*pars[2:4])/500
        b=complex(*pars[4:6]);e=complex(*pars[6:8])/500
    result={tag:([0,0,0.] if pars or tag in 'PJ' else None) for tag in 'ABPVJ'}
    for step in range(1,301):
        true=(initial+(t+step)*dp-ref)/axis
        if pars:person=b+step*e
        for ispre in [1,0]:
            delta=step-ispre;time=delta/500
            turn=cmath.rect(1,w*time);displace=time*vel
            vals={'P':(true-displace)/turn}
            if pars:
                # Express the direct relative forecast in the predicted world before changing frames.
                absp=(a+step*d)*cmath.rect(1,w*step/500)+vel*(step/500)
                vals['A']=(absp-displace)/turn
                vals['B']=(person-displace)/turn
            if step<=n:
                where,heading=car[t+delta]
                vals['J']=(initial+(t+step)*dp-where)/heading
                if pars:vals['V']=(person*axis+ref-where)/heading
            for tag,pt in vals.items():
                d0=gap(pt);z=result[tag]
                if ispre:
                    if not z[0] and d0<=0:z[0]=step
                    if step==n:z[2]=1000*d0
                elif not z[1] and d0<.05:z[1]=step
    return result

def rebuild(g,reg,vis,lengths):
    ledger=x.read(H/'CASES.json');cards=x.read(S/'REGISTRATION.json')['cards']
    families=x.read(S/'split_manifest.json')['TRAIN']
    clock=0.;count=0;cases={}
    for name,path in sorted(reg['paths'].items()):
        check(g)
        sid=name.rsplit('-',1)[0];card=cards[sid];fam=card['layout']
        assert card['split']=='TRAIN' and fam in families and card['radius'][1]==.22
        assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest(),16)%100<60
        car=[None];first=[None,None];who=None
        with gzip.open(x.ROOT/path/'ticks.jsonl.gz','rt') as f:
            for z in f:
                u=json.loads(z);j=len(car);assert u['step']==j and not who
                clock=max(clock,abs(u['time']-j/500))
                car.append(pose(u['qpos']))
                for l in [0,1]:
                    val=0. if f'real_circle_obs_{l}' in u['contact'] else u['surface'][l]
                    assert val==u['gap'][l]
                    if val<.05 and first[l] is None:first[l]=j
                if u['flags'][0]:
                    assert u['status']=='collision'
                    who={'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[u['contact'][0]]
                    assert len(u['contact'])==1
                elif j==900:assert u['status']=='timeout'
                else:assert u['status']=='running'
        count+=j
        assert (who or j==900) and lengths[name]==1+(j-1)//100
        passed=not who and first==[None,None]
        assert [who or 'timeout',passed,j]==ledger['episodes'][name]
        for k in range(5,lengths[name]):
            t=100*k;end=min(t+300,j);n=end-t;key=f'{name}:{k}';old=ledger['windows'][key]
            label=who if who and end==j else 'censored' if n<300 else 'full'
            codes=[]
            for idx in first:
                value=-2 if n<300 else 0
                if idx and idx<=end:value=idx-t if idx>t else -1
                codes.append(value)
            assert old['obs']==vis[key]['obs'] and old['action']==vis[key]['action']
            assert codes==old['first'] and n==sum(a[0] for a in old['parts'])
            assert old['cause']==(who if end==j else None) and (n==300)==old['brier']
            table=compute(vis[key],car,card,t,n)
            row=dict(label=label,n=n,first=codes,pass50=passed,pred=table)
            if label=='rear' and table['B'] is not None:
                b,p,v,z=[table[q][2] for q in 'BPVJ']
                row['parts_mm']=[b-p,p-z,z,b-v,v-z]
                assert abs(math.fsum(row['parts_mm'][:3])-b)<1e-4 and abs(math.fsum(row['parts_mm'][2:])-b)<1e-4
            cases[key]=row
    assert count==530869 and clock<1e-10 and set(vis)==set(cases)
    return cases,count,clock

def stats(rows,signals):
    groups={};late=sorted(k for k,z in rows.items() if z['label']=='rear' and z['n'] in [299,300])
    seen={z[:-5] for z in late}
    for label in ['rear','tail','late299','late300','full','sibling_full']:
        groups[label]={}
        for arm in 'ABPVJ':
            groups[label][arm]=dict(n=0,missing=0,alarm=0)
            if 'full' not in label:groups[label][arm].update(timely=0,within1=0,timely1=0,late=0)
    first={'front':Counter(),'rear':Counter()};br={k+t:[0]*3 for k in 'AB' for t in ['hit','clear']}
    for k,z in rows.items():
        n=z['n'];targets=[];lab=z['label']
        if lab in ('rear','full'):targets.append(lab)
        if k in late:targets.extend(['tail','late'+str(n)])
        if lab=='full' and k.endswith(':6') and k[:-5] in seen:targets.append('sibling_full')
        for role,val in zip(['front','rear'],z['first']):
            state={-1:'prior',0:'clear',-2:'competing' if lab in ('front','rear') else 'unknown'}.get(val,'hit')
            first[role][state]+=1
            if role=='rear' and val>=0:
                for tag in 'AB':
                    cell=br[tag+state];cell[0]+=1
                    if z['pred'][tag] is None:cell[1]+=1
                    else:
                        w=z['pred'][tag][1]
                        if w and (not val or w<=val):cell[2]+=1
        for target in targets:
            for variant,score in z['pred'].items():
                d=groups[target][variant];d['n']+=1
                if score is None:d['missing']+=1;continue
                step=score[0]
                if not step:continue
                d['alarm']+=1
                if lab=='rear':
                    diff=step-n
                    d['late' if diff>0 else 'timely']+=1
                    if diff in (-1,0,1):d['within1']+=1
                    if diff in (-1,0):d['timely1']+=1
    b=groups['tail']['B'];a=groups['tail']['A'];neg=groups['full']
    passed=(len(late)>0 and b['timely1']>a['timely1'] and b['timely1']==len(late) and
            not neg['B']['missing'] and neg['B']['alarm']<=neg['A']['alarm'])
    return dict(labels=dict(Counter(r['label'] for r in rows.values())),tail=late,groups=groups,first=first,breach=br,
        pass50=len({k[:-2] for k,r in rows.items() if r['pass50']}),gate=passed,
        visible=dict(Counter(str(v['count']) for v in signals.values())),unavailable=len([1 for v in signals.values() if not v['fit']]))

def compare(a,b,tol):
    if isinstance(a,dict):
        assert set(a)==set(b)
        return max((compare(v,b[k],tol) for k,v in a.items()),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b)
        return max((compare(u,v,tol) for u,v in zip(a,b)),default=0.)
    if isinstance(a,float):
        assert isinstance(b,float) and math.isfinite(a) and abs(a-b)<=tol,(a,b)
        return abs(a-b)
    assert type(a)==type(b) and a==b,(a,b)
    return 0.
def audit(g,stack):
    assert {p.stem for p in O.iterdir()}=={'REGISTRATION','START','VISIBLE','CASES','RESULT'}
    end=retired(get('START'))
    pins={k:x.sha(O/(k.upper()+'.json')) for k in ('visible','cases','result')}
    x.write(O/'AUDIT_START.json',dict(primary_retired=end,reg=x.sha(REG),**pins,**BASE,**x.identity()))
    for z,val in [(-.3+.525j,0.),(.3-.575j,.05),(.49j,0.),(1+0j,.35)]:assert abs(gap(z)-val)<1e-12
    assert measure([[0.]*51 for _ in range(6)])['fit'] is None
    assert math.dist(line([(-.2,1+1j),(0,2+1j)]),[2.,1.,5.,0.])<1e-12
    assert abs(pose([0,0,0,math.sqrt(.5),0,0,math.sqrt(.5)])[1]-1j)<1e-12
    reg=get('REGISTRATION')
    visible,lengths,nf,clk=packet_check(reg,g)
    own=h(visible)
    rows,total,tau=rebuild(g,reg,visible,lengths)
    summary=stats(rows,visible);check(g)
    for k,s in pins.items():assert x.sha(O/(k.upper()+'.json'))==s
    ref=get('RESULT')
    assert retired(ref)==end and ref['reg']==x.sha(REG) and ref['start']==x.sha(O/'START.json')
    assert pins['visible']==ref['visible'] and pins['cases']==ref['cases']
    assert nf==ref['frames'] and total==ref['steps'] and ref['clock_error']<=1e-10
    err=compare(visible,get('VISIBLE'),1e-7);mm=compare(rows,get('CASES'),1e-4)
    assert x.dumps(summary)==x.dumps(ref['summary'])
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',reg=x.sha(REG),start=x.sha(O/'AUDIT_START.json'),
        **pins,summary=summary,own_visible=own,frames=nf,steps=total,fixtures=7,clock_error=max(clk,tau),case_error_mm=mm,
        visible_error=err,full_comparison=True,resources=g.stats(),**BASE,**x.identity()))
    print('audit PASS',summary['gate'],err,mm,x.sha(O/'INDEPENDENT.json'))
if __name__=='__main__':run(audit)
