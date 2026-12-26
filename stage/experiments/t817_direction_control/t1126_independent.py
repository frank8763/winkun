"""Independent replay of logged poses, identities, windows, support, and returns. No simulator, producer or learner."""
import math,statistics as stat,json,gzip,time,traceback,collections
import numpy as np
from pathlib import Path
import t1091_r1_exporter as x
O=x.RUNS/'t1126_prefix'
S=x.RUNS/'t1109_fork'
H=x.RUNS/'t1124_two'
C=x.RUNS/'t1125_shift'
def main(g):
    reg=x.read(O/'REGISTRATION.json')
    for rel,h in reg['pins'].items():
        g.check()
        assert x.sha(x.ROOT/rel)==h,rel
    raw=x.read(O/'CASES.json');stats=x.read(O/'RESULT.json')
    assert stats['case_sha']==x.sha(O/'CASES.json') and stats['reg_sha']==x.sha(O/'REGISTRATION.json')
    cards=x.read(H/'REGISTRATION.json')['cards']
    assert x.read(S/'REGISTRATION.json')['cards']==cards
    assert x.read(S/'zero/RESULT.json')['cards']==x.read(H/'verify/RESULT.json')['cards']
    assert list(sorted(cards))==reg['names']==sorted(raw)
    assert x.sha(S/'FIELD_UNIT_MAP.json')==x.sha(H/'FIELD_UNIT_MAP.json')
    old=x.read(H/'analysis/CASES.json');old_l=x.read(S/'analysis/CASES.json')
    actions=x.read(x.RUNS/'t1098_readout/preflight/support_contract.json')
    assert len(actions['train_actions'])==677 and actions['d_max']==stats['limit']==.0618029965255788
    maximum=0.;checks=ticks=frames=poses=certrows=certfiles=0
    def eq(a,b):
        nonlocal maximum,checks
        diff=abs(a-b);checks+=1;maximum=max(maximum,diff)
        assert diff<=1e-8,(a,b)
    def seq(u,v):
        assert len(u)==len(v)
        for p,q in zip(u,v):eq(p,q)
    def med(values):
        return [stat.median(col) for col in zip(*values)]
    def angle(q):
        w,i,j,k=q[3:7]
        return math.atan2(2*(i*j+k*w),w*w+i*i-j*j-k*k)
    def sign(v):return 0 if abs(v)<=1e-10 else (1 if v>0 else -1)
    records={};support={'H':[],'L':[]};archive={}
    for i,n in enumerate(sorted(cards)):
        g.check()
        c=cards[n];r=raw[n];z=records[n]={}
        assert c['split']==x.partition(c['layout'])=='TRAIN'
        for k,v in [('family','family'),('group','width'),('speed','speed'),('mirror','mirror')]:assert c[k]==r[v]
        z['orig']={0:'front',1:'rear',None:'timeout'}[old[n]['B0']['hit']]
        z['ok0']=old[n]['B0']['full50']
        assert r['natural']==z['orig'] and r['original_safe']==z['ok0']
        logs={};cmds={};clean=[];gaps={}
        for arm,path in [('H',H),('L',S)]:
            g.check()
            ep=path/'physical'/('slot%d'%(i%16))/(n+'-B0')
            with gzip.open(ep/'ticks.jsonl.gz','rb') as f:log=logs[arm]=[json.loads(line) for line in f]
            with (ep/'decisions.jsonl').open() as f:ds=cmds[arm]=[json.loads(line) for line in f]
            end=len(log);last=log[-1];ticks+=end;frames+=len(ds)
            assert ticks<=115200 and frames<=1152
            out=r[arm]
            assert out['steps']==end and out['frames']==len(ds) and len(ds)==(end+99)//100
            done=x.read(ep/'DONE.json')
            assert done['actor_sha']==reg['actor']==x.read(path/'REGISTRATION.json')['actor_sha']
            assert done['name']==n and done['b']==0 and done['steps']==end
            assert x.digest(ds[0]['frame'])==x.read(path/'zero/RESULT.json')['cards'][n]['initial']
            for j,d in enumerate(ds):
                g.check()
                is_fixed=j in ([1,2,3,4,5] if arm=='L' else [4,5])
                u=d['command']['a']
                assert d['k']==j and d['frame']['step']==100*j and d['command']['source']==('fixed' if is_fixed else 'frozen')
                if is_fixed:assert math.dist(u,[.76,-.90])<1e-7
                else:assert u==d['query']
                dist=[min(math.dist(a,b) for b in actions['train_actions']) for a in [u,d['query']]]
                seq(dist,out['distances'][j]);support[arm].append(dist)
            for j,y in enumerate(log,1):
                assert y['step']==j and abs(y['time']-j/500)<1e-9 and y['entered']==ds[(j-1)//100]['command']['a']
                assert len(y['terms'])==10 and abs(math.fsum(y['terms'])-y['reward'])<1e-10
                assert bool(y['flags'][0])==bool(y['contact']) and (j==end)==(y['status']!='running')
                if j<end:assert not y['contact']
            hit=bool(last['contact'])
            label=last['status']
            if hit:
                assert label=='collision' and len(last['contact'])==1
                who=int(last['contact'][0].split('_')[-1])
                label=['front','rear'][who]
                q=log[-2]['qpos'];yaw=angle(q)
                human=[a+b*end/500 for a,b in zip(c['origin'][who],c['velocity'][who])]
                projected=(human[0]-q[0])*math.cos(yaw)+(human[1]-q[1])*math.sin(yaw)
                assert (projected>0)==(who==0)
            assert label==out['outcome'] and label in ('front','rear','timeout')
            clean.append(end-int(hit))
            gaps[arm]=[[1000*(0. if f'real_circle_obs_{k}' in y['contact'] else y['surface'][k]) for k in (0,1)] for y in log]
            low=[min(col) for col in zip(*gaps[arm])]
            seq(low,out['min_mm'])
            assert out['first']==[next((j for j,y in enumerate(col,1) if y<50),None) for col in zip(*gaps[arm])]
            ok=not hit and end==1800 and label=='timeout' and min(low)>=50.
            assert ok==out['safe']
            if arm=='H':
                assert old[n]['H']['full50']==ok and old[n]['H']['steps']==end
                seq(old[n]['H']['mins'],low)
            else:
                assert old_l[n+'-B0']['safe']==ok and old_l[n+'-B0']['steps']==end and old_l[n+'-B0']['outcome']==label
                seq(old_l[n+'-B0']['mins'],low)
            z[arm]=dict(label=label,ok=ok,hit=hit)
            totals=[math.fsum(y['terms'][k] for y in log[100:]) for k in range(10)]
            seq(totals,out['terms101'])
            eq(math.fsum(y['reward'] for y in log[100:]),out['G101'])
            eq(out['G101'],done['rows'][0]['rtg'])
        a,b=logs['L'],logs['H']
        assert a[:100]==b[:100] and cmds['L'][0]==cmds['H'][0] and cmds['L'][1]['frame']==cmds['H'][1]['frame'] and cmds['L'][1]['query']==cmds['H'][1]['query']
        assert next(j for j,(p,q) in enumerate(zip(a,b),1) if p['entered']!=q['entered'])==101
        end=min(clean);poses+=end;assert end==r['common_pose_steps']
        series=[]
        for p,q in zip(a[:end],b[:end]):
            left,right=p['qpos'],q['qpos']
            phi=angle(right);dy=left[1]-right[1];dx=left[0]-right[0]
            polar=math.atan2(dy,dx)-phi;dist=math.hypot(dx,dy)*1000
            u,v=dist*math.cos(polar),dist*math.sin(polar)
            theta=math.degrees(math.remainder(angle(left)-phi,2*math.pi))
            series.append((u,v,theta,abs(v),abs(theta)))
        npz=O/(n+'.npz');archive[n]=x.sha(npz)
        with np.load(npz,allow_pickle=False) as arrays:
            for k,values in [('pose',series),('gap_L_mm',gaps['L'][:end]),('gap_H_mm',gaps['H'][:end])]:
                arr=arrays[k];assert arr.shape==np.shape(values)
                err=float(np.max(abs(arr-np.asarray(values))))
                eq(err,0)
        seq(series[399],r['at_400']);seq(series[599],r['at_600'])
        for label,start in [('early',750),('late',1275)]:
            w=r['windows'][label];idx=[j for j in range(start-1,start+75) if j<end]
            assert w['observed_steps']==len(idx) and w['complete']==(len(idx)==76)
            z[label]=dict(n=len(idx))
            if idx:
                z[label]['median']=med([series[j] for j in idx]);seq(w['median_pose'],z[label]['median'])
                for arm in 'LH':
                    z[label][arm]=[min(gaps[arm][j][k] for j in idx) for k in (0,1)]
                    seq(z[label][arm],w[arm+'_min_mm'])
        if z['orig']=='timeout':assert r['projection'] is None
        else:
            certfiles+=1;pr=r['projection']
            with np.load(C/(n+'.npz'),allow_pickle=False) as f:
                assert all(f['valid'])
                info={int(t):tuple(float(j*1000) for j in q) for t,q in zip(f['step'],f['bounds_m'])}
            common=[j for j in info if j<=end]
            assert pr['missing']==len(info)-len(common)
            certrows+=len(common)
            def verify_band(ticks,v):
                counts=[0]*6
                for t in ticks:
                    lo,hi,nlo,nhi=info[t];d=series[t-1][0]
                    outside=not lo<=d<=hi;inside=nlo<=d<=nhi
                    actual=min(gaps['L'][t-1])>=50
                    for i,flag in enumerate((outside,inside,not(outside or inside),actual,outside and actual,inside and not actual)):counts[i]+=flag
                assert v['n']==len(ticks) and counts==[v[k] for k in ('outside','inside','undecided','actual_safe','outside_but_actual_safe','inside_but_actual_unsafe')]
            verify_band(common,pr)
            for tag,step in [('early',750),('late',1275)]:
                ts=[j for j in common if step<=j<=step+75]
                if len(ts)<76:assert pr[tag] is None
                else:
                    verify_band(ts,pr[tag])
                    eq(min(series[j-1][0]-info[j][0] for j in ts),pr[tag]['rear_min_excess_mm'])
                    eq(min(info[j][1]-series[j-1][0] for j in ts),pr[tag]['front_min_spare_mm'])
            for j,k in enumerate(('rear','front')):
                witness=pr['witness'][k];st=witness['step']
                assert st==(max if j==0 else min)(info,key=lambda a:info[a][j])
                eq(info[st][j],witness['necessary_mm']);eq(info[st][j+2],witness['sufficient_mm'])
                assert witness['observed']==(st<=end)
                if st<=end:
                    seq(witness['pose'],series[st-1]);seq(witness['actual_gap_mm'],gaps['L'][st-1])
                    eq(witness['slack_mm'],(-1)**j*(series[st-1][0]-info[st][j]))
        common=min(len(a),len(b));val=r['returns']
        assert val['common_steps']==common-100 and val['extra_L_steps']==len(a)-len(b)
        for key,fr,to,prox in [('common',100,common,False),('tail',common,None,False),('common_proximity',100,common,True),('tail_proximity',common,None,True),('delta_G',100,None,False)]:
            f=lambda rows:math.fsum((p['terms'][6] if prox else p['reward']) for p in rows[fr:to])
            z[key]=f(a)-f(b);eq(val[key],z[key])
        z['minus_tail_proximity']=z['delta_G']-z['tail_proximity'];eq(z['minus_tail_proximity'],val['minus_tail_proximity'])
    assert (ticks,frames,poses,certfiles)==(stats['old_ticks'],stats['frames'],stats['common_pose_steps'],18)
    for arm in 'HL':
        p=stats['support'][arm];q=support[arm]
        assert p['n']==len(q);seq(p['max_dist'],[max(z) for z in zip(*q)])
        assert p['over']==[sum(d>stats['limit'] for d in col) for col in zip(*q)]
    def ismember(name,tag):
        c=cards[name];w=records[name]
        test={'all':True,'fast':c['speed']==1,'slow':c['speed']==0,'wide':c['group']=='wide','narrow':c['group']=='narrow',
              'rear':w['orig']=='rear','front':w['orig']=='front','timeout':w['orig']=='timeout','mirror0':c['mirror']==0,'mirror1':c['mirror']==1}
        if '_' in tag:return all(test[t] for t in tag.split('_'))
        return test[tag]
    for tag,bucket in stats['groups'].items():
        members=[v for n,v in records.items() if ismember(n,tag)]
        assert bucket['n']==len(members)
        both=[v for v in members if v['early']['n']==v['late']['n']==76]
        assert bucket['complete_both']==len(both)
        if both:
            diff=[v['late']['median'][0]-v['early']['median'][0] for v in both]
            seq([min(diff),stat.median(diff),max(diff)],bucket['longitudinal_change_mm'])
        keep=collections.Counter((v['L']['ok'],v['H']['ok']) for v in members)
        assert bucket['paired_safe']==[keep[i,j] for i,j in ((1,1),(1,0),(0,1),(0,0))]
        for a in 'HL':
            t=bucket[a]
            for k in ('timeout','arrival','offroad','front','rear'):assert t[k]==sum(v[a]['label']==k for v in members)
            assert t['safe']==sum(v[a]['ok'] for v in members)
            assert t['lost']==sum(v['ok0'] and not v[a]['ok'] for v in members)
            assert t['new_hit']==sum(v['orig']=='timeout' and v[a]['hit'] for v in members)
            assert t['rear_to_front']==sum(v['orig']=='rear' and v[a]['label']=='front' for v in members)
            assert t['rear_to_safe']==sum(v['orig']=='rear' and v[a]['ok'] for v in members)
            assert t['early_rear_late_front']==sum(v['early'][a][1]>=50 and v['late'][a][0]>=50 for v in both)
            if tag=='all':
                rejected=t['rear_to_front'] or not t['rear_to_safe'] or t['new_hit'] or t['lost'] or t['rear'] or t['offroad'] or any(stats['support'][a]['over'])
                assert t['gate']==('FAIL' if rejected else 'PASS')
        for label in ('early','late'):
            p=bucket['windows'][label];eligible=[w[label] for w in members if w[label]['n']==76]
            assert p['full']==len(eligible) and p['none']==sum(not v[label]['n'] for v in members)
            assert p['partial']==len(members)-p['full']-p['none']
            if eligible:
                seq(p['median_pose'],med([v['median'] for v in eligible]))
                for a in 'HL':assert p[a]==[sum(t[a][j]>=50 for t in eligible) for j in (0,1)]
    for key,b in stats['rankings'].items():
        for col,counts in b.items():
            tally=collections.Counter()
            for v in records.values():
                u=(int(v['L']['ok'])-int(v['H']['ok'])) if key=='safe' else (int(v['H']['hit'])-int(v['L']['hit']))
                if u:tally[sign(v[col])*u]+=1
            assert counts==[tally[1],tally[0],tally[-1]]
    assert len(stats['speed_pairs'])==16
    for prefix,z in stats['speed_pairs'].items():
        names=[prefix+'-V0',prefix+'-V1']
        row=[records[n] for n in names]
        slow,fast=[json.loads(json.dumps(cards[n])) for n in names]
        assert slow.pop('speed')==0 and fast.pop('speed')==1
        slowv,fastv=slow['velocity'].pop(1),fast['velocity'].pop(1)
        assert slow==fast and slowv[0]==fastv[0]==0 and abs(slowv[1])<abs(fastv[1]) and slowv[1]*fastv[1]>0
        A,B=[{a for a in 'HL' if z0[a]['ok']} for z0 in row]
        assert [A,B]==list(map(set,z['safe_sets'])) and z['unique_swap']==(len(A)==len(B)==1 and A!=B)
        assert z['G']=={1:'same',-1:'flip',0:'tie'}[sign(row[0]['delta_G'])*sign(row[1]['delta_G'])]
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECOMPUTATION',cases=len(records),old_ticks=ticks,frames=frames,common_pose_steps=poses,
        geometry_files=certfiles,common_geometry_steps=certrows,pose_archive_sha=archive,scalar_and_array_checks=checks,max_abs_error=maximum,
        prefix_equal_100=32,first_command_divergence=101,sha={k:x.sha(O/k) for k in ('RESULT.json','CASES.json','REGISTRATION.json')},
        resources=g.stats(),actor_gate='NO-GO',physics=0,static=0,**x.identity(),**x.BASE))
    print('verified',ticks,frames,poses,certrows,maximum)
if __name__=='__main__':
    with x.locked():
        try:
            x.write(O/'AUDIT_START.json',dict(**x.identity(),result=x.sha(O/'RESULT.json')))
            main(x.Guard())
        except BaseException:
            x.write(O/f'AUDIT_FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
