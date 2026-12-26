"""Separate counts using scalar classifications and resampling of whole paired layouts."""
import math,statistics
import numpy as np
from t1031_audit import guard
def classify(w):
    if w['outcome']=='collision':return 'R' if w['contact']==1 else 'F'
    if w['outcome']!='arrival':return 'T' if w['outcome']=='timeout' else 'B'
    return 'S' if min(w['gap'])>=.05 else 'M'
def check(q,rows,pred):
    s=[[classify(w) for w in r['arms']] for r in rows]
    assert len(s)==96 and all(len(v)==6 for v in s)
    for label,d in q['tables'].items():
        z=[v for i,v in enumerate(s) if dict(all=True,J=i<48,K=i>=48,ordinary=rows[i]['layout']=='ordinary',transition=rows[i]['layout']=='transition',
            stress=rows[i]['layout']=='stress',positive=rows[i]['side']==1,negative=rows[i]['side']==-1,
            policy_A=i%4<2,policy_B=i%4>=2,original_rear=v[0]=='R',original_clear=v[0]=='S',base_clear=v[1]=='S')[label]]
        assert d['n']==len(z)
        for name,codes in [('rear','R'),('front','F'),('safe','S'),('arrival','SM'),('short','M'),('timeout','T'),('boundary','B')]:
            assert d[name]==[sum(r[j] in codes for r in z) for j in range(6)]
    rng=np.random.default_rng(1030);pieces=[]
    for split in range(2):
        for kind,n in [('ordinary',6),('transition',6),('stress',12)]:
            families=[f for f in range(24*split,24*(split+1)) if rows[2*f]['layout']==kind]
            assert n==len(families)
            pieces.append(rng.choice(families,(10000,n),replace=True))
    ix=np.hstack(pieces)
    def ci(delta,valid,actual):
        guard()
        z=np.asarray(delta,dtype=float).reshape(48,2)
        mask=np.asarray(valid,dtype=bool).reshape(48,2)
        y=(z*mask).sum(1)[ix].sum(1);den=mask.sum(1)[ix].sum(1)
        assert actual['empty']==int((den==0).sum())
        if den.any():np.testing.assert_allclose(np.percentile(y[den>0]/den[den>0],[2.5,97.5]),actual['bounds'],rtol=0,atol=1e-10)
        else:assert actual['bounds']==[None,None]
    def ids(fn):return [k for k,v in enumerate(s) if fn(v)]
    for key,p in q['paired'].items():
        i,j=map(int,key.split('_'))
        for name,fn in [('gain',lambda v:v[i]!='S' and v[j]=='S'),('loss',lambda v:v[i]=='S' and v[j]!='S'),
             ('extra_front',lambda v:v[i]!='F' and v[j]=='F'),('extra_rear',lambda v:v[i]!='R' and v[j]=='R'),
             ('removed_front',lambda v:v[i]=='F' and v[j]!='F'),('removed_rear',lambda v:v[i]=='R' and v[j]!='R'),
             ('rear_to_clear',lambda v:v[i]=='R' and v[j]=='S'),('rear_to_front',lambda v:v[i]=='R' and v[j]=='F'),
             ('original_rear_gain',lambda v:v[0]=='R' and v[i]!='S' and v[j]=='S'),('original_rear_loss',lambda v:v[0]=='R' and v[i]=='S' and v[j]!='S')]:
            assert ids(fn)==p[name]
        for label,cm in q['flows'][key].items():
            tab=[[0]*6 for _ in range(6)]
            for v in s:
                if label=='original_rear' and v[0]!='R' or label=='base_clear' and v[1]!='S':continue
                tab['SMFRTB'.index(v[i])]['SMFRTB'.index(v[j])]+=1
            assert tab==cm
        for name,ch,sign in [('safe_ci','S',1),('front_ci','F',-1),('rear_ci','R',-1),('original_rear_ci','S',1)]:
            ci([sign*(int(v[j]==ch)-int(v[i]==ch)) for v in s],[name!='original_rear_ci' or v[0]=='R' for v in s],p[name])
    p=q['paired']['1_2']
    valid=bool(len(set(i//2 for i in ids(lambda v:v[0]=='R')))>=6 and p['original_rear_ci']['bounds'][0]>0 and p['safe_ci']['bounds'][0]>0 and 
          not p['extra_front'] and not p['extra_rear'] and not p['loss'] and p['delta_timeout']<=0 and p['delta_boundary']<=0)
    assert valid==q['physical_pass']==all(q['conditions'].values())
    for task,i in [('early',1),('late',3)]:
        v=q['risk'][task];errors={};pool=[r['i'] for r in pred if r[task] is not None]
        assert v['valid']==pool
        for name,d in v['metrics'].items():
            counts={k:[] for k in ['correct','tie','opposite','true_tie','false_move','original_rear','rear_clear_pred','rear_unsafe_release',
                'both_safe','kept','pred_both','false_both','unsafe_release','clear_found','clear_true']}
            joint={k:{'right':[],'wrong':[],'tie':[]} for k in ['gain','loss']}
            err=[0.]*96;dev=[]
            for packet in pred:
                t=packet['i'];w=s[t];choice=packet[task]
                x,y=choice[name] if choice else (0.,0.)
                if choice and name=='split':assert [x,y]==[min(vec) for vec in choice['people']]
                before=w[i]=='S';after=w[2]=='S';both=x>=.05 and y>=.05
                if before and after:
                    counts['both_safe'].append(t)
                    if both:counts['kept'].append(t)
                if both:
                    counts['pred_both'].append(t)
                    if not (before and after):counts['false_both'].append(t)
                if after:counts['clear_true'].append(t)
                if y>=.05:counts['clear_found' if after else 'unsafe_release'].append(t)
                if w[0]=='R':
                    counts['original_rear'].append(t)
                    if y>=.05:
                        counts['rear_clear_pred'].append(t)
                        if not after:counts['rear_unsafe_release'].append(t)
                z=rows[t]['arms'];actual=min(z[2]['gap'])-min(z[i]['gap']);estimate=y-x
                if choice:
                    err[t]=abs(actual-estimate)*1000;dev.append(err[t])
                if abs(actual)<=1e-9:
                    counts['true_tie'].append(t)
                    if abs(estimate)>1e-9:counts['false_move'].append(t)
                else:counts['tie' if abs(estimate)<=1e-9 else 'correct' if actual*estimate>0 else 'opposite'].append(t)
                if before!=after:
                    direction='gain' if after else 'loss'
                    joint[direction]['tie' if abs(estimate)<=1e-9 else 'right' if (estimate>0)==after else 'wrong'].append(t)
            for key,x in counts.items():assert x==d[key],(name,key)
            for key,u in joint.items():
                for z0,values in u.items():assert values==d[key][z0]
                cases=sum(u.values(),[])
                assert d[key]['n']==len(cases) and d[key]['families']==len(set(n//2 for n in cases))
            if dev:
                assert abs(statistics.mean(dev)-d['mae'])<1.e-8 and abs(math.sqrt(statistics.mean(x*x for x in dev))-d['rmse'])<1.e-8
            errors[name]=err
        for j,person in enumerate(['front','rear']):
            out=v['people'][person]
            values=[]
            for row in pred:
                if row[task] is None:continue
                t=row['i'];actual=rows[t]['arms'][2]['gap'][j]-rows[t]['arms'][i]['gap'][j]
                z=row[task]['people'];estimate=z[1][j]-z[0][j]
                values.append((actual,estimate))
            assert out['n']==sum(abs(x)>1.e-9 for x,y in values)
            assert out['right']==sum(abs(x)>1.e-9 and abs(y)>1.e-9 and x*y>0 for x,y in values)
            if values:assert abs(out['mae']-statistics.mean(abs(x-y) for x,y in values)*1000)<1.e-8
        ci(np.subtract(errors['direct'],errors['split']),[i in pool for i in range(96)],v['direct_minus_split_mae_mm'])
        model=v['metrics']['split']
        test=len(pool)>=.95*48 and all(model[k]['families']>=4 and len(model[k]['right'])>=.8*model[k]['n'] for k in ['gain','loss'])
        assert bool(test)==v['passed']
    m=q['mechanics'];valid=[r for r in rows[::2] if not any(r['clone']['hits']) and not any(rows[r['i']+1]['clone']['hits'])]
    assert m['valid_pairs']==len(valid)
    if valid:
        z=np.max([r['mechanical_max_mm'] for r in valid],axis=0)
        assert z.tolist()==m['max_mm'] and bool(len(valid)==48 and np.max(z)<=.1)==m['symmetric']
    for side in ('all','positive','negative'):
        selected=[r for r in rows if not any(r['clone']['hits']) and (side=='all' or (r['side']==1)==(side=='positive'))]
        for j,ref in enumerate(m['motion'][side],4):
            if selected:
                for k in range(3):
                    for l in range(2):
                        x=[r['arms'][j]['xy'][k][l]-r['arms'][1]['xy'][k][l] for r in selected]
                        y=[r['clone']['xy'][j][k][l]-r['clone']['xy'][3][k][l] for r in selected]
                        for field,values in [('auto',x),('rep',y),('feedback',[a-b for a,b in zip(x,y)])]:
                            assert math.isclose(statistics.median(values),ref[field]['q'][1][k][l],abs_tol=1e-9)
    for j,r in enumerate(m['mirror'],4):
        v=9-j
        for key,fn in [('front_pos_only',lambda a,b:a=='F' and b!='F'),('front_neg_only',lambda a,b:a!='F' and b=='F'),
                       ('both_front',lambda a,b:a=='F' and b=='F'),('both_clear',lambda a,b:a=='S' and b=='S')]:
            assert r[key]==[f for f in range(48) if fn(s[2*f][j],s[2*f+1][v])]
    return dict(state='PASS',pairs=48,arms=6,paired_contrasts=len(q['paired']),test_tasks=2,readouts=4,intervals=4*len(q['paired'])+2)
