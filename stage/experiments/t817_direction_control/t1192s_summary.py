"""Compare both sets of sealed arm and pair records and reconstruct every gate."""
from t1192s_io import *
from t1165_compare import match
import math
KEY='T1097-F0035-V0:0:23'
def s(x):return int(x>1e-10)-int(x< -1e-10)
def metric(xs,cold):
    if not xs:return None
    if cold:return dict(mae=math.fsum(map(abs,xs))/len(xs),rmse=math.sqrt(math.fsum(x*x for x in xs)/len(xs)))
    return dict(mae=float(np.abs(xs).mean()),rmse=float(np.sqrt(np.square(xs).mean())))
def motion(records,cold):
    result={}
    for tag in ('H','E','M','N','late','C'):
        seq=[v['motion'][tag] for v in records if v['motion'][tag] is not None]
        before=metric([v[1] for v in seq],cold);after=metric([v[3] for v in seq],cold)
        result[tag]=dict(n=len(seq),missing=len(records)-len(seq),steps=sum(x[0] for x in seq),
            before=before,after=after,aligned=sum(s(a)*s(b)>0 for _,a,b,c in seq),
            reduced=sum(s(abs(a)-abs(c))>0 for _,a,b,c in seq),increased=sum(s(abs(a)-abs(c))<0 for _,a,b,c in seq),
            passes=bool(seq) and all(after[k]<before[k] for k in ('mae','rmse')))
    return result
def summary(f,groups,threshold,cold):
    arms,pairs=f['arms'],f['pairs'];keys=sorted(pairs)
    tab={k:r['values'] for k,r in pairs.items()}
    steer=[k for k in keys if k.endswith(('01','23'))]
    assert steer==sorted(groups['all'])
    assert sorted([n for k in steer for n in pairs[k]['arms']])==sorted(arms)
    def ok(k,j):return s(tab[k][0])*s(tab[k][j])>0
    def change(ks,j):
        fixed=[k for k in ks if not ok(k,j-1) and ok(k,j)]
        lost=[k for k in ks if ok(k,j-1) and not ok(k,j)]
        wrong=[k for k in ks if not ok(k,j)]
        return dict(n=len(ks),prior=sum(ok(k,j-1) for k in ks),correct=len(ks)-len(wrong),
            ties=sum(s(tab[k][j])==0 for k in ks),fixed=fixed,lost=lost,wrong=wrong)
    def progress(ks,i,j):
        def one(a):
            truth=[sum(tab[k][z] for z in i) for k in ks]
            test=[sum(tab[k][z+a] for z in j) for k in ks]
            return dict(n=len(ks),correct=sum(s(u)*s(v)>0 for u,v in zip(truth,test)),
                        **metric([v-u for u,v in zip(truth,test)],cold))
        return dict(before=one(0),after=one(2))
    bygroup={}
    for name,ks in groups.items():
        subset=sorted(ks);ns=sorted(n for k in subset for n in pairs[k]['arms'])
        assert len(ns)==len(set(ns))
        bygroup[name]=dict(main=change(subset,2),ten=change(subset,4),
            excluded=[k for k in subset if tab[k][17]<=1e-10],
            protected=[k for k in subset if tab[k][16]>1e-10],
            motion_pairs=motion([pairs[k] for k in subset],cold),
            motion_arms=motion([arms[n] for n in ns],cold),
            first=progress(subset,[5],[7]),continuation=progress(subset,[6],[8]),progress=progress(subset,[5,6],[7,8]))
    assert bygroup['correct']['main']['prior']==238 and bygroup['current_wrong']['main']['prior']==0
    assert bygroup['all']['main']['prior']==238 and KEY in groups['focus_persistent']
    classes=dict(all=keys,steer=steer,drive=[k for k in keys if k.endswith(('02','13'))],
                 diagonal=[k for k in keys if k.endswith(('03','12'))])
    assert [len(v) for v in classes.values()]==[858,286,286,286]
    methods={};gates={}
    prog=bygroup['all']['progress']['after'];cont=bygroup['all']['continuation']['after']
    for j,label in [(2,'main'),(4,'ten')]:
        counts={n:change(ks,j) for n,ks in classes.items()}
        changes={};true=[];false=[]
        for k in steer:
            if not k.endswith('01'):continue
            h=k[:-2]+'23'
            changes[k[:-3]]=[tab[h][i]-tab[k][i] for i in [0,j-1,j]]
            if s(tab[k][0])!=s(tab[h][0]):true.append([k,h,ok(k,j) and ok(h,j)])
            elif s(tab[k][j])*s(tab[h][j])<0:false.append(k)
        assert len(changes)==143 and len(true)==23
        speed={}
        for v in ('V1','V2'):
            for m in [False,True]:
                rows=[]
                for k in keys:
                    if '-'+v+':' not in k:continue
                    h=k.replace('-'+v+':','-V0:')
                    if (s(tab[k][0])!=s(tab[h][0]))==m:rows.append(ok(k,j) and ok(h,j))
                speed[v+('_flip' if m else '_same')]=[sum(rows),len(rows)]
        methods[label]=dict(counts=counts,interaction=changes,true=true,false=false,speed=speed,
              flip_correct=sum(row[2] for row in true),interaction_sign=sum(s(a)*s(c)>0 for a,b,c in changes.values()))
        gate={name:counts[name]['correct']>=v for name,v in zip(classes,([816,272,284,283] if j==2 else [816,272,285,285]))}
        gate.update(flips=all(row[2] for row in true),no_spurious=not false,speed=all(0<i==n for i,n in speed.values()),
             progress_direction=prog['correct']>252,continuation_direction=cont['correct']>218,
             progress_error=all(prog[p]<threshold['progress'][p] for p in ['mae','rmse']),
             continuation_error=all(cont[p]<threshold['C'][p] for p in ['mae','rmse']))
        if j==2:
            assert counts['all']['prior']==801
            gate.update({name:not bygroup[name]['main']['wrong'] for name in ['focus','focus_persistent','correct','prior_correct']})
            gate['F0035']=ok(KEY,2)
        gates[label]=gate
    gates['motion']={k+'_'+t:bygroup['all'][k][t]['passes'] for k in ('motion_pairs','motion_arms') for t in ('H','E','late','C')}
    return dict(groups=bygroup,methods=methods,gates=gates,passes_local_checks=all(all(g.values()) for g in gates.values()))
def compare(a,b):
    stat=dict(numeric=0,exact=0,max_error=0.)
    match(a,b,stat)
    return stat
def main():
    out=start('RESULT')
    roles=['COLD5','MAIN5','CHECK','INDEPENDENT','MAIN']
    sources={r:load(out/(r+'.json')) for r in roles}
    for i,r in enumerate(roles):
        nxt=(roles+['RESULT'])[i+1]
        assert sources[r]['wall_ns']<load(out/(nxt+'_START.json'))['wall_ns']
    for r,tag in [('INDEPENDENT','COLD5'),('MAIN','MAIN5')]:
        assert sources[r]['forecast']==sources['CHECK']['snapshot'][tag]==sha(out/(tag+'.json'))
    assert sources['INDEPENDENT']['read_main'] is False
    a,b=[sources[r]['findings'] for r in ('INDEPENDENT','MAIN')]
    stat=compare(a,b)
    g=load(B/'RESULT.json')['groups']
    assert [len(g[k]) for k in ('all','current_wrong','correct','focus','focus_persistent','lost','fixed','prior_correct')]==[286,48,238,19,9,29,20,247]
    for j in range(5):g['fold'+str(j)]=sorted(k for k in g['all'] if b['pairs'][k]['fold']==j)
    a79=load(R/'t1179_ego_score/RESULT.json')['groups']['progress']['6']
    x82=load(R/'t1182_visible_score/RESULT.json')
    a82=x82['groups']['progress']['6']
    c79=x82['transition']['C']['before'];c82=x82['transition']['C']['after']
    assert a82['correct']==252 and c82['correct']==218
    limit={tag:{k:min(x[k],y[k]) for k in ('mae','rmse')} for tag,x,y in [('progress',a79,a82),('C',c79,c82)]}
    one=summary(a,g,limit,True);two=summary(b,g,limit,False)
    agg=compare(one,two)
    finish(out,'RESULT','SUPPLEMENTAL_TRAIN_DIAGNOSTIC_ONLY',train_only=True,training_authorized=False,
       original_run='FAILED_NOT_REPAIRED',prior_labels_known=True,direction='UNRESOLVED',
       whole_run_50mm='NOT_PASSED',unseen_layouts='NOT_TESTED',development_decoded=0,
       comparison=stat,summary_check=agg,forecast_check=sources['CHECK']['comparison'],
       array_max=sources['CHECK']['array_max'],thresholds=limit,groups=g,stats=two,
       columns='y Q0 Q1 ten0 ten1 trueH trueC oldH oldC newH newC delta lower upper margin0 margin1 minMargin maxMargin'.split(),
       motion_columns=['steps','original_error_m','estimated_error_m','remaining_error_m'],
       evidence={r:sha(out/(r+'.json')) for r in roles})
if __name__=='__main__':main()
