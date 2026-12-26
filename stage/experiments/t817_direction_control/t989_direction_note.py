"""Post hoc comparisons on fixed out-of-fold predictions. No learned rule or tuning."""
from statistics import mean,median
import fcntl,math
from t989_trial import s,src,R,OUT,read,write,t,fixed
from t988_target_recount import ROOT

def analyze():
    for f in (OUT,src.OUT,src.REPORT,R/'t989_report'):
        t.check_receipt(f/'LOCAL_READBACK.json')
    x=read(OUT/'estimate/RESULT.json')
    a=read(OUT/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and not a['passed'] and a['sha']==fixed.sha(OUT/'estimate/RESULT.json')
    rows=read(ROOT/'LABELS.json')['rows']
    raw=read(src.OUT/'score/RESULT.json')['rows']
    bykey={(v['key'],v['arm']):v for v in raw}
    assert len(rows)==len(x['order'])==190
    assert x['models'][2]=='clearance'
    gaps=[];predicted=[];grids={};keys=set()
    for j,r in enumerate(rows):
        k=r['key'];ax=r['axis'];side=r['side']
        assert x['order'][j]==[k,r['period'],side,ax]
        g=[z for z in r['gap']]
        assert g==[bykey[k,ax+'_'+b]['future_min'] for b in 'ab']
        p=x['raw_endpoints'][2][j]
        gaps+=g;predicted+=p
        if abs(r['delta_cost'])>=.01:keys.add(k)
        assert r['valid']
        assert abs(r['delta_cost']-(max(0.,1-g[0]/.1)-max(0.,1-g[1]/.1)))<1.e-13
        for n,model in enumerate(x['models']):
            vals=x['endpoints'][n][j]
            assert math.isclose(vals[0]-vals[1],x['prediction'][n+2][j],abs_tol=1e-14)
            if model in ('clearance','current','shuffle'):
                assert all(abs(v-max(0.,1-pred/.1))<1.e-13 for v,pred in zip(vals,x['raw_endpoints'][n][j]))
    for ax in ('drive','steer'):
        for side in ('front','rear','all'):
            ix=[i for i,v in enumerate(rows) if v['axis']==ax and (v['side']==side or side=='all')]
            tab={}
            for n,model in enumerate(x['models']):
                vals=[x['endpoints'][n][i] for i in ix]
                small=sum(p[0]<p[1]-1.e-12 for p in vals)
                large=sum(p[0]>p[1]+1.e-12 for p in vals)
                hits=[int(((p[0]<p[1])==(rows[j]['delta_cost']<0)) and abs(p[0]-p[1])>1.e-12)
                    for j,p in zip(ix,vals) if abs(rows[j]['delta_cost'])>=.01]
                summary=x['metrics'][model]['by'][side+'_'+ax if side!='all' else ax]
                assert sum(hits)==summary['direction']['correct'] and len(hits)==summary['direction']['n']
                tab[model]=dict(smaller_safer=small,larger_safer=large,tied=len(ix)-small-large,
                                 right=sum(hits),active=len(hits))
            labels=[rows[j] for j in ix]
            status=lambda r: (int(r['center']),sum(r['clear']))
            status_table=[[sum(status(r)==(v,u) for r in labels) for u in range(3)] for v in range(2)]
            grids[ax+'_'+side]=dict(predictions=tab,n=len(ix),by_center_and_number_safe=status_table,
                    flipped=sum(r['safe_switch'] for r in labels),median_abs_gap_change_mm=median(abs(r['delta_mm']) for r in labels))
    def describe(arr):
        return dict(min_mm=min(arr)*1000,max_mm=max(arr)*1000,median_mm=median(arr)*1000,mean_mm=mean(arr)*1000,
                 n=len(arr),zero=arr.count(0.),at_least_10cm=sum(z>=.1 for z in arr),below_5cm=sum(z<.05 for z in arr))
    assert len(gaps)==len(predicted)==380
    history=x['metrics']['history'];zero=x['metrics']['zero']
    return dict(analysis='post_hoc_fixed_predictions_only',physical_steps=0,optimizer_steps=0,
        original_clearance=describe(gaps),predicted_clearance=describe(predicted),active_roots=len(keys),
        drive_layout_concordance=sum(grids[ax]['predictions']['history'][k] for ax,k in [('drive_front','smaller_safer'),('drive_rear','larger_safer')]),
        groups=grids,risk_delta_rmse_change=history['rmse']/zero['rmse']-1,
        hashes=[fixed.sha(f) for f in (OUT/'estimate/RESULT.json',src.OUT/'score/RESULT.json',ROOT/'LABELS.json')])

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not s.cal.resource()['overlap'] and not (ROOT/'LOCAL_READBACK.json').exists()
        path=ROOT/'DIRECTION.json'
        assert not path.exists()
        a=analyze()
        write(path,a)
        print({k:v for k,v in a.items() if k not in ('groups','hashes')})
        for g,v in a['groups'].items():print(g,v['by_center_and_number_safe'],v['predictions']['history'])
