from t971_report import read,arms,np,Counter,raw as original,R
raw=R/'t972_finite'
def inspect_heads(rows,hits):
    pred=read(raw/'predict/RESULT.json')
    assert pred==read(raw/'review/RESULT.json')
    if pred['fits']==0:return pred
    hit={(v['key'],v['arm']) for v in hits}
    names=[v['key'] for v in rows]
    assert names==pred['keys']
    y=np.array([[0. if (v['key'],a) in hit else max(0.,min(.25,v['min_m'][i])) for i,a in enumerate(arms)] for v in rows])
    assert np.array_equal(y,pred['truth'])
    safe=y>=.05
    assert np.array_equal(safe,[r['safe'] for r in rows])
    report={};keep={}
    for name,calibration in pred['calibration'].items():
        orig=np.vstack([calibration['pred'],pred['details'][name+'_raw']['pred']])
        # Recompute calibration one geometry at a time and include both safe and unsafe arms.
        scores=[max([0.]+[orig[i,j]-y[i,j] for i in (k,k+1) for j in range(4)]) for k in range(128,192,2)]
        q=float(sorted(scores)[29])
        assert q==calibration['q_m']
        def limiting(begin,end):
            u=max(orig[i,j] for i in range(begin,end) for j in range(4) if not safe[i,j])
            where=[[names[i],arms[j],float(y[i,j])] for i in range(begin,end) for j in range(4) if not safe[i,j] and orig[i,j]==u]
            possible=[i for i in range(begin,end) if any(safe[i,j] and orig[i,j]>=.05 and orig[i,j]>u for j in range(4))]
            return dict(max_unsafe=float(u),binding=where,upper=len(possible),by_category=dict(Counter(rows[i]['category'] for i in possible)),
                by_layout=dict(Counter(rows[i]['layout'] for i in possible)),keys=[names[i] for i in possible])
        lim=limiting(192,256)
        z=orig[192:]-q
        assert np.array_equal(z,pred['details'][name]['pred'])
        accepted=z>=.05;ok=safe[192:]
        released=np.any(accepted&ok,axis=1)
        keep[name]=set(np.array(names[192:])[released].tolist())
        forbidden=np.argwhere(accepted&~ok)
        bad=[[names[192+i],arms[j],float(y[192+i,j]),float(z[i,j])] for i,j in forbidden]
        assert len(bad)==pred['metrics'][name]['miss']
        assert len(keep[name])==pred['metrics'][name]['retained']
        if not bad:assert keep[name]<=set(lim['keys'])
        per_row=[]
        for k in range(192,256):
            r=rows[k]
            per_row.append(dict(key=names[k],layout=r['layout'],category=r['category'],kept=bool(released[k-192]),
                best_safe=max((float(orig[k,j]) for j in range(4) if safe[k,j]),default=None),
                worst_unsafe=max((float(orig[k,j]) for j in range(4) if not safe[k,j]),default=None),
                mistakes=int((accepted[k-192]&~ok[k-192]).sum())))
        report[name]=dict(fit=limiting(0,128),test=lim,raw_cutoff_m=.05+q,calibration_leaders=calibration['at_cut'],
            forecast_errors=bad,rows=per_row,kept=sorted(keep[name]),above_unsafe_rejected=sorted(set(lim['keys'])-keep[name]))
    a,b=keep['ordered_mse'],keep['ordered_rank']
    assert sorted(b-a)==pred['added'] and sorted(a-b)==pred['lost']
    paired=[]
    for k in range(192,256,2):
        ii=set(names[k:k+2])
        paired.append(dict(pair=names[k][:4],layout=rows[k]['layout'],feasible=int(ok[k-192:k-190].any(1).sum()),
           mse=len(ii&a),rank=len(ii&b),added=sorted(ii&(b-a)),lost=sorted(ii&(a-b))))
    assert [[r['feasible'],r['mse'],r['rank']] for r in paired]==pred['counts']
    return dict(passed=pred['passed'],gate=pred['gate'],heads=report,pairs=paired,added=sorted(b-a),lost=sorted(a-b),
        gpu=read(raw/'predict/GPU.json'))

