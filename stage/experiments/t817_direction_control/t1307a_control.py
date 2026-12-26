"""T1307A: metadata only, no original scientific entry point imported or run."""
from t1178_control import *
from t1165_compare import match
P=D/'T1307A_GRAPH_RECEIPT.md'
F=R/'t1307_action_graph'
PRIOR='613cdb37f181c747c85cea56c94ab1ac349f0222610ba9b76ef733ca7f8102b0'
def freeze():
    assert sha(P)=='f19ba2193a541dfdadc1042dc5c983728a85af5f6fcfa0f297d7d67d1582f7b9' and len(list(F.iterdir()))==23
    assert sha(F/'REGISTRATION.json')=='8df2d2d15571e64630f4e612d81382dc61d1e8eaa601e3abc7e263ba4f4d6cd4'
    assert sha(F/'FAILURE_1798274142123806129.json')=='6390b930ba37b2ce8584246a60800cf47d4731c28ff4bf2dd1d07c14488a572e'
    assert sha(F/'RESULT_EXCEPTION.json')=='8c8fb6071c52bf7f155021d1116efe940292ca89c3f7f89753b903885e836b79'
    assert sha(F/'INDEPENDENT.json')=='29ae69c2bfcafda11f578947fe713dbdaeff48680c752767132f17836f237e48'
    assert sha(F/'MAIN.json')=='6e40174342791698aad0c0026b4023dd44187eef459ad91d2f31d0e29e88661b'
    reg=load(F/'REGISTRATION.json');pins=reg['pins'];assert len(pins)==6239
    ids=set(map(tuple,reg['retired']))
    for file in F.iterdir():
        pins[rel(file)]=sha(file);item=load(file)
        if 'pid' in item:ids.add((item['pid'],item['ticks']))
    assert len(ids)==2698 and not (F/'RESULT.json').exists()
    for t in ['t1261_order_compatibility/INDEPENDENT','t1248_tick_onset/MAIN_FORECAST','t1252_scan_clock/MAIN_FORECAST']:
        assert rel(R/(t+'.json')) in pins
    return pins,ids,reg['source']
def reconcile(cold):
    role='INDEPENDENT' if cold else 'MAIN';p='FORECAST' if cold else 'MAIN_FORECAST'
    a=load(F/(role+'.json'));assert a['seal']==sha(F/'SEAL.json')
    z=a['findings'];g=load(F/(p+'.json'))['graph']
    assert len(g['edges'])==len(z['rows'])==960 and g['edges'].keys()==z['rows'].keys()
    if cold:
        old=load(R/'t1261_order_compatibility/INDEPENDENT.json')['data']['registered']
    else:
        info=load(R/'t1248_tick_onset/MAIN_FORECAST.json')['records']
        pred=load(R/'t1252_scan_clock/MAIN_FORECAST.json')['registered']
    valid=[];full=[];right=[];short={};extra=[]
    for key,v in z['rows'].items():
        e=g['edges'][key];names=[e['left'],e['right']]
        if not v['original']:
            extra.append(key)
            for j,ref in enumerate(e['parents']):
                assert g['edges'][ref]['left']==e['base'] and g['edges'][ref]['right']==names[j]
            if v['flags']['official_direct']:assert z['rows'][v['anchor_key']]['flags']['official_aligned']
            continue
        lengths=[z['arms'][n]['steps']-100*v['k'] for n in names]
        if cold:
            t=old[key];assert t['names']==names and t['length']==lengths
            ok=t['valid'];ready=ok and t['complete']
        else:
            t=pred[key];assert t['names']==names
            ok=all(info[n]['valid'] for n in names)
            assert ok==t['valid']
            ready=ok and min(info[n]['T'] for n in names)==100 and min(lengths)>=100
            if ok:assert ready==(t['complete'] and min(lengths)>=100)
        assert ok==v['flags']['estimable']
        if not ok:continue
        valid.append(key)
        if not ready:
            short[key]=lengths;continue
        full.append(key)
        if v['flags']['Q_right']:right.append(key)
        if cold:assert v['flags']['Q_right']==t['P']['right']
    assert [len(v) for v in [valid,full,right,short,extra]]==[406,404,397,2,512]
    return dict(valid=sorted(valid),full=sorted(full),right=sorted(right),short=short,extra=sorted(extra))
def check(x,y,limit):
    stats=dict(exact=0,numeric=0,max_error=0.)
    match(x,y,stats);assert stats['max_error']<=limit
    return stats
def work(role):
    out=start(role)
    if role in ('AUDIT','PRIMARY'):
        if role=='PRIMARY':assert load(out/'AUDIT.json')['wall_ns']<load(out/'PRIMARY_START.json')['wall_ns']
        finish(out,role,'READBACK_ONLY',audit=reconcile(role=='AUDIT'))
    else:
        assert role=='RESULT'
        m,n=[load(out/(v+'.json'))['audit'] for v in ('AUDIT','PRIMARY')]
        assert m==n
        a,b=[load(F/(k+'.json'))['findings'] for k in ('INDEPENDENT','MAIN')]
        stat=check(a,b,1.e-9);geo=check(a['geometry'],b['geometry'],1.e-12)
        seal=load(F/'SEAL.json');verify(seal['files'])
        assert seal['n']==960 and not seal['labels_read']
        summary=b['summary'];r=summary['registered']
        assert r['n']==448 and r['estimable']==len(m['valid']) and r['official_line']==32
        assert [r[k] for k in ['safer_right','safer_left','gain_estimable','protect_estimable','conflict_est','ordered_est']]==[10,5,9,4,46,58]
        assert summary['k6']['n']==416 and not summary['k6']['official_line']
        assert summary['extra']['n']==512 and b['witness']==bool(summary['extra']['official_direct'])
        finish(out,role,'METADATA_RECONCILED',stats=stat,geometry_check=geo,summary=summary,short=m['short'],
               historical_Q=[len(m['right']),len(m['full'])],witness=b['witness'],actor_authorized=False,
               original_result='FAILED_DENOMINATOR_ASSERTION',new_forecasts=0,new_scores=0,source_seal=sha(F/'SEAL.json'))
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role:work(role)
    else:launch('T1307A','t1307a_graph_receipt',P,PRIOR,freeze,
        [[r,Path(__file__).name] for r in ('AUDIT','PRIMARY','RESULT')],dict(MiB=32,metadata_only=True,scientific_reruns=0))
