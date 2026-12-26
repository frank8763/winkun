"""Final local verification, including planning arithmetic and the archived zero-step fault."""
from pathlib import Path
import fcntl,re,hashlib
import stage_paired_power_20261215 as power
import t988_report as origin
from t988_target_recount import ROOT,summarize
from t988_readback import D,E,R,OUT,REPORT,s,t,prior,read,write,fixed
HERE=Path(__file__).resolve()
READINESS=D/'STAGE_SUBMISSION_READINESS_20261215.md'
NEXT=D/'NEXT_AFTER_T988.md'
REC=ROOT/'LOCAL_READBACK.json'
def descriptive(folder,score,x):
    from t989_direction_note import analyze
    z=read(ROOT/'DIRECTION.json')
    assert z==analyze() and z['active_roots']==68 and z['drive_layout_concordance']==87
    est=read(folder/'estimate/RESULT.json')
    assert est['models']==['history','absolute','clearance','current','shuffle']
    assert x['no_opportunity']==['L53'] and len(x['rows'])==190
    pairs=x['rows']
    pts=[(y,p) for r,pred in zip(pairs,est['raw_endpoints'][2]) for y,p in zip(r['gap'],pred)]
    assert len(pts)==380
    assert (sum(y<.05 for y,p in pts),sum(p<.05 for y,p in pts),sum(y<.05 and p<.05 for y,p in pts))==(212,2,1)
    assert all(v < -1.e-12 for v in est['prediction'][4])
    assert [r['key'] for i,r in enumerate(pairs) if r['axis']=='drive' and r['active']
            and r['delta_cost']*est['prediction'][2][i]<=0]==['L46']
    assert all((r['side']=='rear')==(r['delta_cost']>0) for r in pairs if r['active'] and r['axis']=='drive')
    records={(r['key'],r['arm']):r for r in score['rows']}
    assert records['L53','center']['clear']
    for ax,base in [('drive',44),('steer',40)]:
        q=[r for r in pairs if r['axis']==ax]
        assert len(q)==95 and sum(r['center'] for r in q)==43
        assert all(sum(r['clear'][b] for r in q)==base for b in (0,1))
    assert all(r['clear'][0]==r['clear'][1] for r in q)
    assert [sum((r['center']==state and r['clear'][0]!=state and r['side']==side) for r in q)
            for side in ['front','rear'] for state in [True,False]]==[11,0,0,8]
    assert all(records['L00','steer_'+k]['contact']==0 for k in 'ab') and records['L00','center']['clear']
    assert records['L02','center']['contact']==1 and all(records['L02','steer_'+k]['clear'] for k in 'ab')
    assert [round(min(records['L02','steer_'+k]['gap'])*1000,2) for k in 'ab']==[93.93,96.80]
    assert records['L64','steer_a']['goal'] and round(min(records['L64','steer_a']['gap'])*1000,2)==20.78
    assert records['L64','steer_b']['contact']==0
    assert all(abs(records[r['key'],'steer_a']['action'][1])!=abs(records[r['key'],'steer_b']['action'][1]) for r in q)
    assert not any(max(r['gap'][:2])<=.10 for r in score['rows'] if r['arm']!='center')
    print('Matched 43/95, steer restored/lost 8/11, subthreshold TP/FP/FN/TN 1/1/211/167, wrong drive L46')

def validate():
    assert not s.cal.resource()['overlap']
    origin.locked()
    a,score,procs=prior()
    assert len(procs)==40 and a['physics']<=4032000
    ok=a['analysis']['support']['eligible']
    origin_rec=REPORT/'LOCAL_READBACK.json'
    t.check_receipt(origin_rec)
    x=read(ROOT/'LABELS.json')
    assert x==summarize()
    assert read(REPORT/'ISOLATION.json')==origin.t988_ledger.summary()
    assert a['totals']['n']==96+4*x['observed'] and not a['actor_updates']
    receipts=[OUT/'LOCAL_READBACK.json',origin_rec]
    files={ROOT/'LABELS.json',E/'t988_target_recount.py',HERE,READINESS,Path(power.__file__),NEXT,origin.FROZEN,
           s.PROTO,s.AUTH,s.FIRST,s.SOURCES,s.FIX,s.OLD/'FAILURE_zero.json',s.OLD/'zero/FAILED.json',
           OUT/'audit/RESULT.json',OUT/'score/RESULT.json',origin.DOC,origin.IMG,REPORT/'ISOLATION.json',REPORT/'DETAIL.json',
           E/'t988_chain.sh',E/'t988_recovery.sh',E/'t988_trial.py',E/'t988_recovery.py',E/'t988_independent.py',
           E/'t988_pairs.py',E/'t988_workers.py',E/'t988_readback.py',E/'t988_ledger.py',E/'t988_report.py',E/'t988_figure.py'}
    docs=[s.PROTO,s.SOURCES,s.FIX,origin.DOC,READINESS,NEXT,D/'T989_CLEARANCE_PROTOCOL.md',D/'T989_CLEARANCE_SOURCES.md']
    roots=[OUT,REPORT,s.OLD,ROOT]
    if ok:
        folder=R/'t989_clearance'
        assert fixed.base.service.startticks(1025920)!='38533107'
        assert fixed.sha(D/'T989_CLEARANCE_AUTHORIZATION.json')=='ca7bdd4c4fd1bcef7b43a3aa64eb778fe89524be43558ec4046741ce4fe62d62'
        descriptive(folder,score,x)
        docs.append(D/'STAGE_SINGLE_AXIS_RESULTS_EN_20261215.md')
        files.update({ROOT/'DIRECTION.json',E/'t989_direction_note.py',E/'t989_figure.py',D/'T989_CLEARANCE.png'})
        inputs=read(D/'T989_CLEARANCE_AUTHORIZATION.json')
        assert inputs['pairs']==2*x['observed']
        s.leases.verify_inputs(inputs)
        assert not list(folder.rglob('FAIL*'))
        for f in folder.rglob('START.json'):
            v=read(f)
            assert fixed.base.service.startticks(v['pid'])!=v['ticks']
        z=read(folder/'audit/RESULT.json')
        assert z['state']=='AUDIT_PASS' and not z['missing'] and not z['actor_updates']
        assert z['passed']==all(z['gate'].values())
        assert z['comparison']['maximum']<=1.e-7 and z['coverage']['observed_pairs']==inputs['pairs']
        assert z['coverage']['missing_opportunity_ids']==[int(k[1:]) for k in x['no_opportunity']]
        assert z['sha']==fixed.sha(folder/'estimate/RESULT.json')
        docs.append(D/'T989_CLEARANCE_RESULTS.md')
        roots.extend([folder,R/'t989_report'])
        receipts.extend(p/'LOCAL_READBACK.json' for p in roots[-2:])
        files.update({folder/'audit/RESULT.json',folder/'estimate/RESULT.json',R/'t989_report/DESCRIPTION.json',E/'t989_report.py'})
    else:
        assert not (R/'t989_clearance').exists() and not (D/'T989_CLEARANCE_AUTHORIZATION.json').exists()
    for f in receipts:t.check_receipt(f)
    files.update(receipts)
    for row in origin.FROZEN.read_text().splitlines():
        files.add(fixed.ROOT/row.split('  ')[1])
    links=0
    for doc in docs:
        files.add(doc)
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if target.startswith('https://'):continue
            p=(doc.parent/target).resolve()
            assert p.is_relative_to(fixed.ROOT) and (p.is_file() or p==REC),p
            if p!=REC:files.add(p)
            links+=1
    p=ROOT/'POWER_PLANNING.json'
    values=power.planning()
    for row in values['rows']:
        key="|%d%%|%d 个百分点|"%(row['discordant_pp'],row['net_pp'])
        line=next(line for line in READINESS.read_text().splitlines() if line.startswith(key))
        amounts=line.split('|')[3:-1]
        assert len(amounts)==len(row['power'])
        for label,val in zip(amounts,row['power']):
            if label=='>99.9%':assert val>.999
            else:assert label=='%.1f%%'%(val*100),(label,val)
    if not p.exists() and not REC.exists():write(p,values)
    assert read(p)==values
    files.add(p)
    total=sum(f.stat().st_size for z in roots for f in z.rglob('*') if f.is_file())+sum(f.stat().st_size for f in files)
    assert total<2**30
    if not REC.exists():t.receipt(sorted(files),REC)
    t.check_receipt(REC)
    assert {fixed.ROOT/r['path'] for r in read(REC)['members']}==files
    print('prior receipt entries',[len(read(v)['members']) for v in receipts])
    print('verified',len(files),'links',links,'bytes incl. duplicate references',total,'SHA',fixed.sha(REC))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        validate()
