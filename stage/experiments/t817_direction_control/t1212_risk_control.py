"""T1212 archive-only one shot; no training or policy imports."""
from t1178_control import *
from t1165_compare import match
from collections import Counter
import math
import re
import numpy as np

OUT = R/'t1212_train_first_alert'
B = R/'t1210b_missing_evidence'
Z = R/'t1211r1_archive_gate_completion'
OLD = R/'t1169_frozen_transfer'
DOC = D/'T1212_TRAIN_FIRST_ALERT_PROTOCOL.md'
TEST = D/'T1212_SYNTHETIC_RECEIPT.json'
PRE = '10dfe1ff3083219f856610a4074f1def6e4b6d972d0e792eb920b321e2268759'
BR = '88143ec41b0a7b4ec21690cb4a83fb555e3e77b210d5f792f780d31c30ddc337'
BC = '9663c2949c524f8ffb6e96a97a6541f48db2981478fb4d864319a5649f478416'
ROLES = ['SEAL','INDEPENDENT','MAIN','RESULT']
CODE = [E/('t1212_risk_'+s+'.py') for s in ('control','cold','main','synthetic')]
LIMIT = 48*2**20
ORIGINS = {'fit':R/'t1097_returns/physical','grid':R/'t1167_train_capture/physical'}
KEYS = {'1106','1107','1128','1172','1021'}


def ledger(p):
    return {s[66:]:s[:64] for s in p.read_text().splitlines() if s}


def prior_ids():
    incident = load(Z/'INCIDENT.json')
    close = load(Z/'CLOSEOUT_ADDENDUM.json')
    assert close['at_close_sha256']==PRE
    return set(map(tuple,incident['retired'])) | {(x['pid'],x['ticks']) for x in [incident,close]}


def path_for(part, name, path, family):
    p = ROOT/path
    assert p.name=='decisions.jsonl' and p.parent.name==name and p.parents[2]==ORIGINS[part]
    assert re.fullmatch('slot[0-9]+',p.parents[1].name)
    assert re.fullmatch('T1097-F[0-9]{4}-V[012]-B[0-9]+',name)
    fam = name.split('-V')[0]
    assert fam in family and family[fam] in range(5)
    assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+fam).encode()).hexdigest(),16)%100<60
    return p.with_name('DONE.json')


def sources():
    assert sha(B/'REGISTRATION.json')==BR and sha(B/'CHECK.json')==BC
    reg, check = load(B/'REGISTRATION.json'), load(B/'CHECK.json')
    assert check['status']=='SEALED' and check['registration']==BR and check['labels_read'] is False
    assert set(check['snapshot'])=={rel(B/(t+'_VIEW.'+suffix)) for t in ['COLD','MAIN'] for suffix in ['json','npy']}
    verify(check['snapshot'])
    src = reg['source']
    family = src['family_fold']
    assert len(family)==32 and set(family.values())==set(range(5))
    assert {k:len(m) for k,m in src['files'].items()}==dict(fit=648,grid=572)
    paths = {n:path_for(part,n,p,family) for part,items in src['files'].items() for n,p in items.items()}
    assert len(paths)==len(set(paths.values()))==1220
    assert {n.split('-V')[0] for n in paths}==set(family)
    return reg,check,paths


def freeze():
    reg,check,paths = sources()
    pins = dict(check['snapshot'])
    pins.update({rel(B/'REGISTRATION.json'):BR,rel(B/'CHECK.json'):BC,
        rel(DOC):'16a1671c2cf08538d757908ba4c43372986104edd313d4d78d06467cbc8e0140',
        rel(D/'T1212_PREPARATION_NOTE.md'):'90add7d573b6740ce2a2608b95626114ee964f64ac69713c749a52edf5ccbcdd',
        rel(D/'T1212_SYNTHETIC_INCIDENT.md'):'15a584a9aa599c62c8193c07d423f0805ee13fc6df94cede228a1ea409df41be',
        rel(Z/'ADDENDUM_RECEIPT.sha256'):'a20d0931241ff0f3bb47905aada0135785249501fe182adfb7f99e2df8c986c3'})
    pins.update(ledger(Z/'ADDENDUM_RECEIPT.sha256'))
    for p in [*paths.values(),OLD/'INDEPENDENT.json',OLD/'MAIN.json']:
        pins[rel(p)] = reg['pins'][rel(p)]
    for p in [*CODE,TEST,B/'MAIN_VIEW_START.json',B/'CHECK_START.json',B/'COLD_RISK_START.json',
              Z/'REPORT.md',Z/'INCIDENT.json',R/'t1211_archive_gate_audit/FAILURE_CHECK.json',
              D/'T1210_FAILURE_INDEX.md',D/'T1210_OBSERVABILITY_CONTRACT.md',D/'T1210B_MISSING_EVIDENCE.md',
              D/'T1210C_REMAINING_ROLES.md',D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md',
              E/'t1165_compare.py',E/'t1162_control.py',E/'t1095_gate_v2.py',E/'t1091_r1_exporter.py',
              E/'t1097_returns.py',E/'t1169_compare.py',E/'t1210b_view.py']:
        pins[rel(p)] = sha(p)
    for s in (D/'T1210_FAILURE_INDEX.md').read_text().splitlines():
        if s.startswith('- stage/'):
            _,path,tag,h = s.split()
            assert tag=='SHA256' and pins.setdefault(path,h)==h
    fixture = load(TEST)
    assert fixture['status']=='SYNTHETIC_ONLY' and fixture['real_rows']==0
    assert fixture['sources']=={rel(p):sha(p) for p in CODE}
    ids = prior_ids() | {(fixture['pid'],fixture['ticks'])}
    assert bytes_used(B)+bytes_used(R/'t1210c_archive')+LIMIT < 128*2**20
    verify(pins)
    return pins,ids,dict(archive=rel(B),split='TRAIN',family_fold=reg['source']['family_fold'],
                        done={n:rel(p) for n,p in paths.items()},past_label_exposure=True,
                        blind=False,roles_dispatched_once=True)


def sealed(reg, check, paths):
    x,y = [load(B/(t+'_VIEW.json')) for t in ('COLD','MAIN')]
    assert reg['wall_ns'] < x['wall_ns'] < load(B/'MAIN_VIEW_START.json')['wall_ns'] < y['wall_ns']
    assert y['wall_ns'] < load(B/'CHECK_START.json')['wall_ns'] < check['wall_ns'] < load(B/'COLD_RISK_START.json')['wall_ns']
    assert all(obj['registration']==BR and not obj['labels_read'] and not obj['read_other'] for obj in (x,y))
    stat = dict(numeric=0,exact=0,max_error=0.)
    match(x['data'],y['data'],stat)
    src = reg['source']
    for tag,doc in [('COLD',x),('MAIN',y)]:
        v = doc['data']
        assert v['order']==sorted(paths) and len(v['nearest'])==1220
        assert v['counts']==dict(fit=2214,grid=2052) and len(v['meta'])==4266
        assert sorted(v['forecast'])==sorted(src['files']['grid'])
        assert len(v['blocks'])==143 and sorted(sum(v['blocks'].values(),[]))==sorted(v['forecast'])
        by_hist = {}
        counts = Counter()
        for key, (part,k,fold,hashes,codes,act) in v['meta'].items():
            arm,beat = key.rsplit(':',1)
            assert arm in src['files'][part] and k==int(beat) and k in range(5,9)
            assert src['family_fold'][arm.split('-V')[0]]==fold
            assert len(codes)==4 and len(hashes)==2 and len(act)==2 and max(map(abs,act))<=1
            assert all(re.fullmatch('[0-9a-f]{64}',h) for h in codes+hashes)
            assert by_hist.setdefault(codes[0],fold)==fold
            counts[part]+=1
        assert counts==v['counts']
        for arm,other in zip(v['order'],v['nearest']):
            assert arm+':5' in v['meta'] and v['meta'][arm+':6'][2]!=v['meta'][other+':6'][2]
        for info in v['forecast'].values():
            assert len(info['first'])==3
            for pair,cap in zip(info['first'],[400,300,300]):
                assert len(pair)==2 and all(type(p) is int and 0<=p<=cap for p in pair)
        dist = np.load(B/(tag+'_VIEW.npy'),allow_pickle=False)
        assert dist.shape==(1220,1220) and dist.dtype==np.float64 and np.isfinite(dist).all()
        assert np.all(dist>=0) and np.all(dist.diagonal()==0) and np.array_equal(dist.T,dist)
    assert check['snapshot'][rel(B/'COLD_VIEW.npy')]==check['snapshot'][rel(B/'MAIN_VIEW.npy')]
    return dict(comparison=stat, arms=len(paths), histories=len(by_hist),folds=5,counts=dict(counts),
                labels_read=False,snapshot=check['snapshot'],prior_check=BC,source_registration=BR)


def comparison(cold,main):
    stat = dict(numeric=0,exact=0,max_error=0.)
    match(cold,main,stat)
    return stat


def summarize(f):
    W,T,P,F,G,N = [f[q] for q in ('windows','terminal','probability','first','geometry','neighbor')]
    out = dict(denominators={},terminal={},neighbors={},projections={},groups=f['groups'],
               calibration=f['calibration'],alarm={},focus={},last_step={},late_arms=[])
    for part in ('fit','grid','all'):
        names = [n for n in T if part in (N[n][4],'all')]
        late = [n for n in names if T[n][4]]
        out['terminal'][part] = dict(n=len(names),events=dict(Counter(T[n][0] for n in names)),
            contact=dict(Counter(T[n][2] for n in names)),both_clear=sum(not any(T[n][3]) for n in names),
            safe_arrival=sum(T[n][0]=='arrival' and not any(T[n][3]) for n in names),
            late=len(late),late_role=dict(Counter(T[n][2] for n in late)),
            late_H300_below=sum(any(T[n][5]) for n in late),
            late_through_800_below=sum(any(T[n][5]) or any(W[n+':5'][1]) for n in late))
        for beat in ('5','6','7','8','all'):
            keys = [n+':'+str(k) for n in names for k in range(5,9) if beat in ('all',str(k)) and n+':'+str(k) in W]
            for i,h in enumerate([100,200,300]):
                rows = [W[a][0][i] for a in keys]
                out['denominators'][f'{part}/{beat}/{h}'] = dict(n=len(rows),full=sum(z[3] for z in rows),
                    known=sum(z[1]!='censored' for z in rows),role=dict(Counter(z[1] for z in rows)),
                    full_role=dict(Counter(z[1] for z in rows if z[3])),
                    censor=dict(Counter(z[5] for z in rows if z[5])),
                    below=[sum(z[4][j] is not None for z in rows) for j in range(2)])
        for fold in ['all',0,1,2,3,4]:
            use = [n for n in names if fold=='all' or N[n][5]==fold]
            pair = [(W[n+':6'][0][2],W[N[n][0]+':6'][0][2]) for n in use]
            good = [(a,b) for a,b in pair if 'censored' not in (a[1],b[1])]
            dist = [N[n][3] for n in use if N[n][3] is not None]
            out['neighbors'][f'{part}/{fold}'] = dict(n=len(use),both_known=len(good),
                role_same=sum(a[1]==b[1] for a,b in good),role_time_same=sum(a[1:3]==b[1:3] for a,b in good),
                rear=sum(a[1]=='rear' for a,b in good),miss=sum(a[1]=='rear' and b[1]!='rear' for a,b in good),
                false_alarm=sum(a[1]!='rear' and b[1]=='rear' for a,b in good),
                opposite_n=len(dist),closest_opposite=min(dist,default=None))
    out['late_arms'] = [n for n in T if T[n][4]]
    for j,key in enumerate(('T1199_H300','T1199_to_end','R3_base','R3_joint')):
        tally = {}
        for i,person in enumerate(('front','rear')):
            pred = [g[j][i] for g in G.values()]
            tally[person] = dict(classes=dict(Counter(row[3] for row in pred)),
                                 after_end=sum(row[4] for row in pred),after_horizon=sum(row[5] for row in pred),
                                 after_end_in_horizon=sum(row[4] and not row[5] for row in pred))
        tally['both_prefix_exact'] = sum(all(r[1]==r[2] for r in g[j]) for g in G.values())
        out['projections'][key] = tally
    rear = [n for n in F if T[n][2]=='rear']
    out['alarm'] = dict(arms=len(F),rear_arms=len(rear),outcome=dict(Counter(F[n][6] for n in rear)),
        entered=dict(Counter(str(F[n][0]) for n in rear)),first_valid=dict(Counter(str(F[n][2]) for n in rear)),
        rear_reports_before_entry=sum(F[n][1] is not None and F[n][1]<F[n][0] for n in rear),
        other_arms_with_rear_alarm=sum(bool(F[n][7]) for n in F if n not in rear),
        failures=[n for n in rear if F[n][6]!='on_time'])
    for n in F:
        keys = [n+':'+str(k) for k in range(5,9) if n+':'+str(k) in P]
        record = dict(terminal=T[n],alert=F[n],geometry=G[n],neighbor=N[n],
                      windows={a:[P[a],W[a][0][2],W[a][3]] for a in keys})
        if n.split('-B')[-1] in KEYS:
            out['focus'][n]=record
        for a in keys:
            if P[a][2]=='rear' and P[a][3]:
                out['last_step'][a]=record
    return out


def route(role, v, d, paths, head):
    if role=='INDEPENDENT':
        from t1212_risk_cold import score
    else:
        assert role=='MAIN'
        from t1212_risk_main import score
    return score(v, d, paths, head)


def run_role(role):
    assert start(role)==OUT
    reg = load(OUT/'REGISTRATION.json')
    assert (time.time_ns()-reg['wall_ns'])/1e9 < 600
    assert reg['roles']==[[r,'t1212_risk_control.py'] for r in ROLES]
    i = ROLES.index(role)
    if i:
        prev = OUT/(ROLES[i-1]+'.json')
        assert prev.is_file() and prev.stat().st_mtime_ns<= (OUT/(role+'_START.json')).stat().st_mtime_ns
    if i<3:
        assert not (OUT/(ROLES[i+1]+'_START.json')).exists()
    if role=='SEAL':
        return finish(OUT,role,'ARCHIVE_SEALED',**sealed(*sources()))
    gate = load(OUT/'SEAL.json')
    assert gate['status']=='ARCHIVE_SEALED' and not gate['labels_read'] and gate['prior_check']==BC
    assert gate['registration']==os.environ['STAGE_REG_HASH']
    verify(gate['snapshot'])
    if role in ('INDEPENDENT','MAIN'):
        tag = 'COLD' if role=='INDEPENDENT' else 'MAIN'
        v = load(B/(tag+'_VIEW.json'))['data']
        d = np.load(B/(tag+'_VIEW.npy'),allow_pickle=False)
        paths = {n:ROOT/p for n,p in reg['source']['done'].items()}
        assert v['order']==sorted(paths) and len(paths)==1220
        health()
        head = load(OLD/(role+'.json'))['findings']['pred']
        assert len(head)==2052
        findings = route(role,v,d,paths,head)
        return finish(OUT,role,'ARCHIVE_SCORED',findings=findings,read_other=False,
                      device='cpu' if role=='INDEPENDENT' else 'cuda:0',done_count=len(paths),
                      head=rel(OLD/(role+'.json')),gate=sha(OUT/'SEAL.json'))
    assert role=='RESULT'
    a,b = [load(OUT/(r+'.json')) for r in ['INDEPENDENT','MAIN']]
    assert a['wall_ns']<load(OUT/'MAIN_START.json')['wall_ns']<b['wall_ns']
    assert a['gate']==b['gate']==sha(OUT/'SEAL.json') and not a['read_other'] and not b['read_other']
    assert a['pid']!=b['pid'] and a['device']=='cpu' and b['device']=='cuda:0'
    stat = comparison(a['findings'],b['findings'])
    s = summarize(a['findings'])
    assert len(s['focus'])==15 and len(s['last_step'])==5
    assert s['calibration']['all/full'][0]==780 and s['calibration']['all/known'][0]==1294
    assert s['denominators']['all/all/300']['n']==4266
    assert time.time_ns()-reg['wall_ns'] < 600*10**9
    finish(OUT,role,'RETROSPECTIVE_RISK_AUDIT_ONLY',comparison=stat,summary=s,
           independent=sha(OUT/'INDEPENDENT.json'),main=sha(OUT/'MAIN.json'),
           risk_gate='NOT_CLEARED',Q='DEFERRED',training_authorized=False,blind=False,
           calibration_rows=0,development_rows=0,decision_decodes=0,tick_decodes=0,
           reward_direction='UNRESOLVED',unseen_layouts='NOT_TESTED')


def guarded(role, action, save):
    try:
        action(role)
    except BaseException:
        save(OUT/(role+'_TRACE.json'),dict(**who(),trace=traceback.format_exc(),**BASE))
        raise


def register():
    assert not any(k in os.environ for k in ['STAGE_EVIDENCE_DIR','STAGE_ROLE','STAGE_REG_HASH'])
    launch('T1212',OUT.name,DOC,PRE,freeze,[[r,'t1212_risk_control.py'] for r in ROLES],
           dict(MiB=48,combined_MiB=128,seconds=600,including_seal_seconds=900,roles=4,
                arms=1220,windows=4266,TRAIN_only=True,per_role_DONE=1220,head_files_per_score=1,
                extra_prediction=0,physics=0,tick_decodes=0,decision_decodes=0,tolerance=1e-9,
                training_authorized=False,unseen_layouts=0))


if __name__=='__main__':
    if 'STAGE_ROLE' in os.environ:
        guarded(os.environ['STAGE_ROLE'],run_role,put)
    elif sys.argv[1:]==['--register-once']:
        register()
    else:
        raise SystemExit('No implicit launch')
