"""T1138 checked local closing. Verify each immutable input/output before prepending status."""
import datetime,os,subprocess,hashlib,re,sys,time,statistics
from t1138_io import x,O,R,H,D,E,BASE,STATUS,get,verify,retired,run,rel,check
PLAN=O/'CLOSE_PLAN.json';REPORT=D/'T1138_TIMING_REPORT.md'
ENTRY="**T1138 交回首拍的 50 mm 判据识别 0/6 次达标变化，600 ms 识别 3/6 次。统一接近项倍数、统一三段非负权重各自均无解。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1138_TIMING_REPORT.md) · [图](../runs/t817_direction_control/t1138_timing/timing.png) · [协议](day_20261206/global_static_fixed_panel/T1138_TIMING_PROTOCOL.md) · [登记](../runs/t817_direction_control/t1138_timing/REGISTRATION.json) · [逐对](../runs/t817_direction_control/t1138_timing/CASES.json) · [主结果](../runs/t817_direction_control/t1138_timing/RESULT.json) · [独审](../runs/t817_direction_control/t1138_timing/INDEPENDENT.json) · [追加登记](day_20261206/global_static_fixed_panel/T1138_BOUND_NOTE.md) · [不等式](../runs/t817_direction_control/t1138_timing/BOUNDS.json) · [有理数复算](../runs/t817_direction_control/t1138_timing/BOUND_INDEPENDENT.json) · [本地读回](../runs/t817_direction_control/t1138_timing/LOCAL_READBACK.json) · [SHA-256](../runs/t817_direction_control/t1138_timing/RECEIPT.sha256)\n\n仅 T1137 已见 8 个 TRAIN 族 128 对，共同观测 103,763 个双臂时刻。第 700 步全部后方净空增加，前方减少，中位 +4.308、−4.740 mm。窄组自然后碰 15 卡两方向，前方首破均在恢复冻结控制后 48–280 ms，联合尚有至少 200 ms 的仅 9/30。9 次新增前碰全部在 600 ms 窗外。6 对等长达标差异的回报在 600 ms 至终局间全部反向，终局排低 4 条改善。事后代数独审确认接近项倍数必须同时低于约 0.323510、高于约 0.349729。另有 6 组反例排除共用三段非负权重。只限两个分别检验的权重族。风险头、Q、原行为支持、工程门和回报冲突仍未过。零新增物理、策略查询、拟合、优化器与 Actor 更新，闭环收益未测。远端未核。\n\n下一候选先检索和登记，仅用现有记录逐拍核原 300 步窗口是否能在前后人首次失守及碰撞前至少一整拍提供有效监督，再查相应 59 维策略可见历史。分清首拍已失守、后续才可见、提前终止删失，不把不同历史当同前缀 Q。未登记后续，不改窗、不调权、不重跑 T1138、不发新布局或 Actor。\n\n"
def digest(k):return x.sha(O/(k+'.json'))
def files():
    return [p for p in [*O.rglob('*'),*D.glob('T1138*'),*E.glob('t1138*')] if p.is_file()]
def certificates(g):
    assert digest('REGISTRATION')=='4d9874742b727f3ca074c0318e2eea1f0e93c6eaf714d85c79786ec6b538f053'
    assert digest('RESULT')=='21514a87c8563c9386b8a76a3a52e9bda04aedb937cf09fcc3cebdf5df665508'
    assert digest('INDEPENDENT')=='628a0f5a3cc29f8e1eaf7a08b25c80890d730623278e4d3c3897e4a1fcbb9609'
    assert digest('BOUNDS')=='d3deeab63d58eaa0f0dec10d264fcc8cddda5fafeb2e74581121b24b24bde741'
    assert digest('BOUND_INDEPENDENT')=='51caf6df51a5a514f0efecfb4f156f350c9f4224fa8074cb2b4cbe4f2a938bce'
    assert digest('FIGURE')=='b3ec4874ddfcac8b93be909c9d15df1750cbf5bc0eeb10b3db78114282a9c867'
    ids=set()
    for k in 'REGISTRATION START RESULT AUDIT_START INDEPENDENT BOUND_PLAN BOUNDS BOUND_AUDIT_START BOUND_INDEPENDENT FIGURE_PLAN FIGURE'.split():
        v=get(k);assert all(v[key]==val for key,val in BASE.items()) and v['cpu']==[14]
        ids.add(tuple(retired(v)))
        if 'pins' in v:verify(v['pins'],g)
    for source,links in [('REGISTRATION','START.reg RESULT.reg AUDIT_START.reg'),('START','RESULT.start'),('CASES','RESULT.cases AUDIT_START.cases'),
        ('RESULT','AUDIT_START.result'),('AUDIT_START','INDEPENDENT.start'),('BOUND_PLAN','BOUNDS.plan BOUND_AUDIT_START.plan'),
        ('BOUNDS','BOUND_AUDIT_START.source BOUND_INDEPENDENT.source'),('BOUND_AUDIT_START','BOUND_INDEPENDENT.start'),('FIGURE_PLAN','FIGURE.plan')]:
        for s in links.split():
            k,n=s.split('.');assert get(k)[n]==digest(source)
    for k in ['png','svg']:assert get('FIGURE')[k]==x.sha(O/('timing.'+k))
    a=get('INDEPENDENT');bo=get('BOUND_INDEPENDENT');rows=get('CASES');fig=get('FIGURE')
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and a['common']==103763 and a['lines']==361126 and a['tests']==9
    assert a['profiles']==get('RESULT')['profiles'] and not any(a['gates'].values()) and len(rows)==128
    assert bo['status']=='PASS_RATIONAL_RECONSTRUCTION' and len(bo['coefficient'])==3 and len(bo['temporal'])==6 and bo['comparisons']==44
    assert round(fig['upper'],6)==.323510 and round(fig['lower'],6)==.349729
    assert get('RESULT')['device']['device']=='cuda'
    for k in [0,1]:
        vals=[v['spans']['pulse']['end_diff_mm'][k] for v in rows.values()]
        assert all(z>0 if k else z<0 for z in vals)
        assert round(statistics.median(vals),3)==[-4.740,4.308][k]
    assert sum(r['after_common'][0][2] for r in rows.values())==56
    assert sum(r['m']<900 for r in rows.values())==16
    assert all(max(r['spans']['feedback']['max_abs_ctrl_delta'][:2])>1e-10 for r in rows.values())
    selected=[r for r in rows.values() if r['natural_rear'] and r['width']=='narrow']
    assert len(selected)==30 and min(r['lead_ms'][1][0] for r in selected)==48 and max(r['lead_ms'][1][0] for r in selected)==280
    assert sum(r['lead_ms'][1][2]>=200 for r in selected)==9 and sum(r['lead_ms'][1][2]<=0 for r in selected)==5
    added=[r for r in rows.values() if r['contact_avoided']<0]
    assert len(added)==9 and all(r['first'][1][3]>900 and r['first'][0][0] for r in added)
    assert sum(bool(r['first'][1][1] and r['first'][1][1]<r['first'][1][0]) for r in added)==5
    assert all(r['G']<0<r['spans']['window']['G'] for r in rows.values() if r['full_change'])
    for line in REPORT.read_text().splitlines():
        if not line.startswith('| '):continue
        key,*values=[s.strip() for s in line.strip('|').split('|')]
        key={'宽':'wide','窄':'narrow','慢':'V0','快':'V1'}.get(key,key)
        if key not in ('OL','ML','OR','MR','wide','narrow','V0','V1'):continue
        c=a['profiles'][key];fields='n gain loss additional pulse_safe_change_false window_safe_change_correct window_safe_change_false'
        assert list(map(int,re.findall(r'\d+',' '.join(values))))==[c.get(s,0) for s in fields.split()]
    return [list(v) for v in sorted(ids)]
def plan(g,stack):
    check(g);assert not PLAN.exists()
    ids=certificates(g);pins={}
    for s in ['REGISTRATION','BOUND_PLAN','FIGURE_PLAN']:pins.update(get(s)['pins'])
    for f in files():assert pins.setdefault(rel(f),x.sha(f))==x.sha(f)
    x.write(PLAN,dict(pins=pins,retired=ids,prior_status=x.sha(STATUS),seconds=120,**x.identity(),**BASE))
def ledger(f,pins):
    with f.open('x') as out:
        for k,h in sorted(pins.items()):out.write(h+'  '+k+'\n')
    subprocess.run(['sha256sum','--quiet','-c',str(f)],check=True,timeout=60,cwd=x.ROOT)
def seal(g,stack):
    plan=x.read(PLAN);ids=certificates(g);assert ids==plan['retired'];ids.append(retired(plan))
    pins=plan['pins'];verify(pins,g);assert {rel(f) for f in files()}-set(pins)=={rel(PLAN)}
    prior=STATUS.read_bytes();assert hashlib.sha256(prior).hexdigest()==plan['prior_status']==get('REGISTRATION')['prior_status']
    head=datetime.datetime.now().strftime('%Y-%m-%d %H:%M ')+ENTRY;version=head.encode()+prior
    links=[]
    for folder,txt in [(STATUS.parent,head),(D,REPORT.read_text()),(D,(D/'T1138_TIMING_PROTOCOL.md').read_text()),(D,(D/'T1138_BOUND_NOTE.md').read_text())]:
        for s in re.findall(r'\]\(([^)]+)\)',txt):
            if s.startswith('https://'):continue
            f=(folder/s).resolve()
            assert f.is_relative_to(x.ROOT) and (f.exists() or f in (O/'LOCAL_READBACK.json',O/'RECEIPT.sha256')),s
            links.append(f)
    with (O/'STATUS_ENTRY.md').open('x') as f:f.write(head)
    for f in [PLAN,O/'STATUS_ENTRY.md']:pins[rel(f)]=x.sha(f)
    check(g);ledger(O/'SHA256.txt',pins)
    used=sum(f.stat().st_size for f in files())+len(head.encode())
    assert used+len(version)+65536<get('REGISTRATION')['limits']['bytes']==16*2**20
    a=get('INDEPENDENT');b=get('BOUND_INDEPENDENT');fig=get('FIGURE')
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',audit=a['status'],arithmetic=b['status'],gates=a['gates'],files=len(pins),
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),links=len(links),retired=ids,
        status_before=plan['prior_status'],status_after=hashlib.sha256(version).hexdigest(),bytes_before_receipt=used,budget=16*2**20,
        cases=128,lines_per_route=a['lines'],common_per_route=a['common'],error=a['case_error'],arithmetic_error=b['error'],
        coefficient_contradictions=len(b['coefficient']),time_contradictions=len(b['temporal']),upper=fig['upper'],lower=fig['lower'],
        gpu=get('RESULT')['device'],resources=g.stats(),**BASE,**x.identity())
    x.write(O/'LOCAL_READBACK.json',ack);assert get('LOCAL_READBACK')==ack
    ledger(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in (O/'LOCAL_READBACK.json',O/'SHA256.txt')})
    assert all(p.exists() for p in links)
    tmp=O/'STATUS.tmp'
    with tmp.open('xb') as h:h.write(version);h.flush();os.fsync(h.fileno())
    assert x.sha(tmp)==ack['status_after'] and x.sha(STATUS)==ack['status_before']
    g.check(True);assert time.monotonic()-g.start<120 and not (O/'STOP').exists()
    os.replace(tmp,STATUS);assert STATUS.read_bytes()==version
    print('sealed',len(pins),len(links),used,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))
if __name__=='__main__':run({'plan':plan,'seal':seal}[sys.argv[1]])
