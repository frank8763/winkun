"""T1139 Budgeted local readback. Preserve previous status bytes, failed plot and both ledgers."""
import datetime,os,subprocess,hashlib,re,sys,time,shutil
from t1139_finish import x,O,R,D,E,BASE,STATUS,get,verify,retired,run,rel,check,FAIL
PLAN=O/'CLOSE_PLAN.json';REPORT=D/'T1139_WINDOWS_REPORT.md'
ENTRY="**T1139 碰撞标签在 125 次前碰中仅 16 次能提前一拍覆盖首次失守，完整窗为 0。按冻结续行核首破，及时完整覆盖 172→198/230，后方先破 53→69/79。Actor NO-GO。** [报告](day_20261206/global_static_fixed_panel/T1139_WINDOWS_REPORT.md) · [图](../runs/t817_direction_control/t1139_windows/windows.png) · [协议](day_20261206/global_static_fixed_panel/T1139_WINDOWS_PROTOCOL.md) · [登记](../runs/t817_direction_control/t1139_windows/REGISTRATION.json) · [逐条表](../runs/t817_direction_control/t1139_windows/CASES.json) · [主结果](../runs/t817_direction_control/t1139_windows/RESULT.json) · [独审](../runs/t817_direction_control/t1139_windows/INDEPENDENT.json) · [追加登记](day_20261206/global_static_fixed_panel/T1139_SUFFIX_NOTE.md) · [逐决策索引](../runs/t817_direction_control/t1139_windows/SUFFIX_INDEX.json) · [续行核算](../runs/t817_direction_control/t1139_windows/SUFFIX.json) · [独立步号复算](../runs/t817_direction_control/t1139_windows/SUFFIX_INDEPENDENT.json) · [绘图故障接续](day_20261206/global_static_fixed_panel/T1139_FIGURE_CONTINUATION.md) · [本地读回](../runs/t817_direction_control/t1139_windows/LOCAL_READBACK.json) · [SHA-256](../runs/t817_direction_control/t1139_windows/RECEIPT.sha256)\n\n已见 8 个 TRAIN 族 128 对 B/H。k≥6 的 125 次碰撞均能在接触前一拍入窗，但 93 次接触比首次失守晚超过 400 ms，10 次错过决策时刻，6 次起点太晚。窄组自然后碰转前碰 30 条和新增 9 条均无及时碰撞正窗。k=5 有 17 对同历史同动作却因后续干预而联合异标。H 的 k=5 全部隔离，B 从 k=5、H 从 k=6 算起，有 20 次仍来不及、12 次及时但不完整。13 对后方异标慢快对当前帧全部相同，六帧均不同。滚动窗口能分出 6/6 次达标变化，误报 18/122。这里仅为监督可用性，风险、Q、动作支持、回报冲突和工程门未过。零新增物理、查询、辅助拟合、优化器与 Actor 更新，闭环收益未测。远端未核。\n\n下一候选先查同类证据再单独登记，仅在 T1097 已有 TRAIN 真实前后碰分支上核分叉时刻、冻结续行、双人首破、实际后碰提前量、后破转前碰、重复前缀冲突及六帧可区分性。保持完整窗与删失、原阶段分区、预测时限和全部硬门。不重跑 T1139，不动旧开发或留出，不发新布局或 Actor。尚未登记下一项。\n\n"
def digest(k):return x.sha(O/(k+'.json'))
def files():
    return [p for p in [*O.rglob('*'),*D.glob('T1139*'),*E.glob('t1139*')] if p.is_file()]
def certificates(g):
    assert digest('RESULT')=='5bf66f59206fb99b5da8f829d126e6c9d6e2d85a17b2c617d8d2f64d57ded180'
    assert digest('INDEPENDENT')=='fb358258d28e503902eb3cc9150e36a89651e367e9ae75b19d2ad9c3f858aad7'
    assert digest('SUFFIX')=='c0b64508241d8c52b3577cbc3dbebe2bb0ae4f3ea88dc4a0f5828ed863453b6d'
    assert digest('SUFFIX_INDEPENDENT')=='0be670655671bd097725f8f01069a15745425ba3a16cee627dd39762106fd65c'
    assert digest('FIGURE')=='1f3a1a70a86e19de8019ed693e972a7333625855c501634a86781761cf4b0cd4'
    ids=set()
    for k in 'REGISTRATION START RESULT AUDIT_START INDEPENDENT SUFFIX_PLAN SUFFIX_START SUFFIX SUFFIX_AUDIT_START SUFFIX_INDEPENDENT FIGURE_PLAN PLOT_CONTINUATION PLOT_START FIGURE'.split()+[FAIL.stem]:
        v=get(k);assert all(v[key]==val for key,val in BASE.items()) and v['cpu']==[14]
        ids.add(tuple(retired(v)))
        if 'pins' in v:verify(v['pins'],g)
    for source,links in [('REGISTRATION','START.reg RESULT.reg AUDIT_START.reg'),('START','RESULT.start'),('CASES','RESULT.cases AUDIT_START.cases'),
        ('RESULT','AUDIT_START.result'),('AUDIT_START','INDEPENDENT.start'),('SUFFIX_PLAN','SUFFIX_START.plan'),
        ('SUFFIX_START','SUFFIX.start'),('SUFFIX_INDEX','SUFFIX.index SUFFIX_AUDIT_START.index'),('SUFFIX','SUFFIX_AUDIT_START.source'),
        ('SUFFIX_AUDIT_START','SUFFIX_INDEPENDENT.start'),('PLOT_CONTINUATION','PLOT_START.plan FIGURE.plan'),('PLOT_START','FIGURE.start')]:
        for item in links.split():
            k,n=item.split('.');assert get(k)[n]==digest(source)
    for k in ['png','svg']:assert get('FIGURE')[k]==x.sha(O/('windows.'+k))
    a=get('INDEPENDENT');s=get('SUFFIX_INDEPENDENT');v=get('RESULT');fig=get('FIGURE')
    assert a['status']=='PASS_INDEPENDENT_RECONSTRUCTION' and a['profiles']==v['profiles'] and len(a['profiles'])==41
    assert a['tests']==v['tests']==15 and max(a['clock_error'],v['clock_error'])<1.75e-13 and a['gap_error']==v['gap_error']==0
    assert v['device']['device']=='cuda' and not any(a['gates'].values()) and a['gates']==v['gates']
    assert s['status']=='PASS_ABSOLUTE_TIMES' and not s['gate'] and s['count']==2462 and s['isolated']==128 and s['stats']==get('SUFFIX')['stats']
    assert fig['contact']==[93,10,6,16] and fig['margins']==[[172,16,42],[198,12,20],[214,16,0]]
    def fields(d,names):return [d.get(f,0) for f in names.split()]
    z=a['profiles']['all']
    assert fields(z,'n steps windows J C no_contact_breach R_short_absent 6C_own 6C_joint 6C_late 6C_past 6C_joint_full 7C_joint')==[256,368060,3486,230,125,105,83,125,16,35,74,0,0]
    assert fields(a['profiles']['Hnarrow_rear'],'n 6_lag 6J_joint_full 7J_joint_full')==[30,30,25,9]
    assert fields(a['profiles']['Hadded'],'n 6_lag 6C_past 6J_joint_full 7J_joint_full')==[9,9,9,6,3]
    assert fields(a['contrasts']['branch'],'alias5_F alias5_R alias5_J alias5_C J6_correct J6_false J7_correct J7_false k7_range k7_self k7_prev')==[11,10,17,4,6,18,4,15,128,128,128]
    assert fields(a['contrasts']['speed'],'R6 R6_at6 R6_frame R6_six R6_nonrange R6_query R6_cmd J6 J6_frame R7')==[13,13,0,13,0,13,13,9,1,0]
    assert fields(s['stats']['target'],'risk_rows J1 J0 J? C1 C0 C? complete_rows front_late rear_late front_partial')==[1118,582,484,52,73,993,52,995,10,10,12]
    lines=[v for v in REPORT.read_text().splitlines() if v.startswith(('| 两臂','| B 从'))]
    assert len(lines)==3
    for line,rule in zip(lines,['common','target','mixed']):
        assert [int(v.strip()) for v in line.strip('|').split('|')[1:]]==fields(s['stats'][rule],'full partial late front_full rear_full')
    assert all(row['end'] in ['front','timeout'] for row in get('CASES')['trajectories'].values())
    assert shutil.disk_usage(R).free>40*2**30
    return [list(v) for v in sorted(ids)]
def plan(g,stack):
    check(g);assert not PLAN.exists()
    ids=certificates(g);pins={}
    for s in ['REGISTRATION','SUFFIX_PLAN','FIGURE_PLAN','PLOT_CONTINUATION']:pins.update(get(s)['pins'])
    for f in files()+[D/'T1098_GATE_REPORT.md']:assert pins.setdefault(rel(f),x.sha(f))==x.sha(f)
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
    for folder,txt in [(STATUS.parent,head),(D,REPORT.read_text()),(D,(D/'T1139_WINDOWS_PROTOCOL.md').read_text()),(D,(D/'T1139_SUFFIX_NOTE.md').read_text()),(D,(D/'T1139_FIGURE_CONTINUATION.md').read_text())]:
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
    a=get('INDEPENDENT');b=get('SUFFIX_INDEPENDENT');fig=get('FIGURE')
    ack=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',audit=a['status'],arithmetic=b['status'],gates=a['gates'],files=len(pins),
        sha256_list=x.sha(O/'SHA256.txt'),report_sha=x.sha(REPORT),links=len(links),retired=ids,
        status_before=plan['prior_status'],status_after=hashlib.sha256(version).hexdigest(),bytes_before_receipt=used,budget=16*2**20,
        pairs=128,lines_per_route=a['profiles']['all']['steps'],windows_per_route=a['profiles']['all']['windows'],
        gap_error=a['gap_error'],clock_error=a['clock_error'],suffix_rows=b['count'],suffix_gate=b['gate'],
        contacts=fig['contact'],breaches=fig['margins'],retained_failure=rel(FAIL),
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
