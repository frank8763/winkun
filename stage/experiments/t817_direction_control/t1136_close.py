"""Seal existing T1136 outputs, no new trajectory processing."""
import datetime,hashlib,os,re,subprocess,sys,time
from t1136_io import x,O,REG,D,E,R,STATUS,BASE,check,verify,retired,rel,run
PLAN=O/'CLOSE_PLAN.json'
REPORT=D/'T1136_HANDOFF_REPORT.md'
def get(k):return x.read(O/(k+'.json'))
def digest(k):return x.sha(O/(k+'.json'))
def files():return {p for p in O.rglob('*') if p.is_file()}
def guard(g):
    check(g);assert time.monotonic()-g.start<120 and not (O/'RECEIPT.sha256').exists()
def identity(g):
    guard(g)
    assert x.sha(STATUS)==get('REGISTRATION')['prior_status']
    assert digest('REGISTRATION')=='3929ad372db9963d3af448dfbd147f243beca41ac6a94e31ab981a126282b0b6'
    assert digest('RESULT')=='8048ec7cad7eb9acee8924d288419ae4e0547e9e7f3ece3ebb29b4ec1afdc8e9'
    assert digest('INDEPENDENT')=='82049e97fe047084a2eaae8d794f701e0146c2fbf31b83c81250fca02e467111'
    assert digest('FIGURE')=='fc3c8e3049ea3942981807518a16a07a89b75bf4d87ccc9c5b37158f95e8929d'
    ids=set()
    for name in 'REGISTRATION START FROZEN RESULT AUDIT_START INDEPENDENT FIGURE_PLAN FIGURE'.split():
        v=get(name);retired(v);ids.add((v['pid'],v['ticks']))
        assert v['cpu']==[14] and all(v[k]==b for k,b in BASE.items())
        if 'resources' in v:
            a=v['resources'].get('cpu_guard',v['resources'])
            assert a['minimum_available_GiB']>4 and a['cpu']==14 and a['sibling']==30
            assert a['elapsed_s']<(120 if name=='FIGURE' else 210)
    assert len(ids)==4
    for s,t in [('START','RESULT'),('AUDIT_START','INDEPENDENT'),('FIGURE_PLAN','FIGURE')]:
        a,b=get(s),get(t)
        assert (a['pid'],a['ticks'])==(b['pid'],b['ticks'])
        assert 0<=b['wall_ns']-a['wall_ns']<(120 if s=='FIGURE_PLAN' else 210)*10**9
        assert b['plan' if t=='FIGURE' else 'start']==digest(s)
    d,a,f,w=map(get,['RESULT','INDEPENDENT','FIGURE','FROZEN'])
    assert get('REGISTRATION')['wall_ns']<get('START')['wall_ns']<w['wall_ns']<d['wall_ns']<get('AUDIT_START')['wall_ns']<a['wall_ns']<get('FIGURE_PLAN')['wall_ns']
    assert (w['pid'],w['ticks'])==(d['pid'],d['ticks'])
    for names,field,src in [('START RESULT AUDIT_START INDEPENDENT','reg','REGISTRATION'),('RESULT INDEPENDENT','cases','CASES'),
                            ('RESULT INDEPENDENT','frozen','FROZEN'),('AUDIT_START INDEPENDENT','result','RESULT')]:
        assert all(get(n)[field]==digest(src) for n in names.split())
    assert a['status']=='PASS_RECONSTRUCTION' and a['gates']==d['gates']==dict(distance_pass=True,all_novel=True,all_changed=True)
    assert max(a['case_error'],a['summary_error'])<=1e-12 and a['profiles']==d['profiles']
    assert d['resources']['device']=='cuda' and d['resources']['peak_bytes']>0
    for v in (d,a):
        assert v['rank']==644 and abs(v['loo']-.0618029965255788)<=1e-12 and v['clock_error']<=1e-10
        assert v['synthetic']==4 and v['frames']==4704 and v['tick_lines']==403200 and not v['early']
    data=get('CASES');meta=f['summary'];q=a['profiles']['all']
    assert set(data)==set(w['rows'])==set(get('REGISTRATION')['targets']) and len(data)==128
    assert q['old_out']==q['out']==q['no_change']==q['exact']==q['disconnected']==q['at_k6']==0
    assert q['extra_prefixes']==q['shared']==128 and q['drive_only']==64 and q['with_alt']==32 and q['turn_only']==0
    assert all(f[k]==x.sha(O/('handoff.'+k)) for k in ['png','svg'])
    assert len(f['points'])==128 and len(set(r[0] for r in f['points']))==128
    for k,s,u,v,n,m in f['points']:
        z=data[k];base=z['base_support'];test=z['test_support']
        assert all(w['rows'][k][p]==z[p] for p in w['rows'][k])
        assert z['original'][1]==s==z['candidate'][1] and z['change']>0 and z['unchanged_turn']
        assert (u,v,n,m)==(base['distance'],test['distance'],len(base['inside']),len(test['inside']))
        assert base['decisions']==[5,6] and test['decisions']==[5]
        assert z['uncovered']==[0,0,0] and test['train_rows']==m
        assert len(z['alternatives'])==(4 if k.endswith('_O:L') else 0)
        assert all('/t1109_fork/' in item['path'] for item in z['alternatives'])
    assert meta['same_k']==[128,0] and meta['base_range']==[224,418]
    assert sorted({i for z in data.values() for i in z['test_support']['inside']})==meta['candidate_ids']==[658,667,669]
    assert sorted({i for z in data.values() for i in z['test_support']['families']})==meta['source_families']==['T1097-F0023','T1097-F0061']
    assert meta['candidate_counts']==[[i,sum(len(z['test_support']['inside'])==i for z in data.values())] for i in (1,2)]==[[1,64],[2,64]]
    assert sorted([len(z['base_support']['inside']) for z in data.values()])[::127]==meta['base_range']
    return [list(q) for q in sorted(ids)]
def plan(g,stack):
    assert not REPORT.exists() and not PLAN.exists() and not (O/'SHA256.txt').exists()
    ids=identity(g);pins=get('REGISTRATION')['pins']
    for k,h in get('FIGURE_PLAN')['pins'].items():assert pins.setdefault(k,h)==h
    for f in files()|{E/'t1136_close.py'}:
        h=x.sha(f);assert pins.setdefault(rel(f),h)==h
    verify(pins,g);guard(g)
    x.write(PLAN,dict(pins=pins,prior_status=x.sha(STATUS),retired=ids,max_bytes=16*2**20,seconds=120,
          resources=g.stats(),**x.identity(),**BASE))
    print('close plan',len(pins),x.sha(PLAN))
def report():
    root='../../../runs/t817_direction_control/t1136_handoff/'
    def links(seq):return ' · '.join(f'[{a}]({root}{b})' for a,b in seq)
    res=get('RESULT');audit=get('INDEPENDENT');profiles=res['profiles'];rows=get('CASES');q=profiles['all']
    k=max(rows,key=lambda k:rows[k]['test_support']['distance']);z=rows[k]
    lines=['# T1136　保持一拍驱动的动作距离合格，同拍训练邻居为零','',
       '**128/128 个候选都在冻结距离上限内，但只与 3 个不同的 TRAIN 动作相邻，且都来自 k=5。** 干预时刻为 k=6。原冻结查询在这一拍均有邻居，换成保持驱动后均失去同拍邻居。二维动作距离门通过，状态条件下的价值与风险仍无直接验证。没有发出新控制指令或启动训练。','',
       '[事前协议](T1136_HANDOFF_PROTOCOL.md) · '+links([('登记与来源','REGISTRATION.json'),('计算前冻结动作','FROZEN.json'),('逐条原件','CASES.json'),('独审','INDEPENDENT.json')]),'',
       f'![冻结动作空间中的最近距离与邻域来源]({root}handoff.png)','',
       links([('矢量图','handoff.svg'),('图中点值与来源统计','FIGURE.json')])+'。左图每个交回点各有一个原查询与一个保持驱动的候选。部分点重叠。右图按唯一二维动作计邻居，同拍指来源索引与当前 k=6 相同，不要求同一历史。','',
       '## 1　如何构造可比较的动作','',
       '针对 [T1135](T1135_VELOCITY_REPORT.md) 观察到的交回后前进距离高估，只考察一个预先指定的改变。在 [T1130](T1130_TURN_REPORT.md) 的五拍 L 或 R 干预之后，取第 600 步完成时冻结策略的原查询 (d, s)，仅把 k=6 的驱动改为 0.76，保持各自的 s。拟作用于第 601–700 步，共 200 ms。原卡和反射各 32 张，每卡两个交回点，合计 128，来自同一批 8 个已见 TRAIN 族。未用结局筛卡。','',
       '所有候选的转向与各自原查询在 float32 下逐位相同，驱动均发生变化，增量 +0.218635 至 +0.255886。前五拍固定转向的符号只定义此前历史。候选的转向来自本条原查询，不能用旧固定动作代替。','',
       '检索五批按原物理来源去重的记录。T1109、T1110、T1111 各 160 条，T1124 计 64 条，T1130 计新采 128 条。核对 672 条记录的卡片、冻结策略身份、前 600 步字节散列、七帧和查询、前六拍指令。无交回前缺失。只有原卡 L 的 32 个交回点有其他完全相同前缀的记录，各 4 条，均来自 [T1109](T1109_FORK_PROTOCOL.md)。其余 96 点没有同前缀替代记录。','',
       '在这 128 条同前缀替代记录中，64 条驱动相同而转向不同，另外 64 条两个分量都不同。与候选完全相同的为 0。这里的 128 条替代记录集中在 32 个交回点，与 128 个目标点是不同分母。结论仅限上述原件。','',
       '## 2　覆盖来自哪里','',
       '按[原始合同](../../../runs/t817_direction_control/t1098_readout/preflight/support_contract.json)复原 4,437 行中的 2,214 行 TRAIN，仅取 709 个完整窗口，去重后 677 个归一化动作。留一最近距离的第 644 小为 0.0618029965255788。原查询最大最近距离为 0.01436945，候选范围为 0.04926954–0.06148816。按未舍入距离判门。','',
       f"最接近上限的是 {k}，候选为 ({z['candidate'][0]:.8f}, {z['candidate'][1]:.8f})，余量 {res['radius']-q['worst']:.9f}。其唯一邻居来自 T1097-F0061 的 k=5。按固定转向逐个解析原支持圆盘的水平截线，128 条原查询到候选的驱动线段均无缺口。该线段只是二维动作空间内的几何检查，不代表执行器的实际轨迹。",'',
       '原查询每个有 224–418 个不同动作邻居，均含 k=5 和 k=6。候选中 64 个只有 1 个邻居，64 个各有 2 个。所有候选的邻居并集只有三个，按原动作表从零编号为 658、667、669，来源仅为 T1097-F0023、T1097-F0061。候选和原查询的邻域在 128 个交回点均共享至少一个来源族，但共享来源族不能推出共享状态或相同历史。零同拍邻居是来源诊断，未改变预注册的距离判据。','',
       '| 分组 | 交回点 | 有旧同前缀替代的点 | 原查询超距 | 候选超距 | 候选最大距离 | 候选有 k=6 邻居 | 线段有缺口 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
    for tag in ['all','O','M','L','R','OL','OR','ML','MR']+sorted(k for k in profiles if k.startswith('F')):
        p=profiles[tag]
        lines.append(f"| {'全部' if tag=='all' else tag} | {p['n']} | {p['with_alt']} | {p['old_out']} | {p['out']} | {p['worst']:.9f} | {p['at_k6']} | {p['disconnected']} |")
    lines+=['','O 为原卡，M 为同族反射，L、R 为交回前负转和正转。F 行按 T1109 族分层。各层重叠，不增加独立样本。','',
       '## 3　独审和下一步','',
       '登记前只读定位时，T1109 根目录没有单独读回文件。已核实其 160 对原件由 [T1110 联合账本](../../../runs/t817_direction_control/t1110_natural/analysis/SHA256.txt) 覆盖。沿用原账本，未补写历史。登记核验 159 个已退出的 PID 与启动时刻组合、两组写锁、原生锁、同胞核及服务。两路各处理 4,704 个决策包和 403,200 行前缀散列，均未读取下一拍结果用于候选构造。','',
       f"主路以 GPU 双精度计算动作距离和解析截线并合并区间。独审从独立的目录映射、原决策包、原清单重建，用 CPU 标量距离与端点扫描复算。两路各过 4 个合成检查，身份、动作、邻居编号、来源、分母与结论相同。逐条最大数值差 {audit['case_error']:.3g}，汇总最大差 {audit['summary_error']:.3g}。原始读回只证明计算可复核。",'',
       '下一候选为严格同前缀的单拍固定反事实。在这 128 个交回点分别只施加已冻结的驱动改变，转向用当拍冻结查询，从 k=7 恢复同一冻结策略。原 L/R 对照与自然 N 只读复用，不重跑旧臂。须先检索和另行登记预算、装配、实际命令、独审及停止规则。任何前缀、分叉步、控制执行、支持距离或身份不符均停止。要同时检查首拍前进距离、后人首破与前人风险迁移、原达标丢失、双人全程 50 mm、接触、越界、到达、超时及删失。按同前缀从第 601 步起比较原生累计回报、共同步段和额外尾段，不以扣项回报训练。原卡、反射、方向和自然后碰分母分开，不准逐卡择优。本轮没有登记或发出物理任务。','',
       '[T1091-R1](T1091_MIN_REV1_PROTOCOL.md) 和[训练前硬门](T1113_ACTOR_DECISION.md)继续生效。风险头完整窗后碰检出 1/6，Q 排序 884/972，原行为仍有 44/837 超距。[T1130](T1130_TURN_REPORT.md) 的 51/60 对偏碰与等长无碰 9/24 对错选均未解决。不能把 128 个候选的局部距离通过当作原行为支持修复。保持 [T1132](T1132_POSE_ERROR_REPORT.md) 单项限制。零新仿真、策略查询、辅助拟合、优化器和 Actor 更新，未测真实动作效果、新布局和新策略闭环收益。远端未核。','',
       links([('主结果','RESULT.json'),('独立复算','INDEPENDENT.json'),('制图登记','FIGURE_PLAN.json'),('本地读回','LOCAL_READBACK.json'),('逐件散列','SHA256.txt'),('收据','RECEIPT.sha256')]),'']
    return '\n'.join(lines)
def entry():
    d='day_20261206/global_static_fixed_panel/';r='../runs/t817_direction_control/t1136_handoff/'
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    return (f'{now} **T1136 第一拍仅保留驱动，128/128 通过原动作距离门，同拍训练邻居 0/128。仅入口通过，Actor NO-GO。** '
        f'[报告]({d}T1136_HANDOFF_REPORT.md) · [图]({r}handoff.png) · [协议]({d}T1136_HANDOFF_PROTOCOL.md) · [登记]({r}REGISTRATION.json) · '
        f'[冻结对照]({r}FROZEN.json) · [逐条原件]({r}CASES.json) · [主结果]({r}RESULT.json) · [独审]({r}INDEPENDENT.json) · [本地读回]({r}LOCAL_READBACK.json) · [逐件散列]({r}SHA256.txt)\n\n'
        '已见 T1109 八族原卡与反射共 64 卡，L、R 各 64 个交回点。查五批 672 条，32 个原卡 L 各有 4 条旧同前缀替代，但无一与本候选完全相同。固定 k=6 查询转向，驱动保持 0.76，128 条候选驱动均与原查询不同，候选最远 0.061488163，原上限 0.061802997。直线段均无缺口。原查询各有 224–418 个唯一动作邻居，均含 k=6。候选各 1–2 个，合计只有 3 个不同动作、2 个来源族，全部 k=5。未验证状态条件支持。GPU 与 CPU 独审通过。风险、Q、原行为支持和真实回报方向冲突不变。零新增仿真、查询、辅助拟合、优化器与 Actor 更新，闭环收益未测。远端未核。\n\n'
        '下一候选先检索和单独登记同前缀的单拍固定反事实。仅在 L/R 全部 128 个交回点的 k=6 保持驱动 0.76 并用当拍冻结转向，k=7 起恢复同一冻结控制。原 L/R 和 N 不重跑，核前 600 步、七帧查询、指令及执行差异和全程支持。同前缀从 601 步计 G 与共同窗和额外尾段，保留两侧、自然后碰转前碰、原达标丢失、全程双人 50 mm 和删失。不得逐卡选臂或发动作条件车姿验证、新布局或 Actor。尚未登记物理任务，不重跑 T1136。\n\n')
def ledger(p,items):
    with p.open('x') as f:
        for k,h in sorted(items.items()):f.write(f'{h}  {k}\n')
    subprocess.run(['sha256sum','-c','--quiet',str(p)],cwd=x.ROOT,check=True,timeout=60)
def close(g,stack):
    plan=x.read(PLAN);retired(plan)
    assert plan['retired']==identity(g) and plan['cpu']==[14] and all(plan[k]==b for k,b in BASE.items())
    pins=plan['pins'].copy();verify(pins,g)
    assert {rel(f) for f in files()}-set(pins)=={rel(PLAN)}
    old=STATUS.read_bytes();assert hashlib.sha256(old).hexdigest()==plan['prior_status']
    doc=report();head=entry();links=[]
    for folder,txt in [(D,doc),(STATUS.parent,head)]:
        for target in re.findall(r'\]\(([^)]+)\)',txt):
            q=(folder/target).resolve();assert q.is_relative_to(x.ROOT)
            assert q.is_file() or q in (REPORT,O/'LOCAL_READBACK.json',O/'SHA256.txt',O/'RECEIPT.sha256'),q
            links.append(q)
    for path,text in [(REPORT,doc),(O/'STATUS_ENTRY.md',head)]:
        with path.open('x') as f:f.write(text)
        assert path.read_text()==text;pins[rel(path)]=x.sha(path)
    pins[rel(PLAN)]=x.sha(PLAN)
    verify(pins,g);guard(g);ledger(O/'SHA256.txt',pins)
    complete=head.encode()+old
    used=sum(f.stat().st_size for f in [*files(),*D.glob('T1136*'),*E.glob('t1136*.py')])+len(head.encode())
    assert used+len(complete)+65536<plan['max_bytes']==16*2**20
    a=get('INDEPENDENT');d=get('RESULT')
    receipt=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',audit=a['status'],gates=a['gates'],files=len(pins),
        report_sha=x.sha(REPORT),sha256_list=x.sha(O/'SHA256.txt'),links=len(links),bytes_before_receipt=used,budget=plan['max_bytes'],
        retired=plan['retired']+[[plan['pid'],plan['ticks']]],status_before=plan['prior_status'],status_after=hashlib.sha256(complete).hexdigest(),
        split=get('REGISTRATION')['split'],old_trajectories=672,candidates=128,same_prefix_exact=0,
        test_outside=0,segment_gaps=0,same_step_neighbors=0,unique_test_neighbors=3,neighbor_source_families=2,
        candidate_max_distance=a['profiles']['all']['worst'],original_max_distance=a['profiles']['all']['old_worst'],
        radius=a['loo'],frames=a['frames'],tick_lines=a['tick_lines'],case_error=a['case_error'],group_error=a['summary_error'],
        gpu=d['resources']['gpu_name'],peak_device_bytes=d['resources']['peak_bytes'],resources=g.stats(),**x.identity(),**BASE)
    x.write(O/'LOCAL_READBACK.json',receipt)
    assert get('LOCAL_READBACK')==receipt
    ledger(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in [O/'LOCAL_READBACK.json',O/'SHA256.txt']})
    assert all(p.is_file() for p in links)
    temp=O/'NEW_STATUS.tmp'
    with temp.open('xb') as f:
        f.write(complete);f.flush();os.fsync(f.fileno())
    assert x.sha(temp)==receipt['status_after'] and x.sha(STATUS)==plan['prior_status']
    g.check(True);assert not (O/'STOP').exists() and time.monotonic()-g.start<120
    os.replace(temp,STATUS)
    assert STATUS.read_bytes()==complete
    print('sealed',len(pins),len(links),used,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))
if __name__=='__main__':run({'plan':plan,'close':close}[sys.argv[1]])
