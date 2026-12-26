"""Seal existing T1135 outputs, no new trajectory processing."""
import datetime,hashlib,os,re,subprocess,sys,time
from t1135_io import x,O,REG,D,E,R,STATUS,BASE,check,verify,retired,rel,run
PLAN=O/'CLOSE_PLAN.json'
REPORT=D/'T1135_VELOCITY_REPORT.md'
def get(k):return x.read(O/(k+'.json'))
def digest(k):return x.sha(O/(k+'.json'))
def files():return {p for p in O.rglob('*') if p.is_file()}
def guard(g):
    check(g);assert time.monotonic()-g.start<120 and not (O/'RECEIPT.sha256').exists()
def identity(g):
    guard(g)
    assert x.sha(STATUS)==get('REGISTRATION')['prior_status']
    assert digest('REGISTRATION')=='df4a115556ed1aa928d56026424789d0bd48f624226e6bf8b4f2a4946b8ee6cf'
    assert digest('RESULT')=='64825686a4ba45a68344226d49f217c572e11dc27fe423a4319216d54845e294'
    assert digest('INDEPENDENT')=='510c248554d9dcc3ab8ac6cb16e9118fbc7ceea38cc2faa13678112182532574'
    assert digest('FIGURE')=='65e4f232016675a9dee64ed02872b617034aa905278574385f42d4da76f72232'
    ids=set()
    for name in 'REGISTRATION START FORECAST RESULT AUDIT_START INDEPENDENT FIGURE_PLAN FIGURE'.split():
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
    d,a,f,w=map(get,['RESULT','INDEPENDENT','FIGURE','FORECAST'])
    assert get('REGISTRATION')['wall_ns']<get('START')['wall_ns']<w['wall_ns']<d['wall_ns']<get('AUDIT_START')['wall_ns']<a['wall_ns']<get('FIGURE_PLAN')['wall_ns']
    assert (w['pid'],w['ticks'])==(d['pid'],d['ticks']) and w['sha']==x.sha(O/'PREDICTIONS.npy')
    for names,field,src in [('START RESULT AUDIT_START INDEPENDENT','reg','REGISTRATION'),('RESULT INDEPENDENT','cases','CASES'),
                            ('RESULT INDEPENDENT','forecast','FORECAST'),('AUDIT_START INDEPENDENT','result','RESULT')]:
        assert all(get(n)[field]==digest(src) for n in names.split())
    assert a['status']=='PASS_RECONSTRUCTION' and a['gates']==d['gates']==dict(pre=False,post=True,strict=False,improve=False)
    assert a['forecast_points']==172800 and a['class_disagreements']==0 and max(a[k] for k in ['forecast_error','case_error','group_error'])<=1e-8
    assert a['profiles']['FN']['dominant']=={'post':19}
    for v in [d,a]:
        assert v['lines']==167841 and v['frames']==1344 and v['poses']==1041 and v['segments']==438 and v['tests']==4
        assert v['packet_error']==0 and v['clipping_saturation']==[[[0]*4]*2]*2
        assert max(v['decision_clock'],v['tick_clock'])<=1e-10 and v['prior_error']<=1e-8
        assert v['profiles']['all']['rear']['V']['counts']==dict(TP=92,FN=19,TN=65,censored=16)
        assert v['profiles']['all']['either']['V']['counts']==dict(TP=142,FN=9,FP=4,TN=37)
        for z in v['profiles'].values():
            for task in ['rear','either']:assert z[task]['V']==z[task]['J']==z[task]['E']
    assert all(f[k]==x.sha(O/('velocity.'+k)) for k in ['png','svg']) and len(f['points'])==19
    assert all(r['E']['labels']==r['J']['labels']==r['V']['labels'] for r in get('CASES').values())
    return [list(q) for q in sorted(ids)]
def plan(g,stack):
    assert not REPORT.exists() and not PLAN.exists() and not (O/'SHA256.txt').exists()
    ids=identity(g);pins=get('REGISTRATION')['pins']
    for k,h in get('FIGURE_PLAN')['pins'].items():assert pins.setdefault(k,h)==h
    for f in files()|{E/'t1135_close.py'}:
        h=x.sha(f);assert pins.setdefault(rel(f),h)==h
    verify(pins,g);guard(g)
    x.write(PLAN,dict(pins=pins,prior_status=x.sha(STATUS),retired=ids,max_bytes=16*2**20,seconds=120,
          resources=g.stats(),**x.identity(),**BASE))
    print('close plan',len(pins),x.sha(PLAN))
def report():
    d=get('RESULT');a=get('INDEPENDENT');s=d['profiles'];points=get('FIGURE')['points']
    root='../../../runs/t817_direction_control/t1135_velocity/'
    def links(items):return ' · '.join(f'[{n}]({root}{p})' for n,p in items)
    def extent(row):
        n,lo,med,hi,pos,neg=row
        return f'{med*1000:.5g} [{lo*1000:.5g}, {hi*1000:.5g}]，{pos}/{neg}/{n-pos-neg}'
    lines=['# T1135　交回时改用瞬时速度没有补回后方漏报','',
       '**19 次漏报全部保留。** 在冻结网络接回控制后的 0.6 s 窗内，即使用交回时真实的瞬时速度和偏航率，恒速外推仍在这 19 次首次破线时高估后方平面净空 6.575–16.217 mm。交回前的平均估速差和观测编码差在每一条上都较小。19 次里有 10 次前方也报警，单看联合指标只会发现剩下 9 次。','',
       '[预注册协议](T1135_VELOCITY_PROTOCOL.md) · '+links([('登记','REGISTRATION.json'),('逐条原件','CASES.json'),('汇总','RESULT.json'),('独立复算','INDEPENDENT.json')]),'',
       f'![19 次漏报的净空误差与分段前向位移误差]({root}velocity.png)','',
       links([('矢量图','velocity.svg'),('制图点值','FIGURE.json')])+'。按交回后实际首破时间排序，卡号省略 T1109 前缀。左图蓝点为过去两帧平均估速产生的净空差，红点为交回后恒速外推与实测平面车姿的净空差。右图是以交回朝向为正的前向位移误差，分成首个 200 ms 与余下时间。两图所示距离不能相加。','',
       '## 1　冻结对照及分母','',
       '沿用 [T1130](T1130_TURN_REPORT.md) 的 8 个已见 TRAIN 族。原卡 O、同族反射 M 各 32 张，每卡 N 为自然控制，L、R 为第 1 至 5 拍驱动 0.76、转向分别 −0.90、+0.90 的固定干预。第 6 拍由各自历史下的同一冻结策略接回。N 在相同时刻作对照。反射和三臂均不增加独立布局数。','',
       '在第 600 步即 1.2 s 一次性判断第 601–900 步是否出现严格小于 50 mm 的净空。E 用第 500、600 步位姿差，V 只把估速换为策略可见的包内纵横速度和局部 z 角速度，J 用真实瞬时世界平面速度及姿态修正后的偏航率。V 是唯一待检替换，J 只用于归因。三者均保持世界速度和偏航率不变，使用相同的名义车身与后轮三框。绝对车姿和行人状态为离线特权，整套外推不能当成 Actor 可见预测器。前方沿用 [T1131](T1131_WHEEL_NOTE.md) 的独立报警。','',
       '**改进门、零漏零误门均失败。** 三种估速逐条给出相同的窗口分类。原卡仍漏 9 次，反射仍漏 10 次。后方与联合均未丢失旧命中，没有新增误报，也没有修复漏报。联合仍有 4 次误报。下面每行依次为命中、漏报、误报、真阴性、删失。提前量取实际首破步减去 600，满 100 步即至少 200 ms。预测的首次跨线时刻另存，不能当成发出预警的时刻。','',
       '| 分组 | 轨迹 | 后方 TP/FN/FP/TN/删失 | 提前 ≥200 ms 的后方命中 | 联合 TP/FN/FP/TN/删失 | 提前 ≥200 ms 的联合命中 |',
       '|---|---:|---|---:|---|---:|']
    for tag in ['all','O','M','N','L','R','ON','OL','OR','MN','ML','MR','masked','both_miss']:
        z=s[tag];row=[dict(all='全部',masked='前方掩盖',both_miss='联合漏报').get(tag,tag),str(z['n'])]
        for task in ['rear','either']:
            v=z[task]['V'];row.extend(['/'.join(str(v['counts'].get(k,0)) for k in ('TP','FN','FP','TN','censored')),str(v['lead100'])])
        lines.append('| '+' | '.join(row)+' |')
    lines+=['','后方可比 176 条含 111 阳性与 65 完整阴性，另有 16 条提前终止且尚未见后方破线，其后方预测报警数为 0，不能计真阴性。这 16 条均已见前方事件，所以联合分母为 192。N、L、R 与 O、M 分层均有重叠，末两行只拆分原后方漏报。','',
       '## 2　速度编码和净空分解','',
       '三份来源单位表各核 120 维。第 500、600 步共 384 个包，零基索引 53、54 为偏航平面坐标下的 m/s，55 乘 2 为局部 z 角速度 rad/s，56 为平面速率。四项均无剪裁或饱和，按 float32 还原误差为 0。交回时局部 z 角速度与真实偏航率的最大绝对差为 2.664×10⁻⁶ rad/s。两路分别使用欧拉角导数和投影前向轴的复数微分。','',
       'P 取相同时刻的实测车姿平面三框净空。原误差 E−P 分成 E−J 与 J−P。V−J 单列，只表示用观测替代真实瞬时速度的增量。阳性取首次实测破线步，阴性取第 900 步，删失只取最后可见步。各格给出中位数 [最小值, 最大值]，单位 mm，随后是正/负/平的条数。绝对值 ≤10⁻¹⁰ m 计平。','',
       '| 组 | n | E−J 过去平均估速 | J−P 交回后恒速误差 | V−J 观测替换 | 交回后主导 |',
       '|---|---:|---|---|---|---:|']
    for tag,title in [('FN','漏报'),('TP','命中'),('TN','真阴性'),('comparable','全部可比'),('censored','删失末步')]:
        v=s[tag];lines.append(f"| {title} | {v['n']} | "+' | '.join(extent(a) for a in v['terms'])+f" | {v['dominant'].get('post',0)} |")
    lines+=['','19/19 满足 J−P > |E−J| + |V−J| + 10⁻¹⁰ m，交回后主导门通过，交回前主导门失败。V−J 在这 19 条上绝对值最大约 0.000037 mm。完整阴性中也有 59/65 条满足交回后主导，且评估时刻与阳性不同。该条件本身不能识别破线，也不能据此设统一净空补偿。这里以平面车姿为参照，倾斜几何残差见 [T1134](T1134_PROJECTION_REPORT.md)。','',
       '## 3　误差在何时出现','',
       '原后方漏报全部在交回后 324–590 ms 首次破线。固定交回朝向，瞬时恒速对前进距离的高估在首个 200 ms 已出现 19/19 次，中位 3.492 mm，范围 1.383–4.234 mm。此后到首破步又高估 6.224–17.743 mm，中位 10.580 mm。累计中位 14.072 mm，范围 10.246–20.918 mm。各列分别取中位数，不能相加推算累计中位数。','',
       '按首破步截尾，第一、二、三段的实际平均前向速度中位数分别为 85.694、54.768、60.145 mm/s，分母依次为 19、19、15。最早的四次均为负转快速端，第二段已经破线，没有第三段。其余 15 条的第三段也只到首破步。各段长度与组成不同，不能据此宣称第三段普遍回升。沿交回方向的位移变化不能单独证明驱动指令导致减速，转向、惯性和接触前车体动态仍需区分。[T1132](T1132_POSE_ERROR_REPORT.md) 只换实测纵移仍仅解释 15/19，本次未满足其单项放行要求。','',
       '## 4　复核、局限与下一步','',
       f"两路各核 1,344 个决策包，预警只用到 k=6 的决策前信息。各顺序读 167,841 行，解析 1,041 个时点，按目标截成 438 段。每路先过 4 项合成检查。GPU 双精度主路与独立 CPU 标量算法在 172,800 个预测点逐步同侧，最大距离差 {a['forecast_error']:.3g} m，逐条字段最大差 {a['case_error']:.3g}，分组最大差 {a['group_error']:.3g}。两路共享原日志和原定标签。独审通过只说明数值可复现。",'',
       '下一候选是在已见 L、R 两组的全部 128 个交回点先核单一分段驱动对照的可行性。保持已有五拍历史和交回时的原查询转向，只把交回后第一拍驱动保持在原来的 0.76，随后恢复冻结控制。先核已有同前缀对照、指令实际差异及原 677 点支持距离，任一超距即停止，不按结局选卡、不换幅度。须另行检索和登记，当前没有发出新物理任务。若获准做固定反事实，仍须同时核对后碰转前碰、自然达标丢失、双人全程 50 mm 和真实回报，不能把延后破线当成成功。不得启动动作条件车姿验证。','',
       '原 [T1091-R1](T1091_MIN_REV1_PROTOCOL.md) 和[后续训练门](T1113_ACTOR_DECISION.md) 仍有效。完整窗后碰检出 1/6，Q 排序 884/972，至少需 924，原行为 44/837 超距。真实回报在 51/60 个接触差异对中偏碰，在等长无碰达标差异对中仍有 9/24 错选。Actor 为 NO-GO。零新增仿真、查询、辅助拟合、优化器和 Actor 更新，未测新布局或策略闭环收益。远端未核。','',
       links([('逐步预测','PREDICTIONS.npy'),('轨迹顺序与列','FORECAST.json'),('制图登记','FIGURE_PLAN.json'),('本地读回','LOCAL_READBACK.json'),('逐件散列','SHA256.txt'),('收据','RECEIPT.sha256')]),'']
    return '\n'.join(lines)
def entry():
    d='day_20261206/global_static_fixed_panel/';r='../runs/t817_direction_control/t1135_velocity/'
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    return (f'{now} **T1135 瞬时速度补回后方漏报 0/19。交回后恒速外推误差逐条主导 19/19，改进门失败，Actor NO-GO。** '
       f'[报告]({d}T1135_VELOCITY_REPORT.md) · [图]({r}velocity.png) · [协议]({d}T1135_VELOCITY_PROTOCOL.md) · [登记]({r}REGISTRATION.json) · '
       f'[逐条原件]({r}CASES.json) · [主结果]({r}RESULT.json) · [独审]({r}INDEPENDENT.json) · [本地读回]({r}LOCAL_READBACK.json) · [逐件散列]({r}SHA256.txt)\n\n'
       '仅原 8 个已见 TRAIN 族 192 条，交回前两帧差分、包内瞬时速度、真实瞬时速度及偏航率三法窗口分类逐条相同。后方 TP 92、FN 19、TN 65、FP 0、删失 16，联合 TP 142、FN 9、FP 4、TN 37。19 条首破步交回后恒速高估平面净空 6.575–16.217 mm，中位 10.828 mm。前进距离首 200 ms 高估中位 3.492 mm，其后至首破又高估中位 10.580 mm。完整阴性也有 59/65 条交回后误差主导。不能用统一扣减。GPU 与独立 CPU 在 172,800 个点逐步同侧。原回报方向、风险、Q、支持与双人全程门仍未解决。零仿真、查询、辅助拟合、优化器及 Actor 更新，闭环收益未测。远端未核。\n\n'
       '下一候选先检索及登记，只做已见 L、R 全部 128 个交回点的一拍分段驱动支持预检。固定原查询转向，仅将第一拍驱动保持在原 0.76。先查已有同前缀、指令差异和冻结的原 TRAIN 677 点支持，任一超距即止，不换幅度、不挑卡。尚未登记或采集。不得重跑 T1135、发动作条件车姿验证、新布局或启动 Actor。\n\n')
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
    used=sum(f.stat().st_size for f in [*files(),*D.glob('T1135*'),*E.glob('t1135*.py')])+len(head.encode())
    assert used+len(complete)+65536<plan['max_bytes']==16*2**20
    a=get('INDEPENDENT');d=get('RESULT')
    receipt=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',audit=a['status'],gates=a['gates'],files=len(pins),
        report_sha=x.sha(REPORT),sha256_list=x.sha(O/'SHA256.txt'),links=len(links),bytes_before_receipt=used,budget=plan['max_bytes'],
        retired=plan['retired']+[[plan['pid'],plan['ticks']]],status_before=plan['prior_status'],status_after=hashlib.sha256(complete).hexdigest(),
        split=get('REGISTRATION')['split'],new_layouts=0,episodes=192,positive=111,negative=65,censored=16,
        fixed=a['profiles']['all']['rear']['V']['fixed'],missed=a['profiles']['all']['rear']['V']['counts']['FN'],
        post_dominant=a['profiles']['FN']['dominant']['post'],forecast_error=a['forecast_error'],case_error=a['case_error'],
        group_error=a['group_error'],lines=a['lines'],frames=a['frames'],points=a['forecast_points'],segments=a['segments'],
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
