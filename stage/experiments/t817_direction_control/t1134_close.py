"""Receipt and report only. Publish against the pre-registered predecessor hash."""
from collections import Counter
import datetime,hashlib,os,re,subprocess,sys
from pathlib import Path
from t1134_io import x,O,H,D,E,R,REG,STATUS,BASE,rel,retired
from t1134_figure_r1 import guard,recheck,resume,comparable,FAIL
SEAL=O/'CLOSE_PLAN.json'
REPORT=D/'T1134_PROJECTION_REPORT.md'
def read(n):return x.read(O/(n+'.json'))
def sha(n):return x.sha(O/(n+'.json'))
def allfiles():return {f for f in O.rglob('*') if f.is_file()}
def identity_check(g):
    guard(g)
    assert x.sha(STATUS)==read('REGISTRATION')['prior_status']
    assert sha('REGISTRATION')=='c3e6210a98eec0c5117f449a999833d1b73bcb455399790e46144d4cf2794e48'
    assert sha('INDEPENDENT')=='8f08309fb66493c61f8cfb2d8e5a2836ff915025dce87c9c082ef45c2fd7a62e'
    assert sha('SCALE_INDEPENDENT')=='112113dfc1d0cc422b5c268a14b5ca68bab242f82e7434fa22d9ab50ddb3e723'
    assert sha('FIGURE')=='500ee91d6d94d0670ecd92b21ed88e40a1654f47d9e0b77c747102303d0ab48f'
    retired_ids=set()
    for n in ('REGISTRATION START RESULT AUDIT_START INDEPENDENT SCALE_PLAN SCALE_START SCALE SCALE_AUDIT_START '
              'SCALE_INDEPENDENT FIGURE_PLAN FIGURE').split()+[FAIL.stem]:
        v=read(n);retired(v);retired_ids.add((v['pid'],v['ticks']))
        assert v['cpu']==[14] and all(v[k]==b for k,b in BASE.items()),n
        if 'resources' in v:
            a=v['resources'].get('cpu_guard',v['resources'])
            assert a['cpu']==14 and a['sibling']==30 and a['minimum_available_GiB']>4
            assert a['elapsed_s']<=(120 if n.startswith(('FIGURE','SCALE')) else 210)
    assert len(retired_ids)==8
    for s,t,limit in [('START','RESULT',210),('AUDIT_START','INDEPENDENT',210),('SCALE_START','SCALE',120),
                       ('SCALE_AUDIT_START','SCALE_INDEPENDENT',120),('FIGURE_PLAN','FIGURE',120)]:
        u=read(s);v=read(t)
        assert (u['pid'],u['ticks'])==(v['pid'],v['ticks'])
        assert v['plan' if t=='FIGURE' else 'start']==sha(s) and 0<=v['wall_ns']-u['wall_ns']<limit*10**9
    for items,field,source in [('START RESULT AUDIT_START INDEPENDENT','reg','REGISTRATION'),
                               ('AUDIT_START INDEPENDENT','result','RESULT'),('RESULT INDEPENDENT','cases','CASES'),
                               ('SCALE_START SCALE','plan','SCALE_PLAN'),('SCALE_AUDIT_START SCALE_INDEPENDENT','source','SCALE')]:
        assert all(read(n)[field]==sha(source) for n in items.split())
    d,a,s,b,f=map(read,['RESULT','INDEPENDENT','SCALE','SCALE_INDEPENDENT','FIGURE'])
    assert d['steps']==a['steps']==x.sha(O/'STEPS.npy')
    assert a['status']=='PASS_RECONSTRUCTION' and b['status']=='PASS_ARITHMETIC'
    assert a['gates']==d['gates'] and a['gates']['F']==dict(first=True,ticks=True)
    assert comparable(a['groups'],d['groups']) and b['summary']==s['summary']
    assert a['lines']==d['lines']==167841 and b['ticks_read']==a['seen']==d['seen']==52641
    assert a['step_error']<=1e-8 and b['error']<=1e-10 and b['dominant']==19
    assert b['summary']['FN']['complete']==b['summary']['FN']['stable']==19
    assert f['counts']==[[10,84,17],[0,107,4],[0,111,0]]
    assert all(f[suffix]==x.sha(O/('projection.'+suffix)) for suffix in ['png','svg'])
    assert read('FIGURE_PLAN')['prior_failure']==x.sha(FAIL)
    assert x.read(FAIL)['phase']=='draw' and 'AssertionError' in x.read(FAIL)['trace']
    return [list(t) for t in sorted(retired_ids)]
def plan(g,stack):
    assert not SEAL.exists() and not REPORT.exists() and not (O/'SHA256.txt').exists()
    ids=identity_check(g)
    pins={}
    for name in ['REGISTRATION','SCALE_PLAN','FIGURE_PLAN']:
        for k,h in read(name)['pins'].items():assert pins.setdefault(k,h)==h,k
    prior={s[66:]:s[:64] for s in (R/'t1133_history/SHA256.txt').read_text().splitlines()}
    for f in [E/'t1102_packet.py',E/'t965_policy.py',E/'t1091_r1_cold.py']:
        assert x.sha(f)==prior[rel(f)]
        pins[rel(f)]=prior[rel(f)]
    for f in [*allfiles(),Path(__file__).resolve(),*D.glob('T1134*'),*E.glob('t1134*.py')]:
        h=x.sha(f)
        assert pins.setdefault(rel(f),h)==h
    recheck(pins,g)
    x.write(SEAL,dict(pins=pins,retired=ids,prior_status=x.sha(STATUS),max_bytes=read('REGISTRATION')['cap']['bytes'],
        scope='report, SHA-256 readback and status only',seconds=120,resources=g.stats(),**x.identity(),**BASE))
    print('plan',len(pins),x.sha(SEAL))

def render():
    d,a,c,s,b,fig=map(read,['RESULT','INDEPENDENT','CASES','SCALE','SCALE_INDEPENDENT','FIGURE'])
    path='../../../runs/t817_direction_control/t1134_projection/'
    def links(pairs):
        return ' · '.join('['+name+']('+path+file+')' for name,file in pairs)
    lines=['# T1134　实测车姿下的后方净空重建与提前预警误差','',
       '**按车身和后轮的实际倾角做水平投影，后方 111 次首次破线全部与封存记录同一步，52,641 个可见步无一次分处 50 mm 两侧。交回时的旧预测仍漏报 19 次。** 这些漏报都观察满了 0.6 秒。即使把各自实测路径上最大的几何改变量逐步向危险方向扣除，19 条预测仍全部高于 50 mm。','',
       '![首破步对齐和 19 次漏报的净空差](%sprojection.png)'%path,'',
       links([('矢量图','projection.svg'),('图中数值及轨迹键','FIGURE.json')])+' · [事前协议](T1134_PROJECTION_PROTOCOL.md) · [量级对照登记](T1134_SCALE_NOTE.md) · [制图接续](T1134_FIGURE_CONTINUATION.md)','',
       '图 A 按每条轨迹的首次后方破线计数。图 B 为看过主结果后的量级对照，对数纵轴，横向按旧预测最小净空超出 50 mm 的量从小到大排。每对点来自同一条轨迹，连接线不表示时间。','',
       '## 1　重建条件与判据','',
       '仅使用 [T1130](T1130_TURN_REPORT.md) 的 8 个已见 TRAIN 族。宽窄间距、后人慢快、原卡 O 和同族反射 M 合计 64 卡。每卡自然控制 N、五拍负转 L、五拍正转 R 三条记录，主路与独审各一次。L/R 驱动固定 0.76，转向分别为 −0.90、+0.90，1.2 秒交回同一个冻结 Actor。反射、速度对子与不同臂不能当作独立族。没有新采集。','',
       '第 601 至 900 步，每步 2 ms，提前终止即截断。按原 gap 严格小于 0.05 m 判定。后人 111 条阳性、65 条完整阴性、16 条未观察满窗且未破线，三者合计 192 条。阳性包含 28 条破线后提前终止的记录，已观察到的事件保留。其余 16 条只报告可见步，不推断尾段。原生接触置零与步后三维表面净空不同的步有 28 个。','',
       '三种方法都使用每个时刻的实测车姿和后人真值。P 是原偏航三框。C 只按真实安装位置和车体姿态修正后轮中心，轮廓仍为水平矩形。F 进一步使用车身八角投影凸包和两只倾斜轮柱的投影。轮柱投影为轴段与椭圆的和。GPU 以 12 条边和乘子二分求距，CPU 以投影顶点全点对和椭圆参数角二分复核。F 只覆盖车身和两后轮，忽略高度分离，另外 23 个部件未建模。结果只限本批后人和已记录离散时刻。','',
       '## 2　先看首步，再看整窗','',
       '| 方法 | 早判 | 同步 | 晚判 | 窗内未见 | 完整阴性误报 | 删失前破线 | 漏判步 | 误判步 | 首步门 / 逐步门 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for m in 'PCF':
        v=d['groups'][m]['all'];z=v['counts']
        t=[z.get(k,0) for k in ['early','exact','late','unseen','false','censored_hit']]
        lines.append('| '+m+' | '+' | '.join(map(str,t+[v['tick_fn'],v['tick_fp']]))+' | '+
           ' / '.join('过' if d['gates'][m][tag] else '未过' for tag in ['first','ticks'])+' |')
    lines+=['','P 的 17 个目标步分歧全部是晚判，13 条晚 2 ms、3 条晚 4 ms、1 条晚 6 ms。另有 10 条早判 2 ms，只有核对首步才能发现。三种方法在整窗是否发生破线的 176 条可比记录上都一致。由此可见，本批实测车姿下的几何改进主要提高了时刻精度。','',
       '| 实测首破最近部件 | 事件数 | P 早 / 同 / 晚 | C 早 / 同 / 晚 | F 早 / 同 / 晚 |',
       '|---|---:|---:|---:|---:|']
    events=[r for r in c.values() if r['truth']]
    assert Counter(r['P']['delta'] for r in events)=={-1:10,0:84,1:13,2:3,3:1}
    for part,label in [(23,'车身 23'),(29,'左后轮 29'),(31,'右后轮 31'),(None,'其他或并列')]:
        rows=[r for r in events if (r['parts']==[part] if part else r['parts'] not in [[23],[29],[31]])]
        def triple(m):return ' / '.join(str(sum(q[m]['outcome']==t for q in rows)) for t in ['early','exact','late'])
        lines.append('| '+label+' | '+str(len(rows))+' | '+' | '.join(triple(m) for m in 'PCF')+' |')
    lines+=['','10 次早判和 13 次晚判的最近部件均为后轮，修正轮心后全部对齐。其余 4 个晚判均为车身。两项修正的顺序已预先固定，不能把形状修正的差异进一步归因给单一姿态角。','',
        '### 分层与误差','',
        '每个方法列依次为早判、同步、晚判、逐步漏判、逐步误判。前三项的分母是各组阳性数，后两项的分母是可见物理步。TP、FN、TN 按原预警分组。联合漏报与后方漏报不同。下方各类分层相互重叠。','',
        '| 组别 | 记录 | 阳性 | 可见步 | P | C | F |','|---|---:|---:|---:|---|---|---|']
    for t in ['O','M','N','L','R','ON','OL','OR','MN','ML','MR','TP','FN','TN','censored','conflict17','controls159']:
        v=d['groups']['P'][t];n=sum(v['counts'].get(j,0) for j in ['early','exact','late','unseen'])
        def group(m):
            q=d['groups'][m][t]
            return ' / '.join(map(str,[q['counts'].get(j,0) for j in ['early','exact','late']]+[q['tick_fn'],q['tick_fp']]))
        lines.append(f"| {t} | {v['n']} | {n} | {v['evaluated_steps']} | "+' | '.join(group(m) for m in 'PCF')+' |')
    lines+=['','在原 17 个目标步，C 纠正 13 个，F 纠正 17 个。其余 159 个可比目标两者都没有新增错。目标为阳性实测首次破线步或阴性第 900 步。在这 176 个目标上，P、C、F 相对三维表面的平均绝对误差分别为 '+ '、'.join(f"{d['groups'][m]['all']['mae_m']*1000:.6g}" for m in 'PCF')+' mm。各条可见窗口最小净空列在逐卡原件，各方法的首步和最小值独立保存。','',
       '在全部可见步中，F 与三维表面仍有距离差。原 gap 未被接触置零改写的步，最大差 0.048443 mm，位于 F0005-W1-V0_O:R 第 665 步。被改写的 28 步，F 与步后表面的最大差 0.000740 mm。分类一致不能证明几何处处等价或步间安全。','',
       '### 原 17 个分歧逐条定位','',
       '编号省略 T1109 前缀。u、v 是后人相对车体中心的前向和左向位置。误差为相应读数减同一步三维表面。位置与误差均为 mm，步号为原记录绝对步。','',
       '| 轨迹 | 部件 | u / v | 真值首步 | P / C / F 首步 | P / C / F 误差 |',
       '|---|---:|---:|---:|---|---|']
    for k,r in c.items():
        if r['subset']!='conflict17':continue
        u,v=r['uv'];values=' / '.join(f"{r[m]['error']*1000:.6g}" for m in 'PCF')
        steps=' / '.join(str(r[m]['first']) for m in 'PCF')
        lines.append(f"| {k[6:]} | {r['parts'][0]} | {1000*u:.1f} / {1000*v:.1f} | {r['truth']} | {steps} | {values} |")
    lines+=['','## 3　为什么精确重建仍不足以解决 19 次旧漏报','',
       '两组数字容易混淆。17 个分歧比较同一目标步上实测平面车姿三框与三维表面。19 个漏报比较交回时的外推与整窗真实结果。两组只重叠 1 条，即 F0004-W0-V1_O:L。该条实测首次破线在第 777 步，P 到第 780 步才破线，F 在第 777 步破线。','',
       '### 同一目标步的分解','',
       'E 为旧三框外推在实测首破步的读数，S 为同一步三维表面。恒等式 E−S = (E−P) + (P−F) + (F−S)。第一项只改变平面车姿，第二项在实测车姿上修改轮心和形状，第三项保留剩余几何差。下表只含原 19 次后方漏报，单位 mm。','',
       '| 项目 | 最小 | 中位 | 最大 |','|---|---:|---:|---:|']
    assert [k for k,u in s['rows'].items() if u['conflict'] and u['label']=='FN']==['T1109-F0004-W0-V1_O:L']
    for title,v in zip(['平面车姿 E−P','轮心与形状 P−F','剩余差 F−S'],s['terms_stats']):
        lines.append('| '+title+' | '+' | '.join(f'{z*1000:.7g}' for z in v)+' |')
    lines+=['','19/19 条的 E−P 都为正，且大于其余两项绝对值之和。这里只说明平面车姿外推误差占主导。此前 [T1132-R1](T1132_POSE_ERROR_REPORT.md) 已显示只换纵移仍有 4 条不足。不能把三项运动合计的结果当成任一单项通过。','',
        '### 对整窗最小值的量级检查','',
        'W 是原交回时外推的全窗最小值。D 是同条实测轨迹可见部分逐步 |F−P| 的最大值。若每步加性修正的绝对值最多为 D，则修正后各步至少为 W−D。19 条均观察满窗，即使逐步扣除 D，最小剩余量仍为 '+f"{min(r['margin'] for r in s['rows'].values() if r['label']=='FN')*1000:.5f} mm。"+'D 只刻画这些实测路径上的修正量。不同预测位姿的几何差或未观测尾段不受这个经验量约束。','',
        '同一算术检查下，65/65 个 TN 仍在阈值上方，88/92 个 TP 在加 D 后仍有一步低于阈值。余下 4 个 TP 无法由这个充分条件判断。TP 中 28 条观测提前结束，D 只用实测部分。16 条删失不判对错。','',
        '原 19 条按图 B 顺序列出，联合一列中的“掩盖”表示同时有前方报警。余量为 W−D−50 mm，所有数值先以米计算。','',
        '| 图序 | 轨迹 | 联合 | W mm | D mm | 余量 mm | E−P mm | P−F mm | F−S mm |',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for j,(key,w,h) in enumerate(fig['points'],1):
        r=s['rows'][key];assert r['complete'] and r['stable'] and r['label']=='FN'
        assert abs(r['margin']*1000-(w-h))<1e-9
        label='掩盖' if r['joint']=='TP' else '漏报'
        lines.append(f"| {j} | {key[6:]} | {label} | {w+50:.5f} | {h:.5f} | {r['margin']*1000:.5f} | "+' | '.join(f'{a*1000:.7g}' for a in r['terms'])+' |')
    lines+=['','## 4　边界、核验和接续','',
       '两路各顺序读取 167,841 行，前 600 步只跳过，原窗 52,641 行进入计算。两路均先通过 4 个合成点。GPU 双精度主路与独立 CPU 路核对 684,333 个逐步字段，最大数值差为 '+f"{a['step_error']:.3g}。"+'首步、分类和记录身份完全一致。事后量级核对另用独立标量实现，逐条分解与汇总最大差为 0。','',
       '制图入口在生成图前误用整表逐位相等，84 个误差汇总项有浮点末位差，最大 1.11×10⁻¹⁶ m。已保留[原故障]('+path+FAIL.name+')和[接续说明](T1134_FIGURE_CONTINUATION.md)。接续仅按原始容差核对这些浮点量并制图，未重算实验。上轮读窗偏差保留，当前两路均按登记读至终止或第 900 步。','',
       '本轮已知完整未来车姿、后轮关节角和行人位置。[单一冻结策略](../../../experiments/t817_direction_control/t965_policy.py)的每拍 59 维中没有这些未来量。水平投影可作为该场景下的离线核对工具，不能直接接入部署，也未产生新安全动作。[原回报](T1130_TURN_REPORT.md)仍在 51/60 项接触差异中偏碰，等长无碰仍有 9/24 项错选。[训练前硬门](T1113_ACTOR_DECISION.md)仍有完整窗后碰检出 1/6、Q 排序 884/972（至少需 924）、原行为超距 44/837。没有新物理积分、策略查询、辅助拟合、优化器步骤或 Actor 更新。新布局与闭环收益未测。Actor 维持 NO-GO。远端未核。','',
       '下个候选只在已有日志分解速度估计误差。把 1.0–1.2 秒两帧平面车姿差与交回时包内可见的纵横速度和角速度对齐，区分交回前已有的速度偏差与交回后的速度变化，保留阴性、自然臂及删失。先查坐标、截断与单位，再登记。尚未启动，不放行动作条件车姿验证。','',
       links([('登记','REGISTRATION.json'),('逐步矩阵','STEPS.npy'),('逐条记录','CASES.json'),('列名与主结果','RESULT.json'),('独立复算','INDEPENDENT.json')]),'',
       links([('量级对照','SCALE.json'),('量级独审','SCALE_INDEPENDENT.json'),('本地读回','LOCAL_READBACK.json'),('逐件散列','SHA256.txt'),('收据','RECEIPT.sha256')]),'']
    return '\n'.join(lines)

def entry():
    d='day_20261206/global_static_fixed_panel/'
    r='../runs/t817_direction_control/t1134_projection/'
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    return (f'{now} **T1134 倾斜投影在实测车姿下对齐 111/111 次后方首破步，52,641 个可见步无跨侧误差。原提前预警仍漏 19 次，Actor NO-GO。** '
        f'[报告]({d}T1134_PROJECTION_REPORT.md) · [图]({r}projection.png) · [协议]({d}T1134_PROJECTION_PROTOCOL.md) · [逐卡原件]({r}CASES.json) · '
        f'[逐步独审]({r}INDEPENDENT.json) · [追加登记]({d}T1134_SCALE_NOTE.md) · [量级原件]({r}SCALE.json) · [量级独审]({r}SCALE_INDEPENDENT.json) · '
        f'[制图故障]({r}{FAIL.name}) · [制图接续]({d}T1134_FIGURE_CONTINUATION.md) · [本地读回]({r}LOCAL_READBACK.json) · [逐件散列]({r}SHA256.txt)\n\n'
        '仅 T1130 已见 TRAIN 8 族 192 条，第 601 步至第 900 步或更早终止，111 阳性、65 完整阴性、16 删失。原三框早 10、准 84、晚 17，早 2 ms、晚 2–6 ms，无整窗漏判。按实测倾角修正轮心后对齐 107，剩余 4 条均在车身。再投影倾斜实体后两项几何门通过。17 次晚判与交回时的 19 次预警漏报只重叠 1 条。旧漏报全部观察满窗，首破步平面车姿外推高估 7.265–16.094 mm，中位 11.134 mm。按每条实际轨迹的最大几何改变量逐步扣减仍有 19/19 不破线，最小余量 0.190 mm。仅为事后量级检验，不约束新位姿。双路逐步与追加算术独审通过。制图首次因误用浮点全等在绘制前中止，保留故障，按登记容差仅接续制图。原风险、Q、支持与真实回报方向冲突仍在。零新增仿真、查询、拟合、优化器及 Actor 更新，新布局和闭环收益未测。远端未核。\n\n'
        '下一候选在原记录核对 1.0–1.2 s 平面差分与交回时 Actor 可见纵横速度和角速度的坐标、单位、剪裁。分开交回前估速偏差与交回后速度变化，保留阴性、自然臂和删失。先查同类证据并登记。未开始，不重跑 T1134、不发动作条件车姿验证或新布局、不启动 Actor。\n\n')

def write_list(path,map0):
    with path.open('x') as f:
        for k,h in sorted(map0.items()):f.write(f'{h}  {k}\n')
    subprocess.run(['sha256sum','--check','--quiet',str(path)],cwd=x.ROOT,check=True,timeout=60)

def close(g,stack):
    p=x.read(SEAL);retired(p)
    assert p['cpu']==[14] and all(p[k]==v for k,v in BASE.items())
    assert p['retired']==identity_check(g)
    pins=p['pins'].copy();recheck(pins,g)
    assert {rel(f) for f in allfiles()}-set(pins)=={rel(SEAL)}
    old=STATUS.read_bytes()
    assert hashlib.sha256(old).hexdigest()==p['prior_status']
    report=render();head=entry()
    links=[]
    for folder,doc in [(D,report),(STATUS.parent,head)]:
        for target in re.findall(r'\]\(([^)]+)\)',doc):
            dest=(folder/target).resolve()
            assert dest.is_relative_to(x.ROOT)
            assert dest.is_file() or dest in [REPORT,O/'LOCAL_READBACK.json',O/'SHA256.txt',O/'RECEIPT.sha256'],dest
            links.append(dest)
    for path,doc in [(REPORT,report),(O/'STATUS_ENTRY.md',head)]:
        with path.open('x') as f:f.write(doc)
        assert path.read_text()==doc
        pins[rel(path)]=x.sha(path)
    pins[rel(SEAL)]=x.sha(SEAL)
    recheck(pins,g);write_list(O/'SHA256.txt',pins)
    complete=head.encode()+old
    used=sum(f.stat().st_size for f in [*allfiles(),*D.glob('T1134*'),*E.glob('t1134*.py')])+len(head.encode())
    assert used+len(complete)+65536<p['max_bytes']==16*2**20
    guard(g)
    assert STATUS.read_bytes()==old
    a=read('INDEPENDENT');b=read('SCALE_INDEPENDENT');d=read('RESULT')
    receipt=dict(status='LOCAL_READBACK_PASS_WITH_FIGURE_RECOVERY',decision='NO-GO',audit=a['status'],scale_audit=b['status'],
        gates=a['gates'],report_sha=x.sha(REPORT),sha256_list=x.sha(O/'SHA256.txt'),files=len(pins),links=len(links),
        retired=p['retired']+[[p['pid'],p['ticks']]],status_before=p['prior_status'],status_after=hashlib.sha256(complete).hexdigest(),
        bytes_before_receipt=used,budget=p['max_bytes'],gpu=d['resources']['gpu_name'],peak_device_bytes=d['resources']['peak_bytes'],
        lines=a['lines'],visible_steps=a['seen'],step_error=a['step_error'],summary_error=a['summary_error'],scale_error=b['error'],
        episodes=192,positive=111,negative=65,censored=16,first_exact=[a['groups'][k]['all']['counts']['exact'] for k in 'PCF'],
        figure_failure=rel(FAIL),figure_recovered=True,original_forecast_fn=19,scale_dominant=b['dominant'],
        missed_despite_measured_scale=b['summary']['FN']['stable'],split=read('REGISTRATION')['split'],
        new_layouts=0,resources=g.stats(),**x.identity(),**BASE)
    x.write(O/'LOCAL_READBACK.json',receipt)
    assert read('LOCAL_READBACK')==receipt
    write_list(O/'RECEIPT.sha256',{rel(f):x.sha(f) for f in (O/'LOCAL_READBACK.json',O/'SHA256.txt')})
    assert all(q.is_file() for q in links)
    temp=O/'NEW_STATUS.tmp'
    with temp.open('xb') as f:
        f.write(complete);f.flush();os.fsync(f.fileno())
    assert x.sha(temp)==receipt['status_after'] and x.sha(STATUS)==p['prior_status']
    g.check(True)
    assert not (O/'STOP').exists()
    os.replace(temp,STATUS)
    assert STATUS.read_bytes()==complete
    print('sealed',len(pins),len(links),used,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))
if __name__=='__main__':
    resume({'plan':plan,'close':close}[sys.argv[1]])
