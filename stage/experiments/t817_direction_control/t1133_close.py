"""Seal the completed T1133 history and threshold audits without re-evaluating any policy."""
import datetime, fcntl, hashlib, os, re, subprocess, sys, time, traceback
from pathlib import Path
import t1091_r1_exporter as x

R, D = x.RUNS, x.DOC
O, H = R/'t1133_history', R/'t1130_turn'
STATUS = x.ROOT/'stage/docs/RESEARCH_STATUS.md'
REPORT = D/'T1133_HISTORY_REPORT.md'
PLAN = O/'CLOSE_PLAN.json'
BASE = dict(physics=0, policy_queries=0, actor_gate='NO-GO', **x.BASE)
FILES = ('REGISTRATION START SIGNALS CASES RESULT AUDIT_START INDEPENDENT IMPACT_PLAN '
         'IMPACT_START IMPACT IMPACT_AUDIT_START IMPACT_INDEPENDENT').split()
ORIGINAL = {O/(i+'.json') for i in FILES}

def read(name):
    return x.read(O/(name+'.json'))

def rel(path):
    return str(path.relative_to(x.ROOT))

def check_exit(pid, ticks):
    path = Path('/proc', str(pid), 'stat')
    assert not path.exists() or int(path.read_text().rsplit(')', 1)[1].split()[19]) != ticks

def check_guard(g):
    g.check()
    assert time.monotonic()-g.start < 120
    assert not (O/'STOP').exists() and not any(O.glob('*FAIL*')) and not any(O.glob('*ERROR*'))

def verify(g, pins):
    for name, expected in pins.items():
        check_guard(g)
        p = x.ROOT/name
        assert p.resolve().is_relative_to(x.ROOT) and x.sha(p)==expected, name

def check_originals(g):
    reg, sub = read('REGISTRATION'), read('IMPACT_PLAN')
    assert reg['prior_status']==x.sha(STATUS)
    assert x.sha(O/'REGISTRATION.json')=='18c9c5305440bf144544c5d77118acd05edc443ce704c53c1c2c478b99ec5132'
    assert x.sha(O/'IMPACT_PLAN.json')=='f80f3758ba34c66f4f997ecc3a69e35bb5f22c494762f1db1627e04497b6ed3f'
    assert reg['split']=='T1109 seen TRAIN only' and sub['posthoc']
    assert len(reg['paths'])==len(set(reg['paths'].values()))==192
    assert set(reg['paths'].values())<=set(reg['pins'])
    retired=set()
    for name in FILES:
        if name in ('CASES','SIGNALS'):
            continue
        data=read(name)
        check_exit(data['pid'], data['ticks'])
        retired.add((data['pid'],data['ticks']))
        assert data['cpu']==[14] and all(data[k]==v for k,v in BASE.items())
        if 'resources' in data:
            info=data['resources'].get('cpu_guard',data['resources'])
            assert info['cpu']==14 and info['sibling']==30 and info['minimum_available_GiB']>4
            assert info['elapsed_s'] <= (120 if name.startswith('IMPACT') else 210)
    assert len(retired)==6
    for a,b,seconds in [('START','RESULT',210),('AUDIT_START','INDEPENDENT',210),
                        ('IMPACT_START','IMPACT',120),('IMPACT_AUDIT_START','IMPACT_INDEPENDENT',120)]:
        start,end=read(a),read(b)
        assert end['start']==x.sha(O/(a+'.json'))
        assert (start['pid'],start['ticks'])==(end['pid'],end['ticks'])
        assert 0<=end['wall_ns']-start['wall_ns']<=seconds*10**9
    for names,key,target in [
        (['START','RESULT','AUDIT_START','INDEPENDENT'],'reg','REGISTRATION'),
        (['AUDIT_START','INDEPENDENT'],'result','RESULT'),
        (['RESULT','INDEPENDENT'],'cases','CASES'),
        (['RESULT','INDEPENDENT'],'signals','SIGNALS'),
        (['IMPACT_START','IMPACT'],'plan','IMPACT_PLAN'),
        (['IMPACT_AUDIT_START','IMPACT_INDEPENDENT'],'source','IMPACT')]:
        assert all(read(name)[key]==x.sha(O/(target+'.json')) for name in names)
    d,a,i,b=map(read,['RESULT','INDEPENDENT','IMPACT','IMPACT_INDEPENDENT'])
    assert a['status']==b['status']=='PASS_RECONSTRUCTION' and a['max_numeric']==b['error']==0
    assert a['gates']==d['gates']==dict(history=True,order=True,direction=False)
    assert d['frames']==reg['cap']['frames']==1344 and d['pair_frames']==reg['cap']['comparisons']==258048
    assert a['direction']==d['direction'] and a['counts']==d['performance'] and a['dual']==16
    assert b['groups']==i['groups'] and b['targets']==len(i['rows'])==176 and not b['failed_direction_flips']
    assert b['rear_discordant']==9 and b['full_discordant']==2
    assert d['resources']['device']=='cuda' and d['resources']['peak_bytes']>0
    check_guard(g)
    return [list(t) for t in sorted(retired)]

def plan(g):
    assert set(O.iterdir())==ORIGINAL and not REPORT.exists()
    assert b'T1132-R1' in STATUS.read_bytes()[:80]
    retired=check_originals(g)
    pins={}
    for name in ['REGISTRATION','IMPACT_PLAN']:
        for k,h in read(name)['pins'].items():
            assert pins.setdefault(k,h)==h
    source={s[66:]:s[:64] for s in (H/'SHA256.txt').read_text().splitlines()}
    for p in [D/'T1130_TURN_PROTOCOL.md',x.HERE/'t1130_cold.py',H/'cold/RESULT.json']:
        assert pins.setdefault(rel(p),source[rel(p)])==source[rel(p)]
    for p in [*ORIGINAL,Path(__file__).resolve()]:
        h=x.sha(p)
        assert pins.setdefault(rel(p),h)==h
    verify(g,pins)
    x.write(PLAN,dict(pins=pins,retired=retired,prior_status=x.sha(STATUS),seconds=120,
        max_bytes=read('REGISTRATION')['cap']['bytes'],scope='seal two already completed audits only',
        resources=g.stats(),**BASE,**x.identity()))
    print('close plan',x.sha(PLAN),len(pins))

def render(d,a,i,b,c):
    base='../../../runs/t817_direction_control/t1133_history/'
    def links(items):
        return ' · '.join(f'[{title}]({base}{filename})' for title,filename in items)
    lines=['# T1133　交回前哪些历史信息能区分后方风险','',
        '**早期测距保留了后人快慢的顺序。方向判据未通过，Actor 仍为 NO-GO。** 在已见数据上，起始两帧可排对 32/32 对快慢。交回前最近两帧完全相同的慢快对子中，9 对在随后 0.6 秒内的后方 50 mm 判断不同。冻结网络在这 9 对给出的动作也不同，因此不能把它们解释为同动作下的因果效应。','',
        '固定转向后，早期回波侧别与上一拍转向的符号组合判对 112/112 个车姿修正方向。自然控制仅判对 24/64。事后检查发现，40 次方向错误没有一次改变目标步的 50 mm 判定。即使给出实测车姿，平面三框与三维表面仍有 17/176 次判定不同。','',
        '[预注册协议](T1133_HISTORY_PROTOCOL.md) · [事后核对登记](T1133_IMPACT_NOTE.md) · [干预设计](T1130_TURN_PROTOCOL.md) · [首破线与预测窗](T1131_CLEARANCE_REPORT.md) · [车姿替换及上轮偏差](T1132_POSE_ERROR_REPORT.md)','',
        '## 观测与分母','',
        '只读 T1109 已见 TRAIN 的 8 个布局族。两种间距、慢快、原卡 O 和反射 M 共 64 张卡。每卡自然 N、负转 L、正转 R 各一条，共 192 条。L/R 在 k=1…5 固定驱动 0.76、转向 −0.90 或 +0.90，k=6 即 1.2 s 交回同一冻结网络。N 一直采用冻结查询。原反、各臂和速度对均相关。','',
        '只从 k=0…6 的决策前包提取每拍实际编码的 59 维。按零基索引，前 48 个分量取 1 减原值，再接 48…56 和 117…118。没有读取 k≥7 的观测来构造信号。角色、速度、臂、车姿和终局只用于配对或标签。六帧是比较窗口，原 GRU 仍逐拍递推。','',
        '后方标签按第 601…900 步是否首次低于 50 mm 判定。111 条发生事件，65 条完整阴性，16 条提前删失排除。方向也只在这 176 条上比较。全程达标要求 1,800 个 2 ms 步双人均至少 50 mm、无碰且无越界。提前接触未达标，跑满超时不自动达标。未测步间连续净空。','',
        '## 完全相同的输入能否对应不同标签','',
        '每格依次为不同输入组数、异标组数、异标组成员数和至少错几条。最后一项为每组样本数减去该组最大类别数再求和，只约束在这批记录上仅使用该输入的确定性分类器。','',
        '| 输入 | 速度档 /192 | 后方破线 /176 | 双人全程达标 /192 | 修正方向 /176 |',
        '|---|---:|---:|---:|---:|']
    for key,label in [('one','交回单帧'),('two','最近两帧'),('six','最近六帧'),('prefix','全部七帧'),
                      ('without_beams','七帧去掉测距'),('one_action','交回单帧加当拍动作')]:
        cells=[]
        for fld in ['speed','rear','full','direction']:
            row=c['floors'][key].get(fld)
            if row is None:
                cells.append('未测')
            else:
                assert a['floors'][key][fld]==[row['conflicts'],row['errors']]
                cells.append(' / '.join(str(row[k]) for k in ['classes','conflicts','involved','errors']))
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines+=['','完整历史没有后方或方向异标组，满足登记的精确区分门。六帧、七帧以及单帧加动作的可比组都是单例，零冲突不能证明学会预测，也不能证明可以泛化。交回当拍动作是查询输出，不可当作产生该动作前的新观测。','',
        '## 早期快慢顺序','',
        '取绝对方位大于 110° 的每侧最外 5 束，最近回波距离为 d。用 (d₀−d₁)/0.2 比较距离缩短率。三臂前两帧相同，96 对折叠为 32 对。原卡 16/16、反射 16/16，按族与间距配对时两侧同时正确 16/16。快端减慢端的最小、中位、最大值依次为 '+ '、'.join(f'{v:.6f}' for v in i['early_delta'])+' m/s。这是配对排序，未识别单条轨迹的绝对速度。交回时 96 对均无双方有效后侧回波，全部平局。','',
        '每行 16 对，序列按 k=0…6 依次列出慢快两端取值不同的对数。测距为全部 48 束，其他为其余 11 维。','',
        '| 卡组与臂 | 测距 | 其他 | 整帧 | 冻结查询 | 实际命令 |',
        '|---|---|---|---|---|---|']
    for tag in ['ON','OL','OR','MN','ML','MR']:
        v=d['performance'][tag]
        lines.append('| '+tag+' | '+' | '.join(' '.join(map(str,v[k])) for k in ['beam','other','frame','query','executed'])+' |')
    lines+=['','固定转向的 64 对在 k=5、6 两帧完全相同，但交回时冻结查询和实际命令均不同。自然控制从 k=1 起命令已不同，k=2 起还可能携带自身动作反馈。不能把自然臂的所有差异都归因于后侧回波。','',
        '## 横移与偏航合计修正方向','',
        '上一轮已看过结局，本轮只检验预先写下的解释性假设。取 k=1 最近后侧回波的方位符号乘以 k=6 包中上一拍转向符号。目标是 P−X 的符号。X 只把外推纵移换成实测量，P 换入全部实测车姿，两者都用车身和两后轮的平面矩形。标签使用事后选定的同一目标步，阳性取实测首次破线，阴性取窗末。该方向不含三维几何残差，也没有预测幅度。','',
        '| 分组 | 条数 | 恒正判对 | 只用转向判对 | 组合判对 |',
        '|---|---:|---:|---:|---:|']
    for k,title in [('all','全体'),('O','原卡'),('M','反射'),('N','自然'),('L','负转'),('R','正转'),
                    ('FN','原后方漏报'),('joint_FN','其中联合漏报'),('x_miss','其中纵移不足'),('x_false','纵移新增阴性误警'),
                    ('TP','原后方命中'),('TN','原后方阴性')]:
        v=d['direction'][k]
        lines.append(f"| {title} | {v['n']} | {v['positive']} | {v['steer']} | {v['correct']} |")
    lines+=['','四个纵移不足病例只用转向也全部判对。19/19 次原漏报方向判对，不等于修复 19 次漏报。全体、原反两组、原命中与原阴性均未满足全部正确的要求，预注册方向门失败。','',
        '原卡与反射各配对 32 次 N↔N、L↔R、R↔L。N 的回波侧别全部翻转，转向符号无一翻转，组合预测全部相反，实测方向 16 对相同、16 对相反。两组固定转向配对各有 32 对侧别与转向同时翻转，组合预测全相同。每组可比 28 对实测方向全相同，另各 4 对至少一端删失。','',
        '## 事后核对一　方向和临界判定','',
        '严格按未舍入值小于 50 mm 计破线，S 为同一步实测三维表面净空。下穿表示 X 未破线而 P 破线，上穿相反。纠错和新增错以 S 为参照。末列为 P 与 S 仍不一致的条数。正误仅指方向判断。','',
        '| 臂与方向 | 条数 | P 与 X 绝对差最小 / 中位 / 最大，mm | 下穿 | 上穿 | 纠错 | 新增错 | 仍错 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,title in [('N+','自然对'),('N-','自然错'),('L+','负转对'),('L-','负转错'),('R+','正转对'),('R-','正转错'),('*+','全部对'),('*-','全部错')]:
        v=i['groups'][k]
        size=' / '.join(f'{a*1000:.6f}' for a in v['magnitude']) if v['n'] else '无记录'
        lines.append(f"| {title} | {v['n']} | {size} | "+' | '.join(str(v[k]) for k in ['down','up','fix','harm','remaining'])+' |')
    lines+=['','40 次方向错误都在自然臂，X 和 P 分居阈值两侧的记录为 0。136 次方向正确中有 19 次改变判定，6 次纠错，13 次新增错。剩余的 17 个三框与三维分歧均在固定转向臂。此处比较的是在已知目标时刻替换真值的结果。既不能据此估算实际报警召回，也不能把完整车姿导致的跨线归功于方向公式。','',
        '## 事后核对二　最近两帧相同的后方异标对','',
        '下表每行对应一对 V0 与 V1。W0 为窄，W1 为宽。九对均为快端后方破线、慢端未破线，早期缩短率排序均正确。两端均在 k=6 交回冻结网络，差值取两维归一化查询差的最大绝对值。按[原命令规则](../../../experiments/t817_direction_control/t1130_turn.py)和[已封存逐步独审](../../../runs/t817_direction_control/t1130_turn/cold/RESULT.json)，该拍查询即实际命令。','',
        '| 族、间距、卡组与臂 | 交回动作差 | 慢端终局 | 快端终局 | 慢端全程达标 | 快端全程达标 |',
        '|---|---:|---|---|---|---|']
    assert set(i['conflicts']['full'])<=set(i['conflicts']['rear'])
    for key,u in sorted(i['conflicts']['rear'].items()):
        v,w=u['slow_outcome'],u['fast_outcome']
        assert u['early_ok'] and u['two_equal'] and u['query_delta']>0 and v[2]==0 and w[2]==1
        assert c['pairs'][key]['executed'][6] and ((v[1]!=w[1])==(key in i['conflicts']['full']))
        title=key[6:].replace('-V0_','_')
        end={'timeout':'超时','front':'前碰'}
        lines.append(f"| {title} | {u['query_delta']:.10f} | {end[v[0]]} | {end[w[0]]} | {'是' if v[1] else '否'} | {'是' if w[1] else '否'} |")
    lines+=['','其中四对两端均前碰，五对两端均超时。只有 F0003-W1_M:L 和 F0004-W1_O:L 两对的全程达标标签不同，均为慢端达标、快端未达标。后方跌破安全线与发生后碰是不同事件。','',
        '## 复算与下一步','',
        f"主路用 GPU 双精度比较 {d['pair_frames']:,} 个帧对，峰值分配 {d['resources']['peak_bytes']:,} 字节。独立 CPU 标量实现核对 {a['exact_checks']:,} 个离散量及 {a['numeric_checks']:,} 个浮点量，跨路最大差 {a['max_numeric']:.0f}，包还原误差最大 {a['packet_error']:.3g}，时钟误差最大 {a['clock_error']:.3g} s。追加算术独审核对 {b['targets']} 个目标，数值最大差 {b['error']:.0f}。两次复算均通过。T1132-R1 先前的读取范围偏差保留。",'',
        '本轮没有新增物理积分、策略前向、辅助拟合、优化器步骤或 Actor 更新。未测新布局和闭环收益。[风险头完整窗后碰检出 1/6、Q 排序 884/972（需至少 924）、原行为超距 44/837](T1113_ACTOR_DECISION.md)仍未解决。[真实回报](T1130_TURN_REPORT.md)在接触不同的比较中 51/60 偏碰，等长无碰仍有 9/24 偏向未达标臂。未证明唯一达标动作互换。维持 [T1091-R1](T1091_MIN_REV1_PROTOCOL.md) 和后续更严门槛。远端未核。','',
        '下一候选只查固定转向下三框与三维判定分歧的具体部件、相对方向，以及首次越线后是否在原窗内再次出现三框破线。先查已有记录并登记，保留原窗末与删失，不移动首破线标签。尚未立项，不重跑既有试验，不启动动作条件车姿验证或训练。','',
        links([('登记','REGISTRATION.json'),('输入信号','SIGNALS.json'),('逐卡原件','CASES.json'),('汇总','RESULT.json'),('历史独审','INDEPENDENT.json')]),'',
        links([('追加登记','IMPACT_PLAN.json'),('逐条临界判定','IMPACT.json'),('临界独审','IMPACT_INDEPENDENT.json'),('本地读回','LOCAL_READBACK.json'),('逐件 SHA-256','SHA256.txt')]),'']
    return '\n'.join(lines)

def status_entry():
    date=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    d='day_20261206/global_static_fixed_panel/'
    r='../runs/t817_direction_control/t1133_history/'
    return (f'{date} **T1133 早期测距排对 32/32 对后人快慢，方向门失败。固定转向 112/112，自然控制 24/64。Actor NO-GO。** '
        f'[报告]({d}T1133_HISTORY_REPORT.md) · [协议]({d}T1133_HISTORY_PROTOCOL.md) · [原件]({r}CASES.json) · '
        f'[历史独审]({r}INDEPENDENT.json) · [事后登记]({d}T1133_IMPACT_NOTE.md) · [临界判定]({r}IMPACT.json) · '
        f'[临界独审]({r}IMPACT_INDEPENDENT.json) · [本地读回]({r}LOCAL_READBACK.json) · [逐件散列]({r}SHA256.txt)\n\n'
        '仅 8 个已见 TRAIN 族，64 卡三臂，1,344 个决策前包。起始 0.2 s 的后侧距离缩短率对原卡和反射各 16/16，三臂共享前缀已折叠。交回最近两帧相同的 9 对后方破线异标均为快端失守，交回动作也不同，只有 2 对全程双人达标异标。六帧及完整前缀均为单例，无泛化结论。后方 176 可比、16 删失。回波侧别乘上拍转向仅判对 136/176 个横移和偏航修正方向。事后看 40 次方向错误均无 50 mm 跨线。方向正确组有 19 次跨线，以三维实测为准纠正 6 次、新增错 13 次。实测车姿三框仍错 17/176，均在固定臂。两次独立复算通过。原回报偏碰、风险、Q 与支持门未解决。零新增积分、策略调用、辅助拟合、优化器或 Actor 更新。闭环收益未测。远端未核。\n\n'
        '下个候选先查已有几何记录，再登记分解三框与三维分歧的部件、方向和原窗内首次破线时差，保留全部对照、末步与删失。尚未登记。不得重跑 T1133、改阈值、发动作条件车姿验证或新布局、启动 Actor。\n\n')

def save_hashes(g,path,pins):
    check_guard(g)
    with path.open('x') as f:
        for k,h in sorted(pins.items()):
            f.write(f'{h}  {k}\n')
    subprocess.run(['sha256sum','--check','--quiet',str(path)],cwd=x.ROOT,check=True,timeout=60)
    check_guard(g)

def close(g):
    assert set(O.iterdir())==ORIGINAL|{PLAN} and not REPORT.exists()
    p=x.read(PLAN)
    check_exit(p['pid'],p['ticks'])
    assert p['cpu']==[14] and p['seconds']==120 and p['max_bytes']==16*2**20
    assert p['resources']['elapsed_s']<120 and all(p[k]==v for k,v in BASE.items())
    pins=p['pins'].copy()
    verify(g,pins)
    assert check_originals(g)==p['retired']
    old=STATUS.read_bytes()
    assert hashlib.sha256(old).hexdigest()==p['prior_status']
    d,a,i,b,c=map(read,['RESULT','INDEPENDENT','IMPACT','IMPACT_INDEPENDENT','CASES'])
    msg=render(d,a,i,b,c)
    entry=status_entry()
    after=entry.encode()+old
    paths=[(REPORT,msg),(O/'STATUS_ENTRY.md',entry)]
    targets=[]
    for path,doc in paths:
        src=STATUS if path!=REPORT else REPORT
        for k in re.findall(r'\]\(([^)]+)\)',doc):
            dest=(src.parent/k).resolve()
            assert dest.is_relative_to(x.ROOT)
            assert dest.is_file() or dest in (REPORT,O/'LOCAL_READBACK.json',O/'SHA256.txt'),dest
            targets.append(dest)
    for path,doc in paths:
        with path.open('x') as f:
            f.write(doc)
        assert path.read_text()==doc
    for f in [PLAN,REPORT,O/'STATUS_ENTRY.md']:
        pins[rel(f)]=x.sha(f)
    verify(g,pins)
    save_hashes(g,O/'SHA256.txt',pins)
    size=sum(f.stat().st_size for f in [*O.iterdir(),*D.glob('T1133*'),*x.HERE.glob('t1133*.py')])+len(entry.encode())
    assert size+len(after)+65536 < p['max_bytes']
    assert STATUS.read_bytes()==old
    meta=dict(status='LOCAL_READBACK_PASS',decision='NO-GO',audit=a['status'],impact_audit=b['status'],
        gates=a['gates'],files=len(pins),source_links=len(targets),report_sha=x.sha(REPORT),
        sha256_list=x.sha(O/'SHA256.txt'),status_before=p['prior_status'],status_after=hashlib.sha256(after).hexdigest(),
        retired=p['retired']+[[p['pid'],p['ticks']]],budget=p['max_bytes'],bytes_before_receipt=size,
        gpu=d['resources']['gpu_name'],peak_device_bytes=d['resources']['peak_bytes'],max_numeric=a['max_numeric'],
        impact_max_numeric=b['error'],split=read('REGISTRATION')['split'],frames=d['frames'],admissible_targets=b['targets'],
        rear_censored=16,unique_speed_pairs=32,correct_speed_pairs=32,two_frame_rear_conflicts=b['rear_discordant'],
        full_conflicts=b['full_discordant'],direction_correct=d['direction']['all']['correct'],
        direction_wrong_crossings=len(b['failed_direction_flips']),posthoc_impact=True,pose_disagreement=17,
        predecessor_audit_span_deviation_preserved=True,resources=g.stats(),**BASE,**x.identity())
    x.write(O/'LOCAL_READBACK.json',meta)
    assert read('LOCAL_READBACK')==meta
    save_hashes(g,O/'RECEIPT.sha256',{rel(q):x.sha(q) for q in [O/'LOCAL_READBACK.json',O/'SHA256.txt']})
    assert all(f.is_file() for f in targets)
    tmp=O/'NEW_STATUS.tmp'
    with tmp.open('xb') as f:
        f.write(after)
        f.flush()
        os.fsync(f.fileno())
    assert x.sha(tmp)==meta['status_after'] and x.sha(STATUS)==p['prior_status']
    check_guard(g)
    os.replace(tmp,STATUS)
    assert STATUS.read_bytes()==after
    print('sealed',len(pins),len(targets),size,x.sha(O/'RECEIPT.sha256'),x.sha(STATUS))

if __name__=='__main__':
    with x.locked(), (R.parent/'.stage_native_exclusive.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        assert not (O/'RECEIPT.sha256').exists() and not (O/'STOP').exists()
        try:
            {'plan':plan,'close':close}[sys.argv[1]](x.Guard())
        except BaseException:
            x.write(O/f'CLOSE_ERROR_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**BASE))
            raise
