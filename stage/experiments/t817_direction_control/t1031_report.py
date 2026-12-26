"""Report only, using closed records from the locked comparison."""
import fcntl,math,os,statistics
import numpy as np
from t1031_audit import s,guard,OUT,H,PRE,R,D,ROOT,ARMS,read,AUTH,REG,_sha,E,t,base,fixed,_retired,write
from t1031_plot import NAMES,MODES,TITLES,FIG,FIG2
from t1031_recount import classify
DOC=D/'T1031_TIMING_RESULTS.md';NOTE=D/'T1031_PAPER_NOTE.md'
LAB=['C','B','A','U','S−','S+']
def ok(x):return '通过' if x else '未通过'
def num(x,p=2):return f'{x:.{p}f}' if x is not None and abs(x)>=.5*10**(-p) else f'{0:.{p}f}' if x is not None else '—'
def med(x,p=2):return num(x[1] if x is not None else None,p)
def ci(x,m=100):return '['+', '.join(f'{b*m:+.2f}' for b in x['bounds'])+']' if x['bounds'][0]!=None else '—'
def ids(xs):return '、'.join(f'L{i:02d}' for i in xs) or '无'
def seq(xs):return ' / '.join(map(str,xs))
def units(x):return ' / '.join(num(z) for z in x) if x is not None else '—'
def label(v):return dict(S='达标',M='不足',R='后碰',F='前碰',T='超时',B='越界')[classify(v)]
def gainrow(g):return f"{g['n']}（{g['families']}） {seq(len(g[k]) for k in ('right','wrong','tie'))}"
def pairrow(v):
    n=lambda key:len(v[key])
    return f"|{LAB[v['i']]} → {LAB[v['j']]}|{n('gain')} / {n('loss')}|{ci(v['safe_ci'])}|{n('removed_rear')} / {n('extra_rear')}|{ci(v['rear_ci'])}|{n('removed_front')} / {n('extra_front')}|{ci(v['front_ci'])}|{n('rear_to_front')}|{n('original_rear_gain')} / {n('original_rear_loss')}|{ci(v['original_rear_ci'])}|"
def packets():
    a=s.end('check');rows=s.end('read');info=read(AUTH);fit=s.end('fit');physical=read(H/'audit/RESULT.json')
    assert a['state']==physical['state']=='AUDIT_PASS' and a['independent']['state']=='PASS'
    assert len(rows)==96 and a['missing']==0 and not a['actor_updates']
    for f in OUT.rglob('START.json'):
        v=read(f);assert _retired(v['pid'],v['ticks'])
    logs=[*info['ledgers'].values(),*a['ledger'].values()]
    env=dict(pauses=sum(len(l['pauses']) for l in logs),samples=sum(l['samples'] for l in logs),
             waves=[len(l['waves']) for l in logs],overlap=sum(l['overlap_samples'] for l in logs))
    return a,rows,info,fit,physical,env
def generate():
    a,rows,info,fit,phys,env=packets()
    tb=a['tables'];Z=tb['all'];U=tb['original_rear'];P=a['paired'];p=P['1_2'];u=P['3_2']
    mech=a['mechanics'];T=a['totals'];w=a['risk']
    cases=[r for r in rows if r['arms'][0]['contact']==1]
    def counts(v,j):return seq(v[k][j] for k in ('safe','short','front','rear'))
    def sgn(v):return '正' if v==1 else '负'
    def gap(v):return seq(num(x*1000,1) for x in v['gap'])
    def elapsed(v):return '—' if v is None else num(v*.002,3)
    def when(v):return num(v['steps']*.002,3) if v['contact'] is not None else '—'
    def armrow(j):
        v=a['by_arm'][ARMS[j]]
        return f"|{LAB[j]} {NAMES[j]}|{v['arrival']}|{v['clear']}|{v['arrival']-v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|0|{v['steps']:,}|"
    h=['# 提前三拍能否兼顾前后净空？','',
       f"**物理对照完成，独立复算通过。提前增驱的联合条件{ok(a['physical_pass'])}。** 把增驱起点从 0.8 秒（B）提前到 0.2 秒（A），后段减驱保持不变。两者在相同的 96 个起点上分别达标 {Z['safe'][1]}、{Z['safe'][2]} 个。逐起点对照，新增 {len(p['gain'])} 个，损失 {len(p['loss'])} 个。原控制后碰共 {U['n']} 个，来自 {U['families']} 个独立布局。其中 A 达标 {U['safe'][2]} 个，未达净空但到达 {U['short'][2]} 个，前碰 {U['front'][2]} 个，后碰 {U['rear'][2]} 个。",'',
       f"早期增驱时机预测{ok(w['early']['passed'])}，晚期减驱时机预测{ok(w['late']['passed'])}。真实 Actor 更新 0。所有干预按时钟固定施加，预测从未进入控制。当前不能据此估计学习策略的闭环收益。",'',
       '[事前协议](T1030_MIRROR_PROTOCOL.md) · [依据与反例](T1030_MIRROR_SOURCES.md) · [英文补证](T1031_PAPER_NOTE.md) · [上轮独审](T1029_MATCHED_RESULTS.md)','',
       '![六种干预与原后碰结果](T1031_OUTCOMES.png)','','## 一　先建立后方净空，再检查前方代价','',
       '同一布局的两侧关于初始纵轴镜像，同用一套冻结网络。J 和 K 各 24 个布局，每组常规 6、过渡 6、压力 12，各层均分给两套权重。96 个起点各跑六条，统计单位为 48 个布局。每 0.2 秒决策一次，积分间隔 2 毫秒。首次接触即终止，碰撞按行人初始身份归类。达标要求到达且全程与三人的最小净空均不低于 50 毫米。第三人始终大于 150 毫米。','',
       'C 沿用原网络。B 从 0.8 秒到 3.6 秒增驱，3.6 秒起减驱到 6.0 秒。A 只把增驱提前到 0.2 秒。U 与 A 共享前段，到 3.6 秒后直接恢复原网络。S− 和 S+ 仅在 B 的 0.8 秒那一拍改变转向。增减均为每拍网络输出在 tanh 前叠加 ±0.40，转向为 ±0.31。时段左闭右开，未指定的动作交还各自网络。','',
       '|方案|到达|达标|到达但不足|前碰|后碰|超时|越界|缺测|物理步|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
       *[armrow(j) for j in range(6)],'',
       '### 配对变化与不确定性','',
       '箭头从对照指向比较方案。净增与碰撞减少的 95% 区间单位为百分点，正向均表示改善。按 J/K 和场景压力分层，层内重抽完整布局 10,000 次，每对镜像同进同出。原后碰子集逐抽重算分母，分母为零的次数见下。区间为描述性结果，未做多重比较校正。','',
       '|对照|达标新增 / 损失|净增区间|后碰消除 / 新增|减少区间|前碰消除 / 新增|减少区间|后转前|原 C 后碰中达标新增 / 损失|子集净增区间|','|---|---:|---|---:|---|---:|---|---:|---:|---|',
       *[pairrow(v) for v in P.values()],'',
       f"主比较 B → A 的原后碰子集空分母 {p['original_rear_ci']['empty']} 次。原 B 达标的 {tb['base_clear']['n']} 个起点中 A 保住 {tb['base_clear']['safe'][2]} 个。B → A 新增达标为 {ids(p['gain'])}，损失为 {ids(p['loss'])}。新增前碰为 {ids(p['extra_front'])}，新增后碰为 {ids(p['extra_rear'])}。",'',
       f"共享提前增驱前缀后，U → A 消除前碰 {len(u['removed_front'])} 个，其中直接转为达标 {a['flows']['3_2']['all'][2][0]} 个，转为到达但不足 {a['flows']['3_2']['all'][2][1]} 个，转为后碰 {a['flows']['3_2']['all'][2][3]} 个。新增前碰 {len(u['extra_front'])} 个，新增后碰 {len(u['extra_rear'])} 个。对照仅识别在这个固定前缀上加入后段减驱的总效应。",'',
       '|主比较的事前条件|结论|','|---|---|']
    for key,desc in zip(['support','original_rear_gain','total_gain','no_new_front','no_new_rear','no_clear_loss','timeout','boundary'],
      ['原后碰至少 6 个布局','原后碰子集净增区间下限大于零','全组净增区间下限大于零','无新增前碰','无新增后碰','无达标损失','超时不增加','越界不增加']):
        h.append(f"|{desc}|{ok(a['conditions'][key])}|")
    h+=['','### 同一批次的分层结果','','各格为达标 / 已到达但不足 / 前碰 / 后碰，分层之间有重叠。两套权重按布局分配，不能当作同一布局下随机切换控制器。','',
        '|范围|起点数|独立布局|C|B|A|U|S−|S+|','|---|---:|---:|---|---|---|---|---|---|']
    for k,title in zip(['J','K','ordinary','transition','stress','positive','negative','policy_A','policy_B','original_rear','original_clear','base_clear'],
        ['J 开发','K 留出','常规','过渡','压力','前人起点正侧','前人起点负侧','权重 85188','权重 379cf','原 C 后碰','原 C 达标','原 B 达标']):
        v=tb[k];h.append(f"|{title}|{v['n']}|{v['families']}|"+'|'.join(counts(v,j) for j in range(6))+'|')
    h+=['','### 原后碰逐例与时序','','L 编号为起点，相邻偶奇号共享布局。表中 B、A 分人净空单位为毫米，按前 / 后排列。后人首次低于 50 毫米的时间按秒列出。碰撞者的净空记为零，接触后截断，无法推断另一人的后续最小值。','',
        '|起点|C 后碰时刻|B|A|U|S−|S+|B 前 / 后|A 前 / 后|B / A 后人首次不足|','|---|---:|---|---|---|---|---|---|---|---|']
    for r in cases:
        z=r['arms']
        h.append(f"|L{r['i']:02d}|{when(z[0])}|"+'|'.join(label(v) for v in z[1:])+f"|{gap(z[1])}|{gap(z[2])}|{elapsed(z[1]['threshold'][1])} / {elapsed(z[2]['threshold'][1])}|")
    h+=['','原后碰子集的净空下界和上界取各自全程最小值，再列 P10 / 中位数 / P90。阈值跨越计至 3.6 秒（含），首次不足及接触时刻只在发生该事件的起点内统计。','',
       '|方案|前人下界 mm|后人下界 mm|后人上界 mm|此前不足前 / 后|首次前 / 后不足中位 s|前 / 后碰中位 s|到达不足中前 / 后更近|跨阈值不确定例|','|---|---|---|---|---|---|---|---|---:|']
    for j,v in enumerate(a['timing']['original_rear']):
        def qq(key,col):return units([x[col] for x in v[key]] if v[key] else None)
        h.append(f"|{LAB[j]}|{qq('min_mm',0)}|{qq('min_mm',1)}|{qq('upper_mm',1)}|{seq(v['short_before_36'])}|{seq(med(y,3) for y in v['first_s'])}|{med(v['front_s'],3)} / {med(v['rear_s'],3)}|{len(v['limited_front'])} / {len(v['limited_rear'])}|{len(v['uncertain'])}|")
    h+=['','在每个起点上先计算干预差，再取组内中位数。速度取该时点之前一拍的实测纵向均速，仅比较两条轨迹都仍在运行的时刻。全程净空受首次碰撞的截断影响。','',
        '|组别|对照|2.8 s 纵移差 mm|前 / 后净空差 mm|0.4 / 1.0 / 2.8 / 3.6 / 3.8 / 5.0 / 6.0 s 速度差 mm/s|','|---|---|---:|---|---|']
    for key,title in [('all','全部'),('original_rear','原后碰'),('stress','压力'),('K','留出')]:
        for pair,desc in [('1_2','B → A'),('3_2','U → A')]:
            z=a['response'][key][pair]
            h.append(f"|{title}|{desc}|{med(z['disp_28_mm'])}|{units(z['changes_mm'][1] if z['changes_mm'] else None)}|{seq(num(x[1]*1000) if x else '—' for x in z['dv'])}|")
    h+=['','## 二　镜像控制与转向后的纵移','','![固定后续命令与自主续行的对照、留出预测误差](T1031_MIRROR_AND_RISK.png)','',
       f"每个起点复制相同初始状态，做六条 2.8 秒短窗。B 命令回放逐步核对两个位置量和四个关节量，最大绝对差 {mech['replay_error']:.3g}（原生单位）。短窗发生接触的起点为 {ids(mech['censored'])}，完整镜像对 {mech['valid_pairs']}/48。通用命令镜像核验{ok(mech['symmetric'])}，事前上限是逐步最大偏差 0.10 毫米。",'',
       '|通用命令，以正侧为准|纵移差最大绝对值 mm|横移和最大绝对值 mm|','|---|---:|---:|']
    for desc,v in zip(['不转向','单拍负转','单拍正转'],mech['max_mm'] or []):h.append(f"|{desc}|{v[0]:.6g}|{v[1]:.6g}|")
    h+=['','固定续行重放 B 命令，仅替换 0.8 秒那一拍的转向。自主续行由各臂网络继续输出，保留 B 的驱动时序。下表相对各自的 B 取差。前三列位移为 1.0 / 1.2 / 2.8 秒的配对中位数。设定及实际后轮均速差均在自主续行 1.0 至 2.8 秒内计算。','',
        '|侧别和扰动|自主纵移 mm|固定纵移 mm|自主减固定 mm|2.8 s 自主绝对值中位 / 残差绝对值中位 mm|保留条件|设定 / 真实后轮均速差 rad/s|','|---|---|---|---|---|---|---|']
    for side,title in [('positive','正侧'),('negative','负侧'),('all','合并')]:
        for j,z in enumerate(mech['motion'][side],4):
            def triple(k):return units([x[0] for x in z[k]['q'][1]] if z[k]['q'] else None)
            h.append(f"|{title} {LAB[j]}|{triple('auto')}|{triple('rep')}|{triple('feedback')}|{num(z['base_abs'])} / {num(z['residual_abs'])}|{ok(z['preserved'])}|{med(z['cmd']['q'],5)} / {med(z['rate']['q'],5)}|")
    h+=['','保留条件要求自主纵移增量的绝对值中位数至少 1 毫米，且残差的绝对值中位数小于前者的 20%。残差包含后续命令反馈及其动力学交互。下表在镜像两侧交换转向符号后，计算正侧纵移增量减负侧纵移增量。两侧都前碰、仅一侧前碰均按完整布局计。','',
        '|正侧 / 负侧|2.8 s 自主差 P10 / P50 / P90 mm|固定差 mm|仅正侧前碰|仅负侧前碰|均前碰|均达标|','|---|---|---|---:|---:|---:|---:|']
    for z in mech['mirror']:
        def mirror(k):return units([q[2][0] for q in z[k]['q']] if z[k]['q'] else None)
        h.append(f"|{LAB[z['positive']]} / {LAB[z['negative']]}|{mirror('auto')}|{mirror('rep')}|{len(z['front_pos_only'])}|{len(z['front_neg_only'])}|{len(z['both_front'])}|{len(z['both_clear'])}|")
    h+=['','场景镜像保持前后行人身份。通用命令检验仅覆盖本批动作与时间窗，未镜像车身机械结构，也没有单独改变摩擦、增益或接触求解器。不能据此锁定唯一力学原因。','',
       '## 三　动作时机能否由已有观测判断','',
       '在 J 中只做四次线性岭方程求解及独立 QR 复算。每个决策时点都用训练组均值、标准差和 0.001 倍有效训练起点数的岭惩罚，截距不惩罚。先锁定系数，再用 K 的干预前观测出具预测，然后由独立程序解压 K 结局计分。物理六臂已按协议执行，预测没有参与选臂。K 不是外部验收集。','',
       '早期用 0 和 0.2 秒两包观测，判断 B → A。晚期用 A 与 U 的共享前缀，读取 0 至 0.8 秒五包和 3.6 秒动作前车况，判断 U → A。激光视野 270°。分人模型分别估计每个动作下前后两人的全程净空，再取较小值。直接回归使用相同输入直接估计最小净空。去速度对照删掉速度与到达时间四列，仍可能从其他特征间接推断运动。常量只取 J 的目标均值。','',
       '主判要求 K 有效率至少 95%，新增、损失达标各涉及至少四个独立布局，各自方向准确率至少 80%。方向为 A 减对照的最小净空，绝对差不超过 1e−9 米算平局。缺测算预测平局，不放行，连续误差只计有效观测。真平局单列。判双达标误放表示预测两者均达标、实际至少一项未达标。这里的放行是离线阈值判断。','']
    for ix,(task,title) in enumerate([('early','0.2 秒判断提前增驱'),('late','3.6 秒判断后段减驱')]):
        v=w[task];m=v['metrics']['split']
        h+=[f"### {title}",'',
            f"J 有效 {fit['n'][ix]}/48，K 有效 {len(v['valid'])}/48，缺测 {ids(v['missing'])}。主判{ok(v['passed'])}。实际净空差绝对值的 P10 / 中位数 / P90 为 {units(m['actual_magnitude'])} 毫米。新增和损失列先列起点数（独立布局数），再列判对 / 判反 / 预测平局。",'',
            '|读出|新增达标|损失达标|总体对 / 反 / 预测平|真平局 / 误报变化|MAE mm|RMSE mm|预测绝对变化 P10 / P50 / P90 mm|','|---|---|---|---|---|---:|---:|---|']
        for mode,sub in zip(MODES,TITLES):
            z=v['metrics'][mode];c=lambda k:len(z[k])
            h.append(f"|{sub}|{gainrow(z['gain'])}|{gainrow(z['loss'])}|{c('correct')} / {c('opposite')} / {c('tie')}|{c('true_tie')} / {c('false_move')}|{num(z['mae'])}|{num(z['rmse'])}|{units(z['magnitude'])}|")
        h+=['','|读出|实际双达标保留 / 总数|预测双达标误放 / 总数|A 判对达标 / 实际达标|A 误放|原 C 后碰中预测 A 达标 / 起点|其中误放|','|---|---:|---:|---:|---:|---:|---:|']
        for mode,sub in zip(MODES,TITLES):
            z=v['metrics'][mode];c=lambda k:len(z[k])
            h.append(f"|{sub}|{c('kept')} / {c('both_safe')}|{c('false_both')} / {c('pred_both')}|{c('clear_found')} / {c('clear_true')}|{c('unsafe_release')}|{c('rear_clear_pred')} / {c('original_rear')}|{c('rear_unsafe_release')}|")
        h+=['',f"直接回归减分人取小的 MAE 差为 {num(v['diff_mae_mm'])} 毫米，配对 95% 区间 {ci(v['direct_minus_split_mae_mm'],1)} 毫米，空分母 {v['direct_minus_split_mae_mm']['empty']} 次。分人误差优势条件{ok(v['advantage'])}。",'']
        for key,person in [('front','前人'),('rear','后人')]:
            z=v['people'][key]
            h.append(f"- {person}净空变化在有效观测中有 {z['n']} 个非平局，判对 {z['right']}、判反 {z['wrong']}、预测平局 {z['tie']}，MAE 为 {num(z['mae'])} 毫米。")
        h+=[f"- 分人取小在实际新增达标上判反 {ids(m['gain']['wrong'])}，平局 {ids(m['gain']['tie'])}。实际损失上判反 {ids(m['loss']['wrong'])}，平局 {ids(m['loss']['tie'])}。",
            f"- 分人取小在实际双达标上未保住 {ids(sorted(set(m['both_safe'])-set(m['kept'])))}，预测双达标误放 {ids(m['false_both'])}。原后碰中误放 A 为 {ids(m['rear_unsafe_release'])}。",'']
    h+=['## 四　研究判断与下一步','',INTERPRET,'',
       '前、后行人沿预设横向轨迹移动，0.5 秒改变速度，前后两段速率之和固定为 0.438 米/秒。因而早期速度可能携带未来速度线索。镜像配对控制几何侧别，无法排除这种时序捷径。早晚任务的动作对照、决策前数据和结局分布都不同，不能直接用两者误差高低判断等待是否更好。原后碰是依据 C 的结局做的事后分层，部署时未知。','',
       '## 五　复核与原件','',
       f"正式轨迹 {T['n']} 条、{T['steps']:,} 步，另有 576 个短窗、{a['auxiliary']:,} 步，合计 {T['steps']+a['auxiliary']:,} 步。控制器决策 {T['decisions']:,} 次，独立核对干预时段共 {a['ncontrol']:,} 组执行器命令。物理复核记录几何帧 {phys['geometry_rechecked']:,}。独立程序逐条解压、核对前缀和终止，按起点重计九组对照、38 个区间、两时点四种读出及误放编号。工程复核和科学条件分开判定。",'',
       f"Stage 仅使用 CPU 8–15、24–31，调度核 14。六阶段各 16 名工人，依序批次数 {seq(env['waves'])}。资源采样 {env['samples']:,} 次，遇重叠仅暂停 Stage 工人，暂停及恢复各 {env['pauses']} 次。Phase 只读资源元数据。独立 QR 复算使用{'空闲 GPU' if fit['gpu']['enabled'] else 'CPU'}，重抽矩阵核对使用{'空闲 GPU' if a['gpu']['enabled'] else 'CPU'}。未更新策略、价值网络或优化器，未加相机、全场、外验、晋升、投稿或推送。远端未核。",'',
       '[物理登记](T1030_MIRROR_AUTHORIZATION.json) · [读出登记](T1031_RISK_AUTHORIZATION.json) · [物理审计](../../../runs/t817_direction_control/t1030_mirror/audit/RESULT.json) · [物理收据](../../../runs/t817_direction_control/t1030_mirror/LOCAL_READBACK.json) · [冻结系数](../../../runs/t817_direction_control/t1031_evidence/FROZEN.json) · [留出预测](../../../runs/t817_direction_control/t1031_evidence/FORECAST.json) · [逐例复核](../../../runs/t817_direction_control/t1031_evidence/read/RESULT.json) · [统计和独立复算](../../../runs/t817_direction_control/t1031_evidence/check/RESULT.json) · [独审实现](../../../experiments/t817_direction_control/t1031_audit.py) · [标量复核](../../../experiments/t817_direction_control/t1031_recount.py)']
    en=['# Paired timing interventions under mirrored pedestrian crossings','',
        'Supplementary analysis for a frozen navigation policy. This note records prespecified contrasts, unselected outcomes and limitations. It does not report policy learning or a safety guarantee.','',
        '## Design and estimands','',
        'We sampled 48 layouts and reflected each about the starting longitudinal axis. The goal, the initial pose and the scripted pedestrian paths were reflected together. Each pair used one of two frozen networks. Within each development and held-out half, the ordinary, intermediate and high-pressure strata contained 6, 6 and 12 layouts. The statistical unit was the layout. We resampled whole pairs 10,000 times within each split and stratum and used percentile intervals. All intervals are descriptive. No multiplicity adjustment was applied.','',
        'Each side received six fixed interventions at 5 Hz in the same simulator. The control C used the original network. B added 0.40 to the pre-tanh drive output from 0.8 to 3.6 s and subtracted 0.40 from 3.6 to 6.0 s. A moved only the onset of the first interval to 0.2 s. U omitted the late negative offset from A. The two steering conditions added −0.31 or +0.31 to the steering output of B for the single interval starting at 0.8 s. All time intervals were half-open. After each initial difference the network observed its own trajectory. No forecast chose an action.','',
        'We stopped on first contact, goal attainment, boundary exit or timeout. Clearance-qualified arrival required a conservative minimum clearance of at least 50 mm throughout the observed trajectory. Front and rear denote initial pedestrian identity. Other clearances after a first contact are unobserved.','',
        '|Arm|Arrivals|Qualified|Arrived below threshold|Front contacts|Rear contacts|Timeouts|Exits|Qualified among original rear contacts|Switched to front contact|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for j,title in enumerate(LAB):
        en.append('|'+title+'|'+'|'.join(str(Z[k][j]) for k in ['arrival','safe','short','front','rear','timeout','boundary'])+f"|{U['safe'][j]}|{U['front'][j]}|")
    en+=['',f"Relative to B, A gained {len(p['gain'])} qualified arrivals and lost {len(p['loss'])} across 96 starts (net {100*(len(p['gain'])-len(p['loss']))/96:+.2f} percentage points, paired 95% interval {ci(p['safe_ci'])}). Among {U['n']} rear-contact starts under C from {U['families']} layouts, the interval was {ci(p['original_rear_ci'])} percentage points. The joint physical criterion {'passed' if a['physical_pass'] else 'failed'}. Adding the late negative offset to U removed {len(u['removed_front'])} front contacts and introduced {len(u['extra_front'])}. Only {a['flows']['3_2']['all'][2][0]} of those removed became qualified arrivals.",'',
        '## Mechanical controls','',
        f"Six 2.8 s windows per start replayed either common commands or commands from B. The largest absolute discrepancy in the two positions and four joint coordinates of the unmodified B replay was {mech['replay_error']:.4g} in native units. We retained {mech['valid_pairs']} complete reflected pairs. The common-command symmetry test at a 0.10 mm tolerance {'passed' if mech['symmetric'] else 'failed'}. In the replay contrast only steering at 0.8 s changed. The autonomous continuation retained feedback. Their difference includes feedback and its interaction with the plant.",'',
        '|Initial front side|Steering|Autonomous median change at 2.8 s (mm)|Replay median change (mm)|Median absolute residual (mm)|',
        '|---|---|---:|---:|---:|']
    for side in ['positive','negative']:
        for j,v in enumerate(mech['motion'][side],4):
            def middle(k):return num(v[k]['q'][1][2][0] if v[k]['q'] else None)
            en.append(f"|{side}|{LAB[j]}|{middle('auto')}|{middle('rep')}|{num(v['residual_abs'])}|")
    en+=['','## Timing forecasts on held-out layouts','',
        'Two offline tasks predicted changes in minimum clearance. At 0.2 s we compared A with B using two sensor packets. At 3.6 s we compared A with U using five packets through 0.8 s and the pre-action vehicle state at 3.6 s. We fitted separate ridge systems on J and froze coefficients before the independent reader accessed K labels. The fixed physical runs preceded offline prediction. Person-specific predictions were reduced by taking their minimum for each arm. The direct baseline estimated the minimum using identical features. The ablation removed explicit pedestrian speeds and crossing times. Missing inputs count as forecast ties and preclude clearance approval. Continuous errors use valid inputs only.','',
        '|Decision|Model|Valid starts|MAE (mm)|RMSE (mm)|Correct among gains|Correct among losses|Both qualified retained|Both predicted qualified in error / both predicted qualified|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for task,title in [('early','0.2 s'),('late','3.6 s')]:
        for mode,sub in zip(MODES,['Per person','Direct','No explicit speed','Mean']):
            v=w[task];z=v['metrics'][mode]
            def hit(k):return f"{len(z[k]['right'])}/{z[k]['n']}" if z[k]['n'] else 'no cases'
            en.append(f"|{title}|{sub}|{len(v['valid'])}|{num(z['mae'])}|{num(z['rmse'])}|{hit('gain')}|{hit('loss')}|{len(z['kept'])}/{len(z['both_safe'])}|{len(z['false_both'])}/{len(z['pred_both'])}|")
    en+=['','The primary task required at least 95% coverage, four independent layouts in each direction of threshold change and 80% correct decisions in each direction. A missing direction cannot establish bidirectional discrimination.','']
    for task,desc in [('early','Early'),('late','Late')]:
        v=w[task];z=v['metrics']['split']
        en.append(f"- {desc} timing {'passed' if v['passed'] else 'failed'}. Gains and losses spanned {z['gain']['families']} and {z['loss']['families']} layouts. Direct minus person-specific MAE was {num(v['diff_mae_mm'])} mm with a paired interval of {ci(v['direct_minus_split_mae_mm'],1)} mm.")
    en+=['','## Limits of interpretation','',ENLIMIT,'',
        'For each crossing pedestrian the speeds before and after the change at 0.5 s sum to 0.438 m/s by construction. Early velocity can therefore encode future motion in this simulation. Pairing reflected starts cannot remove this dependency. Both networks, the schedule, the sensor field of view and the crossing family limit transportability. The original rear-contact subgroup is outcome-defined. These observations provide no evidence of gains from training an actor or deploying a forecasting policy.','',
        '[Protocol](T1030_MIRROR_PROTOCOL.md) · [Complete paired results](T1031_TIMING_RESULTS.md) · [Outcomes](T1031_OUTCOMES.png) · [Motion and forecast errors](T1031_MIRROR_AND_RISK.png) · [Held-out predictions](../../../runs/t817_direction_control/t1031_evidence/FORECAST.json) · [Audit](../../../runs/t817_direction_control/t1031_evidence/check/RESULT.json)']
    return '\n'.join(h)+'\n','\n'.join(en)+'\n'
INTERPRET="### 提前增驱改善了后方净空，前方余量同步减小\n\n全组 B → A 的达标率净增 20.83 个百分点。原 C 后碰的 40 个起点中，提前三拍使 2.8 秒的纵移增加中位数为 11.63 毫米。后人最小净空的配对变化中位数为 +11.29 毫米，前人为 −10.77 毫米。这个子集内达标从 7 个增至 27 个，无一转为前碰。剩下 13 个全部受后方限制，其中 12 个在 3.6 秒减驱动作前已经跌破 50 毫米。全组 A 未达标的 26 个起点中，前方和后方限制各 13 个。\n\n三种对照各损失一个原本达标的起点，分别为 L50、L49 和 L25。下表均取限制净空的行人，数值为毫米，几何上界和下界在报告精度下相同。\n\n|对照|起点|限制方向|原值|改动后|如何解释|\n|---|---|---|---:|---:|---|\n|B → A|L50|前方|58.61|45.54|提前后前方余量跌破阈值。早期模型判对变化方向，却把 B 也判成不足。|\n|C → A|L49|前方|54.34|44.79|B 已经只有 48.15 毫米。该例在两种固定时序下都失守。|\n|U → A|L25|后方|52.74|49.70|3.6 秒前仍达标，首次不足发生在 3.762 秒。该例属于开发组 J。|\n\n### 镜像后的漂移在固定后续命令下仍然存在\n\n通用命令最大纵向镜像偏差为 0.978 毫米，高于 0.10 毫米容差，不能宣称动力学严格对称。另一方面，逐侧回放 B 的真实动作并仅替换一拍转向后，交换正负转向所得的两个镜像纵移差中位数仍为 81.65、84.72 毫米。自主续行相应为 81.45、83.99 毫米。这说明冻结网络在该拍之后重新决策并非产生大幅漂移的必要条件。\n\n在 B 的 0.8 秒，正侧和负侧的 48 个起点各自全部输出正转向，归一化转向中位数分别为 +0.0961、+0.0510。两侧驱动中位数分别为 0.7545、0.7639。几何严格镜像并没有给出互为镜像的基准动作。S−、S+ 的 36 次和 43 次前碰全部来自正侧。两类对照的初始命令和历史不同，不能直接将两个残差相减并解释为某个执行器的因果贡献。\n\n### 方向判对仍可能把不达标误判成达标\n\n早期唯一判反是 L82，实测最小净空变化 −2.43 毫米，预测 +3.81 毫米。该例由后人限制切到前人限制，两人的变化方向各自都判对。晚期唯一判反是 L93，实测 −0.70 毫米，预测 +0.70 毫米，两臂实际均达标。这两个误判不同于丢失达标的 L50。早期 L53 的激光特征缺测按预测平局计入。\n\n晚期 7 个真平局的全程最小净空均已在共享前缀形成，事后核对两臂全程最小值和前缀后人最小值逐例相等。直接预测整段最小值，容易将过去已经发生的风险当成后续动作可以改变的量。分人读出对这 7 个都报出了变化。早晚两个任务的常量对照也分别猜对全部 12、26 个新增达标起点，所以只报新增命中会掩盖反例不足。晚期 K 没有损失达标样本，早期只有一个独立布局，均不足以检验双向动作时机。\n\n### 最值得验证的三个问题\n\n1. 对同一早期观测，独立改变 0.5 秒后的行人速度，量化在观测完全相同时未来结局能否翻转。将不可辨识部分与读出误差分开。\n2. 在相同初始状态下，分别镜像完整的命令历史和单拍转向扰动，检验前缀命令差能否解释正侧大漂移。先检查物理残差，再评价策略记忆。\n3. 将已发生的最小净空和动作后的未来最小净空分开监督，单列无可改善的真平局。在独立布局上同时核查增益、损失、双达标保留及误放。运行时只能使用观测估计历史净空，不可输入仿真真值。\n\n以上三项为后续假设，尚未执行或登记。"
ENLIMIT="Moving drive onset forward improved the original rear-contact subgroup from 7/40 to 27/40 qualified arrivals. Median paired rear clearance increased by 11.29 mm while front clearance decreased by 10.77 mm. Twelve of the 13 remaining shortfalls in this subgroup occurred by 3.6 s. At L50, front clearance fell from 58.61 to 45.54 mm, violating the no-loss condition. The single loss against C was L49 and the single loss against U was L25.\n\nAt 0.8 s, all 48 starts on each side had a positive baseline steering command. Median steering was +0.0961 and +0.0510, respectively. Replaying side-specific commands retained the cross-side displacement differences (81.65 and 84.72 mm at 2.8 s) seen with autonomous continuation (81.45 and 83.99 mm). All 36 and 43 front contacts under the two steering interventions occurred on the positive side. The common-command control exceeded its prespecified symmetry tolerance. These comparisons identify neither a unique mechanical cause nor a complete decomposition of feedback.\n\nThe two person-specific models improved continuous error against direct regression, but the held-out set contained only one early loss and no late loss. The constant baseline also identified all gains by direction. In all seven late ties, the minimum clearance had already been established along the shared prefix. The model predicted a change in every such case. A future test should separate completed and prospective exposure and vary the two velocity phases independently."
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        assert not DOC.exists() and not NOTE.exists() and FIG.is_file() and FIG2.is_file()
        for path,value in zip([DOC,NOTE],generate()):
            assert '__' not in value
            with path.open('x') as f:f.write(value)
            assert path.read_text()==value
            print(path.name,len(value),_sha(path))
