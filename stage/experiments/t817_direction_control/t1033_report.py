"""Report only, using closed records from the locked comparison."""
import fcntl,math,os,statistics
import numpy as np
from t1033_audit import s,guard,OUT,H,PRE,R,D,ROOT,ARMS,read,AUTH,REG,_sha,E,t,base,fixed,_retired,write
from t1033_plot import NAMES,MODES,TITLES,FIG,FIG2
from t1033_recount import classify
from t1033_accounting import REC,FIRST,FAIL
DOC=D/'T1033_TEMPORAL_RESULTS.md';NOTE=D/'T1033_PAPER_NOTE.md'
LAB=['C','B','A','U']
def ok(x):return '通过' if x else '未通过'
def num(x,p=2):return f'{x:.{p}f}' if x is not None and abs(x)>=.5*10**(-p) else f'{0:.{p}f}' if x is not None else '—'
def med(x,p=2):return num(x[1] if x is not None else None,p)
def ci(x,m=100):return '['+', '.join(f'{b*m:+.2f}' for b in x['bounds'])+']' if x['bounds'][0]!=None else '—'
def ids(xs):return '、'.join(f'L{i:02d}' for i in xs) or '无'
def seq(xs):return ' / '.join(map(str,xs))
def units(x):return ' / '.join(num(z) for z in x) if x is not None else '—'
def label(v):return dict(S='达标',M='不足',R='后碰',F='前碰',T='超时',B='越界')[classify(v)]
def packets():
    a=read(REC/'RESULT.json');rows=read(REC/'SEGMENTS.json');info=read(AUTH);fit=s.end('fit');physical=read(H/'audit/RESULT.json')
    assert a['state']=='INDEPENDENT_RECONCILIATION_PASS' and physical['state']=='AUDIT_PASS' and a['independent']['passed']
    assert len(rows)==128 and a['missing']==0 and not a['actor_updates']
    for f in OUT.rglob('START.json'):
        v=read(f);assert _retired(v['pid'],v['ticks'])
    logs=[*info['ledgers'].values(),*a['ledger'].values()]
    env=dict(pauses=sum(len(l['pauses']) for l in logs),samples=sum(l['samples'] for l in logs),
             waves=[len(l['waves']) for l in logs],overlap=sum(l['overlap_samples'] for l in logs))
    return a,rows,info,fit,physical,env
def pairrow(key,v):
    i,j=map(int,key.split('_'))
    def n(k):return len(v[k])
    return f"|{LAB[i]} → {LAB[j]}|{n('gain')} / {n('loss')}|{ci(v['safe_ci'])}|{n('extra_front')} / {n('extra_rear')}|{n('rear_to_front')}|{n('original_gain')} / {n('original_loss')}|{ci(v['original_ci'])}|"
def generate():
    a,rows,info,fit,phys,env=packets()
    tb=a['tables'];Z=tb['all'];U=tb['original_rear'];P=a['paired'];p=P['1_2'];u=P['3_2']
    m=a['mechanics'];T=a['totals'];w=a['risk'];e=w['early'];l=w['late'];sp=a['speed']
    o=l['metrics']['split'];b=l['metrics']['temporal'];x=e['metrics']['split'];fo=l['future_only']
    preds=read(OUT/'FORECAST.json')['predictions']
    def n(v,*keys):return seq(len(v[k]) for k in keys)
    def controls(key):return seq(Z[key])
    def line(k,j):
        v=a['by_arm'][k]
        return f"|{LAB[j]} {NAMES[j]}|{v['arrival']}|{v['clear']}|{v['arrival']-v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|0|{v['steps']:,}|"
    def grp(k,name):
        v=tb[k]
        return f"|{name}|{v['n']}|{v['layouts']}|{seq(v['safe'])}|{seq(v['front'])}|{seq(v['rear'])}|"
    def share(v):return f"{len(v['right'])}/{v['n']}" if v['n'] else '无样本'
    def counter(v):
        return f"{v['n']}（{v['layouts']} 布局） · {n(v,'right','wrong','tie')}"
    def metric(k,v):
        return f"|{k}|{num(v['mae'],3)} / {num(v['rmse'],3)}|{n(v,'correct','opposite','missed')}|{n(v,'tied','spurious')}|{n(v,'kept','both_safe','false_both')}|{n(v,'unsafe_release','rear_unsafe')}|{share(v['gain'])}|{share(v['loss'])}|"
    titles=dict(constant='常量',direct='直接回归',blind='去显式速度',split='原分人',temporal='分段分人',known_H='诊断 · 真实历史',known_F='诊断 · 真实未来')
    head='|读出|MAE / RMSE（毫米）|真变对 / 反 / 误平|真平对 / 误报|双达标保留 / 真实 / 误放|A 误放 / 其中原后碰|新增判对|损失判对|\n|---|---:|---:|---:|---:|---:|---:|---:|'
    join='\n'.join
    def table(obj):return head+'\n'+join(metric(titles[k],v) for k,v in obj['metrics'].items())
    def mechrow(v):
        a=['正','负'][v['source']];c=['负','正'][v['sign']]
        return '|'+a+'侧源 · '+c+'转|'+ '|'.join(units(x['absolute'][1]) for x in v['blocks'])+'|'
    def eff(k,name):
        d=sp['effects'][k]
        return f"|{name}|{len(d['flips'])}/{d['n']}|{d['flip_layouts']}|{seq(d['safe_flip'])}|{seq(d['gain'])}|{seq(d['loss'])}|{units(d['delta_mm'])}|"
    def sample(i):
        r=rows[i];v=r['arms'];s=preds[i]['late'];vals=lambda a,b:num(1000*min(a[b]),3)
        return f"|L{i:02d}|{seq(label(z) for z in v)}|{vals(v[2],'pre')}|{vals(v[3],'future')} / {vals(v[2],'future')}|{num(l['delta_mm'][i],3)}|{vals(s,'history')}|{units([min(z)*1000 for z in s['future']])}|{units([z*1000 for z in s['temporal']])}|"
    def row(i):
        r=rows[i];v=r['arms']
        def codes(u,ks):return seq({0:'平',1:'正',-1:'负'}[u['directions'][k][i]] for k in ks)
        return f"|L{i:02d}|{i//8+1} / {'正' if i%2==0 else '负'} / {r['variant']}|{seq(label(z) for z in v)}|{units([1000*min(z['gap']) for z in v])}|{num(e['delta_mm'][i],3)}|{codes(e,['split','blind'])}|{num(l['delta_mm'][i],3)}|{codes(l,['split','temporal'])}|"
    trueH=set(l['history_dominant_ties']);other=sorted(set(l['ties'])-trueH);raw=sorted(set(b['unsafe_release']))
    lost=sorted(set(o['kept'])-set(b['kept']))
    assert other==[72,73,74,75] and all(all(rows[i]['arms'][j]['contact']==0 for j in (2,3)) for i in other)
    assert set(b['unsafe_release'])<set(o['unsafe_release']) and set(b['tied'])<=trueH
    assert len(set(i//8 for i in p['extra_front']))==1 and all(i//8==9 for i in p['extra_front'])
    assert all(v['prior_steps']==1 for v in a['changes'])
    cn=f"""# 提前增驱改善部分后碰场景，整体安全到达未增加

T1032–T1033 · 2026 年 12 月 16 日 · 新布局离线方法证据

[事前协议](T1032_FACTOR_PROTOCOL.md) · [方法先例与反例](T1032_FACTOR_SOURCES.md) · [英文补证]({NOTE.name}) · [物理登记](T1032_FACTOR_AUTHORIZATION.json) · [离线登记](T1033_TEMPORAL_AUTHORIZATION.json)

**结论**　保留原分人模型为基线。干预时机通过 {sum(a['physical_gate'].values())}/8 项，分段读出通过 {sum(l['criteria'].values())}/7 项。固定动作对照发现后碰可避免的案例，但提前增驱损失了 {len(p['loss'])} 个B 下达标的起点。预测没有接入控制，真实 Actor、价值网络及优化器更新均为 0。没有训练后闭环收益证据。

## 1　先看原后碰，再看全体

16 个新布局，常规 4、过渡 4、压力 8。每个布局均有两个镜像侧和四种后续速度，共 128 个起点。层内均分两套冻结网络，每起点只运行一套。激光视场 270°，没有相机。B 在 0.8 秒、A 和 U 在 0.2 秒开始增驱。A 和 B 从 3.6 秒减驱至 6 秒，U 不作该段减驱。干预为固定的 tanh 前驱动偏移 ±0.4，车速响应由仿真决定。C 为原控制。到达且全程三人净空均不低于 50 毫米才算安全到达。第三人未成为瓶颈。

|条件|到达|安全到达|到达但不足|前碰|后碰|超时|越界|缺测|物理步|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{join(line(k,j) for j,k in enumerate(ARMS))}

每臂 128 例。以下四元组顺序均为 C / B / A / U。原后碰来自 {U['layouts']} 个压力布局。B 与 A 各有 {U['arrival'][1]} 例到达，但 A 仍有 {U['short'][2]} 例低于净空标准。三次新增前碰都属于布局 10，具体为 {ids(p['extra_front'])}。这些起点在 B 下已低于标准，均不属于原后碰。取消后段减驱的 U 使 {len(P['0_3']['rear_to_front'])} 例原后碰变为前碰。U 改为 A 消除 {len(u['removed_front'])} 次前碰，仍剩 {Z['front'][2]} 次。

|组别|起点|布局|安全到达|前碰|后碰|
|---|---:|---:|---|---|---|
{join(grp(k,z) for k,z in [('ordinary','常规'),('transition','过渡'),('stress','压力'),('original_rear','原后碰'),('original_safe','原安全'),('base_safe','B 安全'),('positive','正侧'),('negative','负侧'),('policy1','冻结网络一'),('policy2','冻结网络二'),('v0','前慢后慢'),('v1','前慢后快'),('v2','前快后慢'),('v3','前快后快')])}

|配对|安全新增 / 损失|净增区间（百分点）|新增前碰 / 后碰|后碰转前碰|原后碰新增 / 损失|原后碰净增区间（百分点）|
|---|---:|---:|---:|---:|---:|---:|
{join(pairrow(k,v) for k,v in P.items())}

净增用同一起点的二元达标差。95% 描述区间按独立布局分层重抽 10,000 次，种子 1032，所有镜像、速度和动作随布局整体抽取。原后碰子集按当次子集样本量归一。以上 10 个区间空分母次数合计 {sum(y[k]['empty'] for y in P.values() for k in ['safe_ci','original_ci'])}。不把 128 个相关起点当成独立样本，也不据此作多重显著性断言。固定提前的未过项为全体增益区间、新增前碰和丢失达标。B → A 增益为 {ids(p['gain'])}，损失为 {ids(p['loss'])}。

![同观测四未来及固定干预结局]({FIG.name})

## 2　速度捷径与可辨识性

前半秒速度与后续速度独立生成。每个布局同一侧、同一臂的四个未来在变速前的观测包、动作、位姿、物理轨迹及几何逐字节一致。早期读出只看 0 和 0.2 秒。对同一输入的四种未来等权，每组正、负方向较小的计数之和为强制二选一的最少错误数。按组中位数预测给出差值 MAE 的经验下界。

- 共有 {len(sp['reversal'])}/32 组的 A−B 全程最小净空差出现正负翻转，覆盖 {sp['reversal_layouts']}/16 个布局，超过事前至少四布局的条件。非平局方向至少错 {sp['directional_floor']}/{sp['nonzero']}，理论上本表最多判对 {sp['nonzero']-sp['directional_floor']} 例，差值 MAE 至少 {num(sp['mae_floor_mm'],3)} 毫米。结论限于这组等权分支。
- 四臂达标发生变化的组数为 {seq(sp['safe_flip'])}，同输入单臂达标最少错误为 {seq(sp['safe_floor'])}。同组内在“仅 A 安全”和“仅 B 安全”之间来回翻转共 {len(sp['threshold_reversal'])} 组。在本表中，同组内能找到一个固定时机，覆盖该组中至少一臂达标的分支。这是看完真值后的存在性判断，尚未证明能从激光历史学出相应规则。
- 只切换一个人，另一人、几何、侧别和网络保持不变。每人有 64 对，差值变化按快减慢，分位数列为第 10、50、90 百分位，单位毫米。

|切换对象|方向翻转|涉及布局|各臂达标改变|转为达标|失去达标|净空差变化分位数|
|---|---:|---:|---|---|---|---|
{eff('front','前人')}
{eff('rear','后人')}

早期分人判对新增 {counter(x['gain'])}，损失 {counter(x['loss'])}。各项依次给出总数、布局数和对 / 反 / 平。去显式速度的读出判对 {len(e['metrics']['blind']['correct'])} 个非平局，达到本表的方向上限，依然只识别 {share(e['metrics']['blind']['loss'])} 个损失。早期“去显式速度减原分人”MAE 区间为 {ci(e['blind_minus_split'],1)} 毫米，晚期为 {ci(l['blind_minus_split'],1)} 毫米。去掉四个显式特征不能排除其余输入含有速度线索。早期已解除前后时段速度和固定的关系，晚期可以观察变速后的数据。

## 3　镜像对照

只用双方慢速的 16 个布局，32 个起点各做 12 段 2.8 秒复制回放。每块先减去本块无扰动的纵移，再取双侧响应差的绝对值，按布局取中位数。扰动为 0.8 秒单拍侧别归一化后的 ±0.31，替换来自另一侧 B，驱动保持、转向翻号。下列三元组依次为 1.0 / 1.2 / 2.8 秒，单位毫米。

|来源与扰动|保留本侧|只换前四拍|只换干预拍|整段替换|
|---|---:|---:|---:|---:|
{join(mechrow(v) for v in m['contrasts'])}

无接触完整布局 {len(m['valid'])}/16，本侧无扰动回放最大误差 {m['err']:.3g}。B 干预时两侧原转向同号 {len(m['same_sign'])}/16。只有整段替换在两个来源、两个符号下均把 2.8 秒中位残差降至原值的 20% 以下。逐步镜像纵、横最大误差 {units(m['absolute_max'])} 毫米，严格 0.10 毫米条件{ok(m['strict'])}。整段同时替换驱动与转向，尚不能区分两类命令和车辆动力学各自的贡献，不能据此直接施加严格镜像约束。

![镜像残差与平局识别]({FIG2.name})

## 4　晚期减驱的历史风险和未来风险

新增的离线岭回归只用旧 J 的 48 个起点，6 列分别预测共享历史 H 和两种后续控制 U、A 在前后两人的未来最小净空 F。H 包含 3.6 秒，F 从下一步至首次终止。每臂在两人、两个时段取最小值，接触者所在时段记零。早期沿用原读出。晚期只用前五包及 3.6 秒动作前车况。新布局有效观测早、晚分别 {len(e['valid'])}/128、{len(l['valid'])}/128，U 和 A 都到达切分点。C 有 {sum(r['arms'][0]['future'] is None for r in rows)} 条在切分前终止，不进入晚期配对。

方向正值表示 A 净空更大。绝对差不超过 10⁻⁹ 米计平局。MAE 和 RMSE 计算净空差误差。双达标误放表示预测两臂均安全而至少一臂不达标。A 误放只核 A 是否被错判为达标。新增和损失列报告该组的方向正确数，不等同安全阈值判断正确数。带真实分量的两行只用于误差定位，不能部署或参与模型比较。

### 0.2 秒判断是否提前增驱，比较 A 与 B

{table(e)}

### 3.6 秒判断是否减驱，比较 A 与 U

{table(l)}

早、晚“直接回归减原分人”MAE 的区间分别为 {ci(e['direct_minus_split'],1)} 和 {ci(l['direct_minus_split'],1)} 毫米。晚期“原分人减分段”均值为 {num(o['mae']-b['mae'],3)} 毫米，95% 区间 {ci(l['split_minus_temporal'],1)} 毫米。5 个预测区间空分母合计 {sum(obj[k]['empty'] for obj in [e,l] for k in obj if '_minus_' in k)}。晚期增益 {counter(b['gain'])}，无损失样本，不能判断双向时机。早期双向条件同样未过。

- {len(l['ties'])} 个真平局来自 {l['tie_layouts']} 个布局。{len(trueH)} 个被共同历史限制且未来实际不同，识别 {len(trueH&set(b['tied']))} 个。其余 {ids(other)} 同属一个布局，两臂都前碰，均被误判为有变化。总识别率 {100*len(b['tied'])/len(l['ties']):.1f}%，低于 80%。真变化新增判对 {ids(l['fixes'])}，原判对后退化 {ids(l['regressions'])}，两例均为原后碰，均被压成平局。判反 {ids(b['opposite'])}。
- 若只判断未来 F，对 / 反 / 误平为 {n(fo,'correct','opposite','missed')}，真平局识别 / 误报为 {n(fo,'tied','spurious')}，MAE / RMSE 为 {num(fo['mae'],3)} / {num(fo['rmse'],3)} 毫米。纯未来双臂均过 50 毫米 {len(fo['both_safe'])} 例，其中模型保留 {len(fo['kept'])} 例、另误放 {len(fo['false_both'])} 例。只看未来会忽略历史已低于标准的 {len(l['early_short'])} 例。
- H 的前 / 后人 MAE 为 {units(l['history_mae_mm'])} 毫米。U 与 A 的 F 分别为 {units(l['future_mae_mm'][0])} 和 {units(l['future_mae_mm'][1])} 毫米。代入真实 F 后差值 MAE 降至 {num(l['metrics']['known_F']['mae'],3)} 毫米，但仍漏掉 {ids(lost)} 两例双达标。代入真实 H 可保住全部双达标，仍有 {len(l['metrics']['known_H']['unsafe_release'])} 个 A 误放。未来预测主导差值误差，历史估计也会影响阈值判断。
- A 误放减少 {len(o['unsafe_release'])-len(b['unsafe_release'])} 例，余下 {ids(raw)}。L27、L88 的前人未来净空分别为 {num(rows[27]['arms'][2]['future'][0]*1000)}、{num(rows[88]['arms'][2]['future'][0]*1000)} 毫米。L123 的 A 未来可达 {num(min(rows[123]['arms'][2]['future'])*1000)} 毫米，但历史后方只有 {num(rows[123]['arms'][2]['pre'][1]*1000)} 毫米。分段模型预测历史后方 {num(preds[123]['late']['history'][1]*1000)} 毫米，跨过安全线。双达标误放仍有 {ids(b['false_both'])}，漏掉的双达标为 {ids(lost)}。

### 关键错例

下表全为毫米，H、F 在两人间取最小。预测全程由模型的 H、F 合并。相同显示值可能受四舍五入影响，判平使用原精度。

|起点|C / B / A / U|真 H|真 F（U / A）|真 A−U|预测 H|预测 F（U / A）|预测全程（U / A）|
|---|---|---:|---:|---:|---:|---:|---:|
{join(sample(i) for i in sorted(set(raw+lost+b['spurious']+b['missed']+b['opposite'])))}

## 5　下一轮应检验什么

1. 把早期任务改为预测“提前增驱会不会让原来达标的起点跌破 50 毫米”。在新的独立分支上同时检查新增与损失，区分对单一未来方向的猜测和对所有分支的安全保留。本组没有跨阈值双向翻转，无法覆盖互斥选择，需独立确认。
2. 复制相同物理状态，完整时段分别只替换驱动、只替换转向，再与共同替换比较。严格镜像仍失败，不能直接用镜像样本强制标签一致。
3. 历史达标、未来接触和未接触时的连续净空分开监督，尤其检查双方前碰的并列失败。把 L35、L103 假平局和 L38、L47 误拒作为已知反例，独立布局再测试。此处均为待测设计，不在本批选参。

验证只覆盖短程受控场景、两套冻结策略和 16 个布局。早期方向的经验上限依赖四种未来等权。侧别、速度和临界病例均非独立重复，原后碰全部来自压力层，新增前碰集中于单一布局。固定干预未使用预测，没有额外的运行时控制器、外部规划、路点或选择器。未跑全场、外验，未晋升、推送或投稿。三区备稿保持原样。

## 6　原件、独立复算与中断记录

T1032 的正式轨迹 {T['n']} 条、{T['steps']:,} 步，另有 384 个复制短窗、{a['auxiliary']:,} 步。物理独审和本地读回通过。旧 J 一次离线联立拟合，独立 QR 复算，然后锁定预测再读取新布局结局。逐条重建了 {a['ncontrol']:,} 拍留存控制命令，核对同侧四分支共同前缀、A/U 共用历史、终止和镜像回放。独审由独立程序完成，未经过外部同行评议。

首次 T1033 check 中止。末帧归零未清除前一物理步的微小负值。第一份取证脚本又误将含末帧的原始最低值当作旧负值，进入统计前即停止。两份失败保留。独立收尾核对 512 份几何，{len(a['changes'])} 个接触者的未来段按事前定义置零，全部旧负值出现在终止前 2 毫秒，最大绝对值 {max(abs(v['mm']) for v in a['changes']):.4f} 毫米。全程标签、样本和预测完全不变，未重跑仿真、拟合或预测。独立标量计数与布局级重抽核对 {a['independent']['model_tables']} 张模型表、{a['independent']['bootstrap_intervals']} 个区间，收尾通过。首次 check 仍记失败。

Stage 仅使用 8–15、24–31，物理与独审各 16 名工人，干预对照按可用内存分两批。监测 {env['samples']:,} 次，重叠 {env['overlap']} 次，工人暂停与恢复各 {env['pauses']} 次。Phase 仅读资源元数据。空闲 GPU 完成独立 QR 和 {a['gpu'].get('cells',0):,} 个重抽矩阵元素核验。远端未核。

- [物理独审](../../../runs/t817_direction_control/t1032_factor/audit/RESULT.json) · [仿真汇总和原路径](../../../runs/t817_direction_control/t1032_factor/score/RESULT.json) · [物理收据](../../../runs/t817_direction_control/t1032_factor/LOCAL_READBACK.json)
- [冻结参数](../../../runs/t817_direction_control/t1033_evidence/FROZEN.json) · [锁定预测](../../../runs/t817_direction_control/t1033_evidence/FORECAST.json) · [首次核对失败](../../../runs/t817_direction_control/t1033_evidence/check/FAILED.json) · [取证更正](T1033_ACCOUNTING_CORRECTION.md) · [失败原件收据](../../../runs/t817_direction_control/t1033_accounting/FAILURE_READBACK.json)
- [按时段核对的逐条记录](../../../runs/t817_direction_control/t1033_accounting/SEGMENTS.json) · [最终独立汇总](../../../runs/t817_direction_control/t1033_accounting/RESULT.json) · [逐例复算代码](../../../experiments/t817_direction_control/t1033_recount.py)

## 附表　全部 128 个起点

布局按 1–16 编号。速度组合按前慢后慢、前慢后快、前快后慢、前快后快顺序编号 0–3。四臂净空为毫米。正负表示 A 相对比较臂的净空差方向。

|起点|布局 / 侧 / 组合|C / B / A / U|四臂全程净空|A−B|早期分人 / 去速度|A−U|晚期分人 / 分段|
|---|---|---|---:|---:|---|---:|---|
{join(row(i) for i in range(128))}
"""
    en=f"""# Timing, mirror replay and prospective clearance

Supplementary evidence for the frozen-policy study · 16 December 2026

[Protocol](T1032_FACTOR_PROTOCOL.md) · [Full tables and exceptions]({DOC.name}) · [Forecasts](../../../runs/t817_direction_control/t1033_evidence/FORECAST.json) · [Reconciled data](../../../runs/t817_direction_control/t1033_accounting/RESULT.json)

## Experimental unit and estimand

We evaluated two frozen policies on 16 new layouts stratified into four ordinary, four transitional and eight rear-pressure layouts. Each layout generated two mirrored sides and four equally weighted continuations. The crossing speeds of the front and rear pedestrians changed independently at 0.5 s. Within each side and action condition, the histories through the switch were byte-identical across continuations. We report paired effects on safe arrival, defined as reaching the goal while maintaining at least 50 mm clearance from all three pedestrians. We resampled entire layouts within strata 10,000 times. The percentile intervals are descriptive.

Each of 128 starts was evaluated with the unmodified controller (C), a drive increase beginning at 0.8 s followed by a decrease at 3.6 s (B), an earlier increase at 0.2 s with the same subsequent decrease (A), and the early increase without the decrease (U). Offsets of magnitude 0.4 were applied before tanh. No readout was connected to control.

|Arm|Arrivals|Safe|Short clearance|Front hits|Rear hits|Timeouts|Boundary exits|Safe on C rear hits|Front hits on C rear hits|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{join(f"|{LAB[j]}|{Z['arrival'][j]}|{Z['safe'][j]}|{Z['short'][j]}|{Z['front'][j]}|{Z['rear'][j]}|{Z['timeout'][j]}|{Z['boundary'][j]}|{U['safe'][j]}|{U['front'][j]}|" for j in range(4))}

Relative to B, A gained {len(p['gain'])} safe arrivals and lost {len(p['loss'])}. The paired 95% interval was {ci(p['safe_ci'])} percentage points overall and {ci(p['original_ci'])} among the {U['n']} original rear collisions. The latter subgroup came entirely from eight high-pressure layouts. All three additional front collisions arose in one layout. Adding the late reduction to U removed {len(u['removed_front'])} front collisions, with {Z['front'][2]} remaining. No trajectories were missing.

![Matched comparisons]({FIG.name})

## Limits of early prediction

The direction of the minimum-clearance contrast A minus B changed within {len(sp['reversal'])} of 32 matched histories across {sp['reversal_layouts']} layouts. A deterministic binary predictor using only the early history must miss at least {sp['directional_floor']} of {sp['nonzero']} non-ties in this balanced panel. The empirical MAE floor was {num(sp['mae_floor_mm'],3)} mm. No history exhibited both types of mutually exclusive safe arrival. The reduced-feature predictor reached the empirical direction ceiling but detected only {share(e['metrics']['blind']['loss'])} losses. Removing explicit velocity features does not remove every motion cue.

## Mirror replay and temporal decomposition

For both-slow continuations, we replayed 384 copied-state windows with and without signed steering perturbations. Only mirroring the entire command sequence reduced median longitudinal response discrepancies below 20% of the original in all four directions. Maximum pointwise longitudinal and lateral discrepancies of {units(m['absolute_max'])} mm exceeded the 0.10 mm requirement. Full replacement changes drive and steering together, so individual actuator effects remain unresolved.

We fitted a six-output ridge readout on 48 earlier starts and froze its weights before reading the new observations. Predictions were locked before the independent outcome reader ran. We estimated shared minimum clearance through 3.6 s and arm-specific subsequent minima for each pedestrian, then took the minimum over pedestrians and time segments. A collision sets the affected segment minimum to zero. The full-horizon contrast was A minus U.

The decomposed readout recovered {len(b['tied'])}/{len(l['ties'])} true ties versus {len(o['tied'])}/{len(l['ties'])} for the original pedestrian-wise readout. It retained {len(b['correct'])}/{128-len(l['ties'])} correct non-tie directions versus {len(o['correct'])}/{128-len(l['ties'])}, and {len(b['kept'])}/{len(b['both_safe'])} jointly safe cases versus {len(o['kept'])}/{len(o['both_safe'])}. False safe calls for A decreased from {len(o['unsafe_release'])} to {len(b['unsafe_release'])}. MAE was {num(b['mae'],3)} versus {num(o['mae'],3)} mm. The paired 95% interval for original minus decomposed MAE was {ci(l['split_minus_temporal'],1)} mm. Seventeen ties arose from a common historical minimum. Four represented a front collision in both arms in one layout. The readout missed all four. No safe-to-unsafe losses occurred for this contrast, so reverse-direction threshold sensitivity remains unknown.

![Mirror and temporal readouts]({FIG2.name})

## Reconciliation and scope

The initial consistency check stopped because setting only the contact frame to zero left small negative penultimate clearances. A first forensic check also stopped before any aggregate analysis. Independent reconciliation applied the prespecified contact convention after taking segment minima across all 512 trajectories. The affected 42 records, both failures and all original forecasts are retained. No rollout, fit or prediction was repeated. Separate scalar counts and layout-level resampling confirmed the reconciled summaries. The improvement criterion failed. These controlled short-horizon results provide no evidence of a learned closed-loop policy improvement. Actor updates were zero.
"""
    return cn,en
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        assert not DOC.exists() and not NOTE.exists() and FIG.is_file() and FIG2.is_file()
        for path,value in zip([DOC,NOTE],generate()):
            assert '__' not in value
            with path.open('x') as f:f.write(value)
            assert path.read_text()==value
            print(path.name,len(value),_sha(path))
