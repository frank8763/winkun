"""Summarize the sealed numerical audit, cross-check counts, and seal the figure."""
import re
from PIL import Image
from t1005_trial import *
from t1005_crosscheck import check
REPORT=R/'t1005_evidence'
DOC=D/'T1005_SIGNAL_RESULTS.md'
FIG=D/'T1005_SIGNAL.png'
REL='../../../runs/t817_direction_control/'
NAMES=[('front','前'),('rear','后')]


def render(a,third):
    d=a['summary']
    p=['''# T1005　270° 激光下，风险预测在哪一步丢掉了行人时序？

2026 年 12 月 16 日　｜　冻结模型，既有轨迹事后分析，独立数值复算通过

**结论。** 第 1 秒的六帧前缀里，前后行人都有回波。在这批规则横穿场景中，车载历史足以恢复过线时差。固定线性探针从冻结记忆读出的时差明显偏小，风险头又常被原有动作偏好主导。当仅有毫米级的连续距离变化、激光束对目标的命中归属不变时，56 对反转仅 1 对两端都判对。后方到最近交会时已在盲区，构成独立限制。没有证据表明现在更换传感器可以修复第 1 秒的误判。

![全部反转配对的幅度与判断](T1005_SIGNAL.png)

**样本与符号。** 复用 [T1003–T1004](T1004_RISK_READOUT_RESULTS.md) 的 48 个布局，每布局四种速度组合。每侧 96 对，每次只变一人，前后各 6 对不满足原有条件，保留逐例记录。第 1 秒只改变一拍驱动，比较后续最小净空。定义 Δ 为小驱动代价减大驱动代价，负值表示小驱动更安全。响应为快条件 Δ 减慢条件 Δ 后除以二。“两端判对”要求在慢、快两个单独起点各自判对 Δ 的符号。预测响应绝对值低于该对实测的 1% 称近零。全部 80 对反转均是慢时偏好小驱动、快时偏好大驱动。因此一直猜响应为正也会有 80/80，响应方向不能作为核心成功率。同向表示偏好未变，与行人行走方向无关。

## 1　盲区什么时候出现

[传感器实现](../../../runtime/mk-mini/training/e2e_phase10_lidar_v1/phase10_scene_e2e_env.py) 为前向 ±135°、48 束、最大 6 m，原点前移 0.48 m。[网络输入](../../../experiments/t817_direction_control/t965_policy.py) 使用激光、目标、车况与上一指令，没有图像。命中 ID 和圆盘几何只在审计中使用。分岔时刻为 1.0 s。最近交会指原控制轨迹从该时刻至终止的该人净空最小值，对应的可见性取其前一包或恰好同时的包。后文的过线时刻则指行人经过车辆初始纵轴。

|变速人及组别|对数 / 布局|六包都有回波的端点|第 1 秒命中束数中位|最近交会中位时刻|交会前可见端点|交会前整圆出视场|
|---|---:|---:|---:|---:|---:|---:|''']
    for side,label in NAMES:
        for kind,title in [('reverse','反转'),('same','同向')]:
            g=d[side][kind]['all'];n=g['n']
            p.append(f"|{label}方{title}|{n} / {g['layouts']}|{g['target_hit_frames']['6']}/{2*n}|{g['median_hits']:.0f}|{g['near_time']:.3f} s|{g['near_seen']}/{2*n}|{g['near_outside']}/{2*n}|")
    p+=['''
后方反转 44 个端点在第 1 秒全部只有两束，前方反转有 4–5 束。侧别和束数高度相关，同一侧缺少“当前完全不可见”的对照，无法把前后差距单独归因于视场。这里没有直接评估交会时才决策的策略。

## 2　连续量程变化和换束

换束指慢、快两个条件中，在 0.2、0.4、0.6、0.8 秒任一对应时刻，同一束是否命中变速行人的答案不同。未换束仍可有量程差，也可能有其他物体的回波变化。共同束差先对每对的共同命中取中位数，再在组内取中位数。历史最大差是四帧全部光束中最大绝对量程差的组内中位数，包含目标与远背景的切换，不能解释为行人位移。

|反转|对数|共同束差 mm|历史最大差 m|实测半差中位幅度|风险头中位幅度|近零|两端均对|本侧预测半差平方和占比|
|---|---:|---:|---:|---:|---:|---:|---:|---:|''']
    for side,label in NAMES:
        for sw in (False,True):
            g=d[side]['reverse']['switched_'+str(sw)];h=g['head'];w=third[side]['reverse']['registered'][str(sw)]
            p.append(f"|{label}方{'换束' if sw else '未换束'}|{g['n']}|{1000*g['common_med_m']:.2f}|{g['history_max_m']:.4f}|{g['truth']:.5f}|{h['med']:.6f}|{h['weak']}|{h['both']}|{w['share']:.1%}|")
    p+=['''
两组实测幅度相近，预测幅度相差约两个数量级。按历史共同命中、换束、其余输入与动作三组重组所有八种慢快输入，精确分摊模型输出变化。换束病例中，换束组贡献绝对值中位为前 0.02303、后 0.00984，共同束仅 0.000070、0.000121。未换束病例中的强响应也需谨慎解释，配对 20、96、130 的主要贡献来自其余输入与动作。混合输入可能偏离数据分布，分解仅说明固定网络如何计算。

## 3　原始历史、冻结记忆和最终风险

以同一秒数单位检验快慢过线时差。前后分别用 [T1002 旧系数](T1002_TIMING_REP_RESULTS.md)，没有在当前数据上重拟合。几何对照从量程和目标向量对齐车体，利用仿真圆柱和横穿匀速段先验，通过圆弧和弦恢复 0.6 与 1.0 秒时的位置，再估过线时刻。没有使用真实身份、半径或速度作为输入。所有 192 对均有几何解。它是特定场景的信息可用性检查，未接入策略，也未验证真实人形、噪声、遮挡或转向后的效果。

|反转时差误差，单位 s|前方中位 / MAE / P95|后方中位 / MAE / P95|
|---|---:|---:|''']
    for k,title in [('mean','旧布局均值'),('scan_now','仅当前扫描'),('scan_history','六帧扫描线性探针'),('geometry','六帧几何对照'),('body_history','车况、目标与前指令'),('actor_state','冻结 Actor 记忆'),('history_h','冻结风险网络当前记忆'),('history_rate','冻结风险网络 0.4 s 变化率')]:
        fields=[]
        for side,_ in NAMES:
            q=d[side]['reverse']['probes']['timing_'+k]
            fields.append(' / '.join(f"{q[u]:.3f}" for u in ('median_error','mae','p95')))
        p.append('|'+title+'|'+'|'.join(fields)+'|')
    p+=['''
几何对照减旧均值的配对 MAE 差，按整布局重抽 2,000 次，反转前方 95% 区间 [−0.180, −0.099] s，后方 [−0.330, −0.169] s。同向的几何 MAE 前 0.010、后 0.045 s。反转的原始历史线性探针虽有较低中位误差，最大误差却达 16.97、17.99 s，单布局最高占平方误差 78.8%、47.1%。后方同向还有 470.03 s 的异常外推，单布局占 97.6%。这些旧探针无界，所有极端值均计入 MAE 和原件。

只看未换束反转，0.8 到 1.0 s 同一风险网络的记忆差范数之比中位为前 89.8%、后 74.1%。最后一个包仍保留部分差异。换束与未换束的激光历史差异在编码后已经悬殊，前方编码差 RMS 的组内中位是 0.0387 与 0.000419，后方是 0.0327 与 0.000428。不能仅靠不同层的范数定位信息丢失。固定探针从记忆恢复时差的误差明显大于几何对照，支持优先改进连续时序表征。不能由此断言所有非线性读出均无法恢复。

|反转的风险半差|前方中位幅度 / MAE|后方中位幅度 / MAE|
|---|---:|---:|''']
    for k,title in [('scan_history','原始历史线性探针'),('actor_state','Actor 记忆探针'),('history_h','风险网络当前记忆探针'),('history_rate','风险网络变化率探针'),('head','冻结风险头'),('bounded','T1004 有界读出')]:
        fields=[]
        for side,_ in NAMES:
            q=d[side]['reverse']['probes']['risk_'+k]
            fields.append(f"{q['median_abs']:.6f} / {q['mae']:.5f}")
        p.append('|'+title+'|'+'|'.join(fields)+'|')
    p+=['''
探针读的是两端特征差，最终风险头对每端单独预测，不能把两者的幅度比当成同一串联网络的增益。冻结风险头内部，变化率与驱动交互项的半差绝对值中位为前 0.000177、后 0.000122，其余项合计为 0.00000231、0.00000137。大多数病例的交互响应本身就弱。两端预测均值的绝对值大于半差的有前 43/58、后 20/22，这些病例的两个预测同号，必定至少错一端。单纯将最终 Δ 乘正数无法改变符号。

## 4　交会顺序及同向代价

|分层|前方反转近零 / 总数|前方两端均对|后方反转近零 / 总数|后方两端均对|
|---|---:|---:|---:|---:|''']
    for key,title in [('trade_True','前后过线顺序交换'),('trade_False','过线顺序不变'),('wide_time_True','过线提前 ≥ 0.8 s'),('wide_time_False','过线提前 < 0.8 s')]:
        fields=[]
        for side,_ in NAMES:
            q=d[side]['reverse'][key];h=q['head']
            fields.extend([f"{h['weak']}/{q['n']}",str(h['both'])])
        p.append('|'+title+'|'+'|'.join(fields)+'|')
    p+=['''
前两行和后两行是同一组病例的两种分层，不相加。过线顺序发生交换且未换束时，前方 23 对、后方 6 对，两端均判对各为 0。后方时差超过或达到 0.8 s 仍有 9/13 近零。时差较大本身不保证方向判断改善。

|病例|冻结头两端均对|有界读出两端均对|保留 / 新增 / 丢失|冻结头 MAE → 有界 MAE|冻结头绝对误差 P95 / 最大值|
|---|---:|---:|---:|---:|---:|''']
    for side,label in NAMES:
        for group,title in [('reverse','反转'),('same','同向')]:
            u=d[side][group]['all'];h=u['head'];b=u['bounded'];n=u['n']
            p.append(f"|{label}方{title}|{h['both']}/{n}|{b['both']}/{n}|{len(u['kept'])} / {len(u['gained'])} / {len(u['lost'])}|{h['mae']:.6f} → {b['mae']:.6f}|{h['p95']:.6f} / {h['maximum']:.6f}|")
    p+=['''
换束的同向病例中，冻结头前 0/4、后 5/11 两端都对。后方有界读出丢失配对 3、111，新增 94、95。两侧同向 MAE 都增加，不能以提升响应幅度代替判断质量。

## 5　方法取舍及可证伪的下一步

观察每条干预中由谁决定最小净空。两种动作对应的最近行人组合在前 58/58、后 22/22 反转中都改变，同向也有前 12/32、后 13/68 改变。只看组合变化不足以判断动作方向。这种变化和前后过线顺序交换是两个不同的事件。

**补充描述，未作为事前门槛。** 按 192 个起点去重，直接对比两次干预保存的逐人最小净空。'''+f"{third['larger_front_and_smaller_rear']}/192 个起点，减小驱动相对增大驱动让前方净空增加、后方净空减少。全体的差值中位分别为 {third['front_gap_mm']:+.2f} mm 和 {third['rear_gap_mm']:+.2f} mm，例外为 {third['exceptions'][0]}。"+'''这些是分岔后的轨迹最小值，两人的最近时刻未必相同，不能推广为所有底盘或所有场景的固定规则。

**建议先保留 270° 激光。** 若相机不覆盖侧后盲区，无法补回后方持续观测。若已有后视或环视相机，应另用相同初始信息、相同预算比较进入盲区后的预测和闭环安全。当前未核实实机相机朝向、视场或同步，也没有跑相机消融。

**下一项建议，尚未执行。** 在相同历史、动作、参数预算和冻结 Actor 下，对照直接预测总风险差与分前后预测两动作的连续净空后再计算风险差。只在训练中提供逐人净空监督，部署不加入行人真值或外部选择。主要检验独立布局中未换束反转的两端判对数，附同向损失、漏减驱、时差误差尾部、布局影响及两侧净空排序。新布局必须包含反方向反转或其他反捷径对照。若只有换束组提高，或同向判断受损，则不支持接入策略。要论证安全强化学习收益仍需同预算真实 Actor 更新和独立闭环对照。

## 6　复核范围

复用既有 576 条轨迹，原记录 575 到达、1 碰撞、0 超时、0 越界、0 缺测。此轮新增物理步、Actor 更新、辅助学习更新均为 0，无全场。两路各 16 个 Stage 工人读回，CPU 8–15、24–31，合计 126 次隔离采样，未观测到重叠。独审在空闲 RTX 5060 上完成 FP64 冻结前向，主算 NumPy，独审另行解压、重建视场、核查共同前缀、净空、动作及配对，用 PyTorch GRUCell 复算。部分分组和统计共用代码，报告另用独立脚本核查关键计数。两路最大数值差 '''+f"{a['maximum']:.3g}"+'''。布局独立于旧探针拟合集，当前分析复用了已看过结果的测试集。未核验远端。

[协议与文献](T1005_SIGNAL_PROTOCOL.md) · [登记](T1005_SIGNAL_AUTHORIZATION.json) · [图](T1005_SIGNAL.png) · [逐对数据]('''+REL+'''t1005_signal/estimate/RESULT.json) · [独立复算]('''+REL+'''t1005_signal/audit/RESULT.json) · [分母复核]('''+REL+'''t1005_evidence/CHECK.json) · [原件读回]('''+REL+'''t1005_signal/LOCAL_READBACK.json) · [原实验报告](T1004_RISK_READOUT_RESULTS.md)''']
    return '\n'.join(p)+'\n'


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        guard()
        assert not REPORT.exists() and not DOC.exists()
        assert fixed.sha(OUT/'LOCAL_READBACK.json')=='cb0da585751dd05bac1fc59be7e219ca69e4c06e4fac5acdc3db97aae440d76a'
        assert fixed.sha(AUTH)=='ebf2cc146b7132891ff2c8f90e6707879728c70a8457b1982471009eab41ad5a'
        t.check_receipt(OUT/'LOCAL_READBACK.json')
        spec=read(AUTH)
        assert SERVICE.startticks(spec['service_pid'])!=spec['service_ticks']
        for f in OUT.rglob('START.json'):
            q=read(f)
            assert SERVICE.startticks(q['pid'])!=q['ticks'] and q['auth']==fixed.sha(AUTH)
        a=s.end('audit')
        assert a['state']=='AUDIT_PASS' and a['sha']==fixed.sha(OUT/'estimate/RESULT.json')
        assert sum(x['samples'] for x in a['resources'].values())==126
        assert all(not x['overlap_samples'] for x in a['resources'].values()) and a['gpu']['enabled']
        with Image.open(FIG) as f:
            assert f.size==(2260,1266);f.verify()
        third=check()
        body=render(a,third)
        links=re.findall(r'\]\(([^)]+)\)',body)
        check_path=REPORT/'CHECK.json'
        paths=[(D/k).resolve() for k in links]
        for f in paths:
            assert f.is_relative_to(fixed.ROOT) and (f.is_file() or f==check_path),f
        assert not s.workers._resources()[1]
        REPORT.mkdir()
        write(check_path,dict(**third,links=len(paths),retired=len(list(OUT.rglob('START.json'))),service_retired=True))
        with DOC.open('x') as f:f.write(body)
        assert body==DOC.read_text()
        files=sorted(set([*paths,DOC,FIG,AUTH,PROTO,Path(__file__).resolve(),E/'t1005_figure.py',E/'t1005_crosscheck.py',
                         OUT/'LOCAL_READBACK.json',sig.BOUND,beams.RAW/'LOCAL_READBACK.json']))
        assert sum(f.stat().st_size for path in [OUT,REPORT] for f in path.rglob('*') if f.is_file())+sum(f.stat().st_size for f in files)<64*2**20
        t.receipt(files,REPORT/'LOCAL_READBACK.json')
        print('PASS',len(files),'links',len(links),'SHA',fixed.sha(REPORT/'LOCAL_READBACK.json'))
