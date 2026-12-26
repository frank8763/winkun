"""Generate the linked Chinese results from fixed audited numerators and post-hoc readouts."""
import re,struct
from t982_verify import *
from t982_tables import counts,paired,side,cases

def seal():
    assert not (REPORT/'LOCAL_READBACK.json').exists()
    a=s.end('audit');d=read(REPORT/'DETAIL.json')
    d.update(a['analysis']);m=read(REPORT/'FIXED_HISTORY.json')
    assert d['metrics']==a['analysis']['totals'] and not a['analysis']['passed']
    assert a['physics']==882674 and a['decisions']==8893 and a['geometry_rechecked']==9650
    assert d['procs']==process(OUT,EXPECTED,975421,37894957)
    assert d['frames']==d['gpu']['frames']==882802 and d['raw_files']==989
    assert d['sample']['overlap_samples']==0 and d['sample']['samples']==3918
    assert fixed.sha(AUTH)==EXPECTED and fixed.sha(OUT/'LOCAL_READBACK.json')==d['source']
    s.leases.verify_inputs(read(AUTH))
    assert all(len({r['code'] for r in v['arms'].values()})==1 for v in d['rows'].values())
    assert all([v[k] for k in ('n','arrival','clear','front','rear')]==[32,28,20,1,3] for v in d['metrics'].values())
    x=m['contrasts'];assert x['centered-measured']['fork']['drive_up']==0 and x['centered-frozen']['reset']['drive_up']==48
    assert abs(m['exploration_l2_median']-.45879)<1e-5
    fit=s.end('fit');target=fit['details']
    assert a['refit']['max_parameter_error']<1.e-13 and all(u['changed_tensors']==8 for u in fit['models'].values())
    doc=D/'T982_LOCAL_RESULTS.md'
    def gap_table():
        lines=['|起点|冻结策略（cm）|仅回报（cm）|实测代价（cm）|约束偏移（cm）|候选终局|','|---|---:|---:|---:|---:|---|']
        for k,v in d['rows'].items():
            q=v['arms']['centered']
            if q['clear']:continue
            tag={'A':'到达但净空不足','R':'后侧碰撞','F':'前侧碰撞'}[q['code']]
            path='../../../'+q['source'].removeprefix('stage/')+'/trace.npz'
            vals='|'.join(f"{v['arms'][arm]['minimum_cm']:.3f}" for arm in plan.ARMS)
            lines.append(f'|[{k}]({path})|{vals}|{tag}|')
        return '\n'.join(lines)
    def shifts():
        rows=['|同一历史下的策略差|起步时|训练分岔时|全部决策帧|','|---|---:|---:|---:|']
        for k,n in [('reward-frozen','B − A'),('measured-reward','C − B'),('centered-reward','D − B'),('centered-measured','D − C'),('centered-frozen','D − A')]:
            rows.append('|'+n+'|'+'|'.join(f"{x[k][u]['median_l2']:.6f}" for u in ('reset','fork','path'))+'|')
        return '\n'.join(rows)
    content="""# T980–T982　单拍动作可改变安全结果，当前更新未提高闭环安全到达率

2026-12-15。三个实验均完成独立进程复算。单拍作用通过最低门槛，六帧预测纠偏与限制安全更新平均偏移均未通过。四组在 32 个新留出起点的终局逐一一致。没有改变已保留的全场模型或外部对照。

![三阶段证据](T982_OVERVIEW.png)

## 一、三个问题和各自的答案

1. [T980 单拍干预](T980_LOCAL_RESULTS.md)在相同历史下，只改变第 1 秒开始的 0.2 秒动作，然后交还给原策略。96 对有 17 对改变安全到达，前紧 10 对、后紧 7 对。20 个原不安全起点中 7 个出现安全样本，28 个原安全起点中 10 个出现不安全样本。只能说明动作有影响。事后取最优分支没有部署意义。
2. [T981 预测检验](T981_CONTRAST_RESULTS.md)将相同起点的所有记录一起留出。六帧模型对安全结果不同的 17 对判对 10 对，风险差 RMSE 从零预测的 0.28487 升至 0.31127，整网梯度离差从 2.33453 升至 2.94638。预测器未参与训练。单独报告后紧 6/7 会遗漏前紧只有 4/10 的反例。
3. [T982 实测局部策略梯度](T982_LOCAL_PROTOCOL.md)把单拍重复抽样的后果用于真实策略更新。保留冻结策略 A，B 只用回报，C 在 B 上加入实测峰值代价，D 只比 C 多一项训练约束，去除风险更新引起的训练分岔点平均输出的一阶偏移。三组从同一个冻结网络各更新一次，全部 8 个参数张量改变。新规则在部署时不参与决策，仍由一个循环 Actor 用车载信息直接控制驱动与转向。

[一手方法与反例](T982_LOCAL_SOURCES.md) · [登记](T982_LOCAL_AUTHORIZATION.json) · [局部策略梯度代码](../../../experiments/t817_direction_control/t982_update.py) · [预定协议](T982_LOCAL_PROTOCOL.md)

## 二、T982 独立留出结果

训练数据仅来自 T980 的 48 个起点、96 对独立抽样。检验是另外 32 个新起点，按前后冲突各 16 个。每组同一底盘、传感器、目标与审核条件。安全到达须进入 20 cm 目标区，且所有采样帧车身与行人的最低净空至少 5 cm。前后碰撞按行人初始位置统计。

"""+counts(d)+"""

"""+side(d)+"""

"""+cases(d)+""" D 相对每组均保留 28/28 次到达、20/20 次安全到达，新增和丢失均为零。按起点分层重采样 10,000 次，两项净增区间均为 [0, 0]。这是样本内逐一相同的直接结果，不能宣称总体等效。没有通过安全增益、后紧改善和区间下限要求。

![逐起点终局与最低净空](T982_MATCHED.png)

下表给出全部未安全到达的起点。点击编号可打开候选轨迹，接触按零记录。完整四组路径见[逐起点明细](../../../runs/t817_direction_control/t982_report/DETAIL.json)。

"""+gap_table()+"""

## 三、为什么权重改变了，成功数却没变

**后侧净空仍是限制。** D 相对 A 在前紧组有 15/16 个起点的前侧净空增加，中位差 +1.265 cm。在后紧组有 12/16 个起点的后侧净空减少，中位差 −0.360 cm。D 对 C 两项中位差为 +0.102 和 −0.050 cm。D 与 A 共同到达的用时差中位数为 +0.304 秒。分析包含碰撞，不把剩余净空的微小改善当成新增成功。没有停车接触证据。

**训练约束的实际影响很小。** 在训练第六拍，把风险项施加到标准化均值上的一阶平均改变量从驱动 +0.000455、转向 −0.000256 降到了数值零。实际网络经过非线性变化，D 相对 B 的这两项平均改变量仍为 +0.000810 和 −0.000484。权重共用，约束只覆盖该拍的平均变化，不能限制起步和其余时间的输出。

**附加只读核查。** 把不同权重放在冻结策略的同一批 48 条训练中心轨迹上，重放原始车载历史和原始上拍动作。下表为两个二维归一化动作之差的欧氏长度中位数。起步和分岔各 48 个值，全程 3,106 个值。后者受回合长度影响。没有拟合、调参或追加仿真。

"""+shifts()+"""

D 和 C 在训练分岔那一拍的动作差中位数只有 0.000153。T980 两个随机探索动作的差中位数为 0.458792。后一数字描述抽样尺度，并非成功需要的最小动作差。D 相对冻结策略在起步时的变化大于分岔时，起步驱动 48/48 增加。这个结果提示一个可检验的问题，即单一时刻的局部训练信号是否会经共享权重更多地改变其他时刻。当前证据不足以把失败归因于某一层、某个步长或感知缺失。

## 四、论文结论和后续检验

可以写入方法稿的是同一历史干预、折外风险差和独立双抽样梯度核查的完整流程。目前不能主张预测增强优于实测安全代价、控制优于其他论文或硬安全保证。不同批次的场景难度不同，T982 的 28/32 不应与 T979 的 24/32 相减来宣称进步。没有重做全场和 DS-RNN。

下一步建议只改变**采集训练信号的时刻**。在独立训练场，以动作前可见的车载距离变化确定冲突临近时刻，与固定第 1 秒对照。两组等起点、等物理预算、同一局部更新和留出。事先记入未触发、提前碰撞与错误触发，核对更新在触发前后和起步时的实际动作改变。若只有起步改变或后侧安全继续下降，就否定这一改动。触发规则仅用于训练采样，不能移入部署。该建议尚未登记或执行。

## 五、复核和资源

T982 共 128 条、882,674 物理步和 8,893 决策。三次全网络更新，另一进程逐历史重建并丢弃三次，最大参数绝对差 9.44×10⁻¹⁵。独立复核 9,650 个关键几何帧，空闲 RTX 5060 核查含初帧 882,802 帧及重采样。T980 与 T982 合计 368 条、2,338,404 物理步，场景分母各自独立。Stage 16 工人绑定 8–15、24–31，两个采集阶段重叠采样 0/6,231 和 0/3,918。T982 主服务与 24 个登记进程身份均退。原件读回 T980 共 1,686 项、T981 共 11 项、T982 共 989 项。复核共享部分实现，非外部团队复现。远端未核，未推送。止于本次训练场，不补发、不晋级。

[权重与更新](../../../runs/t817_direction_control/t982_local/fit/RESULT.json) · [独立重建](../../../runs/t817_direction_control/t982_local/refit/RESULT.json) · [闭环独审](../../../runs/t817_direction_control/t982_local/audit/RESULT.json) · [同历史动作差](../../../runs/t817_direction_control/t982_report/FIXED_HISTORY.json) · [原件收据](../../../runs/t817_direction_control/t982_local/LOCAL_READBACK.json) · [报告收据](../../../runs/t817_direction_control/t982_report/LOCAL_READBACK.json)
"""
    with doc.open('x') as f:f.write(content)
    files={*E.glob('t982_*'),*D.glob('T982_*'),E/'t962_manuscript.py',E/'t969_analysis.py',E/'t980_effect.py',*REPORT.glob('*.json')}
    for name in ('t980_local','t980_report','t981_contrast','t981_report','t982_local'):
        r=R/name/'LOCAL_READBACK.json';t.check_receipt(r);files.add(r)
    receipt=REPORT/'LOCAL_READBACK.json'
    for f in list(files):
        if f.suffix=='.md':
            for link in re.findall(r'\]\(([^)\n]+)\)',f.read_text()):
                if link.startswith(('http','#')):continue
                obj=(f.parent/link.split('#')[0]).resolve()
                if obj!=receipt:files.add(obj)
    for f in files:assert f.is_file() and f.stat().st_size and f.resolve().is_relative_to(fixed.ROOT),f
    for fn,dims in [('T982_MATCHED.png',(2832,1588)),('T982_OVERVIEW.png',(2952,1352))]:
        assert struct.unpack('>II',(D/fn).read_bytes()[16:24])==dims
    size=sum(f.stat().st_size for folder in [OUT,REPORT] for f in folder.rglob('*') if f.is_file())+sum(f.stat().st_size for f in files if not f.is_relative_to(R))
    assert size+2**20<440*2**20 and size+2**20+read(AUTH)['prior_bytes']<2**30
    t.receipt(sorted(files),receipt);t.check_receipt(receipt)
    print('PASS',len(files),fixed.sha(receipt),size)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);s.cal.resource();seal()
