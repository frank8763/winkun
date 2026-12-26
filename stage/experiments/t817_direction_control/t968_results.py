"""Human-readable T968 endpoint report derived from the post-audit data."""
from t968_manuscript import *
from t962_manuscript import R,D
raw=R/'t968_pair'
def read(p):return json.loads(p.read_text())
audit=read(raw/'audit/RESULT.json');pr=read(raw/'predict/RESULT.json')
sample=read(raw/'measure/SAMPLING.json');rc=read(raw/'LOCAL_READBACK.json')
waits=[read(f)['wait'] for f in (raw/'measure').glob('slot*/END.json')]
assert len(waits)==16
def mkname(name):
    return dict(fit='拟合',calibrate='校准',test='封闭检验',all='全部',flank='车侧',cross_front='前方横穿',cross_back='后方横穿')[name]
def group(k):
    z=g[k];return '|'+mkname(k)+'|'+'|'.join(str(z[t]) for t in ['pairs','matched','opposite','during','brake','drive','both','neither','prefix_below'])+'|'
def arm(k,name):
    z=audit['arms'][k]
    return f"|{name}|256|"+'|'.join(str(z[t]) for t in ['clear','contacts','stopped','completed','continued','steps'])+'|'
def single(k,name):
    z=m[k]
    return f"|{name}|{z['rmse_cm']:.3f} cm|{z['pair_correct']}/{n}|{z['drive_correct']}/{n}|{z['brake_correct']}/{n}|"
def change(k):
    u=m[k];return f"{u['miss']}/{d['unsafe']}，其中接触漏警 {u['contact_miss']}/{d['contacts']}"
def blk():
    return '、'.join(str(k) for k in s['errors']['history_cal']['released_none']) or '无'
def verdict(v):return '通过' if v else '未通过'
def arm_set(v):return {q for q,hit in enumerate(v['margin']) if hit>=.05}
test=rows
comb=dict()
for i in range(0,64,2):
    z=[r['label']['category'] for r in rows[i:i+2]]
    code=' / '.join([dict(neither='均未达标',both='两种驱动',drive='仅推进',brake='仅制动')[t] for t in z])
    comb[code]=comb.get(code,0)+1
modes='，'.join(f'{k} 有 {v} 对' for k,v in sorted(comb.items(),key=lambda kv:-kv[1]))
by_type=[]
for layout,lab in [('flank','车侧'),('cross_front','前方横穿'),('cross_back','后方横穿')]:
    starts=[i for i,r in enumerate(test) if r['layout']==layout]
    opp=[i for i in starts if i%2==0 and {test[i]['label']['category'],test[i+1]['label']['category']}=={'brake','drive'}]
    def correct(key):return sum(pr['details'][key]['pair_correct'][i//2] for i in opp)
    den0=sum(bool(arm_set(test[i])) for i in starts)
    retained=sum(bool(arm_set(test[i])) and test[i]['key'] not in s['errors']['history_cal']['feasible_rejected'] for i in starts)
    mistake=sum(key in {test[i]['key'] for i in starts} for key,t in s['errors']['history_cal']['unsafe_arms'])
    by_type.append(f"|{lab}|{len(starts)//2}|{len(opp)}|{correct('history')}|{correct('swapped')}|{mistake}|{fraction(retained,den0)}|")
detail='\n'.join(by_type)
failed='、'.join(dict(quality='末包配对',enough_pairs='相反需求对数量',enough_none='全不达标数量',
    pair_success='整对正确率',drive='推进判别',brake='制动判别',history_contrast='历史交换反证',
    fewer_misses='比末包严格减少漏警',zero_contact_miss='接触零漏警',no_false_release='全不达标零误放',
    retention='保留至少 80% 可行起点')[k] for k,val in p.items() if not val) or '无'
md=f"""# T968　同一观测下，行人运动历史能否改变动作判断？

2026-12-15　**软件冷审通过，科学条件整体{verdict(pr['passed'])}。** {note}{calnote}未满足的预设条件为{failed}。本次为训练场运动辨别检验，0 次策略更新，未进行全场导航、外部比较或晋升。

[十页方法稿](STAGE_PAIRED_METHOD_20261215.pdf) · [事前协议](T968_PAIR_PROTOCOL.md) · [登记与输入散列](T968_PAIR_AUTHORIZATION.json) · [论文、实现和反证](T968_PAIR_SOURCES.md) · [补充推导](T968_IDENTIFIABILITY_NOTE.md)

## 物理检验

每个方向先固定 2 秒前缀，随后 1.8 秒强制干预，再交还冻结策略。满 6.4 秒为采集窗截止。全窗达标按干预开始至结束的最小采样净空至少 5 cm 判定。独立检验的单位是 32 个配对，分为 64 个方向起点和 256 条分支。所有分区合计 128 对、256 个起点、1,024 条，不能当作 1,024 个独立样本。

|分区或布局|对数|匹配|相反需求|干预期已相反|仅制动|仅推进|两种均可|四臂均不达标|前缀不足 5 cm|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{group('fit')}
{group('calibrate')}
{group('test')}
{group('all')}
{group('flank')}
{group('cross_front')}
{group('cross_back')}

前四个数值列以对计，后五个以方向起点计。最后三行按布局另分层，与前三行重叠。检验集中依方向 a / b 计数，{modes}。检验集共 {s['test']['steps']:,} 物理步，{s['test']['continued']} 条执行到释放后。跨方向逐位核对车辆积分态、实际动作、当前人员几何和末包，早期激光必须有差异。同方向内四臂还核对完整记忆。下图按编号展示全部检验对。

![32 个封闭检验对](T968_MATCHED.png)

|强制干预|分支|干预后达标|接触|其中停车接触|窗截止|实际续行|物理步|
|---|---:|---:|---:|---:|---:|---:|---:|
{arm('brake_minus','制动 −')}
{arm('brake_plus','制动 +')}
{arm('drive_minus','推进 −')}
{arm('drive_plus','推进 +')}

合计 0 到达、{ct['contacts']} 接触、{ct['censored']} 采集截止、0 越界、0 缺测，共 {ct['steps']:,} 步及 {ct['decisions']:,} 次决策。其中 {ct['post_clear']} 条干预后达标，若把前 2 秒也纳入则全程达标 {ct['clear']} 条。前缀中曾低于 5 cm 的案例不计为全程安全。记录没有常规导航超时或导航成功率的解释。

![按检验编号选择的实测净空案例](T968_TRAJECTORY.png)

## 历史辨别与联合校准

|输入|四动作净空 RMSE|整对全对|仅推进判对|仅制动判对|
|---|---:|---:|---:|---:|
{single('last','末包')}
{single('history','11 包历史')}
{single('swapped','对内交换前十包激光')}

判别只在真实相反需求对上计数。固定模型对内交换早期激光不重拟合。整对正确率区间 {ci('pair_accuracy')}，有效重采样 {s['interval']['pair_accuracy']['valid']}/10,000。误差统计覆盖完整检验集 256 条。末包预测的数学下界为 {b['rmse_cm']:.3f} cm。{boundtext}

|读出|不足 5 cm 漏警|其中接触漏警|误报|四臂全不达标误放|可行起点保留|
|---|---:|---:|---:|---:|---:|
{printrow('末包','last')}
{printrow('末包校准后','last_cal')}
{printrow('历史','history')}
{printrow('历史校准后','history_cal')}

以整对最大高估量校准。32 个独立于拟合和检验的校准对排序后取第 30 个，末包扣减 {x['last']:.3f} cm，历史扣减 {x['history']:.3f} cm。末包、历史校准后的联合覆盖分别为 {lc['coverage']}/32 与 {hc['coverage']}/32。历史可行起点保留的 95% 区间为 {ci('retained')}。末包减历史的漏警率差区间为 {ci('fewer_misses')}，均为按整对重采样的条件性描述。校准后的历史模型在四臂均未达标的 10 个起点中没有误放。

![绝对安全风险与可行保留](T968_CALIBRATION.png)

## 为什么校准后保留率下降

以下为[封存后分层复核](../../../runs/t817_direction_control/t968_report/STRATA.json)。按原门槛逐项读回，不搜索新的扣减量。未校准历史模型唯一漏警出现在 P102b，正转向推进的预测净空为 5.685 cm，实测 4.694 cm。历史校准量来自 P078，位于第 30 至 32 位的 P078、P079、P071 全是横穿场景。在 25 个因统一扣减失去可行选项的起点中，24 个起点的最佳实测净空距 5 cm 不足这个扣减量。误差较大的横穿场景决定了用于所有场景的扣减量。

|组别|可行起点|未校准历史保留|校准历史保留|
|---|---:|---:|---:|
|车侧方向 a|24|24|24|
|车侧方向 b|24|23|0|
|前方横穿|2|1|0|
|后方横穿|4|1|0|

24 个保留起点均在车侧方向 a，负转向推进与正转向推进各 12 个。没有任何制动分支获放行。车侧方向 b 的最佳实测净空为 5.197–5.509 cm。这种偏差意味着零漏警还不足以支持双向控制。约束为零漏警时，末包规则的最佳可能保留数为 8，历史实测 24。这个补充发现不改变预设门槛未通过的判定。

## 辅助复核与外推限制

|检验场景|总对数|相反需求|历史判对整对|换历史判对整对|校准后漏警分支|校准后保留起点|
|---|---:|---:|---:|---:|---:|---:|
{detail}

有 {b['common']} 对共享至少一个可行动作，{b['disjoint_both_possible']} 对双方都可行但动作集合不相交，{b['just_one_possible']} 对只有一侧有可行动作，{b['neither_possible']} 对两侧都没有可行动作。穷举每对的 16 种放行集合，仅作数学界限核对。若要求全部低净空分支零漏警，确定性末包规则最多保留 {b['best_zero_miss_kept']}/{d['feasible']} 个可行起点。含有漏警的结果不能直接与该上限比较。两个界限都是登记后的补充分析，没有调整门槛。

20 对真实翻转全部发生在车侧。其中仅 3 对在交还策略前已经有相反需求。24 对车侧样本的 b 侧前缀全都曾低于 5 cm，a 侧全都没有，历史模型可能利用过去的距离大小。不能认为它已经学会行人速度估计、通用遮挡记忆或恢复推进。

上述结果只涉及当前生成器、四种长时干预和指定续行。多数检验对是沿车侧的缓慢运动，不能外推至一般行人速度、遮挡、交互人群或连续动作。模型使用整段激光包做核回归，尚未证明循环网络学会同样的表示。新方法在真实闭环上优于现有算法的主张仍缺证据。

## 可复核性

零步检查 256 × 2，16 个工人各 64 条，Stage 8–15、24–31。隔离采样 {sample['samples']:,} 次，记录可用物理核不足 8 个的采样 {sample['overlap_samples']} 次，{sum(v>0 for v in waits)} 名工人累计等待 {sum(waits):.1f} 工人秒。检测合并了 Phase 和其他计算占用，汇总记录不能归因给特定进程。仅让 Stage 等待。冷审反序逐臂复算，抽查 {ct['geometry']:,} 帧几何。预测冷审使用另一个动作分支的相同前缀，另作 Cholesky 和标量复核。独立进程共享部分实现。{ct['entries']} 个登记进程和服务主进程已退出。原件 {len(rc['members']):,} 件、{rc['bytes']:,} 字节本地逐件 SHA-256 已读回，远端未核。

[物理逐条](../../../runs/t817_direction_control/t968_pair/measure/RESULT.json) · [完整配对](../../../runs/t817_direction_control/t968_pair/score/RESULT.json) · [物理独审](../../../runs/t817_direction_control/t968_pair/audit/RESULT.json) · [预测与校准](../../../runs/t817_direction_control/t968_pair/predict/RESULT.json) · [预测独审](../../../runs/t817_direction_control/t968_pair/review/RESULT.json) · [实验收据](../../../runs/t817_direction_control/t968_pair/LOCAL_READBACK.json) · [补充核算](../../../runs/t817_direction_control/t968_report/CHECK.json) · [稿件收据](../../../runs/t817_direction_control/t968_report/LOCAL_READBACK.json)
"""
(D/'T968_PAIR_RESULTS.md').write_text(md)
print('Report',len(md),failed)
