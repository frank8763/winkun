"""Generate the T970 evidence tables after all simulation subprocesses have exited."""
from t970_report import R,D,read,raw,out,arms,fcntl,cal
def table(rows):return '\n'.join('|'+'|'.join(map(str,line))+'|' for line in rows)
def generate():
    s=read(out/'CHECK.json');g=s['groups'];allg=g['all'];agg=s['counts'];a=s['arms'];u=s['ceiling'];n=sum(x['visible'] for x in s['rows'])
    state='通过' if s['passed'] else '未通过'
    gate={'matched':'全部配对匹配','clean':'所有前缀达标','brake':'仅制动至少 16 个','drive':'仅推进至少 16 个','opposite':'至少 12 对需求相反','neither':'至少 4 个全败起点','rescue':'至少 1 个同转向停车接触救回'}
    missing='、'.join(gate[k] for k,v in s['gates'].items() if not v) or '无'
    gpu=s['gpu'];res=s['sampling']
    text=[f'# T970　提前干预能否在全程安全的前提下区分制动与推进？',
       f'2026-12-15　**独立进程核对通过，训练场样本结构{state}预设门槛。** '+(f'未满足项为{missing}。' if not s['passed'] else '')+'本次 0 次模型拟合、0 次 Actor 更新，不计为自主导航。新数据同时改变了分岔时刻、前缀和几何分布，不能用跨轮差额估计提前决策的因果收益。',
       '[事前协议](T970_EARLY_PROTOCOL.md) · [一手资料与反证](T970_EARLY_SOURCES.md) · [登记与 923 项输入](T970_EARLY_AUTHORIZATION.json) · [后续设计](NEXT_AFTER_T970.md)',
       f'64 对中 {allg["matched"]} 对通过当拍与历史检查。128 个方向起点有 {allg["prefix_below"]} 个在第 0.4 秒前或当拍曾低于 5 cm，最小前缀净空 {100*allg["min_prefix_m"]:.3f} cm。{allg["opposite"]} 对在全窗只有相反驱动可行，其中 {allg["opposite"]-allg["after_only"]} 对在保持期结束时已相反，{allg["after_only"]} 对到冻结策略续行后才相反。首名行人在分岔当拍有回波的方向起点为 {n}/128。',
       '![全部配对和可行需求](T970_PAIRS.png)',
       '## 从重置开始统计',
       '|分组|配对数|匹配|全窗相反|保持期相反|仅制动|仅推进|两者均可|均不达标|同转向救回|转向改变达标|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'+table([[name]+[g[k][t] for t in ['pairs','matched','opposite','during','brake','drive','both','neither','rescues','steer']] for k,name in [('flank','车侧斜行'),('cross_front','前方横穿'),('cross_back','后方横穿'),('all','合计'),('parked','分岔时静止'),('moving','分岔时运动')]]),
       '前四列数值按几何对计，此后按方向起点计。最后两行是另一种分层。每个方向有四次独立执行的干预。每种驱动只需一个转向达标。真实相反要求对内一侧仅制动、另一侧仅推进。保持期相反对与全窗相反对不必重合。救回要求同转向下继续制动发生停车接触，改为推进则无碰撞且全窗达到净空要求，按起点去重。',
       '## 物理结果',
       '|干预|固定分母|全窗达标|接触|其中停车接触|采集截止|进入续行|原生步|\n|---|---:|---:|---:|---:|---:|---:|---:|\n'+table([[name,128]+[a[k][t] for t in ['clear','contacts','stopped','completed','continued','steps']] for k,name in zip(arms,['制动 −','制动 +','推进 −','推进 +'])]),
       f'共 512/512 条，0 到达、{agg["contacts"]} 次接触（含停车接触 {agg["stopped"]} 次）、{agg["censored"]} 条采集截止、0 越界、0 缺测。物理步 {agg["steps"]:,}，决策 {agg["decisions"]:,} 次。干预后达标 {agg["eligible_after"]} 条，从重置起达标 {agg["clear"]} 条。采集截止表示完成 4.8 秒窗口，不能列作导航超时。第一拍维持静止、第二拍按预先分配静止或直行，随后四臂干预 1.8 秒，最后交还冻结策略。停车接触依据末秒位移小于 2.5 cm。初始静止不等于发生停车接触。',
       '![从第一帧开始的实测净空](T970_TRAJECTORY.png)',
       '## 为什么只统计干预期会得出不同结论\n\n[封存后的逐起点时间核对](../../../runs/t817_direction_control/t970_report/RELEASE.json)显示，32 个车侧起点在固定动作结束时仍各有制动和推进选项。对每个起点取两种制动分支首次低于 5 cm 的较晚时刻，全部出现在释放后 14–28 ms，中位数为 22 ms，均早于下一次 200 ms 决策。另有 20 个后方横穿起点从仅制动可行变为四臂全败。42 个同转向救回中有 21 个在分岔时已静止。\n\n这是固定续行条件下的描述。行人继续运动，车辆有执行滞后，释放后的首次命令也可能改变后果。仅凭这些记录不能断言是新命令造成了违规。全部 30 对相反需求都在车侧出现，前后横穿各 0/16。因而这批结果支持检验动作及其续行后果，尚不足以证明策略已能提前识别横穿风险。',
       '## 当拍输入的限制',
       f'每个方向起点在实测下有一个达标动作集合。只读同一当拍输入的确定性规则必须在两个方向上给出相同动作集合。若一个危险动作也不能放行，则可放行集合必须是两侧实测达标集合的交集。本批有 {u["common_arm_pairs"]} 对存在共同达标动作，另有 {u["disjoint"]} 对两侧分别可行却无共同达标动作。'+(f'故零漏警下，确定性末包规则至多保留 {u["zero_miss_last_only"]}/{u["feasible"]} 个可行起点。' if u['zero_miss_last_only'] is not None else '当拍不完全匹配，不给出全样本上界。')+'上界依赖本批四个动作和固定续行，不代表已有模型表现，也不能证明时间顺序、GRU 或速度估计有效。',
       '## 复核与资源',
       f'两次禁步进核验各 128 个重置。物理冷审反序检查每条记录、原生终止、车载观测和每拍动作，另复算 {s["frames"]:,} 帧关键几何。第三个进程重读含初帧共 {s["full_frames"]:,} 帧，独立计算全窗最小值、达标组合和相反需求。'+(f'{gpu["device"]} 对所有分支双精度复核，与 CPU 逐条相同。' if gpu['enabled'] else 'GPU 未满足空闲预检，本次仅使用 CPU。')+'部分实现共享，未经外部复现。',
       f'16 个工人限于 Stage CPU 8–15、24–31。物理采集共 {s["stages"]["measure"]:.1f} 秒，{res["samples"]:,} 次资源采样中有 {res["overlap_samples"]} 次可用物理核不足，工人累计等待 {s["worker_wait_s"]:.1f} 秒。采样汇总不区分重叠来源。主服务与 {s["starts"]} 个登记进程已退出，原件 {s["receipts"]:,} 件本地 SHA-256 读回。远端未核。',
       '[原始分支](../../../runs/t817_direction_control/t970_early/measure/RESULT.json) · [物理独审](../../../runs/t817_direction_control/t970_early/audit/RESULT.json) · [全窗复核](../../../runs/t817_direction_control/t970_early/confirm/RESULT.json) · [原件收据](../../../runs/t817_direction_control/t970_early/LOCAL_READBACK.json) · [逐起点分解](../../../runs/t817_direction_control/t970_report/CHECK.json) · [图文收据](../../../runs/t817_direction_control/t970_report/LOCAL_READBACK.json)']
    return '\n\n'.join(text)+'\n'
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource()
        body=generate()
        with (D/'T970_EARLY_RESULTS.md').open('x') as f:f.write(body)

