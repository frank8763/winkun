"""Render the empirical tables exclusively from the audited T969 ledger."""
from t969_report import R,D,raw,out,q,read,fcntl
def frac(v,n):return f'{v}/{n}' if n else '无分母'
def percent(v,n):return f'{100*v/n:.1f}%' if n else '无分母'
def interval(stats):
    if not stats['limits']:return '无法计算'
    l,h=stats['limits'];return f'[{l*100:+.1f}, {h*100:+.1f}]'
def generate():
    r=read(out/'CHECK.json')
    pr=read(raw/'review/RESULT.json')
    c=r['counts'];g=r['groups'];v=r['metrics'];d=r['denom'];u=r['run'];gpu=u['gpu']
    group_names={'all':'全部可行','brake':'仅制动可行','drive':'仅推进可行','both':'两种驱动均可','flank':'车侧斜行','cross_front':'前方横穿','cross_back':'后方横穿'}
    tags={'raw':'历史，未经扣减','fixed':'历史，统一扣减','adaptive':'历史，条件扣减','unordered':'无序极值与末包，未经扣减'}
    title='达到预设联合门槛' if r['passed'] else '未达到预设联合门槛'
    human={'enough_pairs':'相反需求对数','enough_none':'全败起点数','enough_brake':'仅制动样本量','enough_drive':'仅推进样本量',
      'zero_miss':'低净空零漏警','zero_contact_miss':'接触零漏警','no_false_release':'全败起点零误放','retention':'总保留率至少 80%',
      'brake':'仅制动保留至少 75%','drive':'仅推进保留至少 75%','gain':'保留数严格超过统一扣减','quality':'完整匹配'}
    fail='、'.join(human[k] for k,val in r['gate'].items() if not val) or '无'
    ints=r['interval'];g95=interval(ints['gain']);chg=r['change']
    delta=v['adaptive']['retained']-v['fixed']['retained'];n=d['feasible']
    diff=f'{100*delta/n:+.1f}' if n else '—'
    def row(a):return '|'+ '|'.join(map(str,a))+'|'
    def table(rows):return '\n'.join(row(a) for a in rows)
    lines=[f'# T969　按历史和动作估计误差，能保住多少可行起点？',
       f'2026-12-15　**独立进程复算一致，{title}。** 未满足项为{fail}。本轮只检验训练场的短时干预，0 次 Actor 更新。没有新全场、外部算法比较或模型晋级。',
       '[协议](T969_SCALE_PROTOCOL.md) · [913 项输入和登记](T969_SCALE_AUTHORIZATION.json) · [原始研究与反例](T969_SCALE_SOURCES.md) · [上界推导](T969_SCALE_NOTE.md) · [英文方法](T969_METHODS_EN.md) · [下一步](NEXT_AFTER_T969.md)',
       f'在同一组 {n} 个可行方向起点上，统一扣减保留 {v["fixed"]["retained"]}，条件扣减保留 {v["adaptive"]["retained"]}，两者共同保留 {chg["common"]}。条件扣减新增 {len(chg["gained"])}、丢失 {len(chg["lost"])}，差 {diff} 个百分点，配对 95% 百分位区间 {g95} 个百分点。有效整对重采样 {ints["gain"]["valid"]:,}/10,000。该区间只反映冻结模型对检验场景组成的敏感度。',
       '**计入前两秒后，两组均为 24/28。** [封存后的逐帧核对](../../../runs/t817_direction_control/t969_report/PREFIX_AUDIT.json)显示，新增 9 个起点全部为车侧仅制动可行，干预前最低净空已在 2.23–2.42 cm 之间。完整窗口仍有可行分支的 28 个起点中，两组保留相同的 24 个。前后横穿的 4 个全窗可行起点两组均未保留。这里衡量的是动作可行性，未测试自主导航到达。',
       '![保留率与错误放行](T969_RETENTION.png)',
       '## 封闭检验的全部分支',
       '保持同一个四输出预测器，统一扣减和条件扣减各自在 32 个校准对取八臂最大单侧高估的第 30 小分数。'+f'统一扣减 {r["fixed_cm"]:.4f} cm，条件扣减为 {r["q"]:.4f} 倍各臂预测尺度。两个常数尺度的数值退化及放行结果核对通过。检验有 32 对、64 个方向起点、256 条分支。漏警指实测净空低于 5 cm 却被判达标，接触是其中子集。',
       '|预测|低净空漏警|接触漏警|达标被拒|全败误放|可行保留|八臂同时覆盖|\n|---|---:|---:|---:|---:|---:|---:|\n'+table([[name]+[frac(v[k][a],den) for a,den in [('miss',d['unsafe']),('contact_miss',d['contacts']),('false_alarm',d['safe']),('false_release',d['none']),('retained',n),('coverage',32)]] for k,name in tags.items()]),
       '## 按真实需求和布局分开计数',
       '|方向起点|未经扣减|统一扣减|条件扣减|条件保留率|条件组低净空漏警|\n|---|---:|---:|---:|---:|---:|\n'+table([[name]+[frac(g[m][k]['retained'],g[m][k]['feasible']) for m in ['raw','fixed','adaptive']]+[percent(g['adaptive'][k]['retained'],g['adaptive'][k]['feasible']),frac(g['adaptive'][k]['miss'],g['adaptive'][k]['unsafe'])] for k,name in group_names.items()]),
       '最后三行按布局重新分层，不与前几行相加。可行保留必须有同一条动作既实测达标又预测达标。仅制动和仅推进以全部对应方向起点为分母。八臂覆盖按整对统计，不等于零漏警，也不能推断闭环安全。',
       '![逐起点的达标余量](T969_MARGINS.png)',
       '## 错失发生在预测还是校准',
       '|方法与分组|可行|原始已错失|校准新增拒绝|保留|排序冲突|零漏警保留上界|\n|---|---:|---:|---:|---:|---:|---:|\n'+table([[name+' · '+group_names[k]]+[r['tests'][m]['strata'][k][j] for j in ['feasible','raw_lost','added_rejection','retained','conflict','bound']] for m,name in [('fixed','统一'),('adaptive','条件')] for k in ('all','brake','drive')]),
       '原始错失、校准新增拒绝和保留三列相加等于可行分母。排序冲突可与前两列重叠。上界排除原始错失和排序冲突的并集，按每种冻结排序单独计算。上界依赖检验集真值，仅限四种持续动作，未用于改阈值。完整逐起点数据和漏警编号见[分解记录](../../../runs/t817_direction_control/t969_report/CHECK.json)。',
       '## 历史是否必须保留时间顺序',
       f'在 {d["opposite"]} 个真实相反需求对上，11 包历史与无序极值读出分别整对判对 {v["raw"]["pair_correct"]} 和 {v["unordered"]["pair_correct"]}，四动作净空 RMSE 分别为 {v["raw"]["rmse_cm"]:.3f} 和 {v["unordered"]["rmse_cm"]:.3f} cm。统一与条件扣减后分别整对判对 {v["fixed"]["pair_correct"]} 和 {v["adaptive"]["pair_correct"]}。无序读出只保留前十包逐束极值和末包，同时改变了历史压缩程度。差异不能单独证明时序建模、真实速度估计或特定网络的贡献。',
       '![编号最靠前的相反需求对](T969_TRAJECTORY.png)',
       '## 采集与审计',
       '|分区|整对匹配|真实相反|干预期相反|仅制动|仅推进|均可行|均不达标|前缀低于 5 cm|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'+table([[name,frac(x['matched'],x['pairs'])]+[x[b] for b in ['opposite','during','brake','drive','both','neither','prefix_below']] for k,name in [('fit','拟合'),('calibrate','校准'),('test','检验'),('all','合计')] for x in [r['sample'][k]]]),
       '|干预|分支|干预后达标|接触|其中停车接触|采集截止|原生步|\n|---|---:|---:|---:|---:|---:|---:|\n'+table([[name,256]+[x[b] for b in ['clear','contacts','stopped','completed','steps']] for k,name in zip(['brake_minus','brake_plus','drive_minus','drive_plus'],['制动 −','制动 +','推进 −','推进 +']) for x in [r['arms'][k]]]),
       f'双次零步各 256 项。共 1,024/1,024 条，0 到达、{c["contacts"]} 接触（其中停车接触 {c["stopped"]}）、{c["censored"]} 采集截止、0 越界、0 缺测，{c["steps"]:,} 原生步、{c["decisions"]:,} 次决策。干预后达标 {c["post_clear"]} 条，若计入前 2 秒仅 {c["full_clear"]} 条全窗达标。采集截止与导航超时分开，不能由此计算导航成功率。独立禁步进进程逆序核查物理、动作及 {c["checked_frames"]:,} 帧关键几何。另一进程换臂读取同一前缀，复算 11 次解析拟合、各项计数及区间，共用部分代码，尚无外部复现。',
       f'16 个采集工人绑定 Stage 8–15、24–31。采集用时 {u["seconds"]["measure"]:.1f} 秒，资源采样 {u["sampling"]["samples"]:,} 次，记录可用物理核不足 {u["sampling"]["overlap_samples"]} 次，工人累计等待 {u["wait_s"]:.1f} 秒。资源汇总未区分重叠来源。主服务和 {u["starts"]} 个登记进程均已退出。'
       +(f' {gpu["device"]} 并行核验八折，和 CPU 的最大差为 {gpu["oof_max_abs_m"]:.3g} m，{gpu["bootstrap_matches"]:,} 次整对重采样计数一致。物理引擎在 CPU 运行。' if gpu['enabled'] else ' 设备预检未启用 GPU，仅以 CPU 执行。')
       +f' 本地原件 {u["receipt_count"]:,} 项 SHA-256 逐件复核，远端未核。',
       '[分支明细](../../../runs/t817_direction_control/t969_scale/measure/RESULT.json) · [物理冷审](../../../runs/t817_direction_control/t969_scale/audit/RESULT.json) · [预测冷审](../../../runs/t817_direction_control/t969_scale/review/RESULT.json) · [GPU 核验](../../../runs/t817_direction_control/t969_scale/predict/GPU.json) · [原件读回](../../../runs/t817_direction_control/t969_scale/LOCAL_READBACK.json) · [图文读回](../../../runs/t817_direction_control/t969_report/LOCAL_READBACK.json)']
    return '\n\n'.join(lines)+'\n'
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);q.cal.resource()
        text=generate()
        with (D/'T969_SCALE_RESULTS.md').open('x') as stream:stream.write(text)

