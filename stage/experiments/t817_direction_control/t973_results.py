"""Emit only post-audit evidence. No fitting, no thresholds selected on test."""
from t973_report import R,D,E,read,raw,out,arms,cal,fcntl
def table(rows):
    return '\n'.join('|'+'|'.join(map(str,row))+'|' for row in rows)
def generate():
    s=read(out/'CHECK.json');p=read(raw/'review/RESULT.json')
    a=s['counts'];g=s['groups'];u=g['all'];sampling=s['sampling']
    passed='通过' if p['passed'] else '未通过'
    text=['# T973　反向运动对标定的激光距离差能否保留更多可行起点？',
        f'2026-12-15　**独立进程复核通过，预测头{passed}预登记的联合门槛。** 本轮只检验训练用的动作条件预测，0 次 Actor 更新。没有全场、外部算法或自主到达的新增证据。',
        '[事前协议](T973_MOTION_PROTOCOL.md) · [一手来源和反证](T973_MOTION_SOURCES.md) · [964 项登记输入](T973_MOTION_AUTHORIZATION.json) · [前项对照](T972_FINITE_RESULTS.md)',
        '## 全新物理记录',
        f'两次零步核验各 128 项。{u["matched"]}/64 对当拍匹配，前缀低于 5 cm 的有 {u["prefix_below"]}/128。每方向 4 条，合计 512 条、{a["steps"]:,} 个物理步、{a["decisions"]:,} 个决策。到达 0，接触 {a["contacts"]}，其中停车接触 {a["stopped"]}，采集截止 {a["censored"]}，越界与缺测 0。全窗达标 {a["clear"]}。截止不记导航超时。相反需求 {u["opposite"]}/64 对，其中 {u["after_only"]} 对在交还冻结策略后才出现。',
        table([['分区','几何对','仅制动','仅推进','两种可行','均不达标','相反需求对'],['---']+['---:']*6]+
        [[title]+[g[k][x] for x in ['pairs','brake','drive','both','neither','opposite']] for k,title in [('calibrate','新校准'),('test','新检验')]]),
        '![检验区的成对干预](T973_TRAJECTORY.png)']
    if p['fits']:
        v=p['denom'];h=s['learning']['heads'];m=p['metrics'];groups=p['groups']
        keys=[('base','冻结三包排序'),('motion','加入有序差值'),('sorted','加入无序差值')]
        text+=['## 封闭检验',
            f'新检验区有 {v["feasible"]} 个可行起点、{v["none"]} 个四臂均不达标起点。{v["safe"]} 条达标，{v["unsafe"]} 条危险，其中 {v["contacts"]} 条接触。每对两个运动方向、每方向四个动作。各组都从相同的 32 对新校准几何取整对最大正高估的第 30 小。仅当扣减后净空预测仍达 5 cm 才放行。',
            table([['输入','拟合成对相似度中位数','原始 RMSE (cm)','原始保留','原始危险误放','扣减 (cm)','扣减后保留','危险误放','接触误放','全败误放','整对判对','零误放上限'],['---']+['---:']*11]+
                [[title,f"{p['similarity'][k]['fit_median']:.6f}",f"{m[k+'_raw']['rmse_cm']:.3f}",m[k+'_raw']['retained'],m[k+'_raw']['miss'],f"{100*p['calibration'][k]['q']:.4f}",m[k]['retained'],m[k]['miss'],m[k]['contact_miss'],m[k]['false_release'],f"{m[k]['pair_correct']}/{v['opposite']}",h[k]['upper']] for k,title in keys]),
            '![同束运动差与独立校准](T973_MOTION.png)',
            table([['分组','可行起点','冻结基线保留','有序差值保留','无序差值保留','有序差值危险误放'],['---']+['---:']*5]+
                [[title,groups['motion'][group]['feasible']]+[groups[k][group]['retained'] for k,_ in keys]+[groups['motion'][group]['miss']] for group,title in [('brake','仅制动'),('drive','仅推进'),('both','两种均可'),('flank','车侧'),('cross_front','前横穿'),('cross_back','后横穿')]]),
            f"有序差值相对基线新增 {len(p['added'])} 个，丢失 {len(p['lost'])} 个。保留率净增 {100*(m['motion']['retained']-m['base']['retained'])/v['feasible']:+.1f} 个百分点。按整对重采样 10,000 次，有效 {p['valid']:,} 次，95% 区间 [{100*p['gain_ci'][0]:+.1f}, {100*p['gain_ci'][1]:+.1f}]。区间只计给定模型在当前检验集的样本波动。",
            '逐起点新增为 '+('、'.join(p['added']) or '无')+'。丢失为 '+('、'.join(p['lost']) or '无')+'。',
            '未达门槛项为 '+('、'.join({'control_zero':'对照零漏放','zero_miss':'危险零漏放','zero_contact':'接触零漏放','no_false_release':'全败零误放','retention':'总保留至少 80%','brake':'仅制动至少 75%','drive':'仅推进至少 75%','gain':'相对基线严格净增'}[k] for k,x in p['gate'].items() if not x) or '无')+'。',
            '上限用检验真值事后计算，要求某条真实达标分支的原始分数至少 5 cm，且严格高于全部危险分支。没有将该阈值用于决策。整对判对只看驱动排序。无序组仅把新增的每束两个差值按大小排列，仍含有序三包，不能用来断言整个网络是否需要历史。']
    else:text+=['样本门槛未通过，未拟合或检验。']
    gpu=s['gpu'];g2=s['learning'].get('gpu',{})
    text+=['## 复核与证据边界',
      f"16 工人仅用 Stage 8–15、24–31。物理采集 {s['stages']['measure']:.1f} s，资源采样 {sampling['samples']:,} 次，其中 {sampling['overlap_samples']} 次可用物理核不足，累计等待 {s['worker_wait_s']:.1f} 工人秒。汇总不区分重叠来源。反向复算关键几何 {s['frames']:,} 帧，独立进程复读包含初帧的 {s['full_frames']:,} 帧。"+('RTX 5060 和 CPU 的最低值与判定一致。' if gpu['enabled'] else '本次全帧复算仅用 CPU。'),
      (f"GPU 对 {g2['iterations']:,} 个状态的双精度复算最大损失差 {g2['max_loss_diff']:.3g}，末次预测最大差 {g2['max_error_m']:.3g} m，10,000 次重采样计数一致。" if g2.get('enabled') else '无 GPU 预测复算记录。')+
      f"预测冷审另取同前缀的另一条记录。物理与学习部分共享实现，尚未外部复现。服务和 {s['starts']} 个登记进程均退出。{s['receipts']:,} 件原件及运行材料已本地 SHA-256 读回，远端未核。",
      '[物理独审](../../../runs/t817_direction_control/t973_motion/audit/RESULT.json) · [逐帧复核](../../../runs/t817_direction_control/t973_motion/confirm/RESULT.json) · [预测独审](../../../runs/t817_direction_control/t973_motion/review/RESULT.json) · [逐条分解](../../../runs/t817_direction_control/t973_report/CHECK.json) · [原件收据](../../../runs/t817_direction_control/t973_motion/LOCAL_READBACK.json) · [报告收据](../../../runs/t817_direction_control/t973_report/LOCAL_READBACK.json)']
    return '\n\n'.join(text)+'\n'
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cal.resource()
        body=generate()
        with (D/'T973_MOTION_RESULTS.md').open('x') as f:f.write(body)
