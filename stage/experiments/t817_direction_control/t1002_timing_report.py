"""Read sealed T1001/T1002 receipts and render the paired findings."""
from pathlib import Path
import fcntl

import t1002_timing_trial as trial
from t1001_readback import D, R, fixed, read, s, t

REL='../../../runs/t817_direction_control/'
TITLE={
    'zero':'恒报零差','timing_mean':'旧布局平均时刻差','scan_now':'当前激光',
    'scan_history':'完整激光历史','body_history':'车况与历史动作','actor_state':'T979 冻结 Actor 的记忆',
    'state_h':'状态基线当前记忆','state_rate':'状态基线记忆变化率','state_shuffled':'状态基线置乱后的变化率',
    'history_h':'变化率模型的当前记忆','history_rate':'变化率模型的记忆变化率',
    'history_shuffled':'变化率模型置乱后的变化率','timing_sign_control':'翻转训练标签的变化率探针',
    'frozen_state':'原封存状态基线风险头','frozen_history':'原封存变化率风险头',
    'interaction_state':'封存状态基线记忆交互','interaction_history':'封存变化率记忆交互',
}
RESULTS=D/'T1002_TIMING_REP_RESULTS.md'


def load_audit():
    trial.guard()
    for directory in (trial.PRE,trial.fresh.OUT,trial.fresh.REPORT,trial.OUT):
        t.check_receipt(directory/'LOCAL_READBACK.json')
    for directory,authority in ((trial.OUT,trial.AUTH),(trial.fresh.OUT,trial.fresh.AUTH)):
        cfg=read(authority)
        assert fixed.base.service.startticks(cfg['service_pid'])!=cfg['service_ticks']
        for f in directory.rglob('START.json'):
            record=read(f)
            assert fixed.base.service.startticks(record['pid'])!=record['ticks']
            assert record['auth']==fixed.sha(authority)
    spec=read(trial.AUTH)
    s.leases.verify_inputs(spec)
    a=read(trial.OUT/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and a['maximum']<=1.e-8
    assert a['sha']==fixed.sha(trial.OUT/'estimate/RESULT.json')
    assert a['actor_updates']==a['optimizer_steps']==a['physical']==a['missing']==0
    assert a['solves']==252
    return a, read(trial.fresh.REPORT/'DETAIL.json'), read(trial.fresh.OUT/'audit/RESULT.json')


def describe(side, part):
    s_time=part['timing']
    gates=('timing_mean','scan_now','body_history','history_shuffled','timing_sign_control')
    p=s_time['history_rate']
    timing=(p['passed'] and p['mse_difference_95']['timing_mean'][-1]<0.)
    attributable=(timing and all(p['mse_difference_95'][key][-1]<0. for key in gates))
    r=part['risk']
    probe=r['history_rate']
    risk=probe['passed']
    head=r['frozen_history']['passed']
    readout=(risk and not head and probe['mse_difference_95']['frozen_history'][-1]<0.)
    input_only=r['scan_history']['passed'] and not r['history_h']['passed'] and not risk
    x=[f'**{side}。**']
    if attributable:
        x+=['有序记忆变化率通过时序幅度检验与所有事前对照。']
    elif timing:
        x+=['记忆变化率通过时序幅度检验，部分对照仍可解释该收益。']
    else:
        x+=['记忆变化率未通过包含训练均值基线的时序幅度检验。']
    if readout:
        x+=['同一冻结变化率的风险读出通过门槛并胜过原风险头，支持检查风险头的读出。']
    elif input_only:
        x+=['完整激光历史的风险读出通过，变化率模型的当前记忆与记忆变化率读出均未过，支持检查该模型的编码和记忆。']
    elif not risk:
        x+=['变化率探针未通过风险幅度和方向联合门槛，现有证据无法单独确认风险头限制了风险响应。']
    else:
        x+=['变化率风险读出通过零报门槛。相对冻结风险头的证据仍见配对区间。']
    return ' '.join(x)


def render(a, detail, physical):
    body=['# T1001–T1002　新布局的时序表征与风险读出','',
        '固定新布局种子 2026121601，48 个新布局各有四种前后时序组合。三臂采用同一冻结 T979 策略，仅在同一前缀改变一拍驱动。旧 T997 布局用于拟合微型线性探针，T1001 新布局仅用于测试。每个新布局的四种条件使用同一封存 T998 副本。','',
        '## 物理对照','',
        '|策略或干预|到达|安全到达|碰撞|超时|越界|物理步|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k,label in [('center','原控制'),('drive_a','减小驱动'),('drive_b','增大驱动')]:
        z=detail['by_arm'][k]
        body.append('|%s|%d/%d|%d/%d|%d|%d|%d|%s|'%(label,z['arrival'],z['n'],z['clear'],z['n'],
                     z['collision'],z['timeout'],z['boundary'],format(z['steps'],',')))
    body+=['','安全到达要求到达目标且全程净空至少 5 cm。独审的工程缺测为 %d。前后两名行人的变速与过线时刻联动。'%physical['missing'],'',
        '## 时序与风险差','',
        '时序为快减慢的过线时刻差，单位秒。风险为快慢条件下两支驱动的实测风险差半差。方向正确率按真实分母报告。时序实际方向由慢快排序固定，判断可辨性以对旧布局均值的误差改善为准。各行的 95% 区间以新布局为单位重抽。','']
    for side,title in [('front','前方行人'),('rear','后方行人')]:
        part=a['summary'][side]
        body+=[describe(title,part),'']
        for task,heading in [('timing','过线时刻差'),('risk','全部有效风险配对'),('reverse','实测风险偏好反转'),('same','实测风险偏好同向')]:
            rows=part.get(task)
            if not rows:
                continue
            body+=['### '+title+' · '+heading,'',
                '|输入或读出|方向正确|RMSE|预测 RMS / 实测 RMS|通过零报门槛|相对关键基线的 MSE 差 95% 区间|',
                '|---|---:|---:|---:|---|---|']
            baseline='timing_mean' if task=='timing' else 'frozen_history'
            for key,v in rows.items():
                ci=v['mse_difference_95'].get(baseline)
                interval='—' if ci is None else '[%+.4g, %+.4g]'%tuple(ci)
                body.append('|%s|%d/%d|%.6f|%.1f%%|%s|%s|'%(TITLE[key],v['correct'],v['n'],v['rmse'],
                    100*v['amplitude']/v['target_rms'] if v['target_rms']>0 else 0.,'是' if v['passed'] else '否',interval))
            body+=['']
    body+=['## 两条驱动的冻结预测','',
        '|模型与输出|反向两端均正确|同向两端均正确|仅较小驱动安全时判对|逐起点 RMSE|',
        '|---|---:|---:|---:|---:|']
    for mode,g in a['full'].items():
        for key,z in g.items():
            label=TITLE[('frozen_' if key=='risk' else 'interaction_')+mode]
            body.append('|%s|%d/%d|%d/%d|%d/%d|%.6f|'%(label,z['reverse_both'],z['reverse_n'],
                         z['same_both'],z['same_n'],z['low_only_correct'],z['low_only_n'],z['rmse']))
    body+=['','## 复核与适用范围','',
        '两路各做 %d 次预定小型线性求解，分别用 NumPy 和 PyTorch 独立计算。独审根据原始记录重算实测风险并核对全部方向。最大绝对差 %.3g，工程缺测 0。没有 Actor 或神经网络优化器更新。两阶段物理采集与离线预测均仅用 Stage CPU，远端未核。'%(a['solves'],a['maximum']),'',
        '读出结果限于同分布的新布局、当前可见性、固定决策时刻和线性探针。时序可辨仍可能不足以确定整段续行的净空差。固定风险头逐起点预测和配对风险半差的分母不同，不能换算为新策略的安全到达率。','',
        '[预定协议](T1001_TIMING_REP_PROTOCOL.md) · [时刻均值对照](T1002_TIMING_READOUT_NOTE.md) · [物理独审]('+REL+'t1001_report/DETAIL.json) · [预测独审]('+REL+'t1002_timing_rep/audit/RESULT.json) · [逐点结果]('+REL+'t1002_timing_rep/estimate/RESULT.json) · [本地读回]('+REL+'t1002_timing_rep/LOCAL_READBACK.json)']
    return '\n'.join(body)+'\n'


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        audit,detail,physical=load_audit()
        body=render(audit,detail,physical)
        with RESULTS.open('x') as out:
            out.write(body)
        assert RESULTS.read_text()==body
        print(fixed.sha(RESULTS),RESULTS)
