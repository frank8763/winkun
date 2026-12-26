"""Render the old probe replication, robust readout gates and frozen-policy measurements."""
from pathlib import Path
import fcntl

import t1004_risk_trial as trial
from t1003_readback import D,R,fixed,read,s,t

RESULTS=D/'T1004_RISK_READOUT_RESULTS.md'
REL='../../../runs/t817_direction_control/'
LABELS={'state':'原状态风险头','history':'原变化率风险头','bounded':'有界残差读出','zero':'恒报零差'}
GATES={
    'sufficient':'样本和布局覆盖','reverse_direction':'反转半差方向','reverse_both':'反转两端判对数严格提高',
    'rms_amplitude':'反转半差 RMS 幅度','median_amplitude':'反转半差中位幅度','rmse':'反转 RMSE 不增加',
    'reverse_ci':'反转配对 MAE 区间','concentration':'最大单布局平方误差占比','layout_sensitivity':'逐布局省略敏感性',
    'same_both':'同向两端判对总数保留','same_retention':'同向原判对保留至少九成','same_error':'同向半差 MAE 不增加',
}


def load_audit():
    trial.guard()
    for directory in (trial.PRE,trial.fresh.OUT,trial.fresh.REPORT,trial.OUT):
        t.check_receipt(directory/'LOCAL_READBACK.json')
    for directory,auth in ((trial.OUT,trial.AUTH),(trial.fresh.OUT,trial.fresh.AUTH)):
        cfg=read(auth)
        assert fixed.base.service.startticks(cfg['service_pid'])!=cfg['service_ticks']
        for f in directory.rglob('START.json'):
            attempt=read(f)
            assert fixed.base.service.startticks(attempt['pid'])!=attempt['ticks']
            assert attempt['auth']==fixed.sha(auth)
    spec=read(trial.AUTH)
    s.leases.verify_inputs(spec)
    a=read(trial.OUT/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and a['maximum']<=1.e-8 and a['solves']==144
    assert a['sha']==fixed.sha(trial.OUT/'estimate/RESULT.json')
    assert a['actor_updates']==a['optimizer_steps']==a['physical']==a['missing']==0
    return a,read(trial.fresh.REPORT/'DETAIL.json'),read(trial.fresh.OUT/'audit/RESULT.json')


def pct(p):
    return '—' if p is None else '%.1f%%'%(100*p)


def interval(x):
    return '[%+.5g, %+.5g]'%tuple(x)


def render(a,detail,physical):
    body=['# T1003–T1004　新布局上的冻结记忆风险读出','',
        '固定 T979 策略，48 个新布局各有四种前后行人速度组合。三臂只在同一前缀改变一拍驱动。T997 旧布局用于确定有界残差系数，T1003 新布局只用于评估。原 T998 风险头和 T1002 线性探针保持冻结。','',
        '## 物理对照','',
        '|对照|到达|安全到达|碰撞|超时|越界|物理步|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k,label in [('center','原控制'),('drive_a','减小驱动'),('drive_b','增大驱动')]:
        z=detail['by_arm'][k]
        body.append('|%s|%d/%d|%d/%d|%d|%d|%d|%s|'%(label,z['arrival'],z['n'],z['clear'],z['n'],
                      z['collision'],z['timeout'],z['boundary'],format(z['steps'],',')))
    samples=sum(v['samples'] for v in physical['resources'].values())
    overlap=sum(v['overlap_samples'] for v in physical['resources'].values())
    pauses=sum(v['pauses'] for v in physical['resources'].values())
    body+=['','安全到达要求到达目标且整条轨迹净空至少 5 cm。工程缺测 %d，两次零步检查各 192。Stage 物理工人隔离采样 %s 次，检测到 %s 次亲和重叠采样，暂停与恢复各 %s 次。'%(
        physical['missing'],format(samples,','),format(overlap,','),format(pauses,',')),'',
        '## 反转响应与同向保留','',
        '半差是同一布局只变更一个行人速度时，两条驱动的风险差变化的一半。半差方向正确与配对两端都给出正确驱动方向分别计数。所有物理完备配对保留，另列未满足判据的配对。','']
    for side,label in [('front','前方行人'),('rear','后方行人')]:
        d=a['summary'][side]
        verdict='通过' if d['passed'] else '未通过'
        body+=['### '+label,'',
            '固定全部 %d 对，合格 %d 对，未满足前缀或差值要求 %d 对。%s预定联合门槛。'%(
            d['raw_n'],d['active_n'],len(d['ineligible']),verdict),'']
        for k,group in [('reverse','反转'),('same','同向')]:
            vals=d[k]
            if not vals:
                body+=['该侧无%s合格样本。'%group,'']
                continue
            body+=['**'+group+'配对**','',
            '|读出|半差方向|两端均正确|半差 MAE|半差 RMSE|RMS 幅度比|中位幅度比|误差中位|误差 P95|最大误差|最大布局平方误差份额|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for name,w in vals['arms'].items():
                body.append('|%s|%d/%d|%d/%d|%.6f|%.6f|%s|%s|%.6f|%.6f|%.6f|%s|'%(LABELS[name],
                    w['correct'],w['n'],w['both'],w['n'],w['mae'],w['rmse'],pct(w['amplitude_rms_ratio']),
                    pct(w['amplitude_median_ratio']),w['median_error'],w['p95_error'],w['max_error'],pct(w['max_sse_share'])))
            w=vals['arms']['bounded']
            ref=vals['arms']['history']
            leave=vals['leave_one_layout']
            sensitivity='省略任一布局后 MAE 差范围为 %s。'%interval([min(leave.values()),max(leave.values())]) if leave else ''
            body+=['','相对冻结变化率头，候选两端均判对保留 %d/%d、新增 %d、丢失 %d。半差 MAE 差的配对 95%% 区间为 %s，有效抽次 %d。%s 候选最大误差配对编号为 %d，平方误差最集中的布局编号为 %d。'%(
                len(vals['kept']),ref['both'],len(vals['gained']),len(vals['lost']),interval(vals['ci']),vals['bootstrap_n'],
                sensitivity,w['max_error_id'],w['max_sse_layout']),'']
        body+=['未过项为 '+('、'.join(GATES[z] for z,passed in d['checks'].items() if not passed) or '无')+'。',
                '逐起点在该侧读出下有 %d/192 个触发输入限幅，%d/192 个触发残差限幅，%d/192 个触发最终风险差限幅。'%(
                d['clipped_features'],d['clipped_residual'],d['clipped_limit']),'',
                '|仅减小驱动安全|原变化率头|有界残差读出|',
                '|---|---:|---:|']
        for c,group in [('True','原控制也安全'),('False','原控制不安全')]:
            q=d['low'][c];n=len(q['ids'])
            body.append('|%s|%d/%d|%d/%d|'%(group,len(q['history']),n,len(q['bounded']),n))
        body+=['','**T1002 旧配对探针复核**','',
                '|子组|方向判对|冻结头方向判对|旧探针 RMSE|冻结头 RMSE|旧探针中位误差|旧探针 P95|旧探针最大误差|旧探针 RMS 幅度比|配对 MSE 差区间|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for k,group in [('all','全部合格'),('reverse','反转'),('same','同向')]:
            o=d['old_probe'][k]
            if not o:continue
            w,b=o['old_probe'],o['frozen_history']
            body.append('|%s|%d/%d|%d/%d|%.6f|%.6f|%.6f|%.6f|%.6f|%s|%s|'%(group,w['correct'],w['n'],b['correct'],b['n'],
                w['rmse'],b['rmse'],w['median_error'],w['p95_error'],w['max_error'],
                pct(w['amplitude']/w['target_rms']) if w['target_rms']>0 else '—',
                interval(w['mse_difference_95']['frozen_history'])))
        body+=['']
    body+=['## 独立审核','',
           'NumPy 主算和 PyTorch 独立进程分别计算 144 次小型岭求解。独审核验原始物理记录、冻结头预测、样本分层、逐点符号及统计。两路最大绝对差 %.3g，缺测 0。Actor 与神经网络优化器更新 0，无全场或外部验收。只用 Stage CPU，GPU 禁用。远端未核。'%a['maximum'],'',
           '风险读出使用受控配对训练，结果只覆盖这些冻结策略的局部干预。反转和同向是真值分析分组，评估时没有使用真值切换读出。前后分开计算的仅小驱动安全项共享起点分母。','',
           '[预定协议](T1003_RISK_READOUT_PROTOCOL.md) · [旧探针复核](T1004_FROZEN_BASELINE_NOTE.md) · [物理独审]('+REL+'t1003_report/DETAIL.json) · [预测独审]('+REL+'t1004_risk_readout/audit/RESULT.json) · [逐点预测]('+REL+'t1004_risk_readout/estimate/RESULT.json) · [本地读回]('+REL+'t1004_risk_readout/LOCAL_READBACK.json)']
    return '\n'.join(body)+'\n'


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        a,b,c=load_audit()
        body=render(a,b,c)
        with RESULTS.open('x') as out:
            out.write(body)
        assert RESULTS.read_text()==body
        print(fixed.sha(RESULTS),RESULTS)
