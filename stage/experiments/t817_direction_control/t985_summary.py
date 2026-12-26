"""Descriptive outcomes and fixed-denominator labels. No selection, training or simulation."""
from pathlib import Path
import fcntl, json
import numpy as np
from t985_readback import R,D,E,REPORT,OUT,s,read,write,prior,fixed,t,base
TARGET=D/'T985_VISIBILITY_RESULTS.md'
IMAGE=D/'T985_VISIBILITY.png'
CROSS=REPORT/'PAIR_COUNTS.json'
def subgroups(a,score):
    out={}
    cards=read(s.AUTH)["cards"]
    assert all(cards[r["key"]]["layout"]==r["side"] for r in a["analysis"]["table"])
    for side in ('front','rear'):
        for time in ('early','late'):
            records=[r for r in a['analysis']['table'] if r['side']==side and r[time]]
            totals=dict(rescue_one=[],rescue_both=[],harm_one=[],harm_both=[],swap=[],prior=[],tied=[],effective=[],both_contact=[])
            for r in records:
                k=r['key'];pair=r[time]
                u,v=score['rows'][pair['first']:pair['first']+2]
                assert u['key']==v['key']==k and u['action']!=v['action']
                diff=abs(u['cost']-v['cost'])
                if pair['prefix_min']<.05:totals['prior'].append(k)
                elif diff>=.01:totals['effective'].append(k)
                if diff==0:totals['tied'].append(k)
                if u['contact'] is not None and v['contact'] is not None:totals['both_contact'].append(k)
                count=int(u['clear'])+int(v['clear'])
                if count==1:totals['swap'].append(k)
                if r['center'] and count<2:totals['harm_one' if count==1 else 'harm_both'].append(k)
                if not r['center'] and count>0:totals['rescue_one' if count==1 else 'rescue_both'].append(k)
            stat=a['analysis']['support'][time][side]
            assert len(totals['rescue_one']+totals['rescue_both'])==stat['rescue']
            assert len(totals['harm_one']+totals['harm_both'])==stat['harm']
            assert len(totals['swap'])==stat['switches'] and len(totals['effective'])==stat['active']
            out[side+'_'+time]=totals
    return out

def summary(a,score,dt,cross):
    st=a['analysis']['support'];q=st['late']['rear']
    name={'front':'前紧','rear':'后紧','all':'合计','early':'第 1 秒','late':'出视场','center':'无噪中心'}
    result='通过，可单独登记折外预测' if st['eligible'] else '未通过，不启动预测拟合或策略训练'
    lines=['# T985　后方行人离开视场后，改变一拍动作还来得及吗？','',
       '2026 年 12 月 15 日。独立进程复算通过。**支持条件'+result+'。** 后紧晚期 48 个起点中，前缀未越线且有动作对的起点 %d 个（要求 ≥12），其中未来峰值代价差达到 0.01 的有 %d 个（要求 ≥8），原不安全中心出现安全替代的有 %d 个（要求 ≥2）。本块冻结策略，0 次 Actor 更新。'%(q['valid'],q['active'],q['rescue']),'',
       '![各起点在两种时机的分支结果](T985_VISIBILITY.png)','',
       '## 1　同一中心轨迹下的早、晚动作对','',
       '每个起点先运行冻结策略。早、晚分别从其自身的共同前缀重建，独立执行两个扰动动作，每次只改变 0.2 秒。早期和晚期共用这两个随机数，随后由同一网络续行。晚期分岔要求此前至少两包看到后方行人，上一包仍可见，当前包无回波且整圆已移出激光视场。真值用于训练期标注，策略只看车载信息。未触发不补。严格要求相邻两包发生转变，因激光离散而提前丢失回波的起点可能无法触发。','',
       '|条件|实际配对 / 全部|前缀已破 5 cm|有效代价差 / 有效前缀|两抽安全不同|挽回 / 原不安全|损伤 / 原安全|',
       '|---|---:|---:|---:|---:|---:|---:|']
    for h in ('front','rear','all'):
        for m in ('early','late'):
            b=st[m][h]
            lines.append(('|'+name[h]+' · '+name[m]+'|{observed}/{roots}|{prior_breach}|{active}/{valid}|{switches}|{rescue}/{unsafe_center}|{harm}/{safe_center}|').format(**b))
    lines+=['','挽回表示原未安全到达的起点中，两个随机动作至少有一个安全到达。损伤表示原安全起点至少有一条变得不安全。两个分支都安全或都失败时，仍可能分别计入挽回或损伤，但不能仅靠两条轨迹的安全标签学习方向。两项都按起点计数，分母为该层所有原不安全或原安全中心，包含未触发者。不能相减后当作学习后成功率。','',
        '## 2　替代动作与方向信息','',
        '|条件|只一抽挽回|两抽都挽回|只一抽损伤|两抽都损伤|未来代价完全相同|两抽均碰撞|有效前缀中差不足 0.01|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for h in ('front','rear'):
        for m in ('early','late'):
            x=cross[h+'_'+m]
            lines.append('|'+name[h]+' · '+name[m]+'|'+'|'.join(str(len(x[j])) for j in ('rescue_one','rescue_both','harm_one','harm_both','tied','both_contact'))+'|'+str(st[m][h]['valid']-st[m][h]['active'])+'|')
    lines+=['','代价完全相同按全部实测对统计，包含分岔前已破线者。最后一列仅限前缀未破线者，含零差和不足阈值的非零差。代价取分岔初帧至终点的 10 cm 带内峰值，安全到达仍要求整局到达且每个 2 ms 采样的净空均至少 5 cm。发生首次接触即终止。前后按行人初始相对位置区分，晚期所指均为后方行人的视场事件。','']
    for side in ('front','rear'):
        m=dt['timing'][side];p=dt['common']
        dist='无可用时刻' if not m['times'] else '时刻最早、中位和最晚分别为 %.1f、%.1f、%.1f 秒'%tuple(m['times'])
        lines+=['%s层有 %d 个共同配对起点，%s。仅计共同起点，早期和晚期的挽回数分别为 %d、%d，损伤分别为 %d、%d。两个时刻都能挽回的起点有 %d 个。共同起点中原不安全 %d 个，原安全 %d 个。'%(name[side],p['late'][side]['roots'],dist,p['early'][side]['rescue'],p['late'][side]['rescue'],p['early'][side]['harm'],p['late'][side]['harm'],len(m['both_rescue']),p['late'][side]['unsafe_center'],p['late'][side]['safe_center']),'']
    lines+=['## 3　全部轨迹与复核','',
        '|来源|实跑|到达|安全到达|前撞|后撞|停车接触|越界|超时|物理步|决策|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in [*a['analysis']['by_arm'].items(),('all',a['totals'])]:
        lines.append(('|'+name[k]+'|{n}|{arrival}|{clear}|{front}|{rear}|{stopped}|{boundary}|{timeout}|{steps:,}|{decisions:,}|').format(**v))
    rs=list(a['resources'].values())
    gpu='GPU 逐帧复核 {:,} 帧，含初帧。'.format(dt['gpu']['frames']) if dt['gpu']['enabled'] else 'GPU 不可用，仅核 CPU。'
    lines+=['','两次零步各 96 个起点。原始分支存在重复起点，只能按 96 个独立起点分析。工程缺测 0。%s独立审计禁步进，逐条核对动作、噪声、前缀、终局及代价。关键几何独立重查 %s 帧，使用半平面距离复核极角边界。审计共享部分仿真实现，未做外部复现。'%(gpu,format(a['geometry_rechecked'],',')),'',
        'Stage 仅 CPU 8–15、24–31，16 工人，中心和分支合计隔离采样 {:,} 次，重叠 {:,} 次。暂停 {} 次，恢复 {} 次。重叠采样仅表明当时检测到其他任务使用同一物理核，无法据此断言对其他任务没有影响。主服务和 {} 个登记进程身份均已退出。{} 项原件与代码本地 SHA-256 逐件读回，物理和几何流按列无损压缩并核验解码字节。远端未核。'.format(*[sum(v[k] for v in rs) for k in ('samples','overlap_samples','pauses','resumes')],len(dt['procs']),len(read(OUT/'LOCAL_READBACK.json')['members'])),'',
        '早晚历史与车辆状态不同，不能将两时刻差值解释为延迟的因果效应。结果限于独立训练起点的一拍探索，不等于策略改进、全场或外部方法比较。','',
        '[协议](T985_VISIBILITY_PROTOCOL.md) · [依据](T985_VISIBILITY_SOURCES.md) · [登记](T985_VISIBILITY_AUTHORIZATION.json) · [逐条来源](../../../runs/t817_direction_control/t985_visibility/score/RESULT.json) · [独审](../../../runs/t817_direction_control/t985_visibility/audit/RESULT.json) · [分支与反例](../../../runs/t817_direction_control/t985_report/PAIR_COUNTS.json) · [同起点与 GPU](../../../runs/t817_direction_control/t985_report/DETAIL.json) · [隔离复核](../../../runs/t817_direction_control/t985_report/ISOLATION.json) · [原件](../../../runs/t817_direction_control/t985_visibility/LOCAL_READBACK.json) · [图文](../../../runs/t817_direction_control/t985_report/LOCAL_READBACK.json)']
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not s.cal.resource()['overlap'] and not TARGET.exists()
        a,score,procs=prior()
        dt=read(REPORT/'DETAIL.json')
        assert dt['procs']==procs and dt['receipt']==fixed.sha(OUT/'LOCAL_READBACK.json')
        cross=subgroups(a,score);text=summary(a,score,dt,cross)
        write(CROSS,cross)
        with TARGET.open('x') as f:f.write(text)
        print(text)
