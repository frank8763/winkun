"""Read back the saved out-of-fold arrays after the fitting process has exited."""
import os,math,fcntl,shutil
from pathlib import Path
import numpy as np
from t1022_chord import AUTH,OUT,PROTOCOL,D,E,R,ROOT,guard,fixed,t,read,write
from t1022_recount import recount
DOC=D/'T1022_CHORD_RESULTS.md'
END=R/'t1022_evidence'
def finish():
    guard();assert not DOC.exists() and not END.exists() and not (OUT/'FAILURE.json').exists()
    reg=read(AUTH);assert fixed.base.service.startticks(reg['service_pid'])!=reg['service_ticks']
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    for n,(k,h) in enumerate(reg['inputs'].items()):
        if n%64==0:guard()
        assert fixed.sha(ROOT/k)==h
    d=read(OUT/'OOF.json');result=recount(d);assert not d['actor_updates'] and not d['physics']
    assert max(d['checks'])<1e-7 and len(d['checks'])==6 and d['feature_error']<1e-7
    for k,v in d['primary'].items():
        s=result['scores'][k]
        for name,x in v.items():assert abs(x-(s['rear']['motion'] if name=='motion' else s[name]))<1e-8
        for side,step in [('front',2),('rear',1)]:
            y=np.array(d['truth']);pred=np.asarray(d['pred'][k])
            i=np.arange(576);i=i[(i&step)==0];j=i+step
            ok=(abs(y)>=.01)&(np.asarray([r['prefix'] for r in d['labels']])>=.05)
            good=ok&(abs(pred)>1e-12)&(pred*y>0)
            for label,rev in [('reverse',True),('same',False)]:
                mask=ok[i]&ok[j]&((y[i]*y[j]<0)==rev)
                assert mask.sum()==s[side][label]['n'] and (mask&good[i]&good[j]).sum()==s[side][label]['both']
    Y=np.asarray([r['gaps'] for r in d['labels']]).reshape(576,4)
    for mode,v in result['intervals'].items():
        def loss(k):
            a=np.array(d['gaps'][k])-Y
            values=abs(np.array(d['pred'][k])-d['truth']) if mode=='point' else 1000*abs(a[1::2,1::2]-a[::2,1::2])
            return values.reshape(144,4).mean(1)
        y=loss('chord')-loss('split')
        ix=np.random.default_rng(2026121622).integers(0,144,(2000,144))
        assert abs(y.mean()-v['delta'])<1e-8 and np.max(abs(np.quantile(y[ix].mean(1),[.025,.975])-v['ci']))<1e-8
    lines=[];p=lines.append
    p('# T1022　不积分横摆率，直接从短弧估计转角\n')
    p(f"**开发筛查 {sum(result['gate'].values())}/8 项，要求同时满足。** 双路计算和退出后独立核算通过。此项只看 144 个开发布局的六折预测，未在 F 或其他新测试组验证。没有全量定版、策略更新或新增仿真。")
    p('\n[事前协议、依据及反例](T1022_CHORD_PROTOCOL.md) · [F 组独审](T1021_ALIGNMENT_RESULTS.md) · [折外记录](../../../runs/t817_direction_control/t1022_chord/OOF.json) · [独立计数](../../../runs/t817_direction_control/t1022_evidence/CHECK.json)')
    p('\n## 如何分离两个误差来源\n')
    p('目标方位差容易混入平移，稀疏横摆积分又可能放大不同起点间的差值误差。若从初始帧到当前帧沿无侧滑圆弧运动，车身位移的弦方向等于航向转角的一半。把目标向量换到这个半角坐标系，两个时刻的横向分量应相等，由此可解转角。每个起点单独推断，前后行人各五个输入重算，车况和动作的 11 个输入、分人拟合与最小净空读出保持不变。')
    p(f"\n合成直行和左右圆弧最大角误差 {max(r[2] for r in d['synthetic'][:3]):.2g} rad，加入 25 mm 横滑后偏差 {d['synthetic'][-1][2]*1000:.2f} mrad。侧滑会破坏约束。")
    p('\n|方法|转角误差 mrad|后横距 mm|后速度 mm/s|后横距差 mm|后速度差 mm/s|后净空变化 mm|Δ RMSE|Δ MAE|方向正确|平局|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    labels={'split':'原方位差','aligned':'横摆积分','chord':'短弧反解'}
    for k,name in labels.items():
        q=result['scores'][k]
        p(f"|{name}|{q['yaw']:.4f}|{q['dist']:.4f}|{q['speed']:.4f}|{q['dist_change']:.4f}|{q['speed_change']:.4f}|{q['rear']['motion']:.4f}|{q['rmse']:.6f}|{q['mae']:.6f}|{q['correct']}/{q['active']}|{q['ties']}|")
    p('\n除 RMSE 和计数外均为平均绝对误差。差值列按同一布局中只改变后人速度的 288 对计算。净空变化取同一行人、同一动作的快慢差，两动作均计入。')
    p('\n|方法|前反转|后反转|前同向|后同向|应选小|两干预仅小|三臂仅小|两干预仅大|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,name in labels.items():
        q=result['scores'][k];counts=[]
        for typ in ('reverse','same'):
            for side in ('front','rear'):
                a=q[side][typ];counts.append(f"{a['both']}/{a['n']}")
        for field in ('small','low','alone','high'):
            a=q[field];counts.append(f"{a['hit']}/{a['n']}")
        p('|'+name+'|'+'|'.join(counts)+'|')
    p('\n每对两端都对才得分，安全子集不预筛方向。以下是短弧反解减原方位差的探索性区间。以完整布局为单位重抽 2,000 次，训练折共享数据，不能视为独立测试的置信保证。')
    for k,label in [('point','全部起点风险差 MAE'),('motion','后人净空变化 MAE，mm')]:
        v=result['intervals'][k];p(f"\n{label} 变化 {v['delta']:+.6f}，95% 区间 [{v['ci'][0]:+.6f}, {v['ci'][1]:+.6f}]，{v['wins']}/144 布局降低。")
    p('\n## 按事前判据逐项判断\n')
    for key,name in [('rear_measurements','后方两项单点误差均降'),('rear_differences','两项差值误差均不升'),('rear_motion','后人净空变化的区间全负'),('risk','总体风险差区间全负且 RMSE 不升'),('rear_reverse','后方反转严格增加'),('preservation','前反转和两侧同向不降'),('directions','总方向正确数不降'),('safety','全部指定安全判断保留')]:
        p(f"- {name}　{'通过' if result['gate'][key] else '未过'}")
    for field,name in [('small','应减小驱动'),('low','两干预仅小安全'),('alone','三臂仅小安全'),('high','仅大安全')]:
        old,new=[set(result['scores'][k][field]['miss']) for k in ['split','chord']]
        p(f"\n{name}中，较原法恢复 {len(old-new)} 个，新增错判或平局 {len(new-old)} 个。")
    p(f"\n双路特征最大差 {d['feature_error']:.3g}，六折数值核查最大差 {max(d['checks']):.3g}。GPU 启用标记 {d['gpu']['enabled']}。本地 SHA-256 读回，未核远端。独审为独立实现复算，非外部同行审稿。")
    p('\n开发筛查只能决定该近似是否值得另做独立检验。任何开发改善都不计入 F，不改写 A–F 论文结果，也不用于实际控制。')
    body='\n'.join(lines)+'\n'
    END.mkdir();write(END/'CHECK.json',dict(**result,state='AUDIT_PASS',retired=True,actor_updates=0,physics=0))
    with DOC.open('x') as file:file.write(body)
    paths=[DOC,AUTH,PROTOCOL,OUT/'LOCAL_READBACK.json',OUT/'OOF.json',END/'CHECK.json',E/'t1022_chord.py',E/'t1022_finish.py',E/'t1022_recount.py',D/'T1021_ALIGNMENT_RESULTS.md']
    t.receipt(paths,END/'LOCAL_READBACK.json')
    assert DOC.read_text()==body and sum(f.stat().st_size for f in paths)<12*2**20
    print(result['gate'],result['intervals'],fixed.sha(END/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        finish()
