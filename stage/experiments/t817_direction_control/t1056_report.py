"""Read back and report the finite-set order conflicts without any model choice."""
import os,fcntl,re,time
from pathlib import Path
from t1056_order import *
from t1056_order import _sha,_retired
DST=R/'t1056_paper';DOC=D/'T1056_ORDER_RESULTS.md'
def tag(n):return f"{['T1049','T1052','T1055'][n//64]} L{n%64:02d}"
def run():
    guard();assert not DST.exists() and not DOC.exists()
    seal=OUT/'LOCAL_READBACK.json';t.check_receipt(seal)
    chk=read(OUT/'CHECK.json');data=read(OUT/'matrix.json')['data']
    c=chk['proc'];assert _retired(c['pid'],c['ticks']) and chk['state']=='AUDIT_PASS'
    res=chk['results'];assert res==read(OUT/'scalar.json')['result']==read(OUT/'matrix.json')['result']
    reg=read(AUTH)
    for path,sha in reg['inputs'].items():assert _sha(ROOT/path)==sha
    def percent(n,d):return f'{n}/{d} ({100*n/d:.1f}%)' if d else 'NA'
    def bound(x,k):return percent(x[k]['ceiling'],len(x['safe']))
    forbidden={k:['UA'[j]+' '+tag(h*64).split()[0] for j in (0,1) for h,x in enumerate(res[j]) if 10*x[k]['ceiling']<9*len(x['safe'])] for k in ORDER}
    z=['# 不改模型和阈值，哪些安全动作一定会损失？','',
       '**事后机制核查，双路复算一致。** 三批结局均已知。数字是要求三批原有误放全部被挡住时，每种排序在有限样本上的保留上界。它们不是新规则的实测保留率，也不能用于估计新场景风险。','',
       '[登记口径与出处](T1056_ORDER_PROTOCOL.md) · [独立压力布局](T1055_UNCERTAINTY_RESULTS.md) · [矩阵证据](../../../runs/t817_direction_control/t1056_order/matrix.json) · [标量证据](../../../runs/t817_direction_control/t1056_order/scalar.json) · [本地收据](../../../runs/t817_direction_control/t1056_order/LOCAL_READBACK.json)','',
       '## 单调性给出的限制','',
       'U 不额外减驱，A 在 3.6 秒起减驱。考察同一臂跨批共享规则。e 是联合预测超过 50 毫米的量，扣除数值容差。s 是旧布局最近邻的局部误差尺度。原本不放行的动作无法仅靠加留量恢复。','',
       '固定规则依据 e 排序，比例规则依据 e/s 排序。更宽的二维规则只要求预测净空提高、尺度不升时不能从许可改为拒绝。若一个不达标样本在相应排序中至少与一个达标样本同样有利，想挡住前者，就得同时挡住后者。每个达标样本只扣一次，逐条反例见独审文件。','',
       '|批次|动作|原规则保留|原误放|固定上界|比例上界|二维单调上界|',
       '|---|---|---:|---:|---:|---:|---:|']
    for h in range(3):
        for j in range(2):
            x=res[j][h];n=len(x['safe'])
            z+=['|'+tag(64*h).split()[0]+'|'+'UA'[j]+'|'+percent(n-len(x['veto']),n)+f'|{len(x["false"])}|'+'|'.join(bound(x,k) for k in ORDER)+'|']
    z+=['','逐批逐臂检查 90% 目标。若上界低于 90%，该规则族在这些已知样本上便无法子组全部达标。没有出现这种情况也无法证明迁移成功。','']
    for k,name in zip(ORDER,['固定','比例','二维单调']):
        z.append('- '+name+'排序中低于 90% 的批次与臂为 '+('、'.join(forbidden[k]) or '无')+'。')
    z+=['','## L47 的跨批反例','',
        '|批次与起点|动作|实测，mm|预测，mm|e，mm|s，mm|e/s|',
        '|---|---|---:|---:|---:|---:|---:|']
    for j,i in [(0,63),(0,175),(0,86),(0,102),(0,110),(1,110),(1,115),(1,171),(1,175)]:
        v=data[j][i]
        z.append(f'|{tag(i)}|{"UA"[j]}|{v["observed"]*1000:.4f}|{(v["e"]+.05+1e-12)*1000:.4f}|{v["e"]*1000:.4f}|{v["s"]*1000:.4f}|{v["e"]/v["s"]:.6f}|')
    assert 63 in res[0][2]['scaled']['witnesses']['175']
    assert '175' not in res[0][2]['absolute']['witnesses'] and '175' not in res[0][2]['partial']['witnesses']
    z+=['','T1049 L63 的 U 实测不足 50 mm，T1055 L47 的 U 是该起点唯一达标动作。L63 的 e 更小，但 s 也更小，除法使它的 e/s 排在 L47 之前。任何按 e/s 单调放行且跨批共享的 U 规则，一旦保住 L47，就会放过旧 L63。调整一个比例系数解决不了这对冲突。按 e 或二维偏序看，这对样本本身没有同样的障碍。','',
        '## 新压力布局带来的额外约束','',
        '下列各项列出原来不受旧两批误放约束、纳入新批误放后才发生冲突的旧达标样本。未用这些信息产生可部署的阈值。','']
    for j in (0,1):
        for k,name in zip(ORDER,['固定','比例','二维单调']):
            ids=[i for x in res[j][:2] for i in x[k]['new_veto']]
            z.append(f'- {"UA"[j]} {name}，新增 {len(ids)} 例，'+('、'.join(tag(i) for i in ids) or '无')+'。')
    assert res[0][1]['partial']['witnesses']=={'86':[63],'102':[63],'110':[63]}
    assert res[1][1]['partial']['witnesses']=={'110':[175],'115':[175]}
    assert len(res[0][0]['safe'])==18 and len(res[0][0]['veto'])==2
    assert res[0][1]['scaled']['ceiling']==12 and res[0][2]['scaled']['ceiling']==25
    z+=['','## 设计含义','',
        '1. 只调比例系数有明确上限。跨批拒绝所有误放时，T1055 的 U 最多 25/28，低于 90%。T1052 的 U 更低，最多 12/20。只看新批内部相互比较会漏掉旧误放约束。', 
        '2. 即便允许任意二维单调边界，T1049 L63 的 U 同时具有更大的预测净空和更小的误差尺度，压过 T1052 L22、L38、L46 三个实际达标的 U，最多保留 17/20。T1055 L47 的 A 同理压过 T1052 L46、L51 两个达标的 A。再加原本漏掉的两例，最多保留 34/38。',
        '3. T1049 的 U 即使不增加留量也只保留 16/18。若要求每批每臂都超过或达到 90%，就必须同时处理原规则的漏保。下一项可证伪的问题是分开预测历史已失守、未来前人不足和未来后人不足后，能否消除这些冲突，又不把已判对的减速病例改错。此处未拟合或验证这个设想。','',
        '上述证明假定同一臂只有 e 和 s 两个输入，共用规则且不放宽原规则的拒绝。它没有排除更多可观测特征、改变点预测或重做历史判别的办法。各批分别为 8 个布局，每个布局内的镜像、速度和两臂均相互关联。','']
    z+=['','## Interpretation for the manuscript','',
       'This retrospective audit compares order restrictions, without fitting a new threshold. A ratio-based permission rule for U cannot both retain the uniquely safe U action at T1055 L47 and reject the unsafe U action at T1049 L63. Dividing by a smaller estimated error scale reverses their clearance ordering. This is a counterexample to a shared monotone ratio rule on the observed panels. Even a rule monotone in both predicted clearance and decreasing uncertainty cannot retain more than 17/20 safe U actions or 34/38 safe A actions on T1052 under the same zero-error constraint across panels. These bounds assume that previously rejected actions cannot be recovered. They do not preclude other representations or establish their generalization.','',
       f'三批共 192 个旧起点，零新增物理、拟合和 Actor 更新。独立程序从不同的许可与净空计算路径重建局部尺度及逐一冲突，{"GPU 额外交叉核对全部冲突矩阵。" if chk["gpu"]["enabled"] else "CPU 两路核对。"}本地读回，远端未核。']
    value='\n'.join(z)+'\n'
    for link in re.findall(r'\]\(([^)]+)\)',value):assert (D/link).is_file()
    guard();DST.mkdir()
    with DOC.open('x') as fp:fp.write(value)
    assert DOC.read_text()==value
    write(DST/'EXIT.json',dict(**proc(),source=_sha(seal),forbidden=forbidden))
    fs=[Path(__file__).resolve(),DOC,seal,DST/'EXIT.json']
    assert sum(p.stat().st_size for p in fs)+read(seal)['bytes']<reg['bytes_max']
    t.receipt(fs,DST/'LOCAL_READBACK.json');print(value,_sha(DST/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
