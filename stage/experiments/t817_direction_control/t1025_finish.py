"""Recover the G manuscript tables using only the sealed files and retained recount."""
import fcntl
import re
from t1025_verify_records import (
    R, D, E, DEV, PHYS, TEST, DEST, CHECK, DOC, PAPER, FIG, RECEIPT,
    ARMS, GROUPS, MODES, LABELS, RECEIPTS, read, sha, run, ROOT,
)


def ids(values):
    return '、'.join(f'G{i}' for i in values) or '无'


def ratio(group, part='full'):
    counts = group[part]
    return f"{counts['hit']}/{counts['n']}" if counts['n'] else '无样本'


def errors(entry):
    z = entry['active']['accepted']
    return f"{z['n']-z['hit']}/{z['n']}"


def report(data, verified, audit, dev):
    physical = data['physical']
    summary = audit['summary']
    checks = verified['resources']
    result = ["""# 联合残差与独立迁移检验 · G 组

**联合方案通过 2/8 项条件，保留原分人模型。** 48 个独立新布局提供 192 个起点。两个模型在 184 个有效起点上都判对 180 个，错在完全相同的四处。联合方案降低了相对强直接回归的平均绝对误差，与原分人相比差值区间跨零。真实 Actor 更新 0，优化器更新 0。实际轨迹由事前指定的控制器和探测动作产生，闭环收益尚待验证。

[事前协议](T1023_JOINT_PROTOCOL.md) · [方法先例与反例](T1023_JOINT_SOURCES.md) · [论文英文补证](T1025_PAPER_NOTE.md) · [三区保留稿](auro_20261216/Manuscript.pdf) · [前一轮结果](STAGE_ALGORITHM_DECISION_20261216.md)

![预测区间覆盖与三种动作达到安全净空的数量](T1025_TRANSFER.png)

## 为什么方向正确仍可能不安全

在 109/192 个起点上，原控制、减小驱动和增大驱动均未达到安全到达标准。其中 103 个有明确风险排序，联合方案判对 101 个。**这 101 次正确判断只表明风险较小的方向选对了。** 在所测的三个动作里，仍然找不到一条达到 50 mm 门槛的分支。该统计由封存轨迹事后交叉核对，其他动作、转向或更早干预仍待验证。

|交会位置|三臂全部不安全|恰好一臂安全|恰好两臂安全|三臂全部安全|
|---|---:|---:|---:|---:|"""]
    for shift, label in [('0.0','原位'), ('0.04','沿前向轴前移 40 mm')]:
        counts = verified['descriptive']['n_safe_by_group'][shift]
        result.append('|' + label + '|' + '|'.join(map(str,counts)) + '|')
    result.append("""
后方碰撞共 18 条，涉及前移组的 7 个起点。G61、G63、G95、G183、G191 三臂碰撞，两个干预代价均饱和为 1，风险差为零，按协议退出方向分母，同时计入总误差和碰撞统计。G119 的原控制和减小驱动碰撞，G176 的减小驱动碰撞。两者增大驱动虽到达，最近净空仅 2.76 和 6.13 mm。位置组使用不同布局，分层结果只描述相关性。G 后的数字对应本批原记录 L 的起点序号。

## 第一步 · 布局外校准与冻结

T1023 仅用 T997、T1001、T1003 的 144 个开发布局。六个外折各留出 24 个布局，其余 120 个布局按五折生成 480 条样本外残差。每路完成 36 次四输出求解。最终冻结 T1007 全量权重和 576 条外折残差。每条残差以小驱动前人、小驱动后人、大驱动前人、大驱动后人的顺序加回四列净空预测。逐动作取最近人，经 0 至 100 mm 线性截断映射为风险，风险差 Δ 等于小驱动风险减大驱动风险，正值偏好增大驱动。

联合方法保留同一起点的四列残差，独立对照将两动作的边际分布取笛卡尔积，并保留每个动作内部两人的相关性。两种方法的期望风险差相同。均值相对原分人的变化源于取最小值和截断后再平均。跨动作相关性可以改变方差、概率、区间和弃判排序。Brier 分数比较预测的正号概率与实际正号，越低越好，概率统计给平局半票。

|开发折外|MAE|RMSE|方向正确|Brier|
|---|---:|---:|---:|---:|""")
    for key, name, bk in [('split','原分人',None),('joint','联合残差','brier'),('joint','拆开动作','independent')]:
        d = dev[key]
        prob = f'{dev[bk]:.6f}' if bk else '—'
        result.append(f"|{name}|{d['mae']:.6f}|{d['rmse']:.6f}|{d['correct']}/{d['n']}|{prob}|")
    result.append(f"""
开发折外 90% 经验区间覆盖 {dev['covered']}/{dev['n']}，平均宽度 {dev['width']:.6f}。双路回归最大差 {data['development']['max_fold_error']:.3g}，概率与区间等分布统计最大差 {data['development']['law_error']:.3g}。开发结果只作描述。

## 第二步 · 新布局、控制器与传感器扰动

T1024 每布局四个起点，交叉改变同一行人的远近和快慢。变动人、控制器与交会位置分成八组，每组 6 个布局。每条轨迹始终使用指定的 T979 冻结控制器。输入为 270° 激光、48 束、6 帧，间隔 0.2 秒。探测分支在 1 秒处固定转向，将驱动的 tanh 前数值减小或增大 0.40，维持 0.2 秒再交回原控制器。实测速率变化比较探测拍与前一拍平均速率。

|分支|到达|安全到达|碰撞|超时|越界|缺测|步数|减速 / 加速 / 平局|
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for k, label in ARMS.items():
        arm, speed = physical['by_arm'][k], data['speed'][k]
        result.append(f"|{label}|{arm['arrival']}/192|{arm['clear']}/192|{arm['collision']}|{arm['timeout']}|{arm['boundary']}|{192-arm['n']}|{arm['steps']:,}|{speed['down']} / {speed['up']} / {speed['ties']}|")
    result.append(f"""
总计 {physical['totals']['steps']:,} 个物理步。192 个起点前缀均安全。安全到达要求完成到达且全程净空至少 50 mm。方向要求前缀安全且 |Δ| ≥ 0.01。预测绝对值 ≤ 10⁻¹² 计平局，不得分。安全子集使用全部起点。T1025 两路各读取 576 条记录，零拟合。扰动仅在预测输入上添加标准差 1 mm 的高斯误差，六帧各束独立，同布局四格共享，原无回波保持 6 m，轨迹与真值固定。

### 全量预测和相同覆盖率下的错误

每次先从全部起点中按置信度保留 ⌊0.9n⌋ 个，同分按起点序号排序，再计其中有效方向的错误。全组每法保留 172 个、弃判 20 个。置信度为 |2p−1|，原分人和八网络强直接采用风险差绝对值。每个子组单独排序。方向错误包含平局。下表区间为绝对误差的 5% 和 95% 分位点。

|记录|方法|MAE|RMSE|全量方向正确|错向 / 平局|保留后方向错误|Brier|平均预测方差|绝对误差区间|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for mode, label in MODES.items():
        for key, name in LABELS.items():
            entry = summary[mode]['scores']['all'][key]
            active = entry['active']['full']
            brier = f"{entry['brier']:.6f}" if 'brier' in entry else '—'
            variance = f"{entry['variance']:.6f}" if 'variance' in entry else '—'
            lo, hi = data['panels'][mode]['absolute_error_90'][key]
            result.append(f"|{label}|{name}|{entry['mae']:.6f}|{entry['rmse']:.6f}|{ratio(entry['active'])}|{len(active['miss'])} / {len(active['ties'])}|{errors(entry)}|{brier}|{variance}|[{lo:.5f}, {hi:.5f}]|")
    result.append("""
按 48 个完整布局配对重抽 2,000 次，固定种子 2026121625。差值使用联合减对照，负数有利于联合。区间为探索性分位区间，未作多重校正。

|原始记录|差值|95% 区间|联合较好 / 较差布局数|
|---|---:|---:|---:|""")
    for key, label in [('split','MAE 对原分人'), ('mlp','MAE 对强直接'), ('brier','Brier 对拆开动作')]:
        v = data['panels']['clean']['paired'][key]
        lo, hi = v['ci']
        result.append(f"|{label}|{v['delta']:+.7f}|[{lo:+.7f}, {hi:+.7f}]|{v['wins']} / {v['losses']}|")
    result.append("""
### 减速误判和安全判断

原始记录中，原分人与联合均在 G2、G9、G32 应减小驱动时判为增大，G52 反向误判。G2 和 G32 三臂都达不到净空阈值，G9 和 G52 三臂均安全。加入测距扰动后，联合相较原分人纠正 G36，原先判对的起点全部保留，G132 从平局变为错向。下表净空单位为毫米，p 为联合方法偏好大驱动的概率。

|起点|原控制|减小驱动|增大驱动|实测 Δ|联合 Δ|p|联合是否弃判|
|---|---:|---:|---:|---:|---:|---:|---|""")
    cases = {item['i']: item for item in data['panels']['clean']['details']}
    for i in [2,9,32,52,162]:
        v = cases[i]
        c, small, large = verified['descriptive']['minima_mm'][str(i)]
        result.append(f"|G{i}|{c:.2f}|{small:.2f}|{large:.2f}|{v['truth']:+.5f}|{v['pred']['joint']:+.5f}|{v['prob']:.4f}|{'是' if 'joint' in v['abstain'] else '否'}|")
    result.append("""
G9 的小驱动比大驱动多 8.57 mm 净空，联合方法仍给大驱动 97.22% 的概率。G162 是唯一只有小驱动安全的起点，减小驱动后超过阈值约 0.65 mm，四种方法都判断正确。G66、G108、G110 的原控制也安全。下表仅小、仅大比较两种干预。三臂唯一小还要求原控制不安全。弃判列为每种方法全组固定弃判的 20 个起点在各子集中的数量。

|记录|方法|子集|全量正确|错向编号|平局编号|保留后正确|保留后错向 / 平局|弃判|
|---|---|---|---:|---|---|---:|---:|---:|""")
    subsets = {'small':'应小', 'large':'应大', 'low':'两干预仅小', 'low_nominal':'仅小且原亦安全',
               'unique':'三臂唯一小', 'high':'两干预仅大'}
    for mode, label in MODES.items():
        for key, name in LABELS.items():
            scores = summary[mode]['scores']['all'][key]
            for tag, title in subsets.items():
                group = scores[tag]
                f, kept = group['full'], group['accepted']
                result.append(f"|{label}|{name}|{title}|{ratio(group)}|{ids(f['miss'])}|{ids(f['ties'])}|{ratio(group,'accepted')}|{len(kept['miss'])} / {len(kept['ties'])}|{len(group['abstained'])}|")
    result.append("""
### 布局内配对

主反转 37 对来自 20 个布局，同向 140 对来自 48 个布局。主配对包含同距变速与同速变距，冲突对单列远快与近慢。双中指一对起点的两端都判对。保留列为原分人已双中的配对里，联合仍双中的比例。拆开动作与联合的全量方向完全相同。

|记录|变动人|配对|类型|布局|对数|原分人|强直接|联合|保留|
|---|---|---|---|---:|---:|---:|---:|---:|---:|""")
    for mode, label in MODES.items():
        for side, person in [('front','前方'),('rear','后方')]:
            for tag, title in [('primary','主配对'),('speed','同距变速'),('distance','同速变距'),('conflict','远快与近慢')]:
                for typ, kind in [('reverse','反转'),('same','同向')]:
                    pair = summary[mode]['pairs'][side][tag+'_'+typ]
                    keep = f"{pair['kept']}/{pair['split']}" if pair['split'] else '无样本'
                    result.append(f"|{label}|{person}|{title}|{kind}|{pair['layouts']}|{pair['n']}|{pair['split']}|{pair['mlp']}|{pair['joint']}|{keep}|")
    result.append("""
### 迁移与经验区间

前移组与替代控制器组交叉，各自使用 24 个布局。四个交叉小组各 12 个布局。唯一小一列给出支持数。替代控制器和前移组均没有三臂唯一小病例，因此这两组的安全保留条件没有检验力。区间为风险差的经验 5% 至 95% 分位区间，宽度单位为风险差。

|记录|分组|原分人方向|强直接方向|联合方向|唯一小例数|联合覆盖|平均宽|保留后错误，原 / 强 / 联合 / 拆开|
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
    for mode, label in MODES.items():
        for tag, title in GROUPS.items():
            s = summary[mode]['scores'][tag]
            ci = s['interval']
            err = ' · '.join(errors(s[key]) for key in LABELS)
            result.append(f"|{label}|{title}|{ratio(s['split']['active'])}|{ratio(s['mlp']['active'])}|{ratio(s['joint']['active'])}|{s['joint']['unique']['full']['n']}|{ci['covered']}/{ci['n']} ({ci['covered']/ci['n']:.1%})|{ci['width']:.6f}|{err}|")
    for mode, label in MODES.items():
        ind = data['panels'][mode]['independent_interval']
        result.append(f"\n{label}记录的拆开动作区间覆盖 {ind['covered']}/192，平均宽度 {ind['width']:.6f}。")
    result.append(f"""
## 事前条件逐项核对

|条件|判定|依据|
|---|---|---|
|完整性|通过|双路特征均齐全，最大数值差 {audit['maximum']:.3g}|
|方向概率|未过|Brier 差的区间跨零|
|等覆盖选择|未过|联合与拆开动作均错 1/167，未严格降低|
|平均误差|未过|相对强直接有改善，相对原分人 MAE 上升 0.000111|
|反转与同向|未过|后方同距变速反转涉及 9 布局，原分人已经 10/10，联合 10/10，严格超越在本批不可达|
|安全子集|未过|原判对均保留，三臂唯一小只有 1 例，低于至少 4 例的要求|
|迁移|通过|替代控制器和前移组方向持平，扰动多对 1 个。唯一小的支持量依次为 0、0、1|
|区间覆盖|未过|全体 83.9%，替代控制器和前移各 84.4%，扰动 78.1%，均低于 85%|

工具核验通过和预测门槛分开记录。原法达到上限、稀有病例支持不足与数值退化分别解释。联合残差不接入 Actor。下一项可证伪的问题是，能否在决策前识别两个探测动作都无法达到净空门槛的情况，同时保留只有减小驱动安全的起点。若开展新检验，需要独立开发划分、足量的唯一安全病例及预先锁定的错放和错拒指标。

## 独审与材料

物理逐帧核查、两路冻结预测和独立标量复算均已完成。标量程序从三个分支的原始结果重建真值和安全集合，复核概率、弃判、配对、区间及八项条件。这里的独审为本地程序复算。首次文稿导出误读开发摘要，写出逐例核算后中止。尝试修复时报告源一度偏离登记散列，已按原 SHA-256 逐字节恢复。独立收尾程序只使用已存结果。原件与结果均保留，远端未核。

开发、仿真、预测三个登记进程及 {verified['retired_records']} 条启动记录均已按 PID 和启动时钟核退。{verified['inputs']:,} 个去重输入散列和四份收据逐件核对通过。CPU 8–15、24–31，四个并行阶段各 16 工人同批。共 {checks['samples']:,} 次采样，{checks['overlap_samples']} 次观察到重叠，仅 Stage 工人暂停、恢复各 {checks['pauses']} 次。开发、物理读回、预测复核均在 GPU 空闲时使用 RTX 5060 Laptop。Phase 仅读取资源元数据。

[开发审计](../../../runs/t817_direction_control/t1023_joint/AUDIT.json) · [物理轨迹索引](../../../runs/t817_direction_control/t1024_timing/LOCAL_READBACK.json) · [物理独审](../../../runs/t817_direction_control/t1024_report/DETAIL.json) · [预测原件](../../../runs/t817_direction_control/t1025_transfer/estimate/RESULT.json) · [预测冷审](../../../runs/t817_direction_control/t1025_transfer/audit/RESULT.json) · [独立逐例复算](../../../runs/t817_direction_control/t1025_evidence/CHECK.json) · [退出与资源核验](../../../runs/t817_direction_control/t1025_evidence/EXIT_AND_HASH.json) · [文稿导出故障](../../../runs/t817_direction_control/t1025_evidence/REPORT_FAILURE.json)
""")
    return '\n'.join(result)

def save_once(path, payload):
    content = payload.encode('utf-8')
    if not path.exists():
        with path.open('xb') as fp:
            fp.write(content)
    assert path.read_bytes() == content, path


def close():
    run.guard()
    verified = read(DEST / 'EXIT_AND_HASH.json')
    assert verified['local_readback'] and verified['retired_records'] == 78
    assert sha(CHECK) == read(DEST / 'REPORT_FAILURE.json')['retained_check_sha']
    assert run.pin_files() == read(run.SEAL)['inputs']
    for folder, digest in RECEIPTS.items():
        assert sha(folder / 'LOCAL_READBACK.json') == digest
    checked = read(CHECK)
    audit = read(TEST / 'audit/RESULT.json')
    assert checked['gates'] == audit['summary']['gate']
    body = report(checked, verified, audit, read(DEV / 'AUDIT.json')['summary'])
    assert body.count('应小|') == 8 and body.count('同距变速|') == 8
    assert '通过 2/8' in body and '161/192' in body and '150/192' in body
    links = set()
    for doc, content in [(DOC,body), (PAPER,PAPER.read_text())]:
        for target in re.findall(r'\]\(([^)]+)\)', content):
            path = (doc.parent / target).resolve()
            assert path.is_relative_to(ROOT) and (path.is_file() or path == DOC), target
            links.add(path)
    save_once(DOC, body)
    files = {p for parent in [D,E] for p in parent.iterdir() if p.is_file() and p.name.lower().startswith(('t1023_', 't1024_', 't1025_'))}
    records = [folder / 'LOCAL_READBACK.json' for folder in RECEIPTS]
    evidence = links | files | set(records) | {CHECK, DEST / 'EXIT_AND_HASH.json', DEST / 'REPORT_FAILURE.json'}
    evidence.update({PHYS / 'score/RESULT.json', PHYS / 'audit/RESULT.json', DEV / 'JOINT.json'})
    run.guard()
    if not RECEIPT.exists():
        run.t.receipt(sorted(evidence), RECEIPT)
    run.t.check_receipt(RECEIPT)
    assert {ROOT / item['path'] for item in read(RECEIPT)['members']} == evidence
    def size(*folders):
        return sum(p.stat().st_size for folder in folders for p in folder.rglob('*') if p.is_file())
    budgets = [size(DEV),size(PHYS,run.REPORT),size(TEST,DEST)+sum(p.stat().st_size for p in files)]
    assert all(v < cap*2**20 for v,cap in zip(budgets,[12,960,52])) and sum(budgets) < 2**30
    print('REPORT',len(evidence),len(links),budgets,sum(budgets),sha(RECEIPT))


if __name__ == '__main__':
    with (R / '.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        close()
