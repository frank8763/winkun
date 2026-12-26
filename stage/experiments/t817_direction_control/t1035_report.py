"""Report only, using closed records from the locked comparison."""
import fcntl,math,os,statistics
import numpy as np
from t1035_audit import s,guard,OUT,H,PRE,R,D,ROOT,ARMS,read,AUTH,REG,_sha,E,t,base,fixed,_retired,write
from t1035_plot import NAMES,MODES,TITLES,FIG,FIG2
from t1035_recount import classify
DOC=D/'T1035_THRESHOLD_RESULTS.md';NOTE=D/'T1035_PAPER_NOTE.md'
LAB=['C','B','A','U']
def ok(x):return '通过' if x else '未通过'
def num(x,p=2):return f'{x:.{p}f}' if x is not None and abs(x)>=.5*10**(-p) else f'{0:.{p}f}' if x is not None else '—'
def med(x,p=2):return num(x[1] if x is not None else None,p)
def ci(x,m=100):return '['+', '.join(f'{b*m:+.2f}' for b in x['bounds'])+']' if x['bounds'][0]!=None else '—'
def ids(xs):return '、'.join(f'L{i:02d}' for i in xs) or '无'
def seq(xs):return ' / '.join(map(str,xs))
def units(x):return ' / '.join(num(z) for z in x) if x is not None else '—'
def label(v):return dict(S='达标',M='不足',R='后碰',F='前碰',T='超时',B='越界')[classify(v)]
def packets():
    a=s.end('check');rows=s.end('read');info=read(AUTH);fit=s.end('fit');physical=read(H/'audit/RESULT.json')
    assert a['state']=='AUDIT_PASS' and physical['state']=='AUDIT_PASS' and a['independent']['passed']
    assert len(rows)==64 and a['missing']==0 and not a['actor_updates']
    for f in OUT.rglob('START.json'):
        v=read(f);assert _retired(v['pid'],v['ticks'])
    logs=[*info['ledgers'].values(),*a['ledger'].values()]
    env=dict(pauses=sum(len(l['pauses']) for l in logs),samples=sum(l['samples'] for l in logs),
             waves=[len(l['waves']) for l in logs],overlap=sum(l['overlap_samples'] for l in logs))
    return a,rows,info,fit,physical,env
def pairrow(key,v):
    i,j=map(int,key.split('_'))
    def n(k):return len(v[k])
    return f"|{LAB[i]} → {LAB[j]}|{n('gain')} / {n('loss')}|{ci(v['safe_ci'])}|{n('extra_front')} / {n('extra_rear')}|{n('rear_to_front')}|{n('original_gain')} / {n('original_loss')}|{ci(v['original_ci'])}|"
def generate():
    a,rows,info,fit,phys,env=packets()
    tb=a['tables'];Z=tb['all'];U=tb['original_rear'];P=a['paired'];p=P['1_2'];u=P['3_2']
    m=a['mechanics'];T=a['totals'];w=a['risk'];e=w['early'];l=w['late'];sp=a['speed']
    o=l['metrics']['temporal'];b=l['metrics']['joint'];x=e['metrics']['split'];fo=l['future_only']
    preds=read(OUT/'FORECAST.json')['predictions']
    def n(v,*keys):return seq(len(v[k]) for k in keys)
    def controls(key):return seq(Z[key])
    def line(k,j):
        v=a['by_arm'][k]
        return f"|{LAB[j]} {NAMES[j]}|{v['arrival']}|{v['clear']}|{v['arrival']-v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|0|{v['steps']:,}|"
    def grp(k,name):
        v=tb[k]
        return f"|{name}|{v['n']}|{v['layouts']}|{seq(v['safe'])}|{seq(v['front'])}|{seq(v['rear'])}|"
    def share(v):return f"{len(v['right'])}/{v['n']}" if v['n'] else '无样本'
    def counter(v):
        return f"{v['n']}（{v['layouts']} 布局） · {n(v,'right','wrong','tie')}"
    def metric(k,v):
        return f"|{k}|{num(v['mae'],3)} / {num(v['rmse'],3)}|{n(v,'correct','opposite','missed')}|{n(v,'tied','spurious')}|{n(v,'kept','both_safe','false_both')}|{n(v,'unsafe_release','rear_unsafe')}|{share(v['gain'])}|{share(v['loss'])}|"
    titles=dict(constant='常量',direct='直接回归',blind='去显式速度',split='原分人',temporal='分段分人',known_H='诊断 · 真实历史',joint='接触事件监督')
    head='|读出|MAE / RMSE（毫米）|真变对 / 反 / 误平|真平对 / 误报|双达标保留 / 真实 / 误放|A 误放 / 其中原后碰|新增判对|损失判对|\n|---|---:|---:|---:|---:|---:|---:|---:|'
    join='\n'.join
    def table(obj):return head+'\n'+join(metric(titles[k],v) for k,v in obj['metrics'].items())
    def mechrow(v):
        a=['正','负'][v['source']];c=['负','正'][v['sign']]
        return '|'+a+'侧源 · '+c+'转|'+ '|'.join(units(x['absolute'][1] if x['absolute'] else None) for x in v['blocks'])+'|'
    gr=e['group'];events=gr['events'];modes=['unchanged','split','direct','blind','events']
    nam=dict(unchanged='始终不变',split='分人净空',direct='直接回归',blind='去显式速度',events='新增事件监督')
    def result(v):return n(v,'tp','fn','fp')
    def grow(k):
        z=gr[k]
        return f"|{nam[k]}|{result(z['gain'])}|{result(z['loss'])}|{len(z['conflict'])}|{result(z['start_gain'])}|{result(z['start_loss'])}|{len(z['unsafe_gain'])}|"
    def eventrow(k,name):
        z=l['events'][k]
        return f"|{name}|{len(z['actual'])}|{z['layouts']}|{result(z)}|{ids(z['fn'])}|{ids(z['fp'])}|"
    def item(i):
        v=rows[i]['arms'];r=preds[i];ee=r['early'];ll=r['late']
        flags=lambda x:seq('是' if v>=.5 else '否' for v in x)
        return f"|L{i:02d}|{i//8+1} / {'正' if i%2==0 else '负'} / {i%8//2}|{seq(label(z) for z in v)}|{units([1000*min(z['gap']) for z in v])}|{flags(ee['cross']) if ee else '缺测'}|{flags([ll['breach'],*ll['hit']]) if ll else '缺测'}|{num(l['delta_mm'][i],3)}|{seq(num((ll[k][1]-ll[k][0])*1000,3) for k in ['temporal','joint']) if ll else '缺测'}|"
    def hits(g):return f"{len(g['tp'])}/{len(g['actual'])}" if g['actual'] else '无样本'
    def gate(obj,keys):
        assert len(keys)==len(obj['criteria'])
        return '，'.join(f"{name}{ok(passed)}" for name,passed in zip(keys,obj['criteria'].values()))
    def perc(z):return f"{sum(z['criteria'].values())}/{len(z['criteria'])}"
    def match(kk):return len(set(b['tied'])&set(l[kk]))
    def absent(k):
        return '、'.join(map(str,[i+1 for i in k])) or '无'
    labels1=['有效观测','两类支持','两类召回','误报不增','至少一类改善']
    labels2=['有效观测','真平局支持','真平局识别','非平局保留','双达标保留','双达标误放','A 误放','至少一项误放下降','MAE 区间']
    stage=' / '.join(ok(k) for k in m['passed'][1:])
    gapCI=ci(l['temporal_minus_joint'],1)
    gstats=l['events']
    ncrit=read(OUT/'FROZEN.json')['model']['late']
    cn=f"""# 提前增驱的安全得失、整段通道交换与未来接触监督

T1034–T1035 · 新独立布局 · [事前协议](T1034_FACTOR_PROTOCOL.md) · [先例与反例](T1034_FACTOR_SOURCES.md) · [英文补证]({NOTE.name}) · [物理登记](T1034_FACTOR_AUTHORIZATION.json) · [离线登记](T1035_THRESHOLD_AUTHORIZATION.json)

**结论**　早期事件判断{ok(e['strict'])}（{perc(e)}），晚期接触监督{ok(l['strict'])}（{perc(l)}）。整段只换驱动、只换转向、同时换两者的相对残差条件依次为 {stage}。严格机械镜像{ok(m['strict'])}。本轮仅测试固定干预和离线预测，真实 Actor 和价值网络更新均为 0，不能推断训练后闭环提升。

## 1　同场物理结局

常规、过渡、压力布局分别 2、2、4 个。每个布局镜像两侧，每侧四种未来。前后人于 0.5 秒独立改变速度，保留同侧相同历史。两套冻结网络在各层均分，每个起点只用一套。C 原控制，B 在 0.8 秒增驱，A、U 在 0.2 秒增驱。B、A 均于 3.6 秒减驱至 6 秒，U 取消该段减驱。驱动偏移加在 tanh 前。每臂 64 条，全程与三人净空均不低于 50 毫米且达到终点才达标。

|条件|到达|安全到达|到达但不足|前碰|后碰|超时|越界|缺测|物理步|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{join(line(k,j) for j,k in enumerate(ARMS))}

|组别|起点|布局|达标 C / B / A / U|前碰 C / B / A / U|后碰 C / B / A / U|
|---|---:|---:|---|---|---|
{join(grp(k,z) for k,z in [('ordinary','常规'),('transition','过渡'),('stress','压力'),('original_rear','原后碰'),('original_safe','原安全'),('positive','正侧'),('negative','负侧'),('v0','前慢后慢'),('v1','前慢后快'),('v2','前快后慢'),('v3','前快后快')])}

|配对|安全新增 / 损失|净增区间（百分点）|新增前碰 / 后碰|后碰转前碰|原后碰新增 / 损失|原后碰净增区间（百分点）|
|---|---:|---:|---:|---:|---:|---:|
{join(pairrow(k,v) for k,v in P.items())}

B → A 新增 {ids(p['gain'])}，损失 {ids(p['loss'])}，新增前碰 {ids(p['extra_front'])}。原后碰 {U['n']} 例中，A 到达仍不足 {U['short'][2]} 例，U 转前碰 {U['front'][3]} 例。原后碰子集的区间中，分母为空的抽样次数为 {p['original_ci']['empty']}，已排除。

## 2　相同观测下跨越安全阈值的可能性

到 0.5 秒四臂各自的同侧观测、动作和物理前缀按字节一致。16 个布局侧组中 {len(sp['reversal'])} 组在不同未来发生 A−B 净空差正负反转，涉及 {sp['reversal_layouts']} 个布局。等权方向最少错 {sp['directional_floor']}/{sp['nonzero']}，差值 MAE 下界 {num(sp['mae_floor_mm'],3)} 毫米。只切换前人、后人分别反转 {len(sp['effects']['front']['flips'])}/32、{len(sp['effects']['rear']['flips'])}/32。既出现仅 A 达标又出现仅 B 达标的组数为 {len(sp['threshold_reversal'])}。

旧批 128 个起点的 32 组观测用于拟合。早期只读 0、0.2 秒两包，每组两个标签分别表示是否存在至少一个获益分支、是否存在至少一个损失分支。判别线 0.5。另列各臂净空在 50 毫米处跨线的基线。真实新增 {len(events['gain']['actual'])} 组、{events['gain']['layouts']} 个布局，真实损失 {len(events['loss']['actual'])} 组、{events['loss']['layouts']} 个布局。三元组均为检出 / 漏报 / 误报。把组判断套回各分支的列只描述错配，不用其选择动作。最后一列指预测可能新增、但对应起点 A 未达标。

|读出|组新增|组损失|双阳性组|起点新增|起点损失|新增提示下 A 不达标|
|---|---:|---:|---:|---:|---:|---:|
{join(grow(k) for k in modes)}

{gate(e,labels1)}。早期有效 {len(e['valid'])}/64。以下方向计数与阈值事件分开。连续量单位为毫米。双达标误放指同时预测两臂安全但至少一臂不达标。

{table(e)}

![组内阈值变化]({FIG.name})

**互斥反例**　布局 7 正侧的 L48 和 L54 早期输入完全相同。L48 只有 B 达标，L54 只有 A 达标。这里“只有”限于 B 和 A。即使获益和损失两种可能都已识别，依靠该历史的一次二选一仍无法同时保住两条分支。早期特征缺测 {ids(e['missing'])}，均属于常规布局。物理记录完整，不能将特征缺测的无报警解释为模型正确识别安全。

## 3　驱动与转向单独交换

双方慢速的 8 对布局中保留 {len(m['valid'])} 对，因短窗接触排除的布局为 {absent(m['censored'])}。0.8 秒转向同号 {len(m['same_sign'])}/8。用对侧 B 的整段驱动或翻号转向替换，施加侧别归一的 ±0.31 单拍扰动，每块减去自身无扰动轨迹。下表给出两侧纵移响应差绝对值的中位数，每格按 1.0 / 1.2 / 2.8 秒排列，单位毫米。

|来源与扰动|本侧|只换驱动|只换转向|联合替换|
|---|---:|---:|---:|---:|
{join(mechrow(v) for v in m['contrasts'])}

相对条件要求至少 6 对，原中位差至少 1 毫米，两种来源和扰动符号全部低于原差的 20%。逐步纵横最大误差为 {units(m['absolute_max'])} 毫米，严格容差 0.10 毫米。本侧无扰动回放最大原始误差为 {m['err']:.3g}。替换是复制状态上的离线干预，不等于车辆动力学在任意命令下对称。

## 4　把历史不足、未来接触和未接触净空分开

晚期输入来自前五包及 3.6 秒动作前车况。先用旧批共同前缀拟合历史 H，并为 U、A 分别拟合未来 F。新头另判历史不足和未来接触。无接触时的连续读出分别只在 {ncrit['free0']['n']}、{ncrit['free1']['n']} 例旧批无接触样本上估计。预测有接触的臂未来最小值置 0，历史不足报警时拒绝两臂放行。连续差仍按历史和未来取小。所有头使用相同的开发集标准化规则和岭系数 0.001n。历史截至第 1800 步，接触标签对所属段的接触者取小后归零。

晚期有效 {len(l['valid'])}/64，A−U 真平局 {len(l['ties'])} 例，涉及 {l['tie_layouts']} 个布局。历史限制的平局命中 {match('history_dominant_ties')}/{len(l['history_dominant_ties'])}，双碰命中 {match('both_hit')}/{len(l['both_hit'])}，零分母无证据。方向容差 10⁻⁹ 米。缺测计平、拒绝放行，连续误差只计有效样本。真实历史行仅作定位。

{table(l)}

|事件|真实阳性|布局|检出 / 漏报 / 误报|漏报起点|误报起点|
|---|---:|---:|---:|---|---|
{join(eventrow(k,name) for k,name in [('past','历史不足'),('U','U 接触'),('A','A 接触'),('both','双碰')])}

分段减联合头的差值 MAE 配对区间为 {gapCI} 毫米。{gate(l,labels2)}。原分段判对而新判错的起点为 {ids(l['regressions'])}，新增判对为 {ids(l['fixes'])}。联合头把 A 误判为安全的起点为 {ids(b['unsafe_release'])}，丢失原分段双达标保留的起点为 {ids(sorted(set(o['kept'])-set(b['kept'])))}。

![通道交换及晚期判断]({FIG2.name})

**误报代价**　L13 和 L15 两次 U 接触误报与两次新增双达标漏保完全重合。联合头在这两例的绝对差值误差分别为 {num(abs((preds[13]['late']['joint'][1]-preds[13]['late']['joint'][0])*1000-l['delta_mm'][13]))} 和 {num(abs((preds[15]['late']['joint'][1]-preds[15]['late']['joint'][0])*1000-l['delta_mm'][15]))} 毫米。该批没有 A 接触或双碰阳性，不能据此宣称识别了双碰。下一轮先只读检查早期观测为何无法形成特征，以及接触决策把多大连续误差变成置零误差，不调整当前门槛。

## 5　证据边界与独审

试验只有 8 个独立布局，层内最少 2 个布局，镜像和速度组合不能算作独立重复。按布局分层重抽 10,000 次，种子 1034，95% 区间仅作描述。无闭环读出、相机、全场、外验、晋升、推送或投稿，保留既有稿件。仅用 270° 激光和本车状态。事件输出是岭回归分数，未经概率校准。

物理 {T['steps']:,} 步和 192 个复制窗 {a['auxiliary']:,} 步。独立程序复算 {a['ncontrol']:,} 拍留存控制、{a['independent']['event_tables']} 张事件表、{a['independent']['model_tables']} 张连续读出及方向表、{a['independent']['bootstrap_intervals']} 个区间。模型先锁定再读取观测，预测先锁定再解压结局。QR 使用{'空闲 GPU' if fit['gpu']['enabled'] else 'CPU'}，重抽矩阵核对使用{'空闲 GPU' if a['gpu']['enabled'] else 'CPU'}。Stage 16 名工人，六阶段批次数 {seq(env['waves'])}，暂停和恢复各 {env['pauses']} 次，Phase 仅读资源元数据。远端未核。

[物理结果](../../../runs/t817_direction_control/t1034_factor/audit/RESULT.json) · [物理收据](../../../runs/t817_direction_control/t1034_factor/LOCAL_READBACK.json) · [冻结参数](../../../runs/t817_direction_control/t1035_evidence/FROZEN.json) · [预测](../../../runs/t817_direction_control/t1035_evidence/FORECAST.json) · [逐例解压](../../../runs/t817_direction_control/t1035_evidence/read/RESULT.json) · [独立汇总](../../../runs/t817_direction_control/t1035_evidence/check/RESULT.json) · [复算代码](../../../experiments/t817_direction_control/t1035_recount.py)

## 附表　64 个起点

组合 0–3 分别对应前慢后慢、前慢后快、前快后慢、前快后快。净空及差值单位为毫米。

|起点|布局 / 侧 / 组合|C / B / A / U|四臂净空|新增 / 损失报警|历史不足 / U 碰 / A 碰|真实 A−U|分段 / 联合预测 A−U|
|---|---|---|---|---|---|---:|---:|
{join(item(i) for i in range(64))}
"""
    en=f"""# Safety threshold crossings under matched observation histories

[Protocol](T1034_FACTOR_PROTOCOL.md) · [Full tables and exceptions]({DOC.name}) · [Locked predictions](../../../runs/t817_direction_control/t1035_evidence/FORECAST.json)

We reserved eight new layouts for evaluation. Each had two mirrored sides and four continuations with independently switched crossing speeds. This produced 64 starts and 256 fixed-control trajectories. The 50 mm safe-arrival criterion included the entire history. Layout-stratified resampling used 10,000 draws. The two smallest strata contained only two independent layouts each, so intervals are descriptive.

The original controller, the 0.8 s increase with a later decrease, the earlier 0.2 s increase with the same decrease, and the early increase without that decrease achieved {controls('safe')} safe arrivals, respectively. Front collisions numbered {controls('front')} and rear collisions {controls('rear')}. Advancing the increase gained {len(p['gain'])} safe arrivals and lost {len(p['loss'])}, with a paired 95% interval of {ci(p['safe_ci'])} percentage points. Among {U['n']} original rear collisions, {U['safe'][1]} and {U['safe'][2]} reached the clearance criterion with the two respective timings.

Early features were unavailable in 16 of 64 starts, all in the ordinary stratum. One matched history contained opposite exclusive safety outcomes for B and A across two continuations. The event readout used 32 historical groups comprising 128 starts. At 0.2 s, the targets were whether any of four matched continuations would yield a gain or a loss. In 16 held-out groups, it recovered {len(events['gain']['tp'])} of {len(events['gain']['actual'])} gains and {len(events['loss']['tp'])} of {len(events['loss']['actual'])} losses. False positives numbered {len(events['gain']['fp'])} and {len(events['loss']['fp'])}. The joint early criterion {'passed' if e['strict'] else 'failed'}. A zero denominator provides no evidence of sensitivity.

In 192 copied-state windows, replacing only drive, only steering, or both met the prespecified relative residual criterion in {seq(sum(v['blocks'][j]['retained'] for v in m['contrasts']) for j in (1,2,3))} of four source and sign combinations, respectively. The strict pointwise mirror criterion {'passed' if m['strict'] else 'failed'}.

The late readout separately predicted historical breach, future contact and contact-free clearance. Correct ties changed from {len(o['tied'])} to {len(b['tied'])} of {len(l['ties'])}. Correct non-tie directions changed from {len(o['correct'])} to {len(b['correct'])} of {64-len(l['ties'])}. Jointly safe cases retained changed from {len(o['kept'])} to {len(b['kept'])} of {len(b['both_safe'])}. False safe calls for the early increase followed by a decrease changed from {len(o['unsafe_release'])} to {len(b['unsafe_release'])}. The paired 95% interval for baseline minus new contrast MAE was {gapCI} mm. The late criterion {'passed' if l['strict'] else 'failed'}. These predictions were evaluated offline. No actor was updated and no learned closed-loop improvement was tested.
"""
    return cn,en
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        assert not DOC.exists() and not NOTE.exists() and FIG.is_file() and FIG2.is_file()
        for path,value in zip([DOC,NOTE],generate()):
            assert '__' not in value
            with path.open('x') as f:f.write(value)
            assert path.read_text()==value
            print(path.name,len(value),_sha(path))
