"""Write the report from the independently reconstructed counts."""
import os,math,fcntl,re,datetime
from pathlib import Path
import numpy as np
from t1027_audit import s,R,D,H,OUT,PRE,ROOT,REG,E,AUTH,read,write,t,fixed,guard,base,ARMS,_sha,_retired
from t1027_stats import NAMES,MODELS
from t1027_figure import FIG
DOC=D/'T1027_EARLY_RESULTS.md'
PAPER=D/'T1027_PAPER_NOTE.md'
LABEL=['原控制','1.0 秒减驱','1.0 秒增驱','0.8 秒增驱','同号转向','异号转向','增驱加同号转向','增驱加异号转向']
MODES=['分人净空','直接回归','去显式速度','多数类']
def pct(v):
    return '无分母' if v is None else f'{v:.1%}'
def interval(v):
    return '无分母' if v[0] is None else f'[{v[0]*100:+.1f}, {v[1]*100:+.1f}]'
def ids(xs):return '、'.join(f'H{i}' for i in xs) or '无'
def label(s0):return LABEL[NAMES.index(s0)]
def yn(v):return '通过' if v else '未通过'
def fmt(v):return ' / '.join(str(j) for j in v)
def pair(v):return ' / '.join(f'{j:+.2f}' for j in v)
def emit(path,lines):
    assert path in [DOC,PAPER] and not (OUT/'LOCAL_READBACK.json').exists()
    if path.exists():
        old=path.read_text()
        assert old.startswith('# 提前预警与单拍干预' if path==DOC else '# One-step warning')
        tmp=OUT/(path.name+'.new')
        with tmp.open('x') as fp:fp.write('\n'.join(lines)+'\n')
        os.replace(tmp,path)
    else:
        with path.open('x') as fp:fp.write('\n'.join(lines)+'\n')
def dataset():
    a=s.end('check');rows=s.end('read');info=read(AUTH);g=read(PRE/'audit/RESULT.json')
    guard()
    assert a['state']=='AUDIT_PASS' and g['state']=='AUDIT_PASS' and not a['missing'] and not a['actor_updates']
    assert len(rows)==len(a['cases']['three_failed'])+sum(any(k['clear'] for k in r['arms'][:3]) for r in rows)==80
    assert all(_retired(*(read(f)[k] for k in ('pid','ticks'))) for f in OUT.rglob('START.json'))
    for name,x in info['previous'].items():assert _sha(R/name/'LOCAL_READBACK.json')==x['receipt']['sha256']
    ledgers=[l for rec in info['previous'].values() for l in rec['ledgers'].values()]+[a['ledger']]
    led=dict(pauses=sum(len(v['pauses']) for v in ledgers),samples=sum(v['samples'] for v in ledgers),waves=[v['waves'] for v in ledgers])
    total=a['totals'];assert total['n']==640 and total['steps']==sum(r['steps'] for row in rows for r in row['arms'])
    C=a['cases'];perf=a['performance'];p=perf['all']['split'];b=perf['all']['direct']
    pos=p['cm'][0]+p['cm'][1]
    assert pos==len(C['three_failed'])
    return a,rows,info,g,led,total,C,perf,p,b,pos
def render():
    a,rows,info,g,led,total,C,perf,p,b,pos=dataset()
    rear=C['original_rear'];n=len(rear);z=a['panels'];arms=z['all'];K=a['paired']
    cases=[rows[i]['arms'][0] for i in rear]
    notes=[]
    if cases:
        lead=np.array([[r['first_breach']-.8,r['steps']/500-.8] for r in cases if r['first_breach'] is not None])
        assert len(lead)==len(cases)
        notes.append(f"原控制后碰的 {n} 个起点中，预警时后人有回波 {sum(v['rear_beams'][4]>0 for v in cases)} 个。由 0.8 秒到原控制首次低于 50 mm 的中位时间为 {np.median(lead[:,0]):.3f} 秒，到碰撞为 {np.median(lead[:,1]):.3f} 秒。此时间来自事后轨迹，提前一拍专指相对 1.0 秒干预时点。")
    hist=g['panels']
    assert g['gpu']['enabled'] and a['gpu']['enabled'] and led['waves']==[[0]]*5
    intro=[f"# 提前预警与单拍干预　H 组独审结果","",
    f"**完整性独审通过。提前预警{yn(a['warning_pass'])}事前条件，转向协同{yn(a['synergy_pass'])}事前条件。** 真实 Actor 更新 0，优化器更新 0。每条轨迹只施加指定动作并交回冻结控制器，预警未用于控制。没有训练后闭环增益证据。","",
    f"80 个全新起点中，{pos} 个在 1.0 秒的原控制、减驱和增驱三种方案下均未安全到达。0.8 秒分人读出识别出 {p['cm'][0]} 个，漏报 {p['cm'][1]} 个，误报 {p['cm'][2]} 个。在原控制后碰的 {n} 个起点中报警 {len(p['rear_hits'])} 个。五种提前干预中至少有一种安全到达的有 {len(C['any_early_clear'])}/{pos}，其中原控制后碰的有 {len(C['rear_some_early_clear'])}/{n}。这是回看全部分支才知道的覆盖上限。","",
    "[事前判据](T1026_EARLY_PROTOCOL.md) · [一手依据和反例](T1026_EARLY_SOURCES.md) · [论文补证](T1027_PAPER_NOTE.md) · [上轮 G 组](T1025_JOINT_RESULTS.md)","",
    "![H 组预警与八臂比较](T1027_EARLY_INTERVENTION.png)","","## 预警究竟识别了什么","",
    "每 0.2 秒一包，只用截至 0.8 秒的五包观测。由 270° 激光圆弧、目标相对角和车体量估计两个行人的状态。0.6 到 0.8 秒的差分估速使用近似坐标对齐，不能当成真实航向。无相机、真值 ID、地图位置、布局标签、未来指令和策略编号输入。预测按每臂两人取最小净空、再在三臂取最大值，低于 50 mm 报警。阴性要求至少一臂到达且全程三人净空均达标。三臂失守涵盖净空不足，不能等同碰撞，也不表示所有可能动作都已无解。","",
    f"历史 C–F 每次整批留出 192 个起点，另以 C–F 检查已见 G。随后以 C–G 共 {g['n']} 个起点重估并冻结。H 按布局独立生成，每个起点的全部八臂始终配对。40 个常规与 40 个后人近快、前移 40 mm 的富集布局各含两种控制器和两种镜像组合各 10 个。两组同时改变多项条件，组间差异不能归因于单一位移、速度或横距。","",
    "|历史面板|三臂失守|分人命中 / 漏报 / 误报 / 正确排除|直接回归同序|分人误报仅小安全|","|---|---:|---|---|---:|"]
    for name,h in hist.items():
        v=h['metrics']['split'];u=h['metrics']['direct']
        intro.append(f"|{name}|{sum(v[:2])}|{fmt(v[:4])}|{fmt(u[:4])}|{v[6]}/{v[7]}|")
    intro+=["",f"H 特征可用 {a['valid']}/80。去速度对照删除显式速度和预计到达时间，其他几何量仍可携带时序信息。直接回归与分人使用同一二次特征和正则强度。下表区间以独立布局为单位，常规与压力组各抽 40 个、有放回配对重复 10000 次，取 2.5% 和 97.5% 分位。百分点区间未作多重性校正。","",
    "|H 方法|命中 / 漏报 / 误报 / 正确排除|召回率|特异度|精确率|平衡准确率|原后碰报警|仅小安全误报|","|---|---|---:|---:|---:|---:|---:|---:|"]
    for mode,txt in zip(MODELS,MODES):
        q=perf['all'][mode]
        intro.append(f"|{txt}|{fmt(q['cm'])}|{pct(q['recall'])}|{pct(q['specificity'])}|{pct(q['ppv'])}|{pct(q['balanced'])}|{len(q['rear_hits'])}/{n}|{len(q['false_small'])}/{len(q['unique_small'])}|")
    intro+=["",f"分人减直接的平衡准确率差为 {(p['balanced']-b['balanced'])*100:+.2f} 个百分点，95% 区间 {interval(b['split_minus_ci'])}。优势条件{yn(a['superior'])}。分人独对 {ids(C['split_right_direct_wrong'])}，直接独对 {ids(C['split_wrong_direct_right'])}。分人漏报 {ids(p['fn'])}，误报 {ids(p['fp'])}，其中仅小安全误报 {ids(p['false_small'])}。","",
    "|分人分层|命中 / 漏报 / 误报 / 正确排除|召回率|特异度|原后碰漏警|","|---|---|---:|---:|---|"]
    for k,desc in zip(['ordinary','stress','original_controller','alternate'],['常规','压力','原控制器','替代控制器']):
        v=perf[k]['split']
        intro.append(f"|{desc}|{fmt(v['cm'])}|{pct(v['recall'])}|{pct(v['specificity'])}|{ids(v['rear_missed'])}|")
    gateNames=['阳性至少 15','阴性至少 15','覆盖至少 95%','召回至少 85%','特异度至少 85%','原后碰至少 6','原后碰零漏警']
    intro+=['','预警逐项判定为'+'，'.join(f'{k} {yn(v)}' for k,v in zip(gateNames,a['recognition'].values(),strict=True))+'。','',*notes,'',
        '## 物理对照和安全交换','',f"640 条共 {total['steps']:,} 步，独立复核 {total['decisions']:,} 个动作记录。每次在 tanh 前改变一拍，驱动量 ±0.40、转向量 ±0.31，保持 0.2 秒后回到该臂原有冻结策略。后碰指与初始后方行人的碰撞，未标定车身撞击部位。表内后五项在 0.8 秒施加，负、正为原生转向扰动符号。",'',
        '|原生干预|到达|安全到达|前碰|后碰|超时|越界|缺测|物理步|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,arm in zip(LABEL[:4]+['负转','正转','增驱加负转','增驱加正转'],ARMS):
        v=a['by_arm'][arm]
        intro.append(f"|{name}|{v['arrival']}|{v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|0|{v['steps']:,}|")
    intro+=['','为消除镜像抵消，下表按转向扰动符号相对前人初始横向侧重排，每列仍是相同 80 个起点。该侧别来自离线标注，不是可部署的选动作规则。安全与后碰分列，其他到达可能不满足净空。','',
        '|镜像归类|全组安全 / 后碰|常规安全 / 后碰|压力安全 / 后碰|三臂失守中达标|原后碰中达标|前 / 后净空中位数 mm|','|---|---:|---:|---:|---:|---:|---|']
    for k,name in zip(NAMES,LABEL):
        both=lambda group:f"{z[group][k]['safe']} / {z[group][k]['rear']}"
        intro.append(f"|{name}|{both('all')}|{both('ordinary')}|{both('stress')}|{z['failed_three'][k]['safe']}/{pos}|{z['rear_collision'][k]['safe']}/{n}|{fmt([round(v,2) for v in arms[k]['median_mm']])}|")
    intro+=['',f"原控制后碰 {ids(rear)}。三臂都后碰 {len(C['rear_three'])} 个，八臂都后碰 {len(C['rear_all_eight'])} 个。原后碰中至少一条提前分支避免任何碰撞 {len(C['rear_some_early_no_contact'])}/{n}，至少一条达到安全到达 {len(C['rear_some_early_clear'])}/{n}。三臂失守后八臂仍全部未达标 {len(C['all_eight_fail'])} 个。",'',
        '|从基准到干预|消除后碰 / 新增后碰|后碰净减少区间 pp|新增前碰|达标新增 / 损失|达标净增区间 pp|前 / 后净空变化中位数 mm|','|---|---:|---|---:|---:|---|---|']
    i0=intro.index('|从基准到干预|消除后碰 / 新增后碰|后碰净减少区间 pp|新增前碰|达标新增 / 损失|达标净增区间 pp|前 / 后净空变化中位数 mm|')
    cross=['### 原控制已后碰的起点后来怎样了','','以原控制后碰为固定分母，另列碰撞对象转移。发生首次碰撞后终止，不能把前碰后缺失的后人轨迹解释为避开了后人。此表是事后分解，不用于选臂。','',
        '|干预|仍后碰|改为前碰|到达但净空不足|安全到达|超时或越界|','|---|---:|---:|---:|---:|---:|']
    for k,name in zip(NAMES,LABEL):
        v=z['rear_collision'][k];u=v['n']-v['rear']-v['front']-v['arrival']
        assert u>=0 and v['n']==n
        cross.append(f"|{name}|{v['rear']}|{v['front']}|{v['arrival']-v['safe']}|{v['safe']}|{u}|")
    intro[i0:i0]=cross+['','### 同起点得失','']
    for k,v in K.items():
        intro.append(f"|{label(v['base'])} → {label(v['target'])}|{len(v['rear_rescued'])} / {len(v['rear_added'])}|{interval(v['rear_net_ci'])}|{len(v['new_front'])}|{len(v['safe_gain'])} / {len(v['safe_loss'])}|{interval(v['safe_net_ci'])}|{pair(v['front_rear_mm_median'])}|")
    intro+=['',f"提前时点{yn(a['synergy']['timing'])}，同号联合对提前增驱{yn(a['synergy']['combined'])}，同号联合后碰严格少于纯转向{yn(a['synergy']['better_than_steer'])}。主比较要求基准后碰至少 6 例，净减少区间下限大于零，无新增前碰且不丢失原有安全到达。",'']
    for k,v in a['interaction'].items():
        intro.append(f"以联合减纯转、再减提前增驱并加回原控制计算交互，{label(k)}的后碰率交互区间 {interval(v['rear']['ci'])} 个百分点，达标率交互区间 {interval(v['safe']['ci'])} 个百分点。")
    intro+=['','## 实测响应','', '路径速度由相邻 2 ms 位置增量的模累加后除以 0.2 秒。相邻拍比较与同一时段原控制比较分列。驱动指令的正负不能替代物理加减速。原控制行用 0.8 秒作参照点。','',
        '|干预|前拍 / 当拍速度中位数 m/s|相对前拍加 / 减|同拍比原快 / 慢|同拍速度差中位数 mm/s|1.2 秒纵 / 横位移差中位数 mm|','|---|---|---:|---:|---:|---|']
    for name,k in zip(LABEL,NAMES):
        v=a['detail'][k]
        intro.append(f"|{name}|{fmt([round(u,4) for u in v['speed_pre_post_median']])}|{v['later_faster']} / {v['later_slower']}|{v['relative_faster']} / {v['relative_slower']}|{v['diff_mm_s']:+.2f}|{pair(v['xy12_mm'])}|")
    intro+=['','横移正向按前人初始横向侧归一。每行 80 个起点，差值绝对值不超过 10⁻⁹ m/s 记平，其数为 80 减两列相应计数之和。','',
        '## 独审和原件','',
        f"独立进程另解压几何与物理流，复核决策前缀、干预、碰撞对象、全部到达标签和时间。以标量单项式重建已冻结分数，最大差 {a['forecast_max_abs']:.3g} m。历史特征双路最大差 {g['feature_max']:.3g}。历史 QR 与 H 配对重抽均已在 GPU 复核。共核对 {info['inputs_checked']:,} 个去重登记输入。五个并行阶段均使用 16 名工人同批执行。共监测 {led['samples']:,} 次，Stage 工人暂停、恢复各 {led['pauses']} 次。Phase 仅读资源元数据，未操作其任务。远端未核。",'',
        '[T1026 独审](../../../runs/t817_direction_control/t1026_early/audit/RESULT.json) · [冻结系数](../../../runs/t817_direction_control/t1026_early/FROZEN.json) · [H 事前预测](../../../runs/t817_direction_control/t1027_intervention/PREDICTIONS.json) · [物理原件索引](../../../runs/t817_direction_control/t1027_intervention/score/RESULT.json) · [逐起点独审](../../../runs/t817_direction_control/t1027_evidence/read/RESULT.json) · [汇总与区间](../../../runs/t817_direction_control/t1027_evidence/check/RESULT.json) · [登记与进程](../../../runs/t817_direction_control/t1027_evidence/READBACK_INPUTS.json)']
    best=[]
    for r in rows:
        if r['arms'][0]['contact']!=1:continue
        arrivals=[v for v in r['arms'][3:] if v['outcome']=='arrival']
        if not arrivals:continue
        q=max(arrivals,key=lambda v:min(v['gap']))
        best.append((r['id'],1000*min(q['gap']),int(q['gap'][1]<q['gap'][0])))
    assert [r[0] for r in best]==C['rear_some_early_no_contact']
    q1,median,q3=np.quantile([r[1] for r in best],[.25,.5,.75])
    high=max(r[1] for r in best);rb=sum(v[2] for v in best)
    assert ids(p['fn'])=='H10' and ids(p['fp'])=='H74' and C['any_early_clear']==[1,9,73]
    assert a['paired']['late_large__early']['rear_rescued']==[62] and a['paired']['late_large__early']['rear_added']==[14]
    assert a['paired']['late_large__early']['safe_loss']==[42]
    assert all(r['arms'][0]['contact']!=1 or r['layout']=='stress' for r in rows)
    assert z['stress']['original']['safe']==0 and all(z['stress'][k]['safe']==0 for k in NAMES)
    assert all(a['detail'][k]['relative_faster']==80 for k in NAMES[3:])
    scored=read(H/'PREDICTIONS.json')['scores']
    error_lines=[]
    for j in [10,74]:
        actual=[1000*min(r['gap']) for r in rows[j]['arms'][:3]]
        error_lines.append(f"|H{j}|{fmt([round(v,2) for v in actual])}|{1000*scored[j][0]:.2f}|{1000*scored[j][1]:.2f}|{'漏报' if j==10 else '误报'}|")
    intro[3:4]=[intro[3],'','**两个目标需要分开判断。** 直接回归在 H 组 80 个起点上全部判对。分人模型也通过了预警条件，但尚无优于直接回归的证据。压力组 40 个起点三臂全失守，且包揽全部原控制后碰，无法在该组估计特异度。去显式速度的模型也报出了全部 36 个原控制后碰。不能据此断言模型已学会识别后方碰撞，或排除布局捷径。']
    intro[intro.index('## 物理对照和安全交换'):intro.index('## 物理对照和安全交换')]=['### 两个预警错例','',
        '|起点|原、减、增实际全程最小净空 mm|分人预测最佳 mm|直接预测最佳 mm|分人错误|','|---|---|---:|---:|---|',*error_lines,'',
        'H74 是三臂中仅减驱安全的唯一例子，实测刚超门槛约 0.15 mm。不能按这一个样本选阈值，也不能宣称已经保住减速判断。H10 和 H74 的四个带转向分支均发生前碰。','']
    intro[intro.index('## 独审和原件'):intro.index('## 独审和原件')]=['## 后碰还差多少净空','',
        f"以下为事后诊断。固定 36 个原控制后碰起点，{n-len(best)} 个在五个提前分支里全部碰撞。另 {len(best)} 个各取无碰撞到达分支中最高的全程最小净空，中位数仅 {median:.2f} mm，四分位范围 {q1:.2f}–{q3:.2f} mm，最大 {high:.2f} mm。这些最好分支中 {rb} 个受后人限制，{len(best)-rb} 个受前人限制。该统计已经允许事后挑最好的一条，仍未达 50 mm。",'',
        '相对 1.0 秒增驱，提前一拍在 H62 消除了后碰，却在 H14 新增后碰，还丢失 H42 的安全到达。H1、H9、H73 是三臂失守后能由联合干预达标的三个起点，均来自常规组。压力组没有一条轨迹达标。','',
        '仅动转向时，两种符号下 80 个起点的实测路径速度都高于同拍原控制。1.2 秒时，纵向位移差中位数约 13 mm，横向位移差中位数的绝对值不到 1 mm。仅改转向指令仍会改变纵向运动，现有比较无法分清转向几何与速度变化各自的作用。','',
        '下一项可证伪问题是，在累计纵向位移相近时，转向能否独立增加后方净空且不增加前碰。先核执行器映射和车体参考点，再固定同位移的纯驱动与转向对照，并加入既有安全与不安全起点交错的压力布局。在取得新的支持前，保留直接回归作为基准，不接入策略。本项未登记、未运行。','']
    emit(DOC,intro)
    timing=K['late_large__early'];joint=K['early__joint_same'];opp=K['early__joint_opposite']
    lines=['# One-step warning and paired action interventions in crossing encounters','',
    '## Scope and estimand','',
    'We tested whether five observations spaced 0.2 s apart could anticipate failure of a fixed set of three controls. Each of 80 new layouts was evaluated under the frozen original continuation and one-step increases or decreases in drive at 1.0 s. A branch qualified if it reached the goal while maintaining a minimum clearance of 50 mm over its entire trajectory. A positive label means none of these three branches qualified. It does not imply inevitable collision or infeasibility of every control sequence. The 80 layouts are the independent units. Their 640 trajectories share initial conditions within each layout.','',
    'The ordinary and stress strata each contain 40 independent layouts, balanced across mirrored crossings and two frozen controllers. The stress distribution enriches near, fast crossings by the pedestrian initially behind the vehicle while shifting the longitudinal geometry. Its incidence cannot estimate operational prevalence. The original controller and the alternative controller are historical frozen checkpoints. No actor update or online selection occurred.','',
    '## Observations, fitting and separation','',
    'The readout uses five packets ending before the command at 0.8 s. It combines the observed 270-degree range scan with ego and relative-goal signals. Circle fits and the last two observations estimate pedestrian motion, using an approximate relative-goal rotation. No pedestrian identifier, future action, true pose or controller identity enters the feature vector. Eighteen standardized features and their upper-triangular pairwise products yield 189 penalized terms. The intercept is unpenalized. The ridge penalty is 0.001 times the number of observed training layouts and variants counted as rows. Models were trained on 960 starts from 240 historical layout families. Panel G had already informed the hypothesis. Only panel H was new for this test. All predictions were recorded and hashed before the 560 intervention branches were run.','',
    'The six-output model predicts clearance for the two crossing pedestrians under each candidate action. It takes the smaller of the two estimates within each action and the largest resulting margin across actions. Values below 50 mm trigger a warning. A matched direct regressor predicts the best minimum clearance in one step. A reduced-input control removes explicit speeds and arrival times. The warning never determines which control is applied.','',
    '## Paired results','',
    f"Of {pos} positive starts, the six-output model flagged {p['cm'][0]} and missed {p['cm'][1]}. It raised {p['cm'][2]} false alarm among {80-pos} negatives. Sensitivity was {pct(p['recall'])} and specificity was {pct(p['specificity'])}. Balanced accuracy was {pct(p['balanced'])} versus {pct(b['balanced'])} for direct regression. The 95% paired percentile interval for their difference was {interval(b['split_minus_ci'])} percentage points. We used 10,000 layout resamples, preserving stratum sizes. The intervals are descriptive and unadjusted for multiple comparisons.",'',
    f"The original continuation collided with the initially trailing pedestrian in {n} layouts. The warning identified {len(p['rear_hits'])} of those layouts. The comparison concerns pedestrian identity and does not identify the surface of impact. Increasing drive at 1.0 s produced {arms['late_large']['rear']} rear-pedestrian collisions, compared with {arms['early']['rear']} when applied at 0.8 s. The earlier intervention prevented a rear-pedestrian collision in H62 but introduced one in H14. Its paired net reduction interval was {interval(timing['rear_net_ci'])} percentage points. It gained {len(timing['safe_gain'])} qualifying arrivals and lost {len(timing['safe_loss'])}.",'',
    f"At 0.8 s we also tested steering alone and steering combined with increased drive in both directions. Each perturbation was held for 0.2 s. Perturbations of 0.40 in drive and 0.31 in steering were applied before the hyperbolic tangent. We grouped signs by the initial lateral side of the front pedestrian only after collection. The same-sign combination produced {arms['joint_same']['rear']} rear-pedestrian collisions and {arms['joint_same']['safe']} qualifying arrivals. The opposite-sign combination produced {arms['joint_opposite']['rear']} and {arms['joint_opposite']['safe']}, respectively. Relative to early drive alone, the same-sign combination lost {len(joint['safe_loss'])} qualifying arrivals and introduced {len(joint['new_front'])} front-pedestrian collisions. The corresponding opposite-sign counts were {len(opp['safe_loss'])} and {len(opp['new_front'])}.",'',
    f"Among the {pos} starts where all three reference branches failed, {len(C['any_early_clear'])} had at least one qualifying early branch. Among the {n} original rear-pedestrian collisions, {len(C['rear_some_early_no_contact'])} could avoid contact under at least one early branch and {len(C['rear_some_early_clear'])} could satisfy the full clearance and arrival criterion. Because rollouts end at first contact, collision with the front pedestrian can censor the later encounter. In the original rear-collision subset, {z['rear_collision']['joint_same']['front']} same-sign and {z['rear_collision']['joint_opposite']['front']} opposite-sign combined interventions instead ended in front-pedestrian contact. These unions use outcomes unavailable to a deployed agent. They bound coverage of the tested set only.",'',
    '## Interpretation','',
    f"The prespecified warning screen {'passed' if a['warning_pass'] else 'failed'}. The separate superiority screen against direct regression {'passed' if a['superior'] else 'failed'}. The timing and coordination screen {'passed' if a['synergy_pass'] else 'failed'}. A successful warning does not establish an effective intervention. The trial did not test a policy trained on this warning signal, repeated intervention, external acceptance, open-world navigation or camera integration. Neither the warning nor the side labels were supplied to the actor.",'',
    '[Protocol](T1026_EARLY_PROTOCOL.md) · [Audited tables and case identifiers](T1027_EARLY_RESULTS.md) · [Figure](T1027_EARLY_INTERVENTION.png) · [Prior manuscript, unchanged](auro_20261216/Manuscript.pdf)']
    lines[lines.index('## Interpretation'):lines.index('## Interpretation')]=['## Error analysis and limits of attribution','',
        'All 40 stress layouts had a positive three-branch label. All 36 original rear-pedestrian collisions occurred in this stratum. The reduced-input model also flagged all 36. Specificity within the stress stratum is therefore undefined, and detecting a three-branch failure cannot be equated with specifically predicting a rear-pedestrian collision. Both errors of the six-output model occurred on ordinary layouts. H74 was the only layout where reduced drive alone qualified among the three reference branches. Its clearance exceeded the cutoff by about 0.15 mm.','',
        f"In a post hoc analysis of the {len(best)} original rear-collision layouts with at least one contact-free early arrival, the best observed clearance per layout had a median of {median:.2f} mm (interquartile range {q1:.2f} to {q3:.2f} mm) and a maximum of {high:.2f} mm. The initially trailing pedestrian limited the best branch in {rb} of these layouts. The other {n-len(best)} layouts had a collision under every early intervention.",'',
        'Steering alone increased measured path speed relative to the original command in every layout for both signs. At 1.2 s, the median longitudinal offset was approximately 13 mm while the absolute median lateral offset was below 1 mm. A future displacement-matched drive control could distinguish steering geometry from longitudinal motion. The present design cannot separate those mechanisms.','']
    emit(PAPER,lines)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);guard();render()
