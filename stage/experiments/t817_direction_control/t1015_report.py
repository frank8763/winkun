"""One post-exit assembly of the Stage D audit and its reproducible supplement."""
import re,io,subprocess,sys
from PIL import Image
from t1015_trial import *
import t1015_check as recount
import t1015_supp as supp
DEST=R/'t1015_evidence'
DOC=D/'T1015_JOINT_RESULTS.md'
NOTE=D/'T1015_STUDY_D_EN.md'
FIG=D/'T1015_JOINT.png'
ZIP=D/'Stage_Study_D_S3_20261216.zip'
ENFIG=D/'T1015_FIGURE_D.png'
REL='../../../runs/t817_direction_control/'
NAMES={'direct':'直接岭','mlp':'强直接 ReLU','sorted':'排序净空','split':'原分人','joint':'联合监督','no_motion':'去运动量','speed_only':'仅估速','T998':'旧记忆头'}
SIDES={'front':'前方','rear':'后方'}
KINDS={'speed':'同距变速','distance':'同速变距','conflict':'远快对近慢'}
GATES={'rmse':'RMSE 低于四对照','paired_mae':'四个配对区间均低于零','low':'仅减小安全','complete':'几何和速度齐全',
       'front_reverse':'前方主反转','rear_reverse':'后方主反转','front_same':'前方同向保持','rear_same':'后方同向保持'}
for side,label in SIDES.items():
    for factor,name in KINDS.items():GATES[side+'_'+factor]=label+name
def hit(z):return f"{z['correct']}/{z['n']}"
def pc(x):return '—' if x is None else f"{x:.1%}"
def ids(xs):return '、'.join(f'L{i:02d}' for i in xs) or '无'
def ci(v):return '[%.6f, %.6f]'%tuple(v)
def group(r,k):return r[k]['both'] if r['n'] else '—'
import t1015_objective as objective
GATES.update(increment_error='增量 · 误差可靠下降',increment_pairs='增量 · 后方冲突改善且同向保持',increment_safe='增量 · 安全判断保持且方向不降')
def ratio(row,k):
    return str(row[k]['both'])+'/'+str(row['n']) if row['n'] else '—'
def mark(y):return '过' if y else '未过'
def render(phys,a,x,his):
    d=a['summary'];gen=d['start']['all'];arms=gen['arms'];sp=d['speed']
    old=arms['split'];cand=arms['joint'];strong=arms['mlp'];lo=cand['low_only']
    v='通过' if d['passed'] else '未通过'
    dev=read(R/'t1013_joint/AUDIT.json');g=dev['descriptive_C'];s0=his['split'];s1=his['joint']
    cl=gen['vs']['split'];cmp=x['arms']['split']
    rear=d['sides']['rear']['conflict_reverse']
    lines=['# 联合监督能否保住两种驱动动作的净空排序？','',
       f"**新 D 组独立数值复核通过，科学联合判据{v}（{sum(d['gate'].values())}/17）。** 原分人法到联合监督，方向 {hit(old['active'])} → {hit(cand['active'])}，后方冲突反转双中 {ratio(rear,'split')} → {ratio(rear,'joint')}，两干预仅小安全 {hit(old['low_only'])} → {hit(lo)}。联合减原分人 MAE 差为 {cl['delta']:+.6f}，95% 区间 {ci(cl['ci'])}。",'',
       '所有分支均由冻结控制器续行。预测器只做离线判断，真实 Actor 更新 0 次，未验证闭环收益。只用 270° 激光历史、车体与给定动作特征。未加相机、未跑全场，未做外部验收、晋升、推送或投稿。','',
       '![D 组配对误差、反转双中与安全判断](T1015_JOINT.png)','',
       '## 1　训练目标和未见布局的方向能否同时改善','',
       '原方法预测两种动作各自相对前、后行人的最小净空。联合方法保留同样的 21 维输入与四列输出，增加两项损失。第一项惩罚两动作净空差的平方误差，第二项对有效方向施加 1 mm 间隔的平方铰链。训练按实测最近行人计算两项损失，推断按各动作预测净空的最小值计算代价。两项打包比较，不能拆分归因。','',
       f"在全量训练样本上，按实测最近行人取列的净空差 RMSE 从 {s0['gap_rmse_mm']:.3f} 降至 {s1['gap_rmse_mm']:.3f} mm。把两组系数都代入同一联合目标，总值从 {s0['total']:.7f} 降至 {s1['total']:.7f}，其中四列净空平方残差和从 {s0['parts']['clearance']:.7f} 升至 {s1['parts']['clearance']:.7f} m²。联合解仍有 {s1['positive_slack']} 个样本未满足 1 mm 间隔。该项是训练集事后分解。",'',
       '|开发区六折留出|样本|原 RMSE|联合 RMSE|原 MAE|联合 MAE|原方向|联合方向|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,title in [('all','全部'),('switch','换最近行人'),('same','最近行人不变')]:
        l,r=[dev['dev'][key][k] for k in ('split','joint')]
        lines.append(f"|{title}|{l['n']}|{l['rmse']:.5f}|{r['rmse']:.5f}|{l['mae']:.5f}|{r['mae']:.5f}|{l['correct']}/{l['active']}|{r['correct']}/{r['active']}|")
    lines+=['',f"训练区按完整布局分折，联合监督折外纠正 {len(his['gained'])} 例，丢失 {len(his['lost'])} 例。两路均做六折和一次定版。低秩修正与增广最小二乘独立求解，最大差 {dev['maximum']:.3g}，复算一阶条件通过。",'',
       f"旧 C 已用于发现问题，只作描述。原分人 RMSE 0.03448，方向 183/190。联合 RMSE {g['metrics']['rmse']:.5f}，方向 {g['metrics']['correct']}/{g['metrics']['active']}，旧错纠正 {ids(g['corrected'])}，新增 {ids(g['lost'])}。两干预仅小安全保住 {len(g['low'])-len(g['low_missed'])}/{len(g['low'])}。新 D 的参数、判据和布局序列均在看 D 的结果前固定，没有利用 C 或 D 回调参数。",'']
    lines+=['## 2　独立物理记录','',
        '48 个新布局中，前后行人各有 24 个布局作为变动对象。另一人全程运动固定。每布局四格是远慢、远快、近慢、近快。第 1 秒前后横距差分别 5、7 cm，速度差分别 0.040、0.046 m/s。各起点内共享前 1 秒，固定转向，仅改变一拍 0.2 秒驱动。安全到达要求到达且全程每 2 ms 核查的净空均至少为 5 cm。','',
        '|分支|到达|安全到达|前撞|后撞|超时|越界|缺测|物理步|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in [('center','原控制'),('drive_a','减小驱动'),('drive_b','增大驱动')]:
        r=phys['by_arm'][k]
        lines.append(f"|{label}|{r['arrival']}|{r['clear']}|{r['front']}|{r['rear']}|{r['timeout']}|{r['boundary']}|{192-r['n']}|{r['steps']:,}|")
    lines+=['',f"总计 {phys['totals']['steps']:,} 步。比较干预前后两个 0.2 秒路程速率窗，减小驱动实测减速 {sp['down']}/{sp['full']}，增大驱动加速 {sp['up']}/{sp['full']}，两者均成立 {sp['down_up']}，按小、原、大严格递增 {sp['ordered']}，缺窗 {sp['missing']}。减小驱动同时增加前方并减少后方净空 {x['opposite_gap']}/192。",'',
        '## 3　误差与方向','',
        '以两人中更小的未来净空 g 米计算代价 clip(1−g/0.10,0,1)。差值为小驱动代价减大驱动代价，负值偏小。全部起点进入误差，方向仅计前缀净空 ≥5 cm 且实测绝对差 ≥0.01 的起点。预测绝对值 ≤1e−12 算平局。','',
        '|方法|RMSE|MAE|绝对误差 P95|最大误差|单布局最大平方误差份额|偏小正确|偏大正确|全部平局|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in NAMES.items():
        r=arms[k];lines.append(f"|{label}|{r['rmse']:.5f}|{r['mae']:.5f}|{r['p95']:.5f}|{r['maximum']:.5f}|{pc(r['max_layout_share'])}|{hit(r['small'])}|{hit(r['large'])}|{r['ties']}|")
    lines+=['','|联合减对照|配对 MAE 差|整布局 95% 区间|逐一删除布局的范围|纠正方向|新错或平局|','|---|---:|---:|---:|---:|---:|']
    for k in ('split','mlp','direct','sorted','speed_only','no_motion','T998'):
        g=gen['vs'][k];z=x['arms'][k]
        lines.append(f"|{NAMES[k]}|{g['delta']:+.6f}|{ci(g['ci'])}|{ci(g['leave_out'])}|{len(z['corrected'])}|{len(z['lost'])}|")
    az=x['base_ci']['mlp']
    lines+=['',f"整布局重抽 2,000 次，保留每个布局的四起点，未校正多重比较。联合减原分人 MAE 更低 / 更高的布局数为 {x['contrasts']['split']['wins']} / {x['contrasts']['split']['losses']}。联合纠正 {ids(cmp['corrected'])}，新增错误或平局 {ids(cmp['lost'])}。原分人减强直接 MAE 差为 {az['delta']:+.6f}，区间 {ci(az['ci'])}，原分人胜 {az['wins']}/48 个布局。几何无解 {len(a['no_geometry'])} 个，标准化超界后截断 {len(a['clipped'])} 个。",'',
       '## 4　把横距和速度分开改变','',
       '主边每布局四对，另列远快对近慢，后者满足远者先过轴。双中要求两端均正确。同距边上两人初始和第 1 秒的真值横距相同，同速边上两人的速度历史相同。未换束表示 0.2–0.8 秒各帧中该行人的激光命中束集合在配对起点间不变。','',
       '|对象|配对|反转对 / 布局|直接岭|强直接|排序|仅估速|原分人|联合|联合未换束双中|联合同向双中|弱差对|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for side,label in SIDES.items():
        q=d['sides'][side]
        for typ,title in KINDS.items():
            r=q[typ+'_reverse'];z=q[typ+'_same'];weak=q[typ+'_weak']['n']
            stable=f"{r['stable_both']['joint']}/{r['stable_n']}" if r['stable_n'] else '—'
            lines.append(f"|{label}|{title}|{r['n']} / {r['layouts']}|"+''.join(str(group(r,k))+'|' for k in ('direct','mlp','sorted','speed_only','split','joint'))+f"{stable}|{ratio(z,'joint')}|{weak}|")
    lines+=['','|对象|主边|对数|直接岭双中|强直接双中|原分人双中|联合双中|相对原分人保留 / 丢失 / 新增|原 / 联合幅度比|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for side,label in SIDES.items():
        for tag,title in [('reverse_all','反转'),('same_all','同向')]:
            z=d['sides'][side][tag];wins=z['vs_split']
            keep=' / '.join(str(len(wins[k])) for k in ('kept','lost','gained'))
            lines.append(f"|{label}|{title}|{z['n']}|"+''.join(str(group(z,k))+'|' for k in ('direct','mlp','split','joint'))+f"{keep}|{pc(z['split']['ratio'])} / {pc(z['joint']['ratio'])}|")
    for side,label in SIDES.items():
        q=d['sides'][side];z=q['conflict_reverse'];r=x['truth_errors'][side]
        lines+=['',f"{label}冲突反转 {z['n']} 对。远选小、近选大双中 {z.get('shortcut_both',0)}，快选大、慢选小双中 {z['large_then_small']}。本侧全起点横距、速度估计 MAE 为 {1000*r['mae'][0]:.3f} mm、{1000*r['mae'][1]:.3f} mm/s，P95 为 {1000*r['p95'][0]:.3f} mm、{1000*r['p95'][1]:.3f} mm/s。"]
    lines+=['','### 单变量规则的正确数上限（补充推导）','',
        '按固定的变量将全部起点拆成互不重叠的二元组。每个有效反转组至少错一个，其余起点全部判对也只能达到下表上限。允许每组任选最有利的符号，因此这是宽松上界。只约束使用两人真实横距或真实速度的确定性函数。该上界为预设的辅助核查，不计入 17 项门槛。','',
        '|范围|有效起点|只用横距上限|只用速度上限|强直接判对|原分人判对|联合判对|','|---|---:|---:|---:|---:|---:|---:|']
    for lab,title in [('all','总体'),('front','前方变动'),('rear','后方变动')]:
        z=x['bounds'][lab];u=z['distance'];b=z['speed']
        lines.append(f"|{title}|{u['active']}|{u['ceiling']}|{b['ceiling']}|{u['correct']['mlp']}|{u['correct']['split']}|{u['correct']['joint']}|")
    lines+=['','幅度比是预测及实测半差绝对值中位数之比。冲突对不合并进主边，每个起点可参加多对。条件规则预先知道变动者。固定真值不意味着估计值完全相同。六帧激光历史、车体响应、动作值、换束与运动组合仍可能提供线索，不能断言模型恢复了相对交会时间。','',
        '## 5　仅减小驱动安全时是否误判','',
        '|安全子集|例数|直接岭正确|强直接正确|原分人正确|联合正确|联合误判|联合平局|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,title in [('low_only','两干预仅小安全'),('low_center_safe','其中原控制也安全'),('low_alone','三臂唯一小安全'),('high_only','两干预仅大安全')]:
        r=cand[key]
        lines.append(f"|{title}|{r['n']}|{arms['direct'][key]['correct']}|{strong[key]['correct']}|{old[key]['correct']}|{r['correct']}|{r['wrong']}|{r['ties']}|")
    lines+=['','安全子集按实际到达与 5 cm 全程净空划分，不以有效方向筛选。两干预仅小安全包含下列全部起点，负号为判断减小驱动更安全。','',
       '|编号|原控制安全|实测小 / 大净空 mm|真实 Δ|强直接 Δ|原分人 Δ|联合 Δ|','|---|---|---:|---:|---:|---:|---:|']
    for r in sp['low']:
        p=r['prediction'];g=r['gaps']
        lines.append(f"|{r['key']}|{'是' if r['center'] else '否'}|{1000*min(g[0]):.2f} / {1000*min(g[1]):.2f}|{r['cost'][0]-r['cost'][1]:+.5f}|{p['mlp']:+.5f}|{p['split']:+.5f}|{p['joint']:+.5f}|")
    lines+=['','## 6　动作排序在哪些起点失效','',
        '报告的是小驱动最小净空减大驱动最小净空，正值偏向减小驱动，与风险差符号相反。下列分层属于事后描述，3 mm 来自旧 C 组后方冲突的误判范围，不能作新阈值。','',
        '|分层|样本|有效方向|原 / 联合方向正确|原 / 联合两动作最近人均正确|原 / 联合净空差 MAE，mm|','|---|---:|---:|---:|---:|---:|']
    for key,label in [('switch','最近人切换'),('same','最近人相同'),('under3','实测绝对差 <3 mm'),('atleast3','实测绝对差 ≥3 mm')]:
        r=x['groups'][key];l,j=r['split'],r['joint']
        if r['n']:lines.append(f"|{label}|{r['n']}|{r['active']}|{l['correct']} / {j['correct']}|{l['both_roles']} / {j['both_roles']}|{l['mm_mae']:.3f} / {j['mm_mae']:.3f}|")
    for k in ('split','joint'):
        z=x['role_check'][k];g=d['gaps'][k]
        lines+=['',f"{NAMES[k]}两动作都认对最近行人 {z['exact']}/192，其中有效方向仍判错或平局 {len(z['miss_despite_exact'])} 例。前 / 后行人各动作净空 MAE 为 {1000*g['front']['mae']:.3f} / {1000*g['rear']['mae']:.3f} mm。"]
    lines+=['','**只作误差定位的事后核对。** 保持四个预测值不变，强制按实测最近人的位置读取两列。该步骤使用未来信息，不是可用的预测器，不能作为部署上限。','',
       '|方法|正常方向正确|按实测最近人取列正确|纠正|新增错误或平局|','|---|---:|---:|---|---|']
    for k in ('split','joint'):
        u=x['role_check'][k]
        lines.append(f"|{NAMES[k]}|{hit(arms[k]['active'])}|{u['oracle_correct']}/{len(x['active'])}|{ids(u['oracle_gained'])}|{ids(u['oracle_lost'])}|")
    lines+=['','下表含两种分人模型任一有效方向错误或平局的全部起点。最近人一栏按小、大顺序写前或后，安全一栏按原、小、大顺序写是或否。','',
        '|起点|变动者及条件|属冲突反转|三臂安全|实测 / 原 / 联合净空差 mm|实测 / 原 / 联合最近人|真实 / 原 / 联合 / 强直接 Δ|','|---|---|---|---|---:|---|---:|']
    wrong=set(x['role_check']['joint']['miss_ids'])|set(x['role_check']['split']['miss_ids'])
    for i in sorted(wrong):
        q=x['cases'][i];p=q['pred'];lab=['远慢','远快','近慢','近快'][i%4]
        side=['前','后'][i//4%2]
        conflict=any(e['factor']=='conflict' and e['group']=='reverse' and i in (e['a'],e['b']) for e in x['comparisons'])
        safety=''.join('是' if val else '否' for val in (q['center'],*q['safe']))
        roles=' / '.join(''.join('前后'[j] for j in w['roles']) for w in (q,q['split'],q['joint']))
        mm=' / '.join(f"{v:+.2f}" for v in (q['actual_mm'],q['split']['mm'],q['joint']['mm']))
        contrasts=' / '.join(f"{v:+.4f}" for v in (q['delta'],p['split'],p['joint'],p['mlp']))
        lines.append(f"|L{i:02d}|{side} · {lab}|{'是' if conflict else '否'}|{safety}|{mm}|{roles}|{contrasts}|")
    lines+=['','## 7　事前判据与作者判断','',
        '|判据|原分人|联合监督|','|---|---:|---:|']
    for k,v in d['gate'].items():lines.append(f"|{GATES[k]}|{mark(x['baseline'][k]) if k in x['baseline'] else '不适用'}|{mark(v)}|")
    for side,label in SIDES.items():
        for typ,minimum in [('speed',6),('distance',3),('conflict',4)]:
            z=d['sides'][side][typ+'_reverse']
            if z['layouts']<minimum:lines+=['',f"**{label}{KINDS[typ]}支持不足。** 有 {z['layouts']} 个反转布局，事前要求至少 {minimum} 个。"]
    lines+=['',f"**重抽序列复核。** 联合监督 17 项使用 D 组序列 2026121615。原分人 14 项的兼容计数调用了 C 组旧代码，沿用了序列 2026121612。本表按协议以 D 序列重新核算原分人。原分人减强直接的旧序列区间是 {ci(az['legacy_ci'])}，与 D 序列相比，14 项判定{'完全相同' if x['baseline']==x['legacy'] else '有差异，详见独立计数'}。两套结果均保留。",'',DISCUSSION,'','## 8　核查与复算材料','']
    logs=[*a['resources'].values(),*read(feat.RAW/'audit/RESULT.json')['resources'].values()]
    assert all(q['pauses']==q['resumes'] and set(q['cpus'])==set(range(8,16))|set(range(24,32)) for q in logs)
    sample_log=[json.loads(row) for root,stages in ((feat.RAW,('center','measure')),(OUT,('raw','cold'))) for j in stages for row in (root/j/'ISOLATION.jsonl').read_bytes().splitlines() if b'"event":"overlap"' in row]
    assert sum(q['overlap_samples'] for q in logs)>=len(sample_log)
    phase=sum(any(owner['group']=='phase' for owner in ev['owners']) for ev in sample_log)
    x.update(resource_checks={'samples':sum(r['samples'] for r in logs),'overlap':sum(q['overlap_samples'] for q in logs),'changes':len(sample_log),'phase':phase,'worker_pauses':sum(r['pauses'] for r in logs),'worker_resumes':sum(r['resumes'] for r in logs),'waves':[q['waves'] for q in logs]})
    lines+=[f"两路分别读取 576 条原始轨迹。退出后物理复核 {phys['frames']:,} 帧。预测审计最大数差 {a['maximum']:.3g}。独立计数器从物理结果和预测重建了 192 条主边、48 条冲突边、布局重抽区间和两套判据。复核由不同实现完成，未委托外部同行。",'',
       f"Stage 仅用 CPU 8–15 和 24–31，每阶段 16 名工人。隔离采样 {sum(r['samples'] for r in logs):,} 次，CPU 同胞出现重叠的采样有 {sum(r['overlap_samples'] for r in logs)} 次。重叠进程集合变化记录 {len(sample_log)} 条，其中 {phase} 条涉及 Phase 资源元数据。Stage 工人暂停和恢复各 {sum(r['pauses'] for r in logs)} 次。Phase 只读资源元数据。开发、物理读回、预测核查启用 GPU 的情况依次为 {' / '.join('是' if r['gpu']['enabled'] else '否' for r in (dev,phys,a))}。服务及 78 个阶段进程均已退出。本地逐件 SHA-256 读回，远端未核。",'',
       '[英文增补](T1015_STUDY_D_EN.md) · [英文图](T1015_FIGURE_D.png) · [S3 复算包](Stage_Study_D_S3_20261216.zip) · [原英文稿，未合并 C 和 D](submission_20261216/Manuscript_Anonymous.pdf) · [旧 C](T1012_FACTORIAL_RESULTS.md) · [联合协议](T1013_JOINT_PROTOCOL.md) · [先例及反证](T1013_JOINT_SOURCES.md) · [四格协议](T1011_TIMING_PROTOCOL.md) · [预测代码锁](T1015_CODE_LOCK.json)','',
       ' · '.join(f'[{name}]({REL}{path})' for name,path in [('开发独审','t1013_joint/AUDIT.json'),('定版权重','t1013_joint/WEIGHTS.json'),('物理原件','t1014_timing/score/RESULT.json'),('物理独审','t1014_report/DETAIL.json'),('逐例预测','t1015_transfer/estimate/RESULT.json'),('冻结独审','t1015_transfer/audit/RESULT.json'),('独立计数','t1015_evidence/CHECK.json'),('复算输出','t1015_evidence/EXPECTED.txt')])]
    return '\n'.join(lines)+'\n'
def english(phys,a,x,his):
    d=a['summary'];z=d['start']['all'];arms=z['arms'];b=x['bounds']['all']
    dev=read(R/'t1013_joint/AUDIT.json')
    out=['# Study D. Does supervising the clearance difference improve action ranking?','',
       '## Objective and comparison','',
       'In Study C, the original person-specific estimator sometimes identified the limiting pedestrian for both actions but reversed their ranking. We evaluated a single modification to the training loss. Both estimators used the same 21 inputs, training-set standardization, clipping at four standard deviations and a quadratic expansion with 253 columns including the intercept. The four outputs were front and rear clearances for smaller and larger drive.','',
       'For each training start, h selects the measured limiting pedestrian for smaller drive with weight +1 and for larger drive with weight −1. Ties select the front pedestrian. With y the four measured clearances, p the predictions, d = hᵀy and t = hᵀp, the additional loss was (t − d)² + I(|Δ| ≥ 0.01) max(0, 0.001 − sign(d)t)². The original sum of squared errors for all four outputs and the ridge penalty of 0.001 times the training sample count on non-intercept squared coefficients were unchanged. All clearance terms use metres. At inference the two predicted minima replace the training roles. Risk is clip(1 − g/0.1, 0, 1) for minimum clearance g. Δ is risk for smaller drive minus risk for larger drive. Negative values favor smaller drive.','',
       f"On the 576 development starts the training clearance contrast RMSE at measured roles fell from {his['split']['gap_rmse_mm']:.3f} to {his['joint']['gap_rmse_mm']:.3f} mm. In six grouped validation folds, risk contrast RMSE rose from {dev['dev']['all']['split']['rmse']:.5f} to {dev['dev']['all']['joint']['rmse']:.5f}. Correct directions fell from 547 to 543 of 558. Study C was inspected before designing this loss and is descriptive only. All seven original errors remained and one additional error occurred there. The candidate was frozen regardless of its validation performance.",'',
       '## Design and results','',
       'Study D used 48 new layouts in the same scripted simulation family. Each layout varied one pedestrian in a distance-by-speed factorial design with four starts. The front pedestrian varied in 24 layouts and the rear pedestrian in 24. Each start had a nominal continuation and two 0.2 s drive perturbations at 1 s, followed by the same frozen recurrent controller. Prediction used six scans over 270 degrees and the prescribed actions. No predictor controlled a trajectory. No coefficients were fitted to Study D.','',
       f"Of 576 trajectories, {phys['totals']['arrival']} reached the goal, {phys['totals']['collision']} ended in collision, {phys['totals']['boundary']} crossed a boundary and {phys['totals']['timeout']} timed out. None were missing. Safe arrival required a minimum clearance of 0.05 m throughout. Nominal, smaller and larger drive yielded "+', '.join(str(phys['by_arm'][k]['clear']) for k in ['center','drive_a','drive_b'])+" safe arrivals respectively. These are intervention outcomes under fixed continuation.",'',
       'Regression includes 192 starts. Direction scores require a prefix minimum of at least 0.05 m and |Δ| ≥ 0.01. Predicted magnitudes at most 10⁻¹² count as ties and receive no credit. Safety subsets include all relevant starts, independently of direction eligibility.','',
       '|Model|RMSE|MAE|Correct direction|Only smaller safe among interventions|Only smaller safe among all three|','|---|---:|---:|---:|---:|---:|']
    for key,title in [('direct','Direct ridge'),('mlp','Direct ReLU ensemble'),('sorted','Sorted clearances'),('speed_only','Estimated speeds only'),('no_motion','Motion features removed'),('split','Original person-specific'),('joint','Joint supervision')]:
        v=arms[key]
        out.append(f"|{title}|{v['rmse']:.5f}|{v['mae']:.5f}|{hit(v['active'])}|{hit(v['low_only'])}|{hit(v['low_alone'])}|")
    out+=['','|Contrast in absolute error|Mean difference|Layout bootstrap 95% interval|Layouts with lower error|','|---|---:|---:|---:|']
    for title,r in [('Joint minus original',x['contrasts']['split']),('Joint minus direct ensemble',x['contrasts']['mlp']),('Original minus direct ensemble',x['base_ci']['mlp'])]:
        out.append(f"|{title}|{r['delta']:+.6f}|{ci(r['ci'])}|{r['wins']}/48|")
    out+=['','Intervals use 2,000 percentile bootstrap draws of whole layouts. They condition on the fitted estimators and controller. No multiplicity correction was applied. Each pair requires two correct directions. The diagonal compares far-fast with near-slow and is excluded from the primary pairs.','',
       '|Pedestrian varied|Pair group|Layouts|Direct ensemble|Original|Joint|','|---|---|---:|---:|---:|---:|']
    for side in ('front','rear'):
        q=d['sides'][side]
        for tag,name in [('reverse_all','Primary reversals'),('same_all','Primary same direction'),('speed_reverse','Distance held, reversed'),('distance_reverse','Speed held, reversed'),('conflict_reverse','Diagonal, reversed')]:
            v=q[tag]
            out.append(f"|{side}|{name}|{v['layouts']}|"+''.join(ratio(v,k)+'|' for k in ('mlp','split','joint')))
    out+=['',f"Among {b['speed']['active']} eligible starts, a deterministic rule using only the two true lateral distances at the decision time could score at most {b['distance']['ceiling']} correct directions. A rule using only the true speeds could score at most {b['speed']['ceiling']}. Each matched reversal forces one error for a rule that sees identical inputs at its endpoints. The bounds do not apply to noisy laser estimates, action values, beam changes or combinations of cues.",'',
        '![Paired layout errors and matched reversal counts](T1015_FIGURE_D.png)','',
        '## Interpretation','',INTERPRETATION,'',
        'The evaluation concerns local action ranking under a fixed continuation. It cannot establish policy improvement, a unique timing mechanism or safe control with occluded pedestrians. The two additional loss terms were tested together. No conclusion about the effect of either term in isolation follows.']
    return '\n'.join(out)+'\n'

DISCUSSION="**结论。** 这版联合监督没有解决动作排序问题。两种分人模型的 7 个有效错例逐一相同，联合监督却在 33/48 个布局上增大了平均绝对误差。原分人对强直接的误差区间仍跨零。后方冲突只有 3 个反转布局，低于预设的 4 个，且只双中 1 个。前后共 17 对冲突反转均符合快选大、慢选小，不能由此证明模型学到了唯一的过轴时序机制。\n\n**安全方向不对称。** 两种分人模型都保住了 10 个仅减小驱动安全的起点。只有增大驱动安全的 28 个起点中，两者均在 L128、L141 判错，原控制在这两例也未达到 5 cm。实测偏小的 63 个有效方向中，唯一误判增大的是 L142，该起点三臂均安全。强直接在仅小安全组错 L40。这里的编号仅属于 D 组。\n\n**错误来源。** 将实测最近人代入预测值只能纠正 L86。其余 6 例恰好都是两种动作的最近行人发生切换，其中 5 例两次身份均识别正确。后方冲突中，L141 的小驱动净空被联合模型高估 9.92 mm，大驱动净空被低估 1.79 mm，实测大驱动的 9.31 mm 优势被翻转成小驱动的 2.40 mm 优势。这里的偏差超过了 1 mm 训练间隔。L142 的误差则相反。这与全部失败都由行人身份错误或亚毫米平局造成的解释不符。\n\n### 后方布局 35 的四格反例\n\n![同一布局中实测按速度翻转，预测按横距翻转](T1015_LAYOUT35.png)\n\n按远慢、远快、近慢、近快排列，实测偏好为小、大、小、大，原分人和联合均为小、小、大、大。两条同距变速边在观测内部帧均未换束，方向反转都被漏掉。两条同速变距边实测同向，预测反而都改变了方向。四次比较共享一个布局。此处按四格符号事后核对，45 个四起点均有效的布局中，完整判对四格的布局为原分人 39、联合 39、强直接 32。这个错例说明局部仍可能依赖横距，不能据此推断所有布局的模型行为。\n\n**论文取舍。** 原分人保留为主方法，联合监督作为负结果。后续先检验同一布局内改变某一人的速度时，两个动作对该人的净空响应方向和幅度能否同时保真。应分开核对车身运动、感知距离误差与两次跨人净空残差，另看仅大安全的损失。该建议未执行，也未据此修改现有模型。"
INTERPRETATION="Joint supervision preserved all ten smaller-only cases but improved none of the seven directional errors. It increased absolute error in 33 of 48 layouts. The 95% interval comparing the original estimator with the direct ensemble still included zero. Only three rear diagonal reversals were observed, below the planned minimum of four. Both person-specific estimators correctly ranked both endpoints in just one of the three. All 17 diagonal reversals across both sides were consistent with favoring larger drive in the fast condition and smaller drive in the slow condition.\n\nTwo errors, D128 and D141, favored smaller drive when only larger drive was safe. Conversely, the one erroneous preference for larger drive, D142, occurred when all three trajectories were safe. Reading the predicted clearances at the measured limiting roles corrected only D86. In the remaining six errors the limiting pedestrian changed between actions. Five of the six had both roles identified correctly. This post hoc check uses information unavailable at inference.\n\nIn rear layout 35, the four measured preferences in far-slow, far-fast, near-slow and near-fast order were smaller, larger, smaller and larger. Both person-specific estimators predicted smaller, smaller, larger and larger. They missed both matched-distance reversals while preserving the identity of the limiting pedestrian at both diagonal endpoints. The four comparisons share one layout. Across 45 layouts with four eligible starts, the original and joint estimators each got all four directions right in 39 layouts, versus 32 for the direct ensemble. This full-layout count is exploratory."
def publish():
    guard()
    assert all(not p.exists() for p in (DEST,DOC,FIG,ZIP,NOTE,ENFIG))
    assert read(SEAL)['inputs']==pin_files() and fixed.sha(src.AUTH)==PIN
    reg=read(AUTH)
    assert reg['code_lock']==fixed.sha(SEAL) and reg['weights_sha']==fixed.sha(frozen.WEIGHTS)==frozen.SHA
    assert reg['direct_mlp_sha']==fixed.sha(mlp.WEIGHTS)==mlp.SHA
    assert reg['joint_sha']==fixed.sha(joint.WEIGHTS)==joint.SHA
    joint.check()
    for file in (AUTH,src.AUTH,D/'T1013_JOINT_AUTHORIZATION.json',D/'T1010_DIRECT_AUTHORIZATION.json'):
        info=read(file)
        assert fixed.base.service.startticks(info['service_pid'])!=info['service_ticks']
        for i,(k,v) in enumerate(info['inputs'].items()):
            if i%128==0:guard()
            assert fixed.sha(fixed.ROOT/k)==v,k
    for folder,n in [(feat.RAW,40),(REPORT,0),(OUT,38),(mlp.WEIGHTS.parent,0),(joint.WEIGHTS.parent,0)]:
        guard();t.check_receipt(folder/'LOCAL_READBACK.json')
        starts=list(folder.rglob('START.json'))
        for path in starts:
            r=read(path);assert fixed.base.service.startticks(r['pid'])!=r['ticks']
            assert r['auth']==(fixed.sha(AUTH) if folder==OUT else PIN)
        assert len(starts)==n
    a=s.end('audit');phys=read(REPORT/'DETAIL.json')
    assert a['state']=='AUDIT_PASS' and phys['eligible'] and phys['state']=='COLD_RECOUNT_PASS'
    assert a['sha']==fixed.sha(OUT/'estimate/RESULT.json') and phys['receipt']['sha256']==reg['test_receipt']
    assert not a['actor_updates'] and not a['optimizer_steps'] and not a['missing'] and not a['solves_per_path']
    x=recount.check(guard)
    w=supp.W
    history=objective.inspect(read(w/'development.json'),read(joint.WEIGHTS.parent/'AUDIT.json'),read(w/'frozen.json')['split'],read(joint.WEIGHTS))
    x['development']=history
    assert len(history['lost'])==6 and len(history['gained'])==2
    dev=read(joint.WEIGHTS.parent/'AUDIT.json')
    assert dev['descriptive_C']['lost']==[170] and not dev['descriptive_C']['corrected'] and not dev['descriptive_C']['low_missed']
    assert not dev['actor_updates'] and not dev['physics'] and dev['state']=='AUDIT_PASS'
    assert dev['checks'][-1]['primary']['active']==history['joint']['positive_slack']
    assert len(dev['checks'])==7 and max(m['error'] for m in dev['checks'])<=1.e-7
    # Check every case named in the interpretation against independently recovered records.
    assert sum(x['gates'].values())==13 and sum(x['baseline'].values())==12
    assert x['contrasts']['split']['losses']==33 and x['baseline']==x['legacy']
    assert len(x['patterns'])==45
    assert [sum(v['signs'][k]==v['signs']['truth'] for v in x['patterns']) for k in ['split','joint','mlp']]==[39,39,32]
    assert [i for i in x['high'] if x['cases'][i]['pred']['joint']<=0]==[128,141]
    assert len(x['high'])==28 and not any(x['cases'][i]['center'] for i in [128,141])
    assert [i for i in x['active'] if x['cases'][i]['delta']<0 and x['cases'][i]['pred']['joint']>=0]==[142]
    assert x['cases'][142]['safe']==[True,True] and x['cases'][142]['center']
    for k in ('split','joint'):
        ar=x['role_check'][k]
        assert ar['oracle_gained']==[86] and not ar['oracle_lost']
        assert ar['miss_ids']==[86,128,141,142,165,168,188] and not ar['small_miss']
        assert all(x['cases'][i]['roles']==[1,0] for i in ar['miss_ids'] if i!=86)
    assert [round(v,2) for v in x['cases'][141]['joint']['mm_error']]==[9.92,-1.79]
    assert a['summary']['start']['all']['arms']['mlp']['low_only']['misses']==[40]
    assert all(e['stable'] and e['group']=='reverse' for e in x['comparisons'] if e['family']==35 and e['factor']=='speed')
    assert sum(v['conflict_reverse']['large_then_small'] for v in a['summary']['sides'].values())==17
    body=render(phys,a,x,history);note=english(phys,a,x,history)
    figcode=E/'t1015_figure.py'
    data=subprocess.check_output(['/usr/bin/python3','-B',str(figcode)],input=json.dumps(a['summary']).encode())
    with Image.open(io.BytesIO(data)) as p:
        assert p.size==(2300,1490);p.verify()
    casepath=D/'T1015_LAYOUT35.png'
    assert not casepath.exists()
    example=subprocess.check_output(['/usr/bin/python3','-B',str(E/'t1015_case.py')],input=json.dumps(x).encode())
    with Image.open(io.BytesIO(example)) as im:
        assert im.size==(2100,1256);im.verify()
    payload,expected=supp.make(R,x,note)
    import zipfile
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:enfig=archive.read('Figure_D.png')
    with Image.open(io.BytesIO(enfig)) as im:
        assert im.size==(2240,1230);im.verify()
    for doc in (body,note):
        columns=None
        for ln in doc.splitlines():
            if not ln.startswith('|'):columns=None;continue
            if columns is None:columns=ln.count('|')
            assert ln.count('|')==columns,ln
    paths=[(D/k).resolve() for k in re.findall(r'\]\(([^)]+)\)',body+note)]
    assert all(f.is_relative_to(fixed.ROOT) and (f.is_file() or f in (DEST/'CHECK.json',DEST/'EXPECTED.txt',FIG,ZIP,NOTE,ENFIG,casepath)) for f in paths)
    guard()
    assert not s.workers._resources()[1]
    DEST.mkdir();write(DEST/'CHECK.json',dict(**x,links=len(paths),retired_starts=78,services_exited=True))
    for file,content in [(DOC,body.encode()),(FIG,data),(ENFIG,enfig),(casepath,example),(NOTE,note.encode()),(ZIP,payload),(DEST/'EXPECTED.txt',expected)]:
        with file.open('xb') as fp:fp.write(content)
        assert file.read_bytes()==content
    allcode=[p for j in range(1013,1016) for p in E.glob('t%d_*'%j) if p.is_file()]
    alldocs=[p for j in range(1013,1016) for p in D.glob('T%d_*'%j) if p.is_file()]
    receipt=[f/'LOCAL_READBACK.json' for f in (feat.RAW,REPORT,OUT,mlp.WEIGHTS.parent,joint.WEIGHTS.parent)]
    files=sorted(set(paths+allcode+alldocs+receipt+[ZIP,DEST/'CHECK.json',DEST/'EXPECTED.txt',w/'scan_features.py',w/'frozen.json',w/'development.json',mlp.WEIGHTS,frozen.WEIGHTS]))
    total=sum(f.stat().st_size for folder in (OUT,DEST,feat.RAW,REPORT,joint.WEIGHTS.parent) for f in folder.rglob('*') if f.is_file())+sum(f.stat().st_size for f in allcode+alldocs+[ZIP])
    assert total<1023*2**20
    assert sum(f.stat().st_size for root in [OUT,DEST] for f in root.rglob('*') if f.is_file())+sum(q.stat().st_size for q in [*allcode,*alldocs,ZIP])<51*2**20
    assert all(q.is_file() for q in paths)
    t.receipt(files,DEST/'LOCAL_READBACK.json')
    print('EVIDENCE',fixed.sha(DEST/'LOCAL_READBACK.json'),a['summary']['gate'],total,len(files),flush=True)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish()


