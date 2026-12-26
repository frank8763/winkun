"""One post-exit assembly of the Stage C audit and its reproducible supplement."""
import re,io,subprocess,sys
from PIL import Image
from t1012_trial import *
import t1012_check as recount
import t1012_supp as supp
DEST=R/'t1012_evidence'
DOC=D/'T1012_FACTORIAL_RESULTS.md'
NOTE=D/'T1012_STUDY_C_EN.md'
FIG=D/'T1012_FACTORIAL.png'
ZIP=D/'Stage_Study_C_S2_20261216.zip'
ENFIG=D/'T1012_FIGURE_C.png'
REL='../../../runs/t817_direction_control/'
NAMES={'direct':'直接岭','mlp':'强直接 ReLU','sorted':'排序净空','split':'分人净空','no_motion':'去运动量','speed_only':'仅估速','T998':'旧记忆头'}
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
def render(phys,a,x,history):
    d=a['summary'];gen=d['start']['all'];arms=gen['arms'];sp=d['speed']
    cand=arms['split'];strong=arms['mlp'];lo=cand['low_only']
    dev=read(R/'t1010_direct/AUDIT.json')
    chosen=gen['vs']['mlp']
    wins=x['contrasts']['mlp']['wins']
    v='联合条件通过' if d['passed'] else '联合条件未全部通过'
    lines=['# 强直接回归与分人净空在新布局上的动作风险预测','',
       f"**独立数值复核通过，{v}。** 新 C 组全 192 起点的强直接与分人 RMSE 为 {strong['rmse']:.5f}、{cand['rmse']:.5f}。分人减强直接的 MAE 差为 {chosen['delta']:+.6f}，整布局重抽 95% 区间 {ci(chosen['ci'])}，分人 MAE 更低的布局为 {wins}/48。真实 Actor 更新 0。三条分支均由同一冻结控制器续行，未测预测器接管后的闭环收益。",'',
       '![强直接与分人法在新布局上的配对结果](T1012_FACTORIAL.png)','',
       '## 1　直接回归补强是否有效','',
       '新直接回归只学小驱动代价减大驱动代价。它和原方法使用相同的 21 维观测与动作特征。两层各 64 单元的 ReLU 网络可表达分段关系，8 个初值等权，不选优。每个成员 5,633 个参数，计算预算高于原岭。开发区按布局做六折，另用 576 起点拟合一次全量定版。旧 A、B 已查阅，仅作描述。新 C 的结果没有进入拟合或选择。','',
       '|样本|直接岭 RMSE|强直接 RMSE|分人 RMSE|直接岭方向|强直接方向|分人方向|','|---|---:|---:|---:|---:|---:|---:|']
    def old_row(label,old,new,person=None):
        def pair(y):return f"{y['correct']}/{y['active']}"
        val='—' if person is None else f"{person['rmse']:.5f}"
        return f"|{label}|{old['rmse']:.5f}|{new['rmse']:.5f}|{val}|{pair(old)}|{pair(new)}|{pair(person) if person else '—'}|"
    lines.append(old_row('开发折外',dev['oof_ridge'],dev['oof_mlp']))
    for g in 'AB':
        r=history[g]['metrics'];lines.append(old_row('旧 '+g,r['direct'],r['mlp'],r['split']))
    lines.append('|新 C|'+''.join(f"{arms[k]['rmse']:.5f}|" for k in ['direct','mlp','split'])+''.join(hit(arms[k]['active'])+'|' for k in ['direct','mlp','split']))
    lines+=['',f"折外 MAE 从 {dev['oof_ridge']['mae']:.6f} 降至 {dev['oof_mlp']['mae']:.6f}。训练仅限新直接回归，7 组拟合各 8 成员、各 600 步，共 {dev['member_steps']:,} 次成员更新。独立核对开发标签、每折及定版的末步反传、Adam 递推和输出，最大数差 {max(max(c.values()) for c in dev['checks']):.3g}。未独立重训全部轨迹。",'']
    for g in 'AB':
        h=history[g]
        lines.append(f"旧 {g} 分人减强直接 MAE 差 {h['paired']:+.6f}，区间 {ci(h['ci'])}。两干预仅小安全 {len(h['smaller'])} 例，强直接误判 {ids([j for j in h['smaller'] if h['mlp'][j]>1e-12])}，分人误判 {ids([j for j in h['smaller'] if h['split'][j]>1e-12])}。")
        lines.append('')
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
    lines+=['','|分人减对照|配对 MAE 差|整布局 95% 区间|逐一删除布局的范围|纠正方向|新错或平局|','|---|---:|---:|---:|---:|---:|']
    for k in ('mlp','direct','sorted','speed_only','no_motion'):
        g=gen['vs'][k];z=x['arms'][k]
        lines.append(f"|{NAMES[k]}|{g['delta']:+.6f}|{ci(g['ci'])}|{ci(g['leave_out'])}|{len(z['corrected'])}|{len(z['lost'])}|")
    gap=d['gaps']['split']
    lines+=['',f"重抽 2,000 次，布局内四起点不拆分。区间以已拟合模型为条件，未校正多重比较。几何无解 {len(a['no_geometry'])}，至少一维标准化超出 ±4 有 {len(a['clipped'])}。分人法前后净空 MAE 为 {1000*gap['front']['mae']:.2f}、{1000*gap['rear']['mae']:.2f} mm，限制者正确 {gap['limiter_correct']}/384。",'',
        '## 4　单独检验距离与速度规则','',
        '主边每布局四对，另有一对远快与近慢。后者始终是远者先过轴。双中要求两端都判对。同距边的两人初始与 1 秒真值横距相同，同速边的两人速度历史相同。在相应反转上，单用该固定真值量的确定性规则不可能双中。未换束要求 0.2 到 0.8 秒同一束对该人的命中始终一致。','',
        '|对象|配对|反转对数 / 布局|直接岭|强直接|排序|仅估速|分人|分人未换束双中|同向分人双中|弱差对|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for side,label in SIDES.items():
        q=d['sides'][side]
        for typ,title in KINDS.items():
            r=q[typ+'_reverse'];z=q[typ+'_same'];weak=q[typ+'_weak']['n']
            lines.append(f"|{label}|{title}|{r['n']} / {r['layouts']}|"+''.join(str(group(r,k))+'|' for k in ('direct','mlp','sorted','speed_only','split'))+f"{r['stable_both']['split']}/{r['stable_n']}|{group(z,'split')}/{z['n']}|{weak}|")
    lines+=['','|对象|主反转双中（直接岭 / 强直接 / 分人）|分人幅度比|主同向双中（直接岭 / 强直接 / 分人）|相对直接岭保留 / 丢失 / 新增|相对强直接保留 / 丢失 / 新增|','|---|---:|---:|---:|---:|---:|']
    for side,label in SIDES.items():
        q=d['sides'][side];z=q['same_all'];u=q['reverse_all']
        def col(r):return ' / '.join(str(group(r,k)) for k in ('direct','mlp','split'))+'，共 '+str(r['n'])
        def keep(k):return ' / '.join(str(len(z['vs_'+k][name])) for name in ('kept','lost','gained')) if z['n'] else '—'
        lines.append(f"|{label}|{col(u)}|{pc(u['split']['ratio']) if u['n'] else '—'}|{col(z)}|{keep('direct')}|{keep('mlp')}|")
    for side,label in SIDES.items():
        q=d['sides'][side];z=q['conflict_reverse'];r=x['truth_errors'][side]
        lines+=['',f"{label}冲突反转 {z['n']} 对。远选小、近选大双中 {z.get('shortcut_both',0)}，快选大、慢选小双中 {z['large_then_small']}。本侧全起点横距、速度估计 MAE 为 {1000*r['mae'][0]:.3f} mm、{1000*r['mae'][1]:.3f} mm/s，P95 为 {1000*r['p95'][0]:.3f} mm、{1000*r['p95'][1]:.3f} mm/s。"]
    lines+=['','### 单变量规则的正确数上限（补充推导）','',
        '按固定的变量将全部起点拆成互不重叠的二元组。每个有效反转组至少错一个，其余起点全部判对也只能达到下表上限。允许每组任选最有利的符号，因此这是宽松上界。只约束使用两人真实横距或真实速度的确定性函数。该核算未列入预设门槛。','',
        '|范围|有效起点|只用横距上限|只用速度上限|强直接判对|分人判对|','|---|---:|---:|---:|---:|---:|']
    for lab,title in [('all','总体'),('front','前方变动'),('rear','后方变动')]:
        z=x['bounds'][lab];u=z['distance'];b=z['speed']
        lines.append(f"|{title}|{u['active']}|{u['ceiling']}|{b['ceiling']}|{u['correct']['mlp']}|{u['correct']['split']}|")
    lines+=['','幅度比是预测及实测半差绝对值中位数之比。冲突对不合并进主边，每个起点可参加多对。条件规则预先知道变动者。固定真值不意味着估计值完全相同。六帧激光历史、车体响应、动作值、换束与运动组合仍可能提供线索，不能断言模型恢复了相对交会时间。','',
        '## 5　仅减小驱动安全时是否误判','',
        '|安全子集|例数|直接岭正确|强直接正确|分人正确|分人误判|分人平局|','|---|---:|---:|---:|---:|---:|---:|']
    for groupid,title in [('low_only','两干预仅小安全'),('low_center_safe','其中原控制也安全'),('low_alone','三臂唯一小安全'),('high_only','两干预仅大安全')]:
        r=cand[groupid]
        lines.append(f"|{title}|{r['n']}|{arms['direct'][groupid]['correct']}|{strong[groupid]['correct']}|{r['correct']}|{r['wrong']}|{r['ties']}|")
    lines+=['',f"两干预仅小安全时，强直接误判 {ids(strong['low_only']['misses'])}，平局 {ids(strong['low_only']['tied'])}。分人误判 {ids(lo['misses'])}，平局 {ids(lo['tied'])}。下表按 C 组编号列出两方法任一漏判或平局的起点。",'',
        '|起点|原控制安全|小 / 大净空 mm|真实 Δ|强直接 Δ|分人 Δ|','|---|---|---:|---:|---:|---:|']
    missed=[r for r in sp['low'] if max(r['prediction'][k] for k in ['mlp','split'])>=-1e-12]
    for r in missed:
        p=r['prediction'];g=r['gaps']
        lines.append(f"|{r['key']}|{'是' if r['center'] else '否'}|{1000*min(g[0]):.2f} / {1000*min(g[1]):.2f}|{r['cost'][0]-r['cost'][1]:+.5f}|{p['mlp']:+.5f}|{p['split']:+.5f}|")
    if not missed:lines.append('|无|—|—|—|—|—|')
    lines+=['','### 分人法的全部有效方向误判','',
        '|起点|冲突反转|原 / 小 / 大安全|实测小 / 大最小净空 mm|预测小 / 大最小净空 mm|真实 Δ|分人 Δ|强直接 Δ|限制者均判对|','|---|---|---|---:|---:|---:|---:|---:|---|']
    for m in x['errors']:
        mark=' / '.join('是' if yes else '否' for yes in [m['center'],*m['safe']])
        pair=lambda k:' / '.join(f'{z:.2f}' for z in m[k])
        lines.append(f"|L{m['index']:02d}|{SIDES.get(m['conflict'],'—')}|{mark}|{pair('observed_mm')}|{pair('estimated_mm')}|{m['delta']:+.5f}|{m['split']:+.5f}|{m['mlp']:+.5f}|{'是' if m['predicted_role']==m['actual_role'] else '否'}|")
    lines+=['','**事后误差分解。** 后方冲突的三个错判都在近慢端。L06、L14、L150 中，小驱动下最近的是后方行人，大驱动下最近的是前方行人。两次限制者都判对了。实测小驱动的最小净空仅多出 2.92、1.21、1.05 mm，预测的两项净空误差足以颠倒排序。这三例三臂均安全。另一个冲突错判是前方 L90，三臂均低于安全标准。分人法的 7 个方向错误里，6 例两干预均安全，1 例两干预均不安全。','',
        '**结论。** 分人法超过只用真实横距以及只用真实速度的正确数上限。它与强直接的配对 MAE 区间仍跨零。前方同速变距只有 3 个反转布局，恰好达到预设下限。后方冲突只有 6 个反转布局且双中不足。冲突反转全符合快大慢小规则。下一步应先检验限制者切换时两动作净空差能否稳定保序，同时监测原本正确的安全方向。本轮没有追加训练或选择新模型。','',
        '## 6　哪些结论仍需保留','']
    for k,passed in d['gate'].items():
        lines.append(f"- {GATES[k]}　{'通过' if passed else '未过'}")
    for side,label in SIDES.items():
        for typ,minimum in [('speed',6),('distance',3),('conflict',4)]:
            z=d['sides'][side][typ+'_reverse']
            if z['layouts']<minimum:lines+=['',f"**{label}{KINDS[typ]}支持不足。** 有 {z['layouts']} 个反转布局，事前要求至少 {minimum} 个。"]
    logs=[*a['resources'].values(),*read(feat.RAW/'audit/RESULT.json')['resources'].values()]
    lines+=['',f"两路分别读取 576 条原始轨迹，复算特征、净空、速度、预测和分组。冻结预测最大数差 {a['maximum']:.3g}，独审设备 {a['gpu'].get('device','CPU')}。另从物理标签与预测独立核对 192 条主边、48 条冲突边及整布局区间。设备隔离采样 {sum(r['samples'] for r in logs):,} 次，Stage 工人暂停和恢复各 {sum(r['pauses'] for r in logs)} 次，CPU 仅 8–15、24–31。只读 Phase 资源元数据。未操作 Phase。各服务与登记进程已退出，远端未核。",'',
       '## 7　可复核材料','',
       '[英文稿增补](T1012_STUDY_C_EN.md) · [S2 数据与无拟合复算](Stage_Study_C_S2_20261216.zip) · [原英文稿，尚未合入 C](submission_20261216/Manuscript_Anonymous.pdf) · [直接回归协议](T1010_DIRECT_PROTOCOL.md) · [四格协议](T1011_TIMING_PROTOCOL.md) · [证据依据](T1010_DIRECT_SOURCES.md) · [代码锁](T1012_CODE_LOCK.json)','',
       ' · '.join(f'[{name}]({REL}{path})' for name,path in [('直接回归独审','t1010_direct/AUDIT.json'),('定版权重','t1010_direct/WEIGHTS.json'),('物理原件','t1011_timing/score/RESULT.json'),('物理独审','t1011_report/DETAIL.json'),('逐例预测','t1012_transfer/estimate/RESULT.json'),('冻结独审','t1012_transfer/audit/RESULT.json'),('独立计数','t1012_evidence/CHECK.json'),('补充包复算','t1012_evidence/EXPECTED.txt')])]
    return '\n'.join(lines)+'\n'

def english(phys,a,x,hist):
    m=a['summary'];z=m['start']['all'];arms=z['arms'];b=x['bounds']['all'];dev=read(R/'t1010_direct/AUDIT.json')
    out=['# Study C. Testing a direct nonlinear regressor under crossed pedestrian speeds and distances','',
    '## Motivation and models','',
    'Two explanations remained after the first two panels. Taking a minimum over predicted clearances can express piecewise responses that a direct quadratic regressor cannot. In addition, the farther endpoint favored smaller drive on every eligible reversal in Study B. We therefore fitted one direct nonlinear comparator and fixed the weights and analysis plan before collecting the new factorial panel. We computed predictions after collection.','',
    'All readouts used the same six frames and command pair. Eight independently initialised networks mapped the same 21 standardised inputs through two 64-unit ReLU layers to one standardised cost difference. We retained all members, averaged the outputs and clipped the final contrast to [−1, 1]. Each member had 5,633 parameters. This comparison gave direct regression a larger parameter and optimisation budget. Supplement S2 gives the initialisation, objective and optimisation schedule. We used six layout-grouped folds of the original 576 development starts, then fitted the final ensemble on the full development set. No evaluation labels entered a fit.','',
    f"Development RMSE fell from {dev['oof_ridge']['rmse']:.5f} with direct ridge regression to {dev['oof_mlp']['rmse']:.5f} with the ensemble. The corresponding MAEs were {dev['oof_ridge']['mae']:.5f} and {dev['oof_mlp']['mae']:.5f}. Studies A and B had already been inspected and remain descriptive for this comparison. The paired MAE differences for person-specific prediction minus the ensemble were {hist['A']['paired']:+.5f} in A and {hist['B']['paired']:+.5f} in B, with layout intervals of {ci(hist['A']['ci'])} and {ci(hist['B']['ci'])}. Both methods ranked nine of ten smaller-only cases correctly in B, with different errors at B81 and B130.",'',
    '## Crossed design and estimands','',
    'We generated 48 new layouts in the same local simulation family. We varied the front pedestrian in 24 layouts and the rear pedestrian in the other 24. Each layout fixed the other pedestrian and crossed far versus near with slow versus fast. Front and rear distances differed by 0.050 and 0.070 m at the decision, respectively. Speed differences were 0.040 and 0.046 m/s. The first half-second compensated for the change in subsequent speed, matching positions at both 0 and 1 s across the speed factor. This did not match the intermediate scans or vehicle motion. The farther and faster pedestrian crossed the initial vehicle axis before the nearer and slower one in every layout.','',
    'Each start yielded a nominal trajectory and two single-step interventions followed by the same frozen policy. We assessed all 192 contrasts, including weak contrasts, and resampled 48 entire layouts with replacement 2,000 times. Percentile intervals condition on the fitted predictors and policy. They do not correct for multiple comparisons. Directional accuracy required a prefix clearance of at least 50 mm and an observed contrast magnitude of at least 0.01. We scored a pair only when both endpoints were eligible and counted a success only when both directions were correct. Ties received no credit.','',
    '## Results','',
    '| Estimator | RMSE | MAE | Correct eligible directions | Smaller alone safe among interventions, correct |',
    '|---|---:|---:|---:|---:|']
    for k,title in [('direct','Direct ridge'),('mlp','Direct ReLU ensemble'),('sorted','Rank-sorted clearances'),('speed_only','Estimated speeds only'),('no_motion','Without pedestrian speed or time'),('split','Person-specific clearances')]:
        q=arms[k];out.append(f"| {title} | {q['rmse']:.5f} | {q['mae']:.5f} | {hit(q['active'])} | {hit(q['low_only'])} |")
    g=z['vs']['mlp']
    wording=('The interval includes zero, so this comparison does not establish a reliable advantage.' if g['ci'][0]<=0<=g['ci'][1] else 'The interval favors person-specific prediction in this panel.' if g['ci'][1]<0 else 'The interval favors direct nonlinear regression in this panel.')
    out+=['',f"The paired MAE difference against the ensemble was {g['delta']:+.6f}, with a 95% layout interval of {ci(g['ci'])}. {wording} Person-specific prediction had lower MAE in {x['contrasts']['mlp']['wins']}/48 layouts. Removing one layout at a time gave differences ranging from {g['leave_out'][0]:+.6f} to {g['leave_out'][1]:+.6f}.",'',
       '| Changed person | Contrast | Reversals (layouts) | Both correct, ensemble | Both correct, person-specific | Stable beams, person-specific | Same-direction pairs, person-specific |',
       '|---|---|---:|---:|---:|---:|---:|']
    for side in SIDES:
        for factor,label in [('speed','Matched distance'),('distance','Matched speed'),('conflict','Far-fast vs near-slow')]:
            v=m['sides'][side];r=v[factor+'_reverse'];q=v[factor+'_same']
            def score(r,k):return f"{r[k]['both']}/{r['n']}" if r['n'] else 'NA'
            stable=f"{r['stable_both']['split']}/{r['stable_n']}" if r['stable_n'] else 'NA'
            out.append(f"| {side.title()} | {label} | {r['n']} ({r['layouts']}) | {score(r,'mlp')} | {score(r,'split')} | {stable} | {score(q,'split')} |")
    n=b['distance']['active'];r=b['distance'];v=b['speed'];primary=[k for k in m['gate'] if k in ['rmse','paired_mae','complete','low'] or k.endswith(('_same','_reverse'))]
    out+=['','The first two contrasts form the four primary edges of each layout. The last compares a diagonal and is reported separately. Counts share starts and layouts. Stable beams retain the same membership for the changed pedestrian in all four interior scans. NA denotes empty support.','',
       f"In a supplementary bound, we partitioned eligible starts into disjoint matched pairs for each factor. An eligible reversal forces at least one error from a deterministic function that sees only the fixed quantity. Even assigning the most favorable sign separately to each matched group, the maximum correct count was {r['ceiling']}/{n} for the two true decision-time lateral distances and {v['ceiling']}/{n} for the two true speeds. The ensemble and person-specific model achieved {r['correct']['mlp']}/{n} and {r['correct']['split']}/{n}. This bound does not cover noisy scan-derived estimates, intermediate observations, vehicle responses or combinations of cues.",'',
       '![Paired layout errors and counts by changed pedestrian](T1012_FIGURE_C.png)','','**Figure C.** Each point averages four starts from one new layout. The diagonal marks equal absolute error. The table counts eligible reversals for which both endpoints are correct. The pooled criteria and stratum-specific checks are reported separately.','','## Prespecified checks and limitations','',
       f"Study C met {sum(m['gate'][k] for k in primary)} of eight pooled performance and completeness criteria and {sum(ok for k,ok in m['gate'].items() if k not in primary)} of six side-specific shortcut checks. Criteria are conjunctive. A shortfall in the number of informative layouts leaves that comparison unresolved.",'']
    descriptions={'low':'Smaller-only directional retention','complete':'Complete measurements','rmse':'RMSE below all four comparators','paired_mae':'All four upper MAE limits below zero'}
    for side in SIDES:
        for key,title in [('reverse','pooled reversals'),('same','same-direction retention'),('distance','matched speed'),('speed','matched distance'),('conflict','far-fast versus near-slow')]:
            descriptions[side+'_'+key]=side.title()+' pedestrian, '+title
    for key,ok in m['gate'].items():
        out.append('- '+descriptions[key]+(' passed.' if ok else ' did not pass.'))
    out+=['','The primary checks required lower RMSE and negative upper interval endpoints against direct ridge, the ensemble, sorted clearance and estimated-speed prediction. At least four smaller-only starts were required, with at least 75% correct and no decline from either direct predictor. Each side required at least eight primary reversal pairs from six layouts, two-thirds joint accuracy, a higher count than direct ridge and estimated speed, and a ratio of median absolute predicted to observed half-differences in [0.35, 1.65]. Among at least 12 same-direction pairs, the model had to retain at least 90% of a nonempty set of direct-ridge successes and match or exceed its total count. The matched-distance, matched-speed and conflict checks each required two-thirds joint accuracy and at least six, three and four reversal layouts per side, respectively. The conflict score also had to exceed the far-small, near-large rule.','',
       f"Of {len(x['small'])} starts with only smaller drive safe among the interventions, nominal control was also safe at {len(x['both'])}. Only {len(x['alone'])} required smaller drive among all three recorded branches. The nominal, smaller and larger branches had "+', '.join(str(phys['by_arm'][k]['clear']) for k in ('center','drive_a','drive_b'))+" safe arrivals out of 192, respectively. Each branch followed the recorded intervention protocol. None used a predictor to select an action. The study made zero actor updates and supplies no estimate of the benefit of a learned control policy.",'',
       'A post hoc review identified three missed rear reversals in the far-fast versus near-slow comparison. In all three, the error occurred at the near-slow endpoint. The identified limiting pedestrian was correct for both actions, yet the observed advantages of smaller drive were only 2.92, 1.21 and 1.05 mm. The three branches were all safe at each of these starts. The sign of the difference between the two predicted minima was wrong. On the front side, all three matched-speed reversals were correct, but these represented only three layouts. In the diagonal comparison all 21 reversals agreed with a fast-larger, slow-smaller rule. This additional comparison cannot separate speed from crossing order on its own.','',
       'The local test addresses the ranking of a prescribed pair under fixed controller continuation. These results do not identify a unique timing mechanism or establish improvements in navigation safety.']
    return '\n'.join(out)+'\n'
def publish():
    guard()
    assert all(not p.exists() for p in (DEST,DOC,FIG,ZIP,NOTE,ENFIG))
    assert read(SEAL)['inputs']==pin_files() and fixed.sha(src.AUTH)==PIN
    reg=read(AUTH)
    assert reg['code_lock']==fixed.sha(SEAL) and reg['weights_sha']==fixed.sha(frozen.WEIGHTS)==frozen.SHA
    assert reg['direct_mlp_sha']==fixed.sha(mlp.WEIGHTS)==mlp.SHA
    for file in (AUTH,src.AUTH,D/'T1010_DIRECT_AUTHORIZATION.json'):
        info=read(file)
        assert fixed.base.service.startticks(info['service_pid'])!=info['service_ticks']
        for i,(k,v) in enumerate(info['inputs'].items()):
            if i%128==0:guard()
            assert fixed.sha(fixed.ROOT/k)==v,k
    for folder,n in [(feat.RAW,40),(REPORT,0),(OUT,38),(mlp.WEIGHTS.parent,0)]:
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
    history=supp.history()
    body=render(phys,a,x,history);note=english(phys,a,x,history)
    figcode=E/'t1012_figure.py'
    data=subprocess.check_output(['/usr/bin/python3','-B',str(figcode)],input=json.dumps(a['summary']).encode())
    with Image.open(io.BytesIO(data)) as p:
        assert p.size==(2300,1490);p.verify()
    payload,expected=supp.make(R,history,x)
    import zipfile
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:enfig=archive.read('Figure_C.png')
    with Image.open(io.BytesIO(enfig)) as im:
        assert im.size==(2240,1230);im.verify()
    paths=[(D/k).resolve() for k in re.findall(r'\]\(([^)]+)\)',body)]
    assert all(f.is_relative_to(fixed.ROOT) and (f.is_file() or f in (DEST/'CHECK.json',DEST/'EXPECTED.txt',FIG,ZIP,NOTE)) for f in paths)
    guard()
    assert not s.workers._resources()[1]
    DEST.mkdir();write(DEST/'CHECK.json',dict(**x,links=len(paths),retired_starts=78,services_exited=True))
    for file,content in [(DOC,body.encode()),(FIG,data),(ENFIG,enfig),(NOTE,note.encode()),(ZIP,payload),(DEST/'EXPECTED.txt',expected)]:
        with file.open('xb') as fp:fp.write(content)
        assert file.read_bytes()==content
    allcode=[p for j in range(1010,1013) for p in E.glob('t%d_*'%j) if p.is_file()]
    alldocs=[p for j in range(1010,1013) for p in D.glob('T%d_*'%j) if p.is_file()]
    receipt=[f/'LOCAL_READBACK.json' for f in (feat.RAW,REPORT,OUT,mlp.WEIGHTS.parent)]
    files=sorted(set(paths+allcode+alldocs+receipt+[ZIP]))
    total=sum(f.stat().st_size for folder in (OUT,DEST,feat.RAW,REPORT,mlp.WEIGHTS.parent) for f in folder.rglob('*') if f.is_file())+sum(f.stat().st_size for f in allcode+alldocs+[ZIP])
    assert total<1023*2**20
    t.receipt(files,DEST/'LOCAL_READBACK.json')
    print('EVIDENCE',fixed.sha(DEST/'LOCAL_READBACK.json'),a['summary']['gate'],total,len(files),flush=True)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish()

