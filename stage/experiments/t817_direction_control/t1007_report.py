"""After both services exit, verify telemetry, independently recount and publish once."""
import re,io,subprocess
from PIL import Image
from t1007_trial import *
import t1007_check as recount
DEST=R/'t1007_evidence'
DOC=D/'T1007_SPLIT_RESULTS.md'
FIG=D/'T1007_SPLIT.png'
REL='../../../runs/t817_direction_control/'
NAMES={'direct':'直接风险差','sorted':'排序净空','split':'分人净空','no_motion':'去运动量','speed_only':'仅速度','T998':'原变化率头'}
SIDES={'front':'前方','rear':'后方'}
GATES={'rmse':'全样本 RMSE','paired_mae':'配对 MAE 区间','low':'仅减小驱动安全','complete':'完整性',
       'front_reverse':'前方未换束反转','rear_reverse':'后方未换束反转','front_same':'前方同向保留','rear_same':'后方同向保留'}

def render(phys,a,x):
    d=a['summary'];general=d['start']['all'];arms=general['arms']
    cand=arms['split'];ref=arms['direct'];lo=cand['low_only'];dl=ref['low_only']
    failed='、'.join(GATES[k] for k,v in d['gate'].items() if not v)
    verdict='满足全部事前预测门槛。' if d['passed'] else '尚未通过的项目包括'+failed+'。'
    def ci(v):return '［%.5f, %.5f］'%tuple(v)
    text=['# T1006–T1007　把前后行人的净空分开预测，能否减少驱动方向误判？','',
      '**独立数值复核通过。真实 Actor 更新 0，未开展安全强化学习或全场评测，闭环收益未知。** '+verdict,'',
      f"在 48 个新布局、192 个局部起点上，直接风险差与分人净空的 RMSE 分别为 {ref['rmse']:.5f} 和 {cand['rmse']:.5f}。分人减直接的 MAE 差为 {general['vs']['direct']['delta']:.5f}，整布局重抽的 95% 区间为 {ci(general['vs']['direct']['ci'])}。两种干预中仅减小驱动安全的 {lo['n']} 例，直接预测判对 {dl['correct']}，分人预测判对 {lo['correct']}、误判增大 {lo['wrong']}、平局 {lo['ties']}。",'',
      '![风险差与成对方向比较](T1007_SPLIT.png)','',
      '## 1　局部动作干预','',
      '第 1 秒从相同历史分岔，保持转向，只改变一拍 0.2 秒的驱动，其后均由同一冻结策略控制。安全到达要求到达且全程对全部行人的最小净空不小于 5 cm。各臂共享起点，三组到达数不能作为三个学习算法的胜负。','',
      '|动作|到达|安全到达|碰撞（前 / 后）|超时|越界|缺测|物理步|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in [('center','原控制'),('drive_a','减小驱动'),('drive_b','增大驱动')]:
        v=phys['by_arm'][k];assert v['n']==192
        text.append(f"|{label}|{v['arrival']}|{v['clear']}|{v['collision']}（{v['front']} / {v['rear']}）|{v['timeout']}|{v['boundary']}|{192-v['n']}|{v['steps']:,}|")
    sp=d['speed']
    text+=['',f"共 {phys['totals']['steps']:,} 步。两种干预相比，{x['opposite_gap']}/192 例中减小驱动会增加前方净空并减少后方净空。用 0.8–1.0 与 1.0–1.2 秒的路程速率核对，{sp['full']} 例时窗完整，小驱动后减速 {sp['down']}，大驱动后加速 {sp['up']}，两者均满足 {sp['down_up']}，三臂速度严格按小、原、大排序 {sp['ordered']}。缺窗 {sp['missing']}。",'',
      '## 2　相同输入和预算下的预测','',
      '旧训练区 T997、T1001、T1003 共 144 个布局，576 个起点。每个样本只使用自己的六帧 270° 激光、目标与车况、两条已给定的动作。按车载坐标对齐 48 束量程并估计横穿圆柱的位置和过线时间。直接、排序和分人共用相同的 21 维观测特征、二次展开、岭惩罚和四输出预算。仅速度以及去运动量将相应特征置零。原变化率头使用历史模型，仅提供参考。身份真值和配对只用于标签与核查。','',
      '代价将后续最小净空从 0 至 10 cm 线性映射到 1 至 0，超出区间截断，碰撞计 1。风险差 Δ 为小驱动代价减大驱动代价。负值支持小驱动。回归计全部 192 个起点，方向计前缀净空至少 5 cm 且 |Δ| 至少 0.01 的起点。平局不计正确。','',
      '|预测|RMSE|MAE|绝对误差 P95|最大误差|最大布局平方误差占比|小驱动判对|大驱动判对|预测平局|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def hit(z):return f"{z['correct']}/{z['n']}"
    def pct(v):return '无分母' if v is None else f'{v:.1%}'
    for k,label in NAMES.items():
        v=arms[k]
        text.append(f"|{label}|{v['rmse']:.5f}|{v['mae']:.5f}|{v['p95']:.5f}|{v['maximum']:.5f}|{pct(v['max_layout_share'])}|{hit(v['small'])}|{hit(v['large'])}|{v['ties']}|")
    text+=['',f"固定选小、固定选大分别判对 {general['fixed']['small']}、{general['fixed']['large']} 个有效起点，共 {general['fixed']['total']} 个有效起点。训练和检验几何无解共 {len(a['no_geometry'])} 例，均保留。标准化特征触及截断的样本共 {len(a['clipped'])} 例。以下比较以布局为单位重抽 2,000 次。删除单个布局只作敏感性核对，未从主结果中剔除。",'',
      '|检验区域|分人减对照|配对 MAE 差|95% 区间|逐一删除布局后的范围|','|---|---|---:|---:|---:|']
    for region,title in [('all','全部'),('original','原速度分布'),('shift','速度偏移')]:
        for k in ('direct','sorted','speed_only','no_motion'):
            g=d['start'][region]['vs'][k]
            text.append(f"|{title}（{g['layouts']} 布局）|{NAMES[k]}|{g['delta']:.5f}|{ci(g['ci'])}|{ci(g['leave_out'])}|")
    g=d['gaps']['split']
    text+=['',f"分人预测的前后净空 MAE 分别为 {1000*g['front']['mae']:.2f} 和 {1000*g['rear']['mae']:.2f} mm，最近行人判断正确 {g['limiter_correct']}/384，两动作都正确 {g['both_limiters']}/192。排序净空预测中，{d['gaps']['sorted']['crossed']}/384 次输出顺序颠倒，仍按事前指定的第一位计算。排序对照同时检验连续净空监督的作用，不能仅凭胜过直接预测归功于区分行人身份。",'',
      '## 3　谁的速度改变了判断','',
      '每次只改变一位行人的速度，另一人不变。两端风险偏好相反称反转，相同称同向。未换束要求 0.2 至 0.8 秒内同一束是否命中变速行人的判断始终一致。双中要求慢、快两个起点单独判对。响应幅度比为预测与实测的绝对半差中位数之比。近零指该对预测绝对半差不足实测的 1%。','',
      '|变速人|分层|对数 / 布局|原头双中|直接双中|排序双中|分人双中|分人近零|分人幅度比|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for side,label in SIDES.items():
        for k,title in [('reverse_all','反转'),('reverse_unswitched','未换束反转'),('reverse_switched','换束反转'),('reverse_shift','速度偏移反转'),('same_all','同向'),('same_unswitched','未换束同向')]:
            g=d['sides'][side][k]
            if not g['n']:
                text.append(f'|{label}|{title}|0 / 0|—|—|—|—|—|—|');continue
            text.append(f"|{label}|{title}|{g['n']} / {g['layouts']}|{g['T998']['both']}|{g['direct']['both']}|{g['sorted']['both']}|{g['split']['both']}|{g['split']['near_zero']}|{pct(g['split']['ratio']) if k.startswith('reverse') else '—'}|")
    for side,label in SIDES.items():
        g=d['sides'][side];v=g['same_all'].get('vs_direct',{'kept':[],'lost':[],'gained':[]})
        shortcut=x['shortcut'][side]
        text+=['',f"{label}同向中，分人相对直接保留 {len(v['kept'])} 对，丢失 {len(v['lost'])} 对，新增 {len(v['gained'])} 对。另有 {g['weak_all']['n']} 对未满足有效门槛。知道实验快慢条件后，固定慢选小、快选大可命中 {shortcut['positive']}/{shortcut['n']} 对反转。"]
    text+=['', '在未换束反转中，分人相对直接的前方双中从 25/34 增至 33/34，后方从 12/24 增至 23/24。前方仍丢失原本判对的第 153 对。后方同向虽净增 7 对，也丢失第 87、122、154 对。全部 71 对反转都符合“慢选小、快选大”，这一真值规则在同向病例上双中为零。', '', '快慢标签不可用于部署。速度与到达时序仍然联动，部分速度偏移并不保证消除捷径。多个配对共享同一布局，不作独立重复计数。','',
      '## 4　减小驱动的关键病例','',
      '|两干预中仅小驱动安全|例数|原头判对|直接判对|排序判对|分人判对|分人误判增大|分人平局|','|---|---:|---:|---:|---:|---:|---:|---:|']
    def ids(ix):return '、'.join(f'L{i:02d}' for i in ix) or '无'
    for group,title in [('low_only','全部'),('low_center_safe','原控制也安全'),('low_alone','三臂中仅小驱动安全')]:
        v=cand[group]
        text.append(f"|{title}|{v['n']}|{arms['T998'][group]['correct']}|{arms['direct'][group]['correct']}|{arms['sorted'][group]['correct']}|{v['correct']}|{v['wrong']}|{v['ties']}|")
    text+=['',f"分人预测误判增大 {lo['wrong']} 例，平局 {lo['ties']} 例。原头在 L128 误判增大，该起点原控制也安全。三臂中仅小驱动安全的 8 例，原头和直接预测都已全对，不能据此宣称分人法额外挽救了这些病例。两种干预中仅大驱动安全时，分人判对 {hit(cand['high_only'])}，直接判对 {hit(ref['high_only'])}。",'',
      '## 5　证据边界与复核','',
      '本次验证相同观测下固定动作对的辅助监督。规则圆柱、局部横穿和短时间匀速先验限制了外推。没有新增相机、规划器或运行时选择器。当前分析不能说明 270° 视场外仍能识别人，也没有证明原始激光端到端策略已学会这种分解。','']
    logs=[*a['resources'].values(),*read(feat.RAW/'audit/RESULT.json')['resources'].values()]
    text+=[f"原服务初始化因内存限制中止，已发物理任务 0。接续仅执行尚未发出的任务，保留相同登记和两轮零步证明。物理阶段按 8+8 个槽、辅助数据的两次提取各用 16 名工人。共 {sum(v['samples'] for v in logs)} 次隔离采样，Stage 工人暂停 {sum(v['pauses'] for v in logs)} 次、恢复 {sum(v['resumes'] for v in logs)} 次。未操作 Phase。",'',
      f"两路各读取 2,304 条轨迹，按原始字节复核前缀、速度、条件与净空。每路 5 次四输出岭求解，另有合成预检。主算采用 NumPy 中心化正规方程，独审采用 PyTorch 增广最小二乘，设备为 {a['gpu'].get('device','CPU')}。逐项最大绝对差 {a['maximum']:.3g}。关键分组另用独立程序复算。独审指本地独立计算，未作外部同行审查或远端核验。",'',
      '[原协议](T1006_CLEARANCE_PROTOCOL.md) · [一手先例与反例](T1006_CLEARANCE_SOURCES.md) · [中断交接](T1006_CLEARANCE_HANDOFF.md) · [拟合细则](T1007_SPLIT_SPEC.md) · [实施快照](T1007_CODE_LOCK.json) · [物理登记](T1006_CLEARANCE_AUTHORIZATION.json) · [预测登记](T1007_SPLIT_AUTHORIZATION.json)','',
      ' · '.join(f'[{title}]({REL}{path})' for title,path in [('故障收据','t1006_pending/HANDOFF.json'),('物理原件','t1006_pending/score/RESULT.json'),('物理独审','t1006_report/DETAIL.json'),('物理读回','t1006_report/LOCAL_READBACK.json'),('逐例预测','t1007_split/estimate/RESULT.json'),('预测独审','t1007_split/audit/RESULT.json'),('预测读回','t1007_split/LOCAL_READBACK.json'),('独立计数','t1007_evidence/CHECK.json')])]
    return '\n'.join(text)+'\n'

def publish():
    guard()
    assert all(not p.exists() for p in (DEST,DOC,FIG))
    assert fixed.sha(SEAL)=='8a1bfa3b724d4caf53e08b08a3345b3e7e42e6f0d5dc14bd2638a1797d411dc4'
    assert read(SEAL)['inputs']==pin_files() and fixed.sha(origin.PIN)==PIN
    reg=read(AUTH);origin.retire(reg['service_pid'],reg['service_ticks'])
    m=origin.check();origin.retire(m['service_pid'],m['service_ticks'])
    for folder in (feat.RAW,REPORT,OUT):
        guard()
        t.check_receipt(folder/'LOCAL_READBACK.json')
        starts=list(folder.rglob('START.json'))
        for path in starts:
            r=read(path);origin.retire(r['pid'],r['ticks'])
            assert r['auth']==(fixed.sha(AUTH) if folder==OUT else origin.EXPECTED)
        assert len(starts)=={feat.RAW:40,REPORT:0,OUT:38}[folder]
    assert all(fixed.sha(fixed.ROOT/k)==v for k,v in reg['inputs'].items())
    a=s.end('audit');phys=read(REPORT/'DETAIL.json')
    assert a['state']=='AUDIT_PASS' and phys['eligible'] and phys['state']=='COLD_RECOUNT_PASS'
    assert a['sha']==fixed.sha(OUT/'estimate/RESULT.json') and phys['receipt']['sha256']==reg['test_receipt']
    assert not a['actor_updates'] and not a['optimizer_steps'] and not a['missing']
    x=recount.check(guard)
    assert x['alone'] and len(x['alone'])==8 and len(x['small'])==10 and 128 in x['small'] and 128 not in x['alone']
    assert x['shortcut']=={'front':{'positive':47,'n':47},'rear':{'positive':24,'n':24}}
    assert a['summary']['start']['all']['arms']['T998']['low_only']['misses']==[128]
    assert a['summary']['sides']['front']['reverse_unswitched']['vs_direct']['lost']==[153]
    assert a['summary']['sides']['rear']['same_all']['vs_direct']['lost']==[87,122,154]
    body=render(phys,a,x)
    figcode=E/'t1007_figure.py'
    data=subprocess.check_output(['/usr/bin/python3','-B',str(figcode)],input=json.dumps(a['summary']).encode())
    with Image.open(io.BytesIO(data)) as p:
        assert p.size==(2300,1380);p.verify()
    paths=[(D/k).resolve() for k in re.findall(r'\]\(([^)]+)\)',body)]
    assert all(f.is_relative_to(fixed.ROOT) and (f.is_file() or f in (DEST/'CHECK.json',FIG)) for f in paths)
    guard()
    assert not s.workers._resources()[1]
    DEST.mkdir();write(DEST/'CHECK.json',dict(**x,links=len(paths),retired_starts=78,services_exited=True))
    with FIG.open('xb') as f:f.write(data)
    with DOC.open('x') as f:f.write(body)
    assert DOC.read_text()==body and FIG.read_bytes()==data
    files=sorted(set(paths+[DOC,FIG,Path(__file__).resolve(),Path(recount.__file__),figcode,feat.RAW/'LOCAL_READBACK.json']))
    assert sum(f.stat().st_size for folder in (OUT,DEST) for f in folder.rglob('*') if f.is_file())+sum(f.stat().st_size for f in (FIG,DOC,AUTH))<64*2**20
    t.receipt(files,DEST/'LOCAL_READBACK.json')
    print('EVIDENCE',fixed.sha(DEST/'LOCAL_READBACK.json'),a['summary']['gate'],flush=True)

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish()
