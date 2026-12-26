"""One sealed report after the physical and frozen transfer audits. No new predictions."""
import re,io,subprocess
from PIL import Image
from t1009_trial import *
import t1009_check as recount
DEST=R/'t1009_evidence'
DOC=D/'T1009_TRANSFER_RESULTS.md'
FIG=D/'T1009_TRANSFER.png'
REL='../../../runs/t817_direction_control/'
NAMES={'direct':'直接风险差','sorted':'排序净空','split':'分人净空','no_motion':'去运动量','speed_only':'仅估速','T998':'原变化率头'}
SIDES={'front':'前方','rear':'后方'}
GATES={'rmse':'全样本 RMSE','paired_mae':'配对 MAE 区间','low':'仅减小驱动安全','complete':'完整性',
       'front_reverse':'前方反转','rear_reverse':'后方反转','front_same':'前方同向保留','rear_same':'后方同向保留'}

def render(phys,a,x):
    d=a['summary'];general=d['start']['all'];arms=general['arms']
    cand=arms['split'];ref=arms['direct'];lo=cand['low_only'];dl=ref['low_only']
    failed='、'.join(GATES[k] for k,v in d['gate'].items() if not v)
    verdict='满足全部事前迁移门槛。' if d['passed'] else '未通过的项目包括'+failed+'。'
    def ci(v):return '［%.5f, %.5f］'%tuple(v)
    def hit(z):return f"{z['correct']}/{z['n']}"
    def pct(v):return '无分母' if v is None else f'{v:.1%}'
    def ids(ix):return '、'.join(f'L{i:02d}' for i in ix) or '无'
    def number(x):return '无分母' if x is None else f'{x:.6f}'
    lines=['# T1008–T1009　固定行人速度时，冻结预测能否识别风险反转？','',
      '**本地独立计算通过。** '+verdict+' 本次没有重新拟合、没有训练 Actor，也没有全场或外部验收。','',
      f"48 个全新布局中，每一对的前后行人速度曲线完全相同，只有一人的横向距离改变。对全部 192 个起点，直接预测和分人预测的风险差 RMSE 分别为 {ref['rmse']:.5f} 和 {cand['rmse']:.5f}。有效方向分别判对 {hit(ref['active'])} 和 {hit(cand['active'])}。",'',
      '![冻结预测的独立复验](T1009_TRANSFER.png)','',
      '## 1　物理与预测分开核算','',
      '同一布局有四种远近组合。前方平移 5 cm 或后方平移 7 cm。距离较远的条件过线较迟。每个起点内保持前 1 秒历史一致，仅干预一拍 0.2 秒的驱动，此后冻结 Actor 续行。跨远近条件的车况和观测可变。安全为到达且全程每 2 ms 核查的净空至少 5 cm。','',
      '|动作|到达|安全到达|前撞|后撞|超时|越界|缺测|物理步|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in [('center','原控制'),('drive_a','减小驱动'),('drive_b','增大驱动')]:
        v=phys['by_arm'][k]
        lines.append(f"|{label}|{v['arrival']}|{v['clear']}|{v['front']}|{v['rear']}|{v['timeout']}|{v['boundary']}|{192-v['n']}|{v['steps']:,}|")
    sp=d['speed']
    lines+=['',f"共 {phys['totals']['steps']:,} 步。减小驱动同时增加前方、减少后方净空的起点为 {x['opposite_gap']}/192。按干预前后各 0.2 秒路程速率核查，完整窗口 {sp['full']}，减小驱动时减速 {sp['down']}，增大时加速 {sp['up']}，两者均成立 {sp['down_up']}，三臂速度严格按小、原、大排序 {sp['ordered']}，缺窗 {sp['missing']}。",'',
      '## 2　不重拟合的外推检验','',
      '沿用 [T1007](T1007_SPLIT_RESULTS.md) 的所有已存权重及训练标准化参数。六帧 270° 车载激光的几何读出仍假设圆柱横穿。风险差为小驱动代价减大驱动代价，后续净空 0 至 10 cm 对应代价 1 至 0，区间外截断。负值支持小驱动。方向只计前缀净空 ≥5 cm 且实测差绝对值 ≥0.01 的起点。预测平局不给分。误差均保留全部起点。','',
      '|预测|RMSE|MAE|绝对误差 P95|最大误差|最坏布局平方误差占比|小驱动正确|大驱动正确|全部平局|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in NAMES.items():
        v=arms[k]
        lines.append(f"|{label}|{v['rmse']:.5f}|{v['mae']:.5f}|{v['p95']:.5f}|{v['maximum']:.5f}|{pct(v['max_layout_share'])}|{hit(v['small'])}|{hit(v['large'])}|{v['ties']}|")
    lines+=['',f"几何无解 {len(a['no_geometry'])} 例。至少一维超出训练标准化 ±4 范围的起点有 {len(a['clipped'])} 个。仅估速指从扫描中估计的两人速度。去运动量组仍有车况和距离。原头仅作历史参考。",'',
      '|分人减对照|配对 MAE 差|整布局重抽 95% 区间|逐一删除布局后的范围|','|---|---:|---:|---:|']
    for k in ('direct','sorted','speed_only','no_motion'):
        g=general['vs'][k]
        lines.append(f"|{NAMES[k]}|{g['delta']:.5f}|{ci(g['ci'])}|{ci(g['leave_out'])}|")
    g=d['gaps']['split']
    lines+=['',f"分人预测的前后净空 MAE 为 {1000*g['front']['mae']:.2f}、{1000*g['rear']['mae']:.2f} mm，最近行人判断正确 {g['limiter_correct']}/384。重抽 2,000 次，同一布局的四个起点不拆分。",'',
      '## 3　速度与横距捷径','',
      '双中要求远、近两个起点分别判对驱动方向。反转时只用两人真实速度的确定性函数无法双中，因为两个输入完全相同。激光估速却可能因距离不同而出现偏差。下表的远近规则直接读取实验条件，远选小、近选大，只作解释性参考。未换束指 0.2–0.8 秒内同一束对该人的命中归属在两条件间不变。','',
      '|平移对象|组别|对数 / 布局|远近规则|仅估速|直接|排序|分人|分人幅度比|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for side,label in SIDES.items():
        for k,title in [('reverse_all','反转'),('reverse_unswitched','未换束反转'),('reverse_switched','换束反转'),('same_all','同向'),('same_unswitched','未换束同向')]:
            z=d['sides'][side][k]
            if not z['n']:
                lines.append(f'|{label}|{title}|0 / 0|—|—|—|—|—|—|');continue
            lines.append(f"|{label}|{title}|{z['n']} / {z['layouts']}|{z['shortcut_both']}|{z['speed_only']['both']}|{z['direct']['both']}|{z['sorted']['both']}|{z['split']['both']}|{pct(z['split']['ratio']) if k.startswith('reverse') else '—'}|")
    for side,label in SIDES.items():
        g=d['sides'][side];v=g['same_all'].get('vs_direct',{'kept':[],'lost':[],'gained':[]})
        m=g['reverse_all']['motion']
        lines+=['',f"{label}反转有 {m['defined']} 对可比较估速。被平移者两端估速差绝对值中位数及 P95 分别为 {number(m['median'])}、{number(m['p95'])} m/s。同向中，分人相对直接保留 {len(v['kept'])} 对，丢失 {len(v['lost'])} 对，新增 {len(v['gained'])} 对。另有 {g['weak_all']['n']} 对未达有效门。"]
    lines+=['','幅度为两端风险差之差的一半，幅度比用两个绝对中位数相除。固定速度后，远近与过线先后仍一一对应。即使出现双中，也不能据此区分几何距离、过线时序、可见性、车体状态及原控制响应。','',
        '## 4　漏减驱与证据边界','',
        '|安全条件|起点|原头正确|直接正确|排序正确|分人正确|分人错误|分人平局|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for group,title in [('low_only','两干预仅小安全'),('low_center_safe','其中原控制也安全'),('low_alone','三臂中仅小安全'),('high_only','两干预仅大安全')]:
        v=cand[group]
        lines.append(f"|{title}|{v['n']}|{arms['T998'][group]['correct']}|{arms['direct'][group]['correct']}|{arms['sorted'][group]['correct']}|{v['correct']}|{v['wrong']}|{v['ties']}|")
    logs=[*a['resources'].values(),*read(feat.RAW/'audit/RESULT.json')['resources'].values()]
    lines+=['',f"两干预中仅小驱动安全时，分人误判增大 {lo['wrong']} 例（{ids(lo['misses'])}），平局 {lo['ties']} 例（{ids(lo['tied'])}）。样本来自规则横穿训练场，所有证据均限于当前 Actor 附近的单拍驱动预测，未证明安全强化学习或闭环到达率改善。",'',
        f"独立两路分别解码 576 条原始轨迹，核查动作、速度、时序、全部配对和预测。NumPy 与 PyTorch 复算最大差 {a['maximum']:.3g}，独审设备为 {a['gpu'].get('device','CPU')}。物理及离线提取共 {sum(v['samples'] for v in logs)} 次隔离采样，暂停与恢复 {sum(v['pauses'] for v in logs)}、{sum(v['resumes'] for v in logs)} 次。Stage 只用 8–15、24–31，未操作 Phase。预测拟合和 Actor 更新均为 0。独审为本地数值复核，远端未核。",'',
        '[协议](T1008_TIMING_PROTOCOL.md) · [一手来源](T1008_TIMING_SOURCES.md) · [实施快照](T1009_CODE_LOCK.json) · [物理登记](T1008_TIMING_AUTHORIZATION.json) · [迁移登记](T1009_TRANSFER_AUTHORIZATION.json)','',
        ' · '.join(f'[{title}]({REL}{path})' for title,path in [('物理原件','t1008_timing/score/RESULT.json'),('物理独审','t1008_report/DETAIL.json'),('物理读回','t1008_report/LOCAL_READBACK.json'),('逐例预测','t1009_transfer/estimate/RESULT.json'),('冻结独审','t1009_transfer/audit/RESULT.json'),('预测读回','t1009_transfer/LOCAL_READBACK.json'),('独立计数','t1009_evidence/CHECK.json')])]
    return '\n'.join(lines)+'\n'

def publish():
    guard()
    assert all(not p.exists() for p in (DEST,DOC,FIG))
    assert fixed.sha(SEAL)=='3d418441459c626c952672a2b11ba0e4f03e0d7388b1db114c7671ec8a56ed3d'
    assert read(SEAL)['inputs']==pin_files() and fixed.sha(src.AUTH)==PIN
    reg=read(AUTH)
    assert reg['weights_sha']==fixed.sha(frozen.WEIGHTS)==frozen.SHA
    for pid,ticks in ((reg['service_pid'],reg['service_ticks']),(36945,'758007'),(37398,'774421')):
        assert fixed.base.service.startticks(pid)!=ticks
    for folder in (feat.RAW,REPORT,OUT):
        guard();t.check_receipt(folder/'LOCAL_READBACK.json')
        starts=list(folder.rglob('START.json'))
        for path in starts:
            r=read(path);assert fixed.base.service.startticks(r['pid'])!=r['ticks']
            assert r['auth']==(fixed.sha(AUTH) if folder==OUT else PIN)
        assert len(starts)=={feat.RAW:40,REPORT:0,OUT:38}[folder]
    assert all(fixed.sha(fixed.ROOT/k)==v for k,v in reg['inputs'].items())
    a=s.end('audit');phys=read(REPORT/'DETAIL.json')
    assert a['state']=='AUDIT_PASS' and phys['eligible'] and phys['state']=='COLD_RECOUNT_PASS'
    assert a['sha']==fixed.sha(OUT/'estimate/RESULT.json') and phys['receipt']['sha256']==reg['test_receipt']
    assert not a['actor_updates'] and not a['optimizer_steps'] and not a['missing'] and not a['solves_per_path']
    x=recount.check(guard)
    body=render(phys,a,x)
    figcode=E/'t1009_figure.py'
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
