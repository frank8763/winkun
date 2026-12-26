"""Post-exit independent checks and receipt. Does not fit or run a simulator."""
from t1018_trial import *
import t1018_check as recount
import t1018_supp as supp
import subprocess, tempfile,re
DEST=R/'t1018_evidence'
DOC=D/'T1018_RESPONSE_RESULTS.md'
def ratio(a):return f"{a['correct']}/{a['n']}"
def ci(a):return f"{a['delta']:+.6f} [{a['ci'][0]:+.6f}, {a['ci'][1]:+.6f}]"
def ids(ls):return '、'.join(f'L{v}' for v in ls) or '无'
def make(x,dev,phys,a):
    u=a['summary'];m=u['start']['all']['arms'];s=u['speed'];logs=x['resource_checks']
    lines=[];p=lines.append
    p('# E 组独审结果　同一布局内改变行人速度，能否改善动作判断？\n')
    p(f"**数值核对通过。候选通过 {sum(x['gates'].values())}/18 项，原分人通过 {sum(x['baseline'].values())}/14 项。** 条件须同时通过。真实 Actor 更新 0。预测器从未选动作，无闭环获益结论。")
    p('\n[事前协议](T1016_RESPONSE_PROTOCOL.md) · [依据与反例](T1016_RESPONSE_SOURCES.md) · [旧 D 组](T1015_JOINT_RESULTS.md) · [训练独审](../../../runs/t817_direction_control/t1016_response/AUDIT.json) · [物理读回](../../../runs/t817_direction_control/t1017_report/DETAIL.json) · [冻结独审](../../../runs/t817_direction_control/t1018_transfer/audit/RESULT.json) · [逐例复算](../../../runs/t817_direction_control/t1018_evidence/CHECK.json)')
    p('\n## 1　训练与物理记录\n')
    p('144 个开发布局，576 起点，576 条单人变速边。只增加快慢净空差的四列平方误差，权重为 1。推断只看一个起点。按布局六折留出，另一次全量定版，未按折外得分调整。')
    for k in ['split','response']:
        l=dev['dev']['all'][k];v=dev['oof_response'][k]
        p(f"\n{k} 折外 RMSE {l['rmse']:.5f}，方向 {l['correct']}/{l['active']}，前、后变速净空变化 MAE 分别为 {v['front']['varied_mae_mm']:.3f}、{v['rear']['varied_mae_mm']:.3f} mm。")
    p('\n独立 E 组前后各 24 布局。每个布局四格，另一人保持固定。实际反馈可变。分岔在第 1 秒，转向相同，减、增驱动各维持 0.2 秒，随后原控制器续行。安全到达要求全程最小净空至少 50 mm。\n\n|分支|到达|安全到达|前撞|后撞|超时|越界|缺测|步数|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,name in [('center','原'),('drive_a','小'),('drive_b','大')]:
        z=phys['by_arm'][k];assert z['collision']==z['front']+z['rear']
        p(f"|{name}|{z['arrival']}|{z['clear']}|{z['front']}|{z['rear']}|{z['timeout']}|{z['boundary']}|{192-z['n']}|{z['steps']:,}|")
    p(f"\n总步数 {sum(z['steps'] for z in phys['by_arm'].values()):,}。0.8–1.0 与 1.0–1.2 秒实测速率，减速 {s['down']}/192，加速 {s['up']}/192，同时成立 {s['down_up']}，干预后小＜原＜大 {s['ordered']}，缺窗 {s['missing']}。小驱动增加前净空并降低后净空 {x['opposite_gap']}/192。")
    p('\n## 2　全起点与保留\n\n全 192 个起点算误差。前缀净空至少 50 mm 且 |Δ|≥0.01 时计方向。Δ 是小减大代价，负值偏好小。安全子集独立于方向筛选。平局不给分。以下“原亦安全”和“三臂仅小”拆分“两干预仅小”。\n\n|方法|RMSE|MAE|方向|全体平局|该小判大|该小平局|两干预仅小|原亦安全|三臂仅小|两干预仅大|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,name in [('direct','直接岭'),('mlp','强直接'),('sorted','排序'),('speed_only','仅估速'),('no_motion','去行人运动量'),('T998','历史头'),('split','原分人'),('response','速度响应')]:
        z=m[k];p(f"|{name}|{z['rmse']:.5f}|{z['mae']:.5f}|{ratio(z['active'])}|{z['ties']}|{z['small']['wrong']}/{z['small']['n']}|{z['small']['ties']}|{ratio(z['low_only'])}|{ratio(z['low_center_safe'])}|{ratio(z['low_alone'])}|{ratio(z['high_only'])}|")
    for k in ['mlp','split','response']:
        l=m[k]['low_only'];p(f"\n{k} 两干预仅小安全组误判 {ids(l['misses'])}，平局 {ids(l['tied'])}。")
    p(f"\n候选相对原分人方向纠正 {ids(x['arms']['split']['corrected'])}，丢失 {ids(x['arms']['split']['lost'])}。候选减原 MAE {ci(x['contrasts']['split'])}，{x['contrasts']['split']['wins']}/48 布局降低。原减强直接 {ci(x['base_ci']['mlp'])}，候选减强直接 {ci(x['contrasts']['mlp'])}。同种子 2026121618，完整布局重抽 2,000 次，95% 分位区间，不作多重校正。")
    p('\n## 3　变速净空变化与风险差响应\n\n每侧 48 条同距变速边，每边 2 个动作。净空误差取变速者实测与预测的快减慢之差的绝对值，按 24 个布局重抽。风险误差针对整车 Δ 的变化。\n\n|侧|模型|净空 MAE mm|小驱动 mm|大驱动 mm|风险响应 MAE|\n|---|---|---:|---:|---:|---:|')
    for side,label in [('front','前'),('rear','后')]:
        for k in ['split','response']:
            v=u['responses'][side][k];l,h=v['by_action_mm']
            p(f"|{label}|{k}|{v['mm']['mae']:.4f}|{l['mae']:.4f}|{h['mae']:.4f}|{v['risk_change']['mae']:.6f}|")
    for side in ['front','rear']:
        v=u['responses'][side];p(f"\n{side} 候选减原误差 {ci(v['contrast_mm'])} mm，降低 {x['motion'][side]['wins']}/24 布局。")
    p('\n## 4　两端都判对才计入\n\n同距变速和同速变距组成主边。远快与近慢比较另列，不重复累计。保、失、增相对原分人法，按边计数，多个错误可以源于同一起点。换束指中间四个扫描时刻被改变行人的命中束集合发生变化。\n\n|行人|组别|布局|对数|强直接|原分人|候选|保 / 失 / 增|候选未换束|候选换束|\n|---|---|---:|---:|---:|---:|---:|---|---|---|')
    for side,label in [('front','前'),('rear','后')]:
        for tag,descr in [('reverse_all','主反转'),('same_all','主同向'),('speed_reverse','同距变速反转'),('speed_same','同距变速同向'),('distance_reverse','同速变距反转'),('conflict_reverse','远快近慢反转'),('conflict_same','远快近慢同向')]:
            v=u['sides'][side][tag];n=v['n']
            if not n:p(f'|{label}|{descr}|0|0|—|—|—|—|—|—|');continue
            vv=v['vs_split'];l=' / '.join(str(len(vv[r])) for r in ['kept','lost','gained'])
            if 'stable_n' in v:h=v['stable_both']['response'];a0=v['stable_n']
            else:
                st=u['sides'][side][tag.replace('_all','_unswitched')];a0=st['n'];h=st['response']['both'] if a0 else 0
            p(f"|{label}|{descr}|{v['layouts']}|{n}|{v['mlp']['both']}|{v['split']['both']}|{v['response']['both']}|{l}|{h}/{a0}|{v['response']['both']-h}/{n-a0}|")
    b=x['bounds']['all'];p(f"\n只用真实横距、只用真实速度的宽松正确数上限分别为 {b['distance']['ceiling']}、{b['speed']['ceiling']}，共 {len(x['active'])} 个有效起点。固定量相同的每一互斥反转对至少错一次。此上界不约束测量误差、车辆响应或组合捷径。")
    p('\n## 5　逐例对照与事后检查\n\n|起点|变动侧|实测 Δ|原分人|候选|强直接|真实小/大净空 mm|候选小/大净空 mm|安全原小大|两动作最近人均对|\n|---|---|---:|---:|---:|---:|---|---|---|---|')
    for v in x['errors']:
        two=lambda k:'/'.join(f'{t:.2f}' for t in v[k]);z=''.join(str(int(c)) for c in [v['center'],*v['safe']])
        p(f"|L{v['index']}|{('前','后')[v['index']//4%2]}|{v['delta']:+.5f}|{v['split']:+.5f}|{v['response']:+.5f}|{v['mlp']:+.5f}|{two('observed_mm')}|{two('estimated_mm')}|{z}|{'是' if v['actual_role']==v['predicted_role'] else '否'}|")
    for k in ['split','response']:
        r=x['role_check'][k];p(f"\n{k} 两动作都找对最近人仍错 {ids(r['miss_despite_exact'])}。强制用实测最近人取预测列，纠正 {ids(r['oracle_gained'])}，新增错误 {ids(r['oracle_lost'])}。实测角色仅供归因，不可用于推断。")
    rear=u['sides']['rear']['speed_reverse']
    assert rear['n']==rear['split']['both']==rear['response']['both']==24 and rear['layouts']==17
    assert x['role_check']['response']['miss_ids']==x['role_check']['split']['miss_ids']==[22,32,36,78,172]
    assert x['arms']['split']['active']==184 and m['response']['small']['correct']==m['response']['small']['n']==74
    assert m['response']['low_alone']['n']==2 and m['response']['low_only']['n']==3
    assert u['sides']['front']['distance_reverse']['layouts']==2
    p('\\n后方同距变速反转来自 17 个布局，原分人和候选都已 24/24，本批没有可再纠正的该类反转。五错完全相同，均为应选大却选小，故不能把原模型的成功归给新增损失。前方同速变距反转只有 2 个布局，少于 3 个。两干预仅小安全 3 例，三臂唯一小安全 2 例，都不足 4 例。保留已观察到的判断，不能推出安全子集稳定。')
    p('\\n后方变速净空变化误差的区间跨零，且仅 7/24 个后方布局降低。总体 MAE 的差值区间全部高于零。新增目标无法替代原分人法。下一步应另行预设具有足够后方反转和仅小安全支持的独立布局，在观测噪声下检查动作间相对净空误差。未启动。')
    p('\n## 6　判定、资源与审计边界\n')
    for key in ['baseline','gates']:
        p(f"\n{key} 未通过项为 "+('、'.join(k for k,v in x[key].items() if not v) or '无')+'。')
    p(f"\nStage 仅 8–15、24–31，16 名工人，分波记录 {logs['waves']}。隔离采样 {logs['samples']:,}，重叠采样 {logs['overlap_samples']}，只让 Stage 暂停和恢复各 {logs['pauses']} 次。未操作 Phase。空闲 GPU 参与开发、物理和冻结核对的记录为 {dev['gpu']['enabled']}、{phys['gpu']['enabled']}、{a['gpu']['enabled']}。开发双路最大差 {dev['maximum']:.3g}，预测双路最大差 {a['maximum']:.3g}。3 项登记与 78 个阶段 PID/startticks 均退出。")
    p('\n独立实现复算沿用相同模拟器、任务定义和物理原件，不能替代第三方复现。仅检验固定控制器的一拍干预。未加相机、训练 Actor、全场、外验、晋升、推送或投稿。仅本地 SHA-256 读回，远端未核。')
    return '\n'.join(lines)+'\n'
def publish():
    guard()
    assert all(not p.exists() for p in (DEST,DOC))
    assert read(SEAL)['inputs']==pin_files() and fixed.sha(src.AUTH)==PIN
    reg=read(AUTH)
    assert reg['code_lock']==fixed.sha(SEAL) and reg['weights_sha']==fixed.sha(frozen.WEIGHTS)==frozen.SHA
    assert reg['direct_mlp_sha']==fixed.sha(mlp.WEIGHTS)==mlp.SHA
    assert reg['response_sha']==fixed.sha(response.WEIGHTS)==response.SHA
    response.check()
    for file in (AUTH,src.AUTH,D/'T1016_RESPONSE_AUTHORIZATION.json',D/'T1010_DIRECT_AUTHORIZATION.json'):
        info=read(file)
        assert fixed.base.service.startticks(info['service_pid'])!=info['service_ticks']
        for i,(k,v) in enumerate(info['inputs'].items()):
            if i%128==0:guard()
            assert fixed.sha(fixed.ROOT/k)==v,k
    for folder,n in [(feat.RAW,40),(REPORT,0),(OUT,38),(mlp.WEIGHTS.parent,0),(response.WEIGHTS.parent,0)]:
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
    dev=read(response.WEIGHTS.parent/'AUDIT.json')
    assert not dev['actor_updates'] and dev['state']=='AUDIT_PASS' and len(dev['checks'])==7
    logs=[*read(feat.RAW/'audit/RESULT.json')['resources'].values(),*a['resources'].values()]
    assert all(z['pauses']==z['resumes'] for z in logs)
    x['resource_checks']={k:sum(v[k] for v in logs) for k in ['pauses','resumes','samples','overlap_samples']}
    x['resource_checks']['waves']=[v['waves'] for v in logs]
    body=make(x,dev,phys,a)
    files=supp.make(x)
    with tempfile.TemporaryDirectory(dir=R) as td:
        root=Path(td)
        for k,b in files.items():(root/k).write_bytes(b)
        guard()
        expected=subprocess.check_output([sys.executable,'-B','verify.py'],cwd=root,timeout=120)
    paths=[(D/v).resolve() for v in re.findall(r'\]\(([^)]+)\)',body)]
    assert all(p.is_file() or p==DEST/'CHECK.json' for p in paths)
    guard()
    DEST.mkdir()
    write(DEST/'CHECK.json',dict(**x,retired_starts=78,services_exited=True))
    for file,data in [(DEST/'EXPECTED.txt',expected),(DOC,body.encode())]:
        with file.open('xb') as fp:fp.write(data)
        assert file.read_bytes()==data
    code=[f for j in range(1016,1019) for f in [*E.glob(f't{j}_*'),*D.glob(f'T{j}_*')] if f.is_file()]
    receipts=[f/'LOCAL_READBACK.json' for f in (feat.RAW,REPORT,OUT,mlp.WEIGHTS.parent,response.WEIGHTS.parent)]
    items=sorted(set(paths+code+receipts+[DEST/'EXPECTED.txt',supp.W/'scan_features.py',supp.W/'development.json',supp.W/'frozen.json',mlp.WEIGHTS,response.WEIGHTS]))
    t.receipt(items,DEST/'LOCAL_READBACK.json')
    size=lambda *dirs:sum(p.stat().st_size for folder in dirs for p in folder.rglob('*') if p.is_file())
    budgets=[size(response.WEIGHTS.parent),size(feat.RAW,REPORT),size(DEST,OUT)+sum(f.stat().st_size for f in code)]
    assert all(v<cap*2**20 for v,cap in zip(budgets,[12,960,52])) and sum(budgets)<2**30
    guard();print('EVIDENCE',fixed.sha(DEST/'LOCAL_READBACK.json'),budgets,len(items))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish()

