"""Validate the actual record chain and lock the report bytes without editing any trial."""
from t994_paper import (DOC,PRED,NEXT,SEAL,DEST,AUTH,REPORT,OUT,D,R,E,FOLD,PINS,analysis,
        physical,fixed,s,t,read,render_physical,render_prediction,REL,verify_prediction)
import fcntl,math,os,re,sys
from pathlib import Path
import t996_trial as observe
import t996_trace as trace

AT=observe.OUT
OBS=D/'T996_ATTRIBUTION_RESULTS.md'
def show_effects(data):
    assert data['eligible'] and not data['passed']
    assert fixed.sha(observe.AUTH)==os.environ['T996_SHA']
    observe.retired(AT,observe.AUTH)
    s.leases.verify_inputs(read(observe.AUTH))
    a=read(AT/'audit/RESULT.json');p=read(AT/'estimate/RESULT.json')
    assert a['state']=='AUDIT_PASS' and a['sha']==fixed.sha(AT/'estimate/RESULT.json')
    assert a['summary']==p['summary'] and a['decision']==p['decision']
    assert a['missing']==a['actor_updates']==a['physical']==a['fit']==0
    assert a['maximum']<=1.e-9 and a['per_path']==6144 and a['outputs']==12288
    for arm in ['mean','history']:
        rr=p['rows'][arm]
        assert trace.aggregate(rr)==p['summary'][arm]
        for u,v in zip(data['edges'],rr,strict=True):
            assert (u['id'],u['ix'],u['front'],u['category'])==(v['edge'],v['keys'],v['front'],v['category'])
            i,j=u['ix']
            assert math.isclose((data['samples'][j]['delta']-data['samples'][i]['delta'])/2,v['truth'],abs_tol=1.e-12)
            assert math.isclose(sum(v[k] for k in trace.OBS),v['pred'],abs_tol=1.e-12)
        z=p['summary'][arm]['reverse']
        assert math.isclose(z['truth'],data['metrics'][arm]['margin']['truth_rms'],abs_tol=1.e-12)
        assert math.isclose(z['pred'],data['metrics'][arm]['margin']['pred_rms'],abs_tol=1.e-12)
    labels={'all':'全部','reverse':'反向','front':'前人变速反向','rear':'后人变速反向','same':'同向','weak':'方向不明确'}
    names={'history':'显式变化量','mean':'均值'}
    results=['# T996　历史激光、车况与动作对风险差预测各有多大影响？','',
       '仅分析两组已有模型的折外终值。每条物理配对从慢端出发，枚举四组输入的全部 16 种替换组合。混合观测只用于解释网络输出，没有产生新的行驶轨迹。详见[事前协议和参考文献](T996_ATTRIBUTION_PROTOCOL.md)。','',
       '## 四组输入对风险差半差的贡献','',
       '对每种替换顺序，记录加入该组前后的输出差，取 24 种顺序的平均再除以二。逐边的四项有符号贡献之和等于预测半差。表内为各项均方根，不能直接相加。H 为过去五帧激光，L 为第 1 秒的当前激光，B 为车况、目标和上拍动作，A 为待比较的驱动与转向指令。','',
       '|监督|条件|对数/布局数|实测|预测|H|L|B|A|H 与实测同号|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for mode,name in names.items():
        for k,lbl in labels.items():
            z=p['summary'][mode][k]
            if not z['n']:continue
            results.append('|%s|%s|%d/%d|%.7f|%.7f|%.7f|%.7f|%.7f|%.7f|%d/%d|'%(name,lbl,z['n'],z['layouts'],*(z[t] for t in ['truth','pred',*trace.OBS]),z['past_aligned'],z['n']))
    results+=['','## 只替换历史激光时，记忆是否改变','',
       '其余输入固定在慢端。各层用自身坐标均方根表示变化，只有最后两列的记忆量处于同一坐标系。改变不等于能正确区分行人运动方向。','',
       '|监督|条件|历史变化对数|末帧记忆变化对数|过去激光|历史编码|0.8 秒记忆|1 秒记忆|1 秒 / 0.8 秒|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for mode,name in names.items():
        for k,lbl in labels.items():
            z=p['summary'][mode][k]
            if not z['n']:continue
            results.append('|%s|%s|%d/%d|%d/%d|%.7f|%.7f|%.7f|%.7f|%s|'%(name,lbl,z['laser_changed'],z['n'],z['gru_changed'],z['n'],*(z[t] for t in ['laser','encoded','gru08','gru10']),'%.1f%%'%(100*z['retention']) if z['retention'] is not None else '无定义'))
    results+=['','## 同向变化是否在两个动作相减后抵消','',
       '仅列方向反转的配对。将两端都从慢变到快，分别计算减小和增大驱动对应输出的半差，再看相减后的半差。末列为相减后的 RMS 除以两项 RMS 之和。两端绝对输出没有用概率校准，不能据此宣称对真实碰撞概率的估计准确。','',
       '|监督|条件|减小驱动输出|增大驱动输出|两者相减|比值|','|---|---|---:|---:|---:|---:|']
    for mode,name in names.items():
        for k in ('reverse','front','rear'):
            z=p['summary'][mode][k]
            if not z['n']:continue
            results.append('|%s|%s|%.7f|%.7f|%.7f|%s|'%(name,labels[k],z['low'],z['high'],z['pred'],'%.1f%%'%(100*z['cancel_ratio']) if z['cancel_ratio'] is not None else '无定义'))
    branch={'early_motion_readout':'优先检查如何把早期运动表征直接用于动作风险差监督','check_sensor':'先核查测距与运动观察来源','inspect_offset_and_cancellation':'先查共同偏移与通道抵消'}[p['decision']]
    results+=['','## 结论范围','',
       '按事前分流，下一步建议'+branch+'。该结论只能指导后续假设，不能推翻 [T995 的判定](T995_CHANGE_RESULTS.md)或证明闭环收益。','',
       '主算和独立重建各核对 6,144 条输入序列、12,288 个标量输出。NumPy 逐门展开与 PyTorch GRUCell、全排列与子集权重两路对照，最大绝对差 %.3g。缺测 0，新增环境步、拟合、Actor 更新均为 0。远端未核。'%a['maximum'],'',
       '[登记](T996_ATTRIBUTION_AUTHORIZATION.json) · [逐边原件](@t996_attribution/estimate/RESULT.json) · [独审](@t996_attribution/audit/RESULT.json) · [本地读回](@t996_attribution/LOCAL_READBACK.json)']
    return '\n'.join(results).replace('(@','('+REL)+'\n'

def validate(mode):
    assert sys.flags.optimize==0
    assert os.sched_getaffinity(0)=={14} and not s.cal.resource()['overlap']
    data=analysis(physical())
    assert read(DEST/'MECHANISM.json')==data
    docs=[D/'T994_EFFECT_PROTOCOL.md',D/'T994_EFFECT_SOURCES.md',D/'T995_CHANGE_PROTOCOL.md']
    roots=[OUT,REPORT,DEST]
    bodies={DOC:render_physical(data)}
    extra=set()
    if data['eligible']:
        observe.retired(FOLD,PINS)
        bodies[PRED]=render_prediction(data)
        docs.extend([D/'T995_METHOD_DERIVATION.md',D/'T994_SPEED_NOTE.md'])
        refs=read(DEST/'SPEED_GEOMETRY.json')
        s.leases.verify_inputs(refs)
        assert fixed.base.service.startticks(refs['pid'])!=refs['ticks']
        assert read(DEST/'SPEED_PHYSICS.json')['maximum']<=1.e-10
        roots.append(FOLD)
        tests=read(D/'T995_PREFLIGHT.json')
        s.leases.verify_inputs(tests)
        extra.update(fixed.ROOT/k for k in tests['inputs'])
        extra.add(D/'T995_PREFLIGHT.json')
        bridge=tests['bridge']
        assert bridge['synthetic_only'] and bridge['command_gradient_unchanged'] and bridge['detached_inputs_actions_labels']
        assert bridge['gradient_norms']['commands']==bridge['actor_updates']==0
        assert bridge['gradient_max_abs']<1.e-12 and len(bridge['rejected'])==8
        assert all(bridge['gradient_norms'][k]>0 for k in ('encoder','memory','auxiliary_head'))
        if not data['passed']:
            bodies[OBS]=show_effects(data)
            roots.append(AT)
            docs.append(observe.PROTO)
    for doc,body in bodies.items():
        if mode=='write' and not doc.exists():
            with doc.open('x') as out:out.write(body)
        assert doc.read_text()==body
        docs.append(doc)
    if mode=='write':return
    docs.append(NEXT)
    files=extra|{AUTH,DEST/'MECHANISM.json',E/'t962_manuscript.py',E/'t990_confirm.py',E/'t992_pairs.py',E/'t992_trial.py',E/'t992_confirm.py',E/'t988_workers.py'}
    for root in roots:
        if root==DEST:continue
        f=root/'LOCAL_READBACK.json'
        t.check_receipt(f)
        files.add(f)
        print(root.name,len(read(f)['members']),fixed.sha(f))
    for prefix in ['t994','t995','t996']:
        files.update(E.glob(prefix+'*.*'))
    links=0
    for doc in docs:
        files.add(doc)
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if target.startswith('https://'):continue
            path=(doc.parent/target).resolve()
            assert path.is_relative_to(fixed.ROOT) and (path.is_file() or path==SEAL),path
            if path!=SEAL:files.add(path)
            links+=1
    all_files=set(files)|{p for root in roots for p in root.rglob('*') if p.is_file()}
    actual=sum(f.stat().st_size for f in all_files)
    assert actual<2**30-2**20
    if not SEAL.exists():t.receipt(sorted(files),SEAL)
    t.check_receipt(SEAL)
    assert {fixed.ROOT/z['path'] for z in read(SEAL)['members']}==files
    print('LOCAL PASS',len(files),'links',links,'bytes',actual,'SHA',fixed.sha(SEAL))

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert sys.argv[1] in ('write','seal')
        validate(sys.argv[1])
