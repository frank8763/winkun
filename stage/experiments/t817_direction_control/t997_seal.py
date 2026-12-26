"""Validate the actual record chain and lock the report bytes without editing any trial."""
from t997_paper import (DOC,PRED,NEXT,SEAL,DEST,AUTH,REPORT,OUT,D,R,E,FOLD,PINS,analysis,
        physical,fixed,s,t,read,render_physical,render_prediction,REL,verify_prediction)
import fcntl,math,os,re,sys
from pathlib import Path
def summary(data):
    q=read(OUT/'audit/RESULT.json')
    title=['# T997–T998　记忆变化率是否改善减小驱动的判断？','',
        '[物理及资源记录](T997_RATE_RESULTS.md) · [采集协议](T997_RATE_PROTOCOL.md) · [预测判据](T998_RATE_PROTOCOL.md)','']
    groups=data['groups']['all']
    title+=['48 个训练布局共 192 个起点。原控制、减小、增大驱动分别安全到达 %s。全部 %d 条轨迹共 %s 步，碰撞 %d，超时 %d，越界 %d，缺测 %d。'%(
        '、'.join('%d/%d'%(groups[k]['clear'],groups[k]['n']) for k in ('center','drive_a','drive_b')),
        q['totals']['n'],format(q['physics'],','),q['totals']['collision'],q['totals']['timeout'],q['totals']['boundary'],q['missing']),'']
    if data['eligible']:
        p,a=verify_prediction()
        title+=['**'+('通过全部预测判据，下一步只允许另行登记同预算策略小试。' if a['passed'] else
                 '预测未过门。停止向策略传递该训练信号，下一步只允许先单独登记零拟合机制核查。')+'**','',
                 '![仅一种干预安全时的折外预测](T998_DIRECTION.png)','',
                 '同场基线和候选均使用风险差变化量监督。唯一差异是驱动与当前记忆或与记忆变化率的交互。','']
        for k,label in [('state','状态基线'),('history','记忆变化率')]:
            z=p['metrics'][k]; d=p['safety'][k]
            def fmt(v):return str(v['correct'])+'/'+str(v['n'])
            title+=[f"- **{label}**　仅减小驱动安全 {fmt(d['flip_low'])}，仅增大驱动安全 {fmt(d['flip_high'])}。反向双中 {fmt(z['reverse'])}，同向双中 {fmt(z['same'])}。响应幅度 {100*d['rms_ratio']:.2f}%，RMSE {z['rmse']:.6f}。"]
        title+=['','恒报零差 RMSE %.6f。辅助更新 %s 次，CPU 冷审最大差 %.3g。分支干预只有一拍，折外正确数不能换算成真实策略到达率。'%(p['metrics']['zero']['rmse'],format(p['updates'],','),a['comparison']['maximum']),'',
                '[完整对照、实测速率与未过项](T998_RATE_RESULTS.md) · [方法边界](T998_RATE_METHOD.md) · [预测冷审]('+REL+'t998_rate/audit/RESULT.json)','']
        from t997_braking import render
        title+=render(data['samples'],p,a,read(DEST/'SPEED_PHYSICS.json'),read(OUT/'score/RESULT.json'))
    else:title+=['物理支持不足，未发预测或策略训练。保留全部已完成和未触发项。','']
    title+=['本轮真实 Actor 更新 0 次。没有新全场或外部验收，未证明领先。仅本地逐件核验，远端未核。','',
            '[物理冷审]('+REL+'t997_rate/audit/RESULT.json) · [联合读回]('+REL+'t997_evidence/LOCAL_READBACK.json)']
    return chr(10).join(title)+chr(10)

def validate(mode):
    assert sys.flags.optimize==0 and mode in ('write','seal')
    assert os.sched_getaffinity(0)=={14} and not s.cal.resource()['overlap']
    data=analysis(physical())
    assert read(DEST/'MECHANISM.json')==data
    docs=[D/'T997_RATE_PROTOCOL.md',D/'T997_RATE_SOURCES.md',D/'T998_RATE_PROTOCOL.md']
    roots=[OUT,REPORT,DEST]
    bodies={DOC:render_physical(data)}
    extra=set()
    if data['eligible']:
        verify_prediction()
        bodies[PRED]=render_prediction(data)
        docs.extend([D/'T998_RATE_METHOD.md',D/'T997_SPEED_NOTE.md'])
        refs=read(DEST/'SPEED_GEOMETRY.json')
        s.leases.verify_inputs(refs)
        assert fixed.base.service.startticks(refs['pid'])!=refs['ticks']
        assert read(DEST/'SPEED_PHYSICS.json')['maximum']<=1.e-10
        roots.append(FOLD)
        tests=read(D/'T998_PREFLIGHT.json')
        s.leases.verify_inputs(tests)
        extra.update(fixed.ROOT/k for k in tests['inputs'])
        extra.add(D/'T998_PREFLIGHT.json')
        bridge=tests['bridge']
        assert bridge['synthetic_only'] and bridge['command_gradient_unchanged'] and bridge['detached_inputs_actions_labels']
        assert bridge['gradient_norms']['commands']==bridge['actor_updates']==0
        assert bridge['gradient_max_abs']<1.e-12 and len(bridge['rejected'])==8
        assert all(bridge['gradient_norms'][k]>0 for k in ('encoder','memory','auxiliary_head'))
    bodies[NEXT]=summary(data)
    for doc,body in bodies.items():
        if mode=='write' and not doc.exists():
            with doc.open('x') as out:out.write(body)
        assert doc.read_text()==body
        docs.append(doc)
    if mode=='write':return
    assert (D/'T997_RATE.png').is_file()
    if data['eligible']:
        assert all((D/f).is_file() for f in ['T998_RATE.png','T998_DIRECTION.png'])
        assert tests['predict']['rate_seconds']==.4 and tests['predict']['baseline_identity']
        for file in [DEST/'SPEED_GEOMETRY.json',DEST/'SPEED_PHYSICS.json']:extra.add(file)
    docs.extend([D/'OVERNIGHT_20261216.md',D/'T997_HANDOFF.md'])
    files=extra|{AUTH,DEST/'MECHANISM.json',E/'t962_manuscript.py',E/'t990_confirm.py',E/'t992_pairs.py',E/'t992_trial.py',E/'t992_confirm.py',E/'t988_workers.py'}
    for root in roots:
        if root==DEST:continue
        f=root/'LOCAL_READBACK.json'
        t.check_receipt(f)
        files.add(f)
        print(root.name,len(read(f)['members']),fixed.sha(f))
    for prefix in ['t997','t998']:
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
