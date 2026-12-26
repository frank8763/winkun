"""Publish the audited fixed-frame results and explicitly log the audit read-span discrepancy."""
import datetime,fcntl,hashlib,os,re,subprocess,sys,time,traceback
from pathlib import Path
import t1091_r1_exporter as x
R=x.RUNS;D=x.DOC;O=R/'t1132_pose_error_recovery';B=R/'t1132_pose_error';H=R/'t1130_turn'
report=D/'T1132_POSE_ERROR_REPORT.md';status=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
seal=O/'CLOSE_PLAN.json'
base=dict(actor_gate='NO-GO',physics=0,policy_queries=0,**x.BASE)
def read(s):return x.read(O/(s+'.json'))
def rel(p):return str(p.relative_to(x.ROOT))
def digest(b):return hashlib.sha256(b).hexdigest()
def retired(d):
    p=Path('/proc',str(d['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=d['ticks']
def verify(g,pins):
    for k,h in pins.items():
        g.check();assert x.sha(x.ROOT/k)==h,k
def plan(g):
    assert not report.exists() and not seal.exists() and not (O/'SHA256.txt').exists()
    assert b'T1131 ' in status.read_bytes()[:80]
    pins={}
    for s in ['REGISTRATION','READOUT_PLAN','CONTRAST_PLAN']:
        for k,h in read(s)['pins'].items():assert pins.setdefault(k,h)==h
    prior={l.split('  ',1)[1]:l[:64] for l in (H/'SHA256.txt').read_text().splitlines()}
    for n in ['t965_policy.py','t1130_turn.py','t1102_packet.py']:
        p=x.HERE/n
        assert x.sha(p)==prior[rel(p)]
        pins[rel(p)]=prior[rel(p)]
    for p in [*B.iterdir(),*O.iterdir(),Path(__file__).resolve()]:
        assert pins.setdefault(rel(p),x.sha(p))==x.sha(p)
    verify(g,pins)
    meta=set()
    for p in [*B.glob('*.json'),*O.glob('*.json')]:
        d=x.read(p)
        if 'pid' not in d:continue
        retired(d);meta.add((d['pid'],d['ticks']))
        assert d['cpu']==[14] and all(d[k]==v for k,v in x.BASE.items())
        assert d.get('physics',0)==d.get('policy_queries',0)==0
    assert len(meta)==10,len(meta)
    x.write(seal,dict(pins=pins,retired=sorted(meta),prior_status=x.sha(status),seconds=120,max_bytes=32*2**20,
       resources=g.stats(),**x.identity(),**base))
def text(d,a,c,b,rows):
    profiles=d['profiles']
    s=['# T1132-R1　后方漏报的车姿误差分解','',
    '**结论为 NO-GO。** 19 次后方漏报中，纵移贡献全部为负，单独换入实测纵移只让 15 次在原首破线步低于 50 mm。余下 4 次全部出现在负转向的快速端，来自两个已见布局族。全部换成实测车姿后仍有 1 次被平面几何漏掉。统一增加净空留量也无法在这批数据中同时避免漏报和误报。','',
    '[原协议](T1132_POSE_ERROR_PROTOCOL.md) · [接线修复](T1132_POSE_ERROR_RECOVERY_PROTOCOL.md) · [读出登记](T1132_R1_READOUT.md) · [事后核对登记](T1132_R1_CONTRAST.md) · [原轨迹清单](../../../runs/t817_direction_control/t1130_turn/SHA256.txt) · [上一轮窗口预测](T1131_CLEARANCE_REPORT.md)','',
    '## 分母与时刻','',
    '8 个已见 TRAIN 族各有原卡和同族反射。64 张卡各取自然 N、固定负转 L、固定正转 R，共 192 条。反射与速度配对相关，不作独立样本。1.0 s 和 1.2 s 两次车姿差用于外推至 1.8 s 以内。使用登记的行人真值。只按实测事件、原车身报警、窗末的顺序定位一个目标步。44 个无可比目标的角色仍在逐条记录中。','',
    '| 角色 | 首破线 | 仅报警 | 窗末 | 删失排除 | 可比 |','|---|---:|---:|---:|---:|---:|',
    '| 前人 | 72 | 4 | 88 | 28 | 164 |','| 后人 | 111 | 0 | 65 | 16 | 176 |','',
    '后方 111 次由 92 次原预警命中与 19 次漏报构成。另 1 次后方首破线在 1.8 s 之后，故与全轨迹 112 次的分母不同。后方漏报有 9 次也是联合漏报，另 10 次同时存在前方预警。前、后角色各自的目标时刻可以不同。下表是事后在指定一帧进行替换的次数，不能解读为新预测器的召回率、误报率或后碰避免率。','',
    '## 逐项检验','',
    '用世界坐标 x、y 和偏航角表示车姿。车辆起始朝向为世界 x 正方向。每个贡献为六个替换顺序下净空变化的平均，负值表示换入实测分量后更接近行人。几何项为封存三维表面距离减去实测车姿下车身和两只后轮水平矩形的最小净空。四项之和等于实测表面净空减外推净空。','',
    '| 项目 | 使净空减小 | 单项贡献足以越线 | 单独换入实测量后越线 |','|---|---:|---:|---:|']
    fn=profiles['rear_FN']
    for j,k in enumerate(['纵移 x','横移 y','偏航角','几何残差']):
        solo=str(fn['solo'][j])+'/19' if j<3 else '不适用'
        s.append(f"| {k} | {fn['negative'][j]}/19 | {fn['sufficient'][j]}/19 | {solo} |")
    s+=['','19 次漏报在首破线步的外推净空中位数为 61.052 mm，实测车姿三框为 49.857 mm，原三维表面为 49.924 mm。没有一项运动贡献通过事前的逐例 19/19 门。','',
        '### 分组贡献，单位 mm','',
        '每格依次为最小值、中位数、最大值。首破线、误报警和窗末来自不同时间，分组只作描述。O 为原卡，M 为同族反射。N 无后方漏报。','',
        '| 分组 | 条数 | 纵移 | 横移 | 偏航 | 几何 |','|---|---:|---:|---:|---:|---:|']
    groups=[('后方漏报','rear_FN'),('联合漏报','joint_FN'),('被前方预警掩盖','masked_FN'),('其余后方','rear_other'),('后方命中','rear_TP'),('后方阴性','rear_TN'),('前方可比','front'),('前方误报','front_FP')]
    groups += [('后方 '+k,'rear/'+k) for k in ['O','M','N','L','R','ON','OL','OR','MN','ML','MR']]
    groups += [('后方漏报 '+k,'miss/'+k) for k in ['O','M','L','R','OL','OR','ML','MR']]
    for label,key in groups:
        p=profiles[key]
        s.append('| '+label+' | '+str(p['n'])+' | '+' | '.join(' / '.join(f'{v*1000:.3f}' for v in p['series'][k]) for k in ['x','y','yaw','geom'])+' |')
    s+=['','## 事后反例核对','',
       '下表每列换入指定的实测坐标，其余保持原外推。数值是目标帧三框净空低于 50 mm 的条数。所有八列都列出，不用于逐卡选择。','',
       '| 子集 | 无 | x | y | x+y | 偏航 | x+偏航 | y+偏航 | 三项 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,title in [('rear_FN','后方漏报'),('joint_FN','联合漏报'),('rear_TN','后方阴性')]:
        v=c['counts'][k];s.append('| '+title+'（'+str(v['n'])+'） | '+' | '.join(map(str,v['below']))+' |')
    s+=['','### 只换纵移仍未破线的 4 条记录','',
       '全为 L 臂，最近部件均为车身。V1 为同卡后人较快的一端，W0/W1 为窄距和宽距。步长 2 ms。表中均为 mm，按未舍入值判断。','',
       '| 卡片 | 步号 | 联合漏报 | 原外推 | 仅 x | x+y | x+偏航 | 实测车姿三框 | 三维实测 |','|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for k,v in c['exceptions'].items():
        r=rows[k+':1'];id0=k.split(':')[0];twin=id0.replace('V1','V0');cards=x.read(H/'REGISTRATION.json')['cards']
        assert k.endswith(':L') and r['nearest']=='base' and abs(cards[id0]['velocity'][1][1])>abs(cards[twin]['velocity'][1][1])
        s.append('| '+id0[6:]+' | '+str(r['target'])+' | '+('是' if r['joint']=='FN' else '否')+' | '+' | '.join(f'{n*1000:.5f}' for n in [v[0],v[1],v[3],v[5],v[7],r['values']['surface']])+' |')
    s+=['','余下 4 条只换纵移与偏航后仍比 50 mm 高 0.488–0.735 mm，再换入横移后 3 条过线。F0004-W0-V1_O 第 777 步还差 0.05246 mm，完整几何再减少 0.08446 mm，实测 49.96799 mm。该例由前方预警覆盖。','',
       '相反，阴性 F0010-W1-V0_O 的 L 臂在第 900 步只换纵移会得到 44.78612 mm，三项全换为 50.37728 mm，三维实测 50.34814 mm。即使能精确知道未来纵移，单独修这一项仍会给一个未破线样本错误报警。','',
       '### 固定留量的反例','',
       '此处换回第 601–900 步整个预测窗的后人三框最小值，比较实测阳性中的最大预测值与实测阴性中的最小预测值。前者大于等于后者时，任何统一报警阈值都无法将这两类完全分开。未计算最优阈值。','',
       '| 组别 | 阳性 | 阴性 | 阳性最大值 mm | 阴性最小值 mm | 范围重叠 |','|---|---:|---:|---:|---:|---|']
    for k in ['*','O','M','N','L','R','ON','OL','OR','MN','ML','MR']:
        v=c['scalar'][k]
        s.append(f"| {'全部' if k=='*' else k} | {v['n_pos']} | {v['n_neg']} | {1000*v['largest_pos'][0]:.4f} | {1000*v['smallest_neg'][0]:.4f} | {'是' if v['overlap'] else '否'} |")
    s+=['','真实破线的 F0011-W1-V0_M 负转为 64.924 mm，未破线的 F0012-W1-V0_O 自然臂为 52.231 mm。原卡、反射各自也重叠。分臂后本批顺序分离，但 L 臂两端仅差 0.832 mm，R 臂仅差 1.385 mm。臂标识来自干预安排，按臂分别设置阈值会利用设计信息，没有独立泛化证据。','',
        '## 审计和研究边界','',
        '最初的[入口故障](../../../runs/t817_direction_control/t1132_pose_error/T1132_FAIL_1797599981991784247.json)发生在读取卡片时。已保留原件。接续只读取钉住的文件，没有重新采集。GPU 双精度主路与 CPU 标量独审比对 7,514 个浮点量，最大差 2.78×10⁻¹⁶，目标、标签和 34 个分组均一致。每路 340 个目标，按目标重复计至多 1,360 个车姿向量，2,720 个标量子集净空。','',
        '**独审读取范围有偏差。** 主路顺序读 159,767 行。独审为核对首次破线，循环至第 900 步或终止，共读 167,841 行。76 条轨迹合计多读 8,074 行，超出了接续说明中的最晚目标步，仍在原窗口上限内。独审锁存第一次破线，仅在没有事件时取报警或窗末。两路用于外推的车姿只有 500、600 步。逐例目标、原标签和结果一致。记录为数值复算通过且有读取范围偏差，不作无偏差验收。','',
        '这批是特权真值的离线归因，既不检验新布局，也不代表完整有效的预测器。固定反事实的回报方向冲突仍在。没有修复风险头完整窗后碰检出 1/6、Q 排序 884/972 或原行为超出支持距离 44/837。未做新积分、策略查询、风险头或 Q 拟合、优化器或 Actor 更新，闭环收益未测。远端未核。','',
        '下一步只检查交回前可见历史能否区分这两种误差方向。冻结 [Actor](../../../experiments/t817_direction_control/t965_policy.py) 每拍取 59 维，包含速度、偏航率和上一拍动作。[原始包](../../../experiments/t817_direction_control/t1102_packet.py) 中的前轮转角未进入该编码器。优先核对实际输入序列是否存在同观测异结局，前轮实测值只作旁证。禁止使用臂标签、未来位姿或行人真值作为策略输入。未登记新试验，不启动动作条件车姿验证或 Actor。','',
        '[预检](../../../runs/t817_direction_control/t1132_pose_error_recovery/PREFLIGHT.json) · [逐条原件](../../../runs/t817_direction_control/t1132_pose_error_recovery/CASES.json) · [主结果](../../../runs/t817_direction_control/t1132_pose_error_recovery/RESULT.json) · [数值独审](../../../runs/t817_direction_control/t1132_pose_error_recovery/INDEPENDENT.json) · [反例与多读清单](../../../runs/t817_direction_control/t1132_pose_error_recovery/CONTRAST.json) · [反例独审](../../../runs/t817_direction_control/t1132_pose_error_recovery/CONTRAST_INDEPENDENT.json) · [本地读回](../../../runs/t817_direction_control/t1132_pose_error_recovery/LOCAL_READBACK.json)','']
    return '\n'.join(s)
def close(g):
    plan=x.read(seal);retired(plan);pins=plan['pins']
    verify(g,pins)
    assert x.sha(status)==plan['prior_status']
    d,a,c,b,rows=map(read,['RESULT','INDEPENDENT','CONTRAST','CONTRAST_INDEPENDENT','CASES'])
    assert d['pose_gate']==a['pose_gate']=='FAIL' and a['status']=='PASS_RECONSTRUCTION' and b['status']=='PASS_ARITHMETIC'
    assert a['result']==x.sha(O/'RESULT.json') and d['cases']==a['cases']==x.sha(O/'CASES.json')
    assert b['source']==x.sha(O/'CONTRAST.json') and b['counts']==c['counts']
    assert a['max_numeric']<2.78e-16 and a['float_checks']==7514 and a['profile_groups']==34
    assert d['profiles']['rear_FN']['negative']==[19,4,4,6] and d['profiles']['rear_FN']['sufficient']==[15,0,0,0]
    assert d['profiles']['rear_FN']['solo']==[15,0,0] and c['counts']['rear_FN']['below']==[0,15,0,15,0,15,0,18]
    assert c['counts']['rear_TN']['below']==[0,1,0,1,0,1,0,0] and c['counts']['joint_FN']['below'][-1]==9
    assert len(c['exceptions'])==4 and a['lines']==167841 and d['lines']==159767 and b['extra_lines']==8074 and b['extra_tracks']==76
    assert {k for k,v in c['scalar'].items() if v['overlap']}=={'*','M','O'}
    assert all(v[1]>=.05 and v[3]>=.05 and v[5]>=.05 for v in c['exceptions'].values())
    assert [k for k,v in c['exceptions'].items() if v[7]>=.05]==['T1109-F0004-W0-V1_O:L']
    assert [k for k,r in rows.items() if r['person'] and r['label']=='TN' and r['values']['coalitions'][1]<.05]==['T1109-F0010-W1-V0_O:L:1']
    assert len([r for r in rows.values() if r['person'] and r['first'] and r['first']>900])==1
    for start,end,limit in [('START','PREFLIGHT',120),('READ_START','RESULT',210),('AUDIT_START','INDEPENDENT',210),
                            ('CONTRAST_START','CONTRAST',120),('CONTRAST_AUDIT_START','CONTRAST_INDEPENDENT',120)]:
        s,e=read(start),read(end)
        assert (s['pid'],s['ticks'])==(e['pid'],e['ticks']) and e['start']==x.sha(O/(start+'.json'))
        assert 0<=e['wall_ns']-s['wall_ns']<=limit*10**9
    assert x.sha(O/'READOUT_PLAN.json')==d['plan']==a['plan']
    assert not any(O.glob('*ERROR*')) and not any(O.glob('*FAIL*'))
    assert all(not (p/'STOP').exists() for p in [O,B])
    assert not (O/'STATUS_ENTRY.md').exists()
    old=status.read_bytes();msg=text(d,a,c,b,rows)
    date=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    entry=date+' **T1132-R1 纵移能单独解释 15/19 次后方漏报，完整实测车姿三框为 18/19。单项门未过。** [报告](day_20261206/global_static_fixed_panel/T1132_POSE_ERROR_REPORT.md) · [原故障](../runs/t817_direction_control/t1132_pose_error/T1132_FAIL_1797599981991784247.json) · [接续协议](day_20261206/global_static_fixed_panel/T1132_R1_READOUT.md) · [逐条原件](../runs/t817_direction_control/t1132_pose_error_recovery/CASES.json) · [数值独审](../runs/t817_direction_control/t1132_pose_error_recovery/INDEPENDENT.json) · [反例独审](../runs/t817_direction_control/t1132_pose_error_recovery/CONTRAST_INDEPENDENT.json) · [本地收据](../runs/t817_direction_control/t1132_pose_error_recovery/LOCAL_READBACK.json) · [逐件散列](../runs/t817_direction_control/t1132_pose_error_recovery/SHA256.txt)\n\n'+(
    '仅已见 TRAIN 8 族 192 条、两个角色 384 行，可比 340，前 28 后 16 删失。19 次后方漏报的纵移贡献全负，中位 −13.096 mm。只换纵移余下的 4 条均为负转快速端，来自 F0003 反射与 F0004 原卡。全部车姿换入仍差 F0004-W0-V1_O:L，三框 50.05246、实测 49.96799 mm。只换纵移另使 1/65 后方阴性在窗末误报。事后全窗后方阳性最大预测最小值 64.924 mm，阴性最小 52.231 mm，统一留量不能同时消除两错。独审数值一致，76 条轨迹顺序多读 8,074 行至终止或 900 步，超接续说明的最后目标步，未越原窗，偏差保留。原失败不覆盖。0 新积分、查询、拟合、优化器和 Actor 更新。闭环收益未测，远端未核。\n\n'
    '不得发动作条件车姿验证、改阈值、再跑 T1132、发新布局或启动 Actor。下个候选只查交回前冻结 Actor 实际 59 维历史是否存在同观测异结局，以及后人慢快和补偿方向的可辨性。前轮转角虽在 120 维包中但不在现编码器，不能混作策略已见信号。先查已有同类证据，避免重复。未登记。\n\n')
    assert not report.exists()
    with report.open('x') as f:f.write(msg)
    with (O/'STATUS_ENTRY.md').open('x') as f:f.write(entry)
    for p in [report,seal,O/'STATUS_ENTRY.md']:pins[rel(p)]=x.sha(p)
    assert report.read_text()==msg and (O/'STATUS_ENTRY.md').read_text()==entry
    verify(g,pins)
    def save(file,pairs):
        with file.open('x') as f:
            for k,v in sorted(pairs.items()):f.write(f'{v}  {k}\n')
        subprocess.run(['sha256sum','--check','--quiet',str(file)],cwd=x.ROOT,check=True)
    save(O/'SHA256.txt',pins)
    links=0
    for root,doc in [(D,msg),(status.parent,entry)]:
        for k in re.findall(r'\]\(([^)]+)\)',doc):
            f=(root/k).resolve();assert f.is_relative_to(x.ROOT)
            assert f.is_file() or f==O/'LOCAL_READBACK.json',k
            links+=1
    size=sum(p.stat().st_size for p in [*B.iterdir(),*O.iterdir(),*D.glob('T1132*'),*x.HERE.glob('t1132*.py')])+len(entry.encode())
    assert size+65536<plan['max_bytes']
    assert x.sha(status)==plan['prior_status']
    g.check(True)
    combined=entry.encode()+old
    x.write(O/'LOCAL_READBACK.json',dict(status='LOCAL_READBACK_PASS_WITH_AUDIT_SPAN_DEVIATION',decision='NO-GO',
        audit=a['status'],countercheck=b['status'],pose_gate='FAIL',original_failure='PRESERVED_KEYERROR_CARDS',files=len(pins),
        report_sha=x.sha(report),sha256_list=x.sha(O/'SHA256.txt'),status_before=plan['prior_status'],status_after=digest(combined),
        retired=plan['retired']+[[plan['pid'],plan['ticks']]],source_links=links,bytes_before_receipt=size,budget=plan['max_bytes'],
        admissible_targets=340,excluded=44,extra_audit_lines=8074,extra_audit_tracks=76,max_step=900,read_span_deviation=True,
        rear_fn=19,x_alone=15,all_pose=18,x_only_negative_alarm=1,control_negatives=65,global_threshold_overlap=True,
        gpu=d['resources']['gpu_name'],peak_device_bytes=d['resources']['peak_bytes'],max_numeric=a['max_numeric'],
        resources=g.stats(),**base,**x.identity()))
    save(O/'RECEIPT.sha256',{rel(p):x.sha(p) for p in (O/'SHA256.txt',O/'LOCAL_READBACK.json')})
    assert status.read_bytes()==old
    temp=O/'NEW_STATUS.tmp'
    with temp.open('xb') as f:f.write(combined);f.flush();os.fsync(f.fileno())
    assert x.sha(temp)==read('LOCAL_READBACK')['status_after'] and x.sha(status)==plan['prior_status']
    os.replace(temp,status)
    assert status.read_bytes()==combined
    print('sealed',len(pins),links,size,x.sha(O/'RECEIPT.sha256'))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        assert not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists()
        try:{'plan':plan,'close':close}[sys.argv[1]](x.Guard())
        except BaseException:
            x.write(O/f'CLOSE_ERROR_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**base))
            raise
