"""Post-exit geometry and signed within-layout error checks, no fit and no simulator."""
from t1021_trial import *
import t1021_check as recount
import re,math,statistics as st
DEST=R/'t1021_evidence'
DOC=D/'T1021_ALIGNMENT_RESULTS.md'
NOTE=D/'T1021_MANUSCRIPT_NOTE.md'
PAPER=D/'T1021_AURO_REVISED.md'
OLDTEXT=E/'auro_20261216/manuscript.md'
def ci(a):return f"{a['delta']:+.6f} [{a['ci'][0]:+.6f}, {a['ci'][1]:+.6f}]"
def ids(ls):return '、'.join(f'F{v}' for v in ls) or '无'
def ratio(a):return f"{a['correct']}/{a['n']}"
def signed_check():
    rows={r['index']:r for i in range(16) for r in read(OUT/'cold'/f'slot{i}/RESULT.json')['rows']}
    estimates=read(OUT/'estimate/RESULT.json')['weights']['aligned']
    cards=read(src.AUTH)['cards']
    raw=read(src.OUT/'score/RESULT.json')['rows']
    if estimates['missing']:return dict(missing=estimates['missing'],passed=False)
    data=[];signed=[];audit=0.
    for i in range(N):
        if not i%8:guard()
        key=f'L{i:02d}';c=cards[key]
        r=rows[i];scan=np.array(r['pack'])
        o=r['feature'];q=estimates['feature'][i]
        assert q[10:]==read(OUT/'raw'/f'slot{i%16}/RESULT.json')['rows'][i//16]['feature'][10:]
        f=fixed.ROOT/raw[i]['source']
        assert fixed.sha(f/'trace.npz')==read(f/'DONE.json')['hashes']['trace.npz']
        with np.load(f/'trace.npz',allow_pickle=False) as z:
            poses=z['poses'][:6];sensor=z['states'][:6].astype(float)
        assert np.array_equal(scan[:,48:57],sensor[:,48:57])
        c0=np.array(c['goal'])-poses[:,:2]
        ang=np.unwrap(np.arctan2(c0[:,1],c0[:,0])-poses[:,2])
        assert np.max(abs(np.c_[np.sin(ang),np.cos(ang)]-sensor[:,49:51]))<3e-7
        item=geom.metrics(scan,o,q,poses,c,True)
        y0=math.atan2(*sensor[0,49:51])-math.atan2(*sensor[5,49:51])
        y1=.2*np.dot([1,2,2,2,2,1],sensor[:,55])
        record={}
        for k,ang2,vec in [('split',y0,o),('aligned',y1,q)]:
            a={'yaw_mrad':1000*float(ang2-poses[5,2]+poses[0,2])}
            for j,name in enumerate(['front','rear']):
                path=c['paths'][j]
                assert path[0][0]==.5 and path[1][0]>=.5
                yy=c['org'][j][1]+.5*(path[0][-1]+path[1][-1])-poses[0,1]
                a[name+'_mm']=1000*(vec[j*5+2]-abs(float(yy)))
                a[name+'_mmps']=1000*(vec[j*5+3]-abs(path[1][-1]))
            for field,v in a.items():audit=max(audit,abs(abs(v)-item[k][field]))
            record[k]=a
        data.append(item);signed.append(record)
    assert audit<1e-7
    out={'signed':signed,'max_discrepancy':audit,'summary':geom.summary(data),'missing':[]}
    stats0=out['paired']={}
    for field in data[0]['split']:
        a,b=[np.array([z[k][field] for z in data]) for k in ['aligned','split']]
        main=stats.paired(a,b,np.arange(N),False);alt=stats.paired(a,b,np.arange(N),True);compare(main,alt)
        vals=(a-b).reshape(48,4).mean(1)
        stats0[field]=dict(**main,improved=int((vals<0).sum()),worse=int((vals>0).sum()))
    out['passed']=all(stats0[k]['ci'][1]<0 for k in ('yaw_mrad','rear_mm','rear_mmps'))
    # Descriptive only. Estimate how much endpoint bias cancels inside each same-distance speed pair.
    out['pairs']={}
    for j,side in enumerate(['front','rear']):
        for field in (side+'_mm',side+'_mmps','yaw_mrad'):
            group=out['pairs'][side+'_'+field]={}
            ix=np.array([4*f+pos for f in range(j,48,2) for pos in (0,2)])
            for k in ['split','aligned']:
                a=np.array([z[k][field] for z in signed])
                noise=a[ix+1]-a[ix]
                score=float(abs(noise).mean())
                other=math.fsum(abs(signed[i+1][k][field]-signed[i][k][field]) for i in ix)/48
                assert abs(score-other)<1e-9
                group[k]=dict(mae=score,p50=float(np.median(abs(noise))),p95=float(np.quantile(abs(noise),.95)),
                    point=float(abs(np.c_[a[ix],a[ix+1]]).mean()),absolute=abs(noise).tolist())
            change=np.array(group['aligned']['absolute'])-np.array(group['split']['absolute'])
            group['improved_layouts']=int((change.reshape(24,2).mean(1)<0).sum())
    return out
def dev_check(d):
    y=np.array(d['truth']);idx=abs(y)>=.01;ret={}
    assert len(y)==576 and len(d['checks'])==7
    for k,z in d['pred'].items():
        p=np.array(z)
        assert p.shape==y.shape
        right=idx&(np.sign(p)==np.sign(y))&(abs(p)>1e-12)
        a=d['dev'][k];assert a['correct']==int(right.sum()) and a['active']==int(idx.sum())
        recount.close(math.sqrt(st.mean((x-t)**2 for x,t in zip(z,y))),a['rmse'])
        recount.close(st.mean(abs(x-t) for x,t in zip(z,y)),a['mae'])
        ret[k]=dict(missed=np.where(idx&~right)[0].tolist(),small_to_large=int(((y<=-.01)&(p>1e-12)).sum()),ties=int((idx&(abs(p)<=1e-12)).sum()))
    return ret
def article(x,a,phys):
    import ast
    text=OLDTEXT.read_text();source=OLDTEXT.parent
    def patch(a,b):
        nonlocal text
        assert text.count(a)==1,a
        text=text.replace(a,b)
    patch('@authors','Ming Linghu, Xingxing Li, Xiaochen Liu and Xin Liu\n\nSchool of Mechanical and Electrical Engineering, Guizhou Normal University, Guiyang, Guizhou, China\n\n[Corresponding author and email pending confirmation]\n\n*Author review copy. Section 4.1 corrects the description of scan alignment in studies A–E. The subsequent study F is reported in a separate addendum below. [Original A–E supplement](auro_20261216/ESM_1.zip).*')
    patch('We align returns in the initial vehicle frame using heading and target displacement.',
        'We approximate alignment to the initial vehicle frame from the goal vector gₜ expressed in the vehicle frame. Let βₜ be its bearing. For a return pₜ measured from the vehicle reference point, the transformation used in studies A–E is g₀ + R(β₀ − βₜ)(pₜ − gₜ), where R denotes a planar rotation. Translation can change the line of sight to the goal. The bearing difference therefore includes a translation-dependent term and need not equal the change in vehicle yaw.')
    patch('two displacements, heading change,','two displacement estimates based on this transformation, the change in goal bearing (initial minus current),')
    for k,line in enumerate(['ρ(g) = min(1, max(0, 1 − 10g)),   C = ρ(min(gF, gR))','Δ(h) = C(h, a₋) − C(h, a₊)','|Δ_pred − Δ| ≤ 10 (ε₋ + ε₊)'],1):
        patch('@eq'+str(k),'**('+str(k)+')**   '+line)
    code=(source/'make_docx.py').read_text()
    tabs=ast.literal_eval(code.split('tabs=',1)[1].split('tabs+=more')[0].strip())+read(source/'extra_tables.json')
    assert len(tabs)==7
    for j,(title,widths,content) in enumerate(tabs,1):
        lines=content.splitlines();assert all(len(line.split('|'))==len(widths) for line in lines)
        lines.insert(1,'|'.join(['---']*len(widths)))
        patch('@tab'+str(j),f'**Table {j}.** {title}\n\n'+'\n'.join('|'+line+'|' for line in lines))
    for j,caption in enumerate((D/'auro_20261216/Captions_and_alt_text.txt').read_text().strip().split('\n\n'),1):
        cap,alt=caption.split('\nAlternative text\n')
        patch('@fig'+str(j),f'![{alt}](auro_20261216/Figure_{j}.png)\n\n{cap}')
    refs=[]
    for line in (source/'refs.txt').read_text().splitlines():
        body,link=line.rsplit(' ',1)
        refs.append(body+f' [Source]({link})')
    patch('@refs','\n\n'.join(refs))
    assert not re.search(r'^@',text,re.M)
    text=text.replace('<!--page-->','')
    u=a['summary'];m=u['start']['all']['arms'];gm=x['geometry'];s=u['sides'];d=x['dev_check']
    lines=[text.strip(),'\n---\n\n## Addendum for author review • Study F\n',
       '### Does more accurate scan alignment improve action ranking?\n',
       'We specified a new test after studies A–E. It uses 48 new layouts from the crossed design, with the front or rear pedestrian varied in 24 layouts each. We used the same 144 development layouts and did not refit on F. The controller and physical interventions remained fixed. In this test only, we integrated the existing yaw-rate observation over five 0.2 s intervals with the trapezoidal rule. We used the resulting rotation to re-estimate the ten pedestrian features. We kept all eleven vehicle and command features unchanged, including the original bearing-derived proxies. We retrained both the clearance regressor and a matched eight-member direct ensemble on the revised input. Reference pose, scripted speed and pedestrian identity were unavailable to the predictors.\n',
       'The sample unit for uncertainty was a layout. We drew 2,000 bootstrap samples with replacement and report unadjusted percentile intervals. Motion-response errors use the two same-distance speed comparisons within each of the 24 layouts per side. The original panels are reported separately. Study F is excluded from the A–E totals and from the archived Online Resource 1.\n']
    if gm['passed'] or not gm['missing']:
        lines.extend(['|Absolute error at the decision instant|Original mean|Revised mean|Difference (95% interval)|','|---|---:|---:|---:|'])
        for field,label in [('yaw_mrad','Relative yaw (mrad)'),('rear_mm','Rear lateral distance (mm)'),('rear_mmps','Rear approach speed (mm/s)'),('front_mm','Front lateral distance (mm)'),('front_mmps','Front approach speed (mm/s)')]:
            v=gm['summary'];lines.append(f"|{label}|{v['split'][field][0]:.3f}|{v['aligned'][field][0]:.3f}|{ci(gm['paired'][field])}|")
    lines.extend(['\n|Estimator|RMSE|MAE|Eligible hits|Rear speed reversals|Rear unchanged primary pairs|Smaller-only hits|','|---|---:|---:|---:|---:|---:|---:|'])
    back=s['rear']['speed_reverse'];unch=s['rear']['same_all']
    for k,label in [('direct','Direct ridge'),('sorted','Sorted'),('speed_only','Estimated speeds only'),('mlp','Direct ensemble'),('matched','Direct ensemble, revised input'),('split','Original per-person'),('response','Per-person, revised input')]:
        v=m[k];lines.append(f"|{label}|{v['rmse']:.5f}|{v['mae']:.5f}|{ratio(v['active'])}|{back.get(k,{}).get('both',0)}/{back['n']}|{unch.get(k,{}).get('both',0)}/{unch['n']}|{ratio(v['low_only'])}|")
    rows=x['arms']['split'];rear=u['responses']['rear']
    lines.extend([f"\nRevised minus original per-person MAE was {ci(x['contrasts']['split'])}. Against the direct ensemble using the same revised input the difference was {ci(x['contrasts']['matched'])}. Relative to the original per-person model, {len(rows['corrected'])} eligible direction errors were corrected and {len(rows['lost'])} correct rankings were lost. Rear clearance-change MAE was {rear['split']['mm']['mae']:.3f} mm before and {rear['response']['mm']['mae']:.3f} mm after the change. The paired difference was {ci(rear['contrast_mm'])} mm.\n",
        f"Of {len(x['small'])} starts where only the smaller of the two interventions met the safety criterion, nominal control also met it at {len(x['both'])}. Only {len(x['alone'])} starts required smaller drive among the three recorded branches. The revised model met {sum(x['gates'].values())} of 20 joint action criteria. All were required. Branch outcomes were generated by fixed interventions. Neither estimator controlled the vehicle. We made no policy updates and measured no change in closed-loop safety.\n",
        '[Complete results and case-level checks (Chinese)](T1021_ALIGNMENT_RESULTS.md) · [Protocol](T1019_ALIGNMENT_PROTOCOL.md) · [Analysis code](../../../experiments/t817_direction_control/t1021_report.py)'])
    return '\n'.join(lines)+'\n'
def notes(x,dev,phys,a):
    g=x['geometry'];z=a['summary'];m=z['start']['all']['arms']
    d=z['sides']['rear']['speed_reverse'];u=z['sides']['rear']['same_all']
    out=[];p=out.append
    p('# 论文修订与下一步决策\n')
    p('[英文修订稿与独立 F 附记](T1021_AURO_REVISED.md) · [完整结果和反例](T1021_ALIGNMENT_RESULTS.md) · [旧稿审稿记录](auro_20261216/Reviewer_assessment_CN.md) · [选刊依据](auro_20261216/Journal_fit_CN.md)\n')
    p('## 先修正原稿中的观测定义\n')
    p('A–E 原文第 4.1 节两处用 heading 描述了目标方位。环境中第 49、50 槽分别是车架下目标方向的正弦、余弦，51、52 槽是缩放后的目标向量，第 55 槽才是缩放后的横摆角速度。旧公式通过目标向量估计位移和旋转。变化量包含车辆平移引起的视线变化。原点直行、目标不在中线时，即便真实航向恒定，旧算法也会给出非零角度。因此旧法应称目标方位差近似对齐。旧 PDF 或中文说明中涉及车身转角对齐的表述也应按此理解。原代码、原预测、统计表及收据保持原样。')
    p('\n令 g 为车架下目标向量，p 为含 0.48 m 安装偏移的射线端点。对齐为 g₀ + R(θ)(p − g)。角度有小偏差 δ 时，横向一阶误差约为旋转后向量 R(θ)(p − g) 的纵向分量乘 δ。后方点通常离前方目标更远，同样角误差可能有更大影响。这一推导只解释点位敏感性。旧变换把当前目标向量精确转到初始目标射线上，因此估计位移也只能沿这条射线，无法单独恢复横向位移。圆弧拟合、最小净空与方向之间仍隔着多个非线性步骤。')
    p('\n## 为什么需要区分位置误差和动作误判\n')
    if not g['missing']:
        pair=g['pairs']['rear_rear_mmps'];h=g['summary']
        p(f"F 组后人速度的单点 MAE 从 {h['split']['rear_mmps'][0]:.3f} 到 {h['aligned']['rear_mmps'][0]:.3f} mm/s。只看改变后人的 24 个布局，快慢差的 MAE 从 {pair['split']['mae']:.3f} 到 {pair['aligned']['mae']:.3f} mm/s，改善 {pair['improved_layouts']}/24。若两端同有误差 b，做差时 b 会消去，剩下的是两端不同的误差。该拆解是对固定输出的事后描述，不能用来选择这一批上的新权重。")
    p(f"\n后方同距变速反转双中原法 {d.get('split',{}).get('both',0)}/{d['n']}、修正 {d.get('response',{}).get('both',0)}/{d['n']}、同输入强直接 {d.get('matched',{}).get('both',0)}/{d['n']}。后方同向主边原法 {u['split']['both']}/{u['n']}，修正 {u['response']['both']}/{u['n']}。修正减原分人 MAE {ci(x['contrasts']['split'])}，修正减匹配直接 {ci(x['contrasts']['matched'])}。")
    for tag,lab in [('under3','两动作最小净空相差不足 3 mm'),('atleast3','相差至少 3 mm')]:
        q=x['groups'][tag];p(f"\n{lab}的 {q['active']} 个有效方向中，原法错 {q['active']-q['split']['correct']}，修正后错 {q['active']-q['response']['correct']}。这是按事后真值分层，实际推断时不能读取该分层。")
    p(f"\n若诊断时强制用实测最近人的列，修正法能额外纠正 {len(x['role_check']['response']['oracle_gained'])} 个方向，也损失 {len(x['role_check']['response']['oracle_lost'])} 个。这个检验隔离了最近人选错与净空幅度估错的区别，不是部署算法。")
    p('\n## 投稿判断与下一次应验证的证据\n')
    p('若学院按公开的 2025 年中科院升级版大类认定，Autonomous Robots 可按计算机科学三区讨论。其[范围说明](https://link.springer.com/journal/10514/aims-and-scope)偏好真实机器人数据。当前可定位为局部动作排序和失效分析，能否送审、录用没有可信的概率估计。旧稿先核签，正式 Word 与补充包尚未合入 F，通讯作者、贡献、资助、利益冲突和数据许可仍需确认。未投稿。')
    p('\n优先补三类证据。第一，保留按人预测的强对照，用独立标定的时间同步或静态参照检验估速差分噪声，区分角度积分误差与车身运动信息。第二，针对最小净空差很小的起点，先在开发数据估计两动作误差的相关性和差值不确定性，再在未见布局固定比较同样输入的直接集成、按人法和误差模型。必须同时公开覆盖率、弃判数、方向错误与三臂仅小安全组，不能把弃判算正确。第三，补跨控制器或真实雷达重复记录。若使用实机，先在隔离环境用软假人和独立位姿真值做旁路验证。补足这些证据前，不以闭环安全提升或普遍领先作为论文结论。此处只提出待验证问题，不登记追加试验。')
    return '\n'.join(out)+'\n'
def make(x,dev,phys,a):
    u=a['summary'];m=u['start']['all']['arms'];s=u['speed'];logs=x['resource_checks']
    lines=[];p=lines.append
    g=x['geometry'];fail=[k for k,v in x['gates'].items() if not v]
    p('# F 组独立验证　后方行人测得更准，动作会选得更准吗？\n')
    p(f"独立复算通过。姿态与后方测量三项联合条件{'通过' if g['passed'] else '未过'}。动作条件原分人 {sum(x['baseline'].values())}/14，修正分人 {sum(x['gates'].values())}/20，要求全部满足。真实 Actor 更新 0，预测器没有选择车辆动作，没有闭环收益证据。")
    p('\n[事前协议](T1019_ALIGNMENT_PROTOCOL.md) · [方法依据](T1019_ALIGNMENT_SOURCES.md) · [原 E 组](T1018_RESPONSE_RESULTS.md) · [开发核对](../../../runs/t817_direction_control/t1019_alignment/AUDIT.json) · [物理独审](../../../runs/t817_direction_control/t1020_report/DETAIL.json) · [冻结复核](../../../runs/t817_direction_control/t1021_transfer/audit/RESULT.json) · [逐例核对](../../../runs/t817_direction_control/t1021_evidence/CHECK.json) · [英文作者修订稿](T1021_AURO_REVISED.md) · [审稿要点](T1021_MANUSCRIPT_NOTE.md)')
    p('\n## 1　哪些量发生了变化\n')
    p('A–E 把目标相对方位的初值减当前值用作车身转角代理。即使车完全直行，只要目标偏离中线，目标方位也会随接近而变化。F 用观测中已有的横摆角速度积分，只替换两人各五维估计。其余 11 维、拟合形式、动作和控制器均固定。脚本与车姿只用于事后核对。')
    p('\n144 个开发布局，576 个起点，按整布局六折留出。主效应对照只在旧输入上增加两个正交速度主效应的权重，未与几何修正叠加或送进 F。匹配直接法使用相同修正输入，八个网络各 600 步，六折与一次全量合计 33,600 成员步。')
    p('\n|折外方法|风险差 RMSE|MAE|有效方向正确|该小判大|方向平局|后人变速净空变化 MAE，mm|\n|---|---:|---:|---:|---:|---:|---:|')
    for k,name in [('split','原分人'),('main_only','只增主效应权重'),('aligned','横摆率修正分人'),('matched','匹配强直接')]:
        q=dev['dev'][k];r=x['dev_check'][k];z='—' if k=='matched' else f"{dev['oof_response'][k]['rear']['varied_mae_mm']:.4f}"
        p(f"|{name}|{q['rmse']:.6f}|{q['mae']:.6f}|{q['correct']}/{q['active']}|{r['small_to_large']}|{r['ties']}|{z}|")
    p('\n下表为开发与 F 的绝对误差。F 的括号是候选减原方法的整布局 95% 区间，负值有利。按 48 个布局重抽 2,000 次，种子 2026121621，不作多重校正。横距为第 1 秒行人与初始纵轴的距离。')
    if g['missing']:p(f"\n几何缺失 {ids(g['missing'])}，不宣称测量通过。")
    else:
        p('\n|测量项|开发原→新 MAE|F 原→新 MAE|F 原→新中位数|F 原→新 P95|F 配对差与区间|改善布局|\n|---|---:|---:|---:|---:|---:|---:|')
        for k,name in [('yaw_mrad','车身相对转角 mrad'),('front_mm','前横距 mm'),('front_mmps','前速度 mm/s'),('rear_mm','后横距 mm'),('rear_mmps','后速度 mm/s')]:
            def show(r,j):return ' → '.join(f"{r[v][k][j]:.3f}" for v in ('split','aligned'))
            f=g['summary'];d=g['paired'][k];p(f"|{name}|{show(dev['geometry'],0)}|{show(f,0)}|{show(f,1)}|{show(f,2)}|{ci(d)}|{d['improved']}/48|")
        p('\n**布局内差分另核。** 同距变速的两端如果有近似相等的带符号偏差，做差时可以抵消。以下为事后描述，不用于改门。每侧 24 个布局各两对，比较估计快慢差与真实快慢差的绝对偏离。')
        p('\n|变动侧与量|对应端点 MAE 原→新|差分 MAE 原→新|差分中位数原→新|差分 P95 原→新|改善布局|\n|---|---:|---:|---:|---:|---:|')
        for side,name in [('front','前'),('rear','后')]:
            for k,label in [(side+'_mm','横距 mm'),(side+'_mmps','速度 mm/s'),('yaw_mrad','转角 mrad')]:
                w=g['pairs'][side+'_'+k];values=[' → '.join(f"{w[v][col]:.4f}" for v in ('split','aligned')) for col in ('point','mae','p50','p95')]
                p('|'+name+label+'|'+'|'.join(values)+f"|{w['improved_layouts']}/24|")
    p('\n## 2　F 组三臂记录与九种预测器')
    p('\n独立 F 组前后各 24 布局。每个布局四格，另一人保持固定。实际反馈可变。分岔在第 1 秒，转向相同，减、增驱动各维持 0.2 秒，随后原控制器续行。安全到达要求全程最小净空至少 50 mm。\n\n|分支|到达|安全到达|前撞|后撞|超时|越界|缺测|步数|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,name in [('center','原'),('drive_a','小'),('drive_b','大')]:
        z=phys['by_arm'][k];assert z['collision']==z['front']+z['rear']
        p(f"|{name}|{z['arrival']}|{z['clear']}|{z['front']}|{z['rear']}|{z['timeout']}|{z['boundary']}|{192-z['n']}|{z['steps']:,}|")
    p(f"\n总步数 {sum(z['steps'] for z in phys['by_arm'].values()):,}。0.8–1.0 与 1.0–1.2 秒实测速率，减速 {s['down']}/192，加速 {s['up']}/192，同时成立 {s['down_up']}，干预后小＜原＜大 {s['ordered']}，缺窗 {s['missing']}。小驱动增加前净空并降低后净空 {x['opposite_gap']}/192。")
    p('\n### 全起点与保留\n\n全 192 个起点算误差。前缀净空至少 50 mm 且 |Δ|≥0.01 时计方向。Δ 是小减大代价，负值偏好小。安全子集独立于方向筛选。平局不给分。以下“原亦安全”和“三臂仅小”拆分“两干预仅小”。\n\n|方法|RMSE|MAE|方向|全体平局|该小判大|该小平局|两干预仅小|原亦安全|三臂仅小|两干预仅大|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,name in [('direct','直接岭'),('mlp','强直接'),('sorted','排序'),('speed_only','仅估速'),('no_motion','去行人运动量'),('T998','历史头'),('split','原分人'),('matched','匹配强直接'),('response','修正分人')]:
        z=m[k];p(f"|{name}|{z['rmse']:.5f}|{z['mae']:.5f}|{ratio(z['active'])}|{z['ties']}|{z['small']['wrong']}/{z['small']['n']}|{z['small']['ties']}|{ratio(z['low_only'])}|{ratio(z['low_center_safe'])}|{ratio(z['low_alone'])}|{ratio(z['high_only'])}|")
    for k in ['mlp','matched','split','response']:
        l=m[k]['low_only'];p(f"\n{k} 两干预仅小安全组误判 {ids(l['misses'])}，平局 {ids(l['tied'])}。")
    p(f"\n候选相对原分人方向纠正 {ids(x['arms']['split']['corrected'])}，丢失 {ids(x['arms']['split']['lost'])}。候选减原 MAE {ci(x['contrasts']['split'])}，{x['contrasts']['split']['wins']}/48 布局降低。原减强直接 {ci(x['base_ci']['mlp'])}，候选减强直接 {ci(x['contrasts']['mlp'])}。同种子 2026121621，完整布局重抽 2,000 次，95% 分位区间，不作多重校正。")
    p('\n## 3　变速净空变化与风险差响应\n\n每侧 48 条同距变速边，每边 2 个动作。净空误差取变速者实测与预测的快减慢之差的绝对值，按 24 个布局重抽。风险误差针对整车 Δ 的变化。\n\n|侧|模型|净空 MAE mm|小驱动 mm|大驱动 mm|风险响应 MAE|\n|---|---|---:|---:|---:|---:|')
    for side,label in [('front','前'),('rear','后')]:
        for k in ['split','response']:
            v=u['responses'][side][k];l,h=v['by_action_mm']
            p(f"|{label}|{k}|{v['mm']['mae']:.4f}|{l['mae']:.4f}|{h['mae']:.4f}|{v['risk_change']['mae']:.6f}|")
    for side in ['front','rear']:
        v=u['responses'][side];p(f"\n{side} 候选减原误差 {ci(v['contrast_mm'])} mm，降低 {x['motion'][side]['wins']}/24 布局。")
    p('\n## 4　两端都判对才计入\n\n同距变速和同速变距组成主边。远快与近慢比较另列，不重复累计。保、失、增相对原分人法，按边计数，多个错误可以源于同一起点。换束指中间四个扫描时刻被改变行人的命中束集合发生变化。\n\n|行人|组别|布局|对数|强直接|匹配强直接|原分人|候选|保 / 失 / 增|候选未换束|候选换束|\n|---|---|---:|---:|---:|---:|---:|---:|---|---|---|')
    for side,label in [('front','前'),('rear','后')]:
        for tag,descr in [('reverse_all','主反转'),('same_all','主同向'),('speed_reverse','同距变速反转'),('speed_same','同距变速同向'),('distance_reverse','同速变距反转'),('conflict_reverse','远快近慢反转'),('conflict_same','远快近慢同向')]:
            v=u['sides'][side][tag];n=v['n']
            if not n:p(f'|{label}|{descr}|0|0|—|—|—|—|—|—|—|');continue
            vv=v['vs_split'];l=' / '.join(str(len(vv[r])) for r in ['kept','lost','gained'])
            if 'stable_n' in v:h=v['stable_both']['response'];a0=v['stable_n']
            else:
                st=u['sides'][side][tag.replace('_all','_unswitched')];a0=st['n'];h=st['response']['both'] if a0 else 0
            p(f"|{label}|{descr}|{v['layouts']}|{n}|{v['mlp']['both']}|{v['matched']['both']}|{v['split']['both']}|{v['response']['both']}|{l}|{h}/{a0}|{v['response']['both']-h}/{n-a0}|")
    b=x['bounds']['all'];p(f"\n只用真实横距、只用真实速度的宽松正确数上限分别为 {b['distance']['ceiling']}、{b['speed']['ceiling']}，共 {len(x['active'])} 个有效起点。固定量相同的每一互斥反转对至少错一次。此上界不约束测量误差、车辆响应或组合捷径。")
    p('\n## 5　逐例对照与事后检查\n\n|起点|变动侧|实测 Δ|原分人|候选|强直接|真实小/大净空 mm|候选小/大净空 mm|安全原小大|两动作最近人均对|\n|---|---|---:|---:|---:|---:|---:|---|---|---|---|')
    for v in x['errors']:
        two=lambda k:'/'.join(f'{t:.2f}' for t in v[k]);z=''.join(str(int(c)) for c in [v['center'],*v['safe']])
        p(f"|F{v['index']}|{('前','后')[v['index']//4%2]}|{v['delta']:+.5f}|{v['split']:+.5f}|{v['response']:+.5f}|{v['mlp']:+.5f}|{two('observed_mm')}|{two('estimated_mm')}|{z}|{'是' if v['actual_role']==v['predicted_role'] else '否'}|")
    for k in ['split','response']:
        r=x['role_check'][k];p(f"\n{k} 两动作都找对最近人仍错 {ids(r['miss_despite_exact'])}。强制用实测最近人取预测列，纠正 {ids(r['oracle_gained'])}，新增错误 {ids(r['oracle_lost'])}。实测角色仅供归因，不可用于推断。")
    p('\n## 6　事前门槛、资源与边界\n')
    p('主门与方案增量门逐项列出。支持不足也记作未通过。增量门要求后方变速误差区间全负，后方反转严格增加且保住同向，安全子集达到最小支持并保留判断，以及整体误差和正确数满足协议。匹配强直接另占两项。')
    p('\n|项目|原分人|修正分人|\n|---|---|---|')
    desc={'rmse':'四参照 RMSE','paired_mae':'四参照 MAE 配对区间','low':'仅小安全支持与正确数','complete':'特征及速度齐全','increment_motion':'后人变速净空变化误差下降','increment_pairs':'反转增益与同向保留','increment_safe':'安全子集支持与保留','increment_error':'整体误差与方向保留','matched_mae':'优于同输入强直接的 MAE 区间','matched_rear':'后方反转不低于同输入强直接'}
    for side,lab in [('front','前'),('rear','后')]:
        for typ,kind in [('speed','同距变速反转'),('distance','同速变距反转'),('conflict','冲突反转'),('reverse','主反转'),('same','主同向')]:desc[side+'_'+typ]=lab+kind
    label=lambda v:'通过' if v else '未过'
    for k,b in x['gates'].items():
        old=label(x['baseline'][k]) if k in x['baseline'] else '—'
        p(f"|{desc[k]}|{old}|{label(b)}|")
    p(f"\n双路数值最大差 {a['maximum']:.3g}，逐阶段进程 40 + 38 均退出。16 工人并行，Stage 只用 8–15 和 24–31，{logs['samples']:,} 次资源采样，发现重叠的采样 {logs['overlap_samples']:,} 次，Stage 暂停与恢复各 {logs['pauses']:,} 次。Phase 只读资源元数据。开发、物理复核、冻结复核的空闲 GPU 启用标记依次为 {dev['gpu']['enabled']}、{phys['gpu']['enabled']}、{a['gpu']['enabled']}。")
    p('\n独审指本地独立实现复算，复用了相同模拟器、部分解析工具和固定原件。没有独立实验室或外部同行复现。单次无噪声仿真和有限的安全边界样本不能证明实车有效。未做全场或外部验收，无相机、晋升、推送。远端未核。')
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
    for file in (AUTH,src.AUTH,D/'T1019_ALIGNMENT_AUTHORIZATION.json',D/'T1010_DIRECT_AUTHORIZATION.json'):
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
    x['geometry']=signed_check()
    x['dev_check']=dev_check(dev)
    body=make(x,dev,phys,a)
    paper=article(x,a,phys)
    note=notes(x,dev,phys,a)
    payloads={DOC:body,PAPER:paper,NOTE:note}
    paths=[]
    for file,data in payloads.items():
        assert not file.exists()
        for link in re.findall(r'\]\(([^)]+)\)',data):
            if not link.startswith('https://'):
                path=(file.parent/link).resolve()
                assert path.is_relative_to(fixed.ROOT)
                assert path.is_file() or path in payloads or path==DEST/'CHECK.json',path
                paths.append(path)
    guard();DEST.mkdir()
    write(DEST/'CHECK.json',dict(**plain(x),retired_starts=78,services_exited=True))
    for file,data in payloads.items():
        with file.open('xb') as fp:fp.write(data.encode())
        assert file.read_text()==data
    code=[f for j in range(1019,1022) for f in [*E.glob(f't{j}_*'),*D.glob(f'T{j}_*')] if f.is_file()]
    receipts=[f/'LOCAL_READBACK.json' for f in (feat.RAW,REPORT,OUT,mlp.WEIGHTS.parent,response.WEIGHTS.parent)]
    items=sorted(set(paths+code+receipts+[DEST/'CHECK.json',OLDTEXT,OLDTEXT.parent/'make_docx.py',OLDTEXT.parent/'extra_tables.json',
        OLDTEXT.parent/'refs.txt',D/'auro_20261216/Captions_and_alt_text.txt',mlp.WEIGHTS,response.WEIGHTS,matched.WEIGHTS]))
    t.receipt(items,DEST/'LOCAL_READBACK.json')
    t.check_receipt(DEST/'LOCAL_READBACK.json')
    size=lambda *dirs:sum(p.stat().st_size for folder in dirs for p in folder.rglob('*') if p.is_file())
    budgets=[size(response.WEIGHTS.parent),size(feat.RAW,REPORT),size(DEST,OUT)+sum(f.stat().st_size for f in code)]
    assert all(v<cap*2**20 for v,cap in zip(budgets,[12,960,52])) and sum(budgets)<2**30
    guard();print('EVIDENCE',fixed.sha(DEST/'LOCAL_READBACK.json'),budgets,len(items))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish()
