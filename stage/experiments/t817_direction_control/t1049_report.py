"""Render the locked, independently recounted comparison. Never produce a new prediction."""
import fcntl,sys,os,io,re,time,math
from pathlib import Path
import numpy as np
from t1049_audit import H,REG,OUT,AUTH,E,R,D,ROOT,workers,read,write,guard,t,_sha,_retired,base
from t1035_risk import confirm
HERE=Path(__file__).resolve()
DIR=R/'t1049_paper'
def lock_check():
    guard()
    assert workers._resources()[0]==workers.CORES
    audit=read(OUT/'check/RESULT.json')
    assert audit['state']=='AUDIT_PASS' and audit['actor_updates']==0
    proofs=[]
    for w,q,n in [(H,REG,58),(OUT,AUTH,40)]:
        d=read(q);assert _retired(d['service_pid'],d['service_ticks'])
        procs=list(w.rglob('START.json'))
        assert len(procs)==n and not list(w.rglob('FAIL*')) and not (w/'STOP').exists()
        for f in procs:
            x=read(f);assert _retired(x['pid'],x['ticks']) and x['auth']==_sha(q) and read(f.parent/'END.json')['state']=='PASS'
        p=w/'LOCAL_READBACK.json';t.check_receipt(p)
        members=read(p)['members'];files={ROOT/r['path'] for r in members}
        assert all(a in files for a in w.rglob('*') if a.is_file() and a!=p)
        assert sum(z['bytes'] for z in members)+p.stat().st_size<=d['bytes_max']
        proofs.append(dict(sha=_sha(p),items=len(members),bytes=read(p)['bytes'],retired=n,service=[d['service_pid'],d['service_ticks']]))
    assert read(AUTH)['physical_receipt']['sha256']==proofs[0]['sha']
    assert _sha(OUT/'FORECAST.json')==read(OUT/'forecast/RESULT.json')['sha']
    assert (OUT/'forecast/END.json').stat().st_mtime_ns<(OUT/'read/START.json').stat().st_mtime_ns
    a=read(OUT/'matrix/RESULT.json');b=read(OUT/'scalar/RESULT.json')
    for k in b: confirm(b[k],a[k])
    assert audit['strict']==all(a['gates'].values())
    return a,audit,proofs

def graphic(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=a['samples']['rear'];x=np.array(t['observed_mm']);slow=np.array(t['slow'],int)
    if not x.size:return None
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),gridspec_kw={'width_ratios':[1.12,1]})
    blue='#235583';orange='#bf4d29';slate='#33475b'
    fig.subplots_adjust(left=.09,right=.97,bottom=.19,top=.80,wspace=.31)
    fig.text(.09,.935,'When the rear pedestrian changes speed',fontsize=17,weight='bold',color='#162e45')
    fig.text(.09,.87,'Paired changes in the clearance advantage of braking   /   fast minus slow   /   millimetres',fontsize=10,color=slate)
    ax,bx=axes
    for p in axes:
        p.spines[['top','right']].set_visible(False)
        p.spines[['left','bottom']].set_color('#95a7b3')
        p.tick_params(colors=slate,labelsize=9);p.grid(axis='y',color='#e0e8ec',lw=.6);p.set_axisbelow(True)
    c=np.r_[x,t['base'],t['update'],0];pad=max(.3,np.ptp(c)*.09)
    lo=min(c)-pad;hi=max(c)+pad
    ax.plot([lo,hi],[lo,hi],ls='--',lw=1,color='#718899',label='Exact')
    ax.axhline(0,color='#9eaaac',lw=.7)
    for name,label,clr,mark in [('base','Early window',blue,'o'),('update','Updated',orange,'x')]:
        y=np.array(t[name])
        ax.scatter(x,y,color=clr,marker=mark,s=35,alpha=.76,label=label)
        values=[math.sqrt(np.mean((y[slow//8==i]-x[slow//8==i])**2)) if (slow//8==i).any() else np.nan for i in range(8)]
        bx.plot(np.arange(1,9),values,marker=mark,lw=1.25,color=clr,ls='-',label=label)
    ax.set(xlabel='Observed change (mm)',ylabel='Predicted change (mm)',xlim=[lo,hi],ylim=[lo,hi])
    ax.legend(loc='best',frameon=False,fontsize=8)
    bx.set(xlabel='Independent layout',ylabel='Paired RMSE (mm)',xticks=range(1,9));bx.set_ylim(bottom=0)
    bx.legend(loc='best',frameon=False,fontsize=9)
    fig.text(.09,.04,f"All {len(x)} eligible pairs shown. Coincident points may overlap. Each layout contributes up to four pairs.",fontsize=9,color=slate)
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=170,facecolor='white');plt.close(fig)
    return buf.getvalue()
def fmt(v):
    return 'NA' if v is None else f'{v:.3f}'
def ids(row):return '、'.join(f'L{i:02d}' for i in sorted(row)) or '无'
def compare(a):
    samples=a['samples']; out={}
    for key in ('rear','front'):
        d=2 if key=='rear' else 4
        refs=[(i,i+d) for i in range(64) if not (i&d) and not set([i,i+d]).intersection(a['meta']['missing'])]
        sign=lambda v:int(v>1e-6)-int(v< -1e-6)
        obs=a['observed_mm']
        out[key]={}
        for name in ('base','update'):
            f=samples[name]['delta_mm']
            e=[(f[j]-f[i])-(obs[j]-obs[i]) for i,j in refs]
            v=out[key][name]=dict(median_abs=float(np.median(np.abs(e))) if e else None,
                max_abs=max(map(abs,e)) if e else None,paired=[dict(before=i,after=j,observed=obs[j]-obs[i],estimate=f[j]-f[i],
                      group=sign(obs[i])*sign(obs[j]),both=sign(obs[i])==sign(f[i]) and sign(obs[j])==sign(f[j])) for i,j in refs])
            p=a['pairs'][key][name]
            if e:assert abs(math.sqrt(math.fsum(x*x for x in e)/len(e))-p['rmse'])<1.e-9
            for k,m in ((-1,'reverse'),(1,'same')):
                assert sum(x['both'] and x['group']==k for x in v['paired'])==p[m+'_both']
    return out

def generate():
    from datetime import datetime
    a,q,proofs=lock_check();guard()
    extra=compare(a);rows=read(OUT/'read/RESULT.json');p=read(OUT/'FORECAST.json')
    meta=a['meta'];b,u=[a['models'][k] for k in ['base','update']];br=a['bootstrap'];g=a['gates']
    r=a['pairs']['rear'];f=a['pairs']['front']
    intv='['+', '.join(map(fmt,br['bounds']))+']' if br['bounds'] else 'NA'
    vis=a['visibility']
    phys=a['physical'];ls=q['ledger'];paused=sum(len(x['pauses']) for x in ls.values())
    passed='通过' if q['strict'] else '未通过'
    report=D/'T1049_RESPONSE_RESULTS.md';note=D/'T1049_PAPER_NOTE.md';pic=D/'T1049_RESPONSE.png'
    for w in [DIR,pic,report,note]:assert not w.exists()
    labels=['C 原控制','B 晚增后减','A 早增后减','U 早增不减']
    text=[f'# 后方行人晚变速时，更新激光估速能否改善判断？','',
        f'**独立复算一致，预先规定的联合条件{passed}。** 主指标为后方行人快慢配对的净空差变化误差，RMSE 从 {fmt(r["base"]["rmse"])} 变到 {fmt(r["update"]["rmse"])} 毫米。基准减更新的布局分层重抽 95% 描述区间为 {intv} 毫米。全体起点的动作差 RMSE 为 {fmt(b["rmse"])} → {fmt(u["rmse"])} 毫米。0 次重新拟合，0 次 Actor 或优化器更新。任何预测都未修改控制。','',
        '[事前协议](T1048_FACTOR_PROTOCOL.md) · [一手先例和反例](T1048_FACTOR_SOURCES.md) · [历史勘误](T1047_CORRECTION.md) · [英文补证](T1049_PAPER_NOTE.md) · [物理原件清单](../../../runs/t817_direction_control/t1048_factor/LOCAL_READBACK.json) · [预测](../../../runs/t817_direction_control/t1049_response/FORECAST.json) · [逐例物理复核](../../../runs/t817_direction_control/t1049_response/read/RESULT.json) · [主计数](../../../runs/t817_direction_control/t1049_response/matrix/RESULT.json) · [标量复算](../../../runs/t817_direction_control/t1049_response/scalar/RESULT.json) · [逐对记录](../../../runs/t817_direction_control/t1049_paper/PAIRS.json) · [独审收据](../../../runs/t817_direction_control/t1049_response/LOCAL_READBACK.json)','',
        '## 1　固定动作的物理结果','',
        '同一布局两镜像侧，前后各两档速度。C 不干预。B 在 0.8 秒开始增驱，A 与 U 在 0.2 秒开始增驱。A、B 在 3.6 至 6 秒减驱。U 在 3.6 秒结束增驱，此后无减驱偏置。达标要求到达且三人全程最小净空均不低于 50 毫米。前后按初始身份计。','',
        '|固定动作|到达|达标|前碰|后碰|超时|越界|原后碰转前碰|原后碰转达标|原达标损失|步数|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for j,m in enumerate(['center','base','advance','unbraked']):
        v=phys['by_arm'][m]
        text.append('|'+labels[j]+'|'+'|'.join(str(v[k]) for k in ('arrival','clear','front','rear','timeout','boundary'))+'|'+'|'.join(str(len(phys[k][j])) for k in ['rear_to_front','rear_to_safe','safe_loss'])+f'|{v["steps"]}|')
    gained=[x['i'] for x in rows if x['arms'][2]['clear'] and not x['arms'][1]['clear']]
    lost=[x['i'] for x in rows if x['arms'][1]['clear'] and not x['arms'][2]['clear']]
    text.extend(['',f'原后碰 {phys["rear_n"]} 例，原达标 {phys["initial_safe_n"]} 例。B 改 A 新增达标 {len(gained)} 例（{ids(gained)}），损失 {len(lost)} 例（{ids(lost)}）。共 {q["totals"]["steps"]:,} 步，物理缺测 0。选择同一批的四个固定干预只用于对照。','',
          '## 2　变速响应与保留','',
          '令 Δ 为 A 减 U 的全程最小净空，接触者按所在段净空归零。主比较在同布局、同镜像、同前人速度下取 Δ快−Δ慢，前人对照交换两人角色。真实 Δ 异号的两例构成反转，同号且均非平局构成同向。双中要求两例均判对。容差为 10⁻⁹ 米。','',
          f'晚期有效 {meta["n"]}/64，后人更新 {len(meta["used"])}/64，缺测 {ids(meta["missing"])}。后人信息量超过 1 毫米的布局数为 {len(r["informative_layouts"])}/8。真平局 {len(meta["true_ties"])}，共同历史限制 {len(meta["history_limit"])}。各布局整体分层重抽 10000 次，空抽 {br["empty"]}。','',
          '|变速者|方法|有效对|配对 RMSE / mm|绝对误差中位 / mm|最大 / mm|正侧 / mm|负侧 / mm|反转双中|同向双中|',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for key,person in [('rear','后'),('front','前')]:
        pair=a['pairs'][key]
        for name,label in [('base','原窗口'),('update','更新')]:
            v=pair[name];e=extra[key][name]
            text.append(f'|{person}|{label}|{pair["n"]}|{fmt(v["rmse"])}|{fmt(e["median_abs"])}|{fmt(e["max_abs"])}|{fmt(v["by_side"][0])}|{fmt(v["by_side"][1])}|{v["reverse_both"]}/{pair["reverse"]}|{v["same_both"]}/{pair["same"]}|')
    text+=['','0/0 表示无此类样本。正、负侧分别按前人初始侧别定义，分侧误差不能证明转向力学对称。中位与最大绝对误差为描述性补充。','']
    if r['n']:text+=['![两种预测的配对响应和逐布局误差](T1049_RESPONSE.png)','']
    text+=['|方法|全程 MAE / mm|非平局判对|反向误判|非平判平|真平识别|U 达标保留|U 误放|A 达标保留|A 误放|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,v in [('原窗口',b),('更新',u)]:
        text.append(f'|{label}|{fmt(v["mae"])}|{len(v["right"])}|{len(v["opposite"])}|{len(v["missed"])}|{len(v["ties"])}|'+
                   '|'.join(f'{len(v["kept"][j])}/{v["safe"][j]}|{len(v["unsafe"][j])}' for j in [0,1])+'|')
    text+=['','放行须同时满足联合净空至少 50 毫米、历史不足和该臂接触分数均低于 0.50。缺测拒绝并计平。岭回归分数不作概率解释。','']
    for j,k in enumerate('UA'):
        for label,v in [('原窗口',b),('更新',u)]:
            alarm=v['alarms'][j]
            text.append(f'- {k} {label}误放 {ids(v["unsafe"][j])}，其中接触 {ids(v["contact_release"][j])}。接触报警真阳性 {len(alarm["tp"])}、误报 {len(alarm["fp"])}、漏报 {len(alarm["fn"])}。')
        text.append(f'- {k} 更换窗口后新增保留 {ids(set(u["kept"][j])-set(b["kept"][j]))}，损失 {ids(set(b["kept"][j])-set(u["kept"][j]))}。')
    text+=['','## 3　可见性、信息边界与独审','',
           '估速只用 270° 激光和车况。在 1.0 秒变速后的下一拍更新，以新速度折回原 0.8 秒坐标。3.6 秒作出离线判断，两方案均可见当时车况。真实身份、速度档和回波归属仅在预测封存后核验。表内数字均为有记录的起点数。','',
           '|时间（秒）|前人有回波|前人至少两束|前人完全在视场外|后人有回波|后人至少两束|后人完全在视场外|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for k in [4,5,6,18]:
        text.append(f'|{k/5:.1f}|'+ '|'.join(f'{vis[who+"_"+str(k)][v]}/{vis[who+"_"+str(k)]["n"]}' for who in ['front','rear'] for v in ['echo','two','outside'])+'|')
    gm=dict(coverage='原特征覆盖',speed='估速覆盖',pairs='有效后人配对',support='超 1 毫米的布局支持',interval='主区间下界为正',full='全体 RMSE 不升',non_ties='非平局不退',ties='真平局不退',keep='两臂保留不减',no_new='无新增误放',no_collision='无碰撞放行')
    assert set(g)==set(gm)
    text+=['',f'联合条件通过 {sum(g.values())}/{len(g)}。未通过项为'+('、'.join(gm[k] for k in gm if not g[k]) or '无')+'。','',
        '四臂后人快慢配对均通过 1.0 秒共同前缀校验。A 和 U 通过 3.6 秒动作前共同历史校验。独立程序按人、按动作核对历史及未来极小值，标量复算另从分支构造放行和误差。预测封存早于结局读取。这里的独审是独立程序复核，未做第三方复现。','',
        f'Stage 使用 8–15、24–31。五个读取和采集阶段的分批起始槽为 { [ls[k]["waves"] for k in ["center","measure","sequence","test_read","read"]] }。暂停及恢复各 {paused} 次。GPU 重抽交叉核验{"完成" if a["gpu"]["enabled"] else "未使用"}。58 个物理、40 个读出阶段及工人和两个服务均核退出。两份本地 SHA-256 清单各 {proofs[0]["items"]}、{proofs[1]["items"]} 项。远端未核。']

    supplement=f"""# A delayed change in rear pedestrian speed

## Question and controls

Does a later laser observation recover the effect of changing rear pedestrian speed on the clearance advantage of braking? Eight new simulator layouts each contributed two mirror sides and four combinations of front and rear speed. The front and rear pedestrian paths branched at 0.5 and 1.0 s, respectively. The frozen policies and the four prescribed interventions generated 256 trajectories. All rear-speed pairs shared observations and physical histories through 1.0 s within each arm. The early acceleration arms shared their histories through the decision at 3.6 s. One arm then applied a negative drive offset until 6.0 s (A), while the other reverted to its unperturbed drive command (U).

Both readouts used the same frozen regression coefficients and pre-command vehicle state. The baseline processed scans up to 0.8 s. The alternative replaced three rear-motion features with sensor estimates from 1.0 and 1.2 s, extrapolated back to 0.8 s. It fell back to the baseline when the added estimate was unavailable. Neither readout consumed pedestrian identifiers or true velocities. The later vehicle state could carry indirect motion cues even in the baseline. The temporal extrapolation could also bias estimates of earlier clearance.

## Estimand and results

For each start, Δ was the minimum whole-trajectory clearance under A minus that under U. The paired response was Δ at the faster rear speed minus Δ at the slower speed with front speed and mirror side held fixed. The primary contrast used {r['n']} eligible pairs from the eight layout clusters. Paired RMSE was {fmt(r['base']['rmse'])} mm with the baseline and {fmt(r['update']['rmse'])} mm with the update. The descriptive 95% interval for baseline minus updated RMSE was {intv} mm across 10,000 stratified layout resamples. Across eligible starts, RMSE for Δ changed from {fmt(b['rmse'])} to {fmt(u['rmse'])} mm. Correct non-tied decisions changed from {len(b['right'])} to {len(u['right'])}. Correct ties changed from {len(b['ties'])} to {len(u['ties'])} of {len(meta['true_ties'])}.

A hypothetical permission required predicted clearance of at least 50 mm and both the historical breach score and the arm-specific contact score below 0.50. For A, true permissions changed from {len(b['kept'][1])} to {len(u['kept'][1])} of {u['safe'][1]} and false permissions from {len(b['unsafe'][1])} to {len(u['unsafe'][1])}. For U, true permissions changed from {len(b['kept'][0])} to {len(u['kept'][0])} of {u['safe'][0]} and false permissions from {len(b['unsafe'][0])} to {len(u['unsafe'][0])}. The alternative satisfied {sum(g.values())} of {len(g)} predeclared conditions. The joint criterion {'passed' if q['strict'] else 'failed'}.

## Limits on interpretation

There were {r['reverse']} rear-speed pairs in which the true effect reversed sign and {r['same']} with a common nonzero sign. An empty subgroup supplies no estimate of accuracy. Responses from repeated futures in a layout are dependent. The eight clusters and the scripted speed change limit transportability. At 1.2 s, {vis['rear_6']['two']} of {vis['rear_6']['n']} rear pedestrians produced at least two returns. At 3.6 s, {vis['rear_18']['outside']} of {vis['rear_18']['n']} were entirely outside the field of view. Laser-derived features and uncalibrated ridge scores provide no general guarantee for blind sectors.

A score shared by A and U gives exactly zero predicted contrast. The prior person-axis subtraction and the claim that a contact branch is indispensable are withdrawn in the [correction](T1047_CORRECTION.md). Removing a historical veto also changes the estimand for permissions. The current comparison applies the complete rule in both arms. Independent implementations reproduced the paired counts and errors locally. Neither policy parameters nor deployed decisions changed. No trained-policy safety improvement was tested.

[Prespecified protocol](T1048_FACTOR_PROTOCOL.md) · [Results and audit trail](T1049_RESPONSE_RESULTS.md)
"""
    text+=['','## 4　失守病例','',
        '误放均为到达但最小净空未到 50 毫米。L10 两臂均发生前碰，真实差为零。更新后 A 的接触分数低于阈值，条件连续净空外推为负，因而产生方向判断。没有实际接触被放行。','',
        '|起点|臂|实测全程 / mm|原读出 / mm|更新 / mm|历史实测 / mm|未来实测 / mm|原放行|更新放行|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    assert b['unsafe']==[[47],[47]] and u['unsafe']==[[63],[41,59]] and meta['true_ties']==[10]
    for i,j in [(10,0),(10,1),(41,1),(47,0),(47,1),(59,1),(63,0)]:
        arm=rows[i]['arms'][3-j]
        to_mm=lambda x:fmt(x*1000)
        text.append(f'|L{i:02d}|{"UA"[j]}|{to_mm(min(arm["gap"]))}|{to_mm(p["base"][i]["late"]["joint"][j])}|{to_mm(p["update"][i]["late"]["joint"][j])}|{to_mm(min(arm["pre"]))}|{to_mm(min(arm["future"]))}|'+
                   '|'.join('是' if a['samples'][k]['allow'][i][j] else '否' for k in ['base','update'])+'|')
    text+=['','L41 是前人净空不足。L59、L63 均为后人净空不足。三例的真实历史段均达到 50 毫米，失守发生在未来段。原窗口对 L59 和 L63 的历史不足分数超过 0.50，因而挡住它们。旧历史分数在这两例阻止了误放，但与实际历史是否越线并不相符。','',
        'GPU 查询返回设备错误，主计数和独立重抽使用 CPU。未尝试重置 GPU。']
    import tempfile
    with tempfile.TemporaryDirectory(dir=R,prefix='t1049_mpl_') as cache:
        os.environ['MPLCONFIGDIR']=cache
        image=graphic(a)
    guard();DIR.mkdir()
    write(DIR/'PAIRS.json',extra)
    write(DIR/'EXIT_AND_HASH.json',dict(proofs=proofs,ledger_pauses=paused,actor_updates=0,remote=False,pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid())))
    if image:
        with pic.open('xb') as fp:fp.write(image)
    for file,data in [(report,'\n'.join(text)+'\n'),(note,supplement)]:
        with file.open('x') as fp:fp.write(data)
    for file in (report,note):
        for link in re.findall(r'\]\(([^)]+)\)',file.read_text()):
            assert (file.parent/link).is_file(),link
    files=[HERE,report,note,DIR/'PAIRS.json',DIR/'EXIT_AND_HASH.json',H/'LOCAL_READBACK.json',OUT/'LOCAL_READBACK.json']
    if image:files.append(pic)
    assert sum(z.stat().st_size for z in files)+proofs[1]['bytes']<64*2**20-2**20
    t.receipt(files,DIR/'LOCAL_READBACK.json')
    print('SEALED',_sha(DIR/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        generate()

