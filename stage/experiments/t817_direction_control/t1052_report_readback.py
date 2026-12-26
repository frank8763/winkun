"""One-time text, graphic, and hash readback after sealed balanced comparison."""
import io,os,fcntl,sys,tempfile,math,re
from pathlib import Path
import numpy as np
import t1052_audit as q
from t1052_audit import H,REG,AUTH,OUT,guard,workers,_sha,_retired,read,write,t,R,ROOT,D,confirm
PAPER=R/'t1052_paper'
def mm(x):return 'NA' if x is None else f'{x:.3f}'
def cases(v):return '、'.join(f'L{i:02d}' for i in sorted(v)) or '无'
def audit():
    guard()
    assert workers._resources()[0]==workers.CORES
    info=[]
    for d,auth,n in [(H,REG,58),(OUT,AUTH,40)]:
        reg=read(auth);assert _retired(reg['service_pid'],reg['service_ticks'])
        assert not list(d.rglob('FAIL*')) and not (d/'STOP').exists()
        starts=list(d.rglob('START.json'));assert len(starts)==n
        for f in starts:
            x=read(f);assert _retired(x['pid'],x['ticks']) and read(f.parent/'END.json')['state']=='PASS' and x['auth']==_sha(auth)
        p=d/'LOCAL_READBACK.json';t.check_receipt(p)
        data=read(p);files={ROOT/r['path'] for r in data['members']}
        assert all(f in files for f in d.rglob('*') if f.is_file() and f!=p)
        assert data['bytes']+p.stat().st_size<reg['bytes_max']
        info.append(dict(sha=_sha(p),n=len(data['members']),bytes=data['bytes'],retired=n,service_pid=reg['service_pid'],ticks=reg['service_ticks']))
    assert info[0]['sha']==read(AUTH)['physical_receipt']['sha256']
    assert (OUT/'forecast/END.json').stat().st_mtime_ns<(OUT/'read/START.json').stat().st_mtime_ns
    assert _sha(OUT/'FORECAST.json')==read(OUT/'forecast/RESULT.json')['sha']
    x=read(OUT/'matrix/RESULT.json');z=read(OUT/'scalar/RESULT.json');c=read(OUT/'check/RESULT.json')
    for k,v in z.items():confirm(v,x[k])
    assert c['state']=='AUDIT_PASS' and not c['actor_updates']
    for j in range(1,3):assert c[f'q{j}']==all(x['balanced'][f'question{j}'].values())
    return info,x,c
def plot(a):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(p,h)=plt.subplots(1,2,figsize=(11.2,4.6))
    fig.subplots_adjust(left=.08,right=.98,bottom=.17,top=.75,wspace=.26)
    fig.text(.08,.915,'Opposite speed changes from the same observed prefix',color='#183649',fontsize=16,weight='bold')
    fig.text(.08,.84,'Action contrast errors by stratum and true permissions by arm   /   fixed interventions, offline scores',fontsize=10,color='#314f67')
    for j,(k,label,color) in enumerate([('base','Early window','#58738a'),('update','Updated','#077769'),('bounded','Projected + margin','#bd522d')]):
        r=a['balanced']['data'][k]['groups']
        p.bar(np.arange(4)+(j-1)*.24,[np.nan if r[g]['rmse'] is None else r[g]['rmse'] for g in ('slower','faster','positive','negative')],.24,color=color,label=label)
        bars=h.bar(np.arange(2)+(j-1)*.24,[len(v) for v in r['all']['kept']],.24,color=color)
        for b,ids in zip(bars,r['all']['unsafe']):
            h.annotate(f'{int(b.get_height())} / {len(ids)}',(b.get_x()+.12,b.get_height()),ha='center',xytext=(0,4),textcoords='offset points',fontsize=8)
    p.set(xticks=range(4),xticklabels=['Slower','Faster','Side +','Side −'],ylabel='A minus U clearance RMSE (mm)')
    p.legend(frameon=False,fontsize=8,loc='upper left');p.set_ylim(top=p.get_ylim()[1]*1.32)
    h.set(xticks=[0,1],xticklabels=['U   No braking offset','A   Braking offset'],ylabel='True permissions (count)')
    h.set_ylim(top=max(4,h.get_ylim()[1]*1.25));h.text(.02,.95,'Labels show true / false permissions',transform=h.transAxes,fontsize=9,color='#4a5f6b')
    for ax in (p,h):
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',color='#e1e7ed');ax.set_axisbelow(True)
    z=io.BytesIO();fig.savefig(z,dpi=165,format='png');plt.close(fig);return z.getvalue()
def render():
    proof,a,c=audit();guard()
    r=a['pairs']['rear'];m=a['balanced'];v=m['data'];rows=read(OUT/'read/RESULT.json')
    pred=read(OUT/'FORECAST.json');margin=pred['q']*1000
    assert pred['q']==read(REG)['reference_margin']['q']
    hdr=[];labels={'base':'原窗口','update':'更新','bounded':'截零并扣留量'}
    pic=D/'T1052_BALANCED.png';doc=D/'T1052_BALANCED_RESULTS.md';note=D/'T1052_PAPER_NOTE.md'
    assert not any(p.exists() for p in (pic,doc,note,PAPER))
    interval='NA' if a['bootstrap']['bounds'] is None else '['+', '.join(map(mm,a['bootstrap']['bounds']))+']'
    tag=lambda v:'通过' if v else '未通过'
    def value(key):return v[key]['groups']['all']
    def row_text(key):
        z=value(key)
        return '、'.join(f'{k} 保留 {len(z["kept"][j])}/{a["models"]["base"]["safe"][j]}，误放 {len(z["unsafe"][j])}' for j,k in enumerate('UA'))
    text=['# 后人真实减速与加速的同前缀对照','',
         f'**独立程序复算一致。更新问题{tag(c["q1"])}，截零与留量问题{tag(c["q2"])}。** 8 个新布局，每个布局的两个镜像和两档前人速度各有一对后人真实减速、加速样本，共 64 起点。后人 1.0 秒之前保持同一路径。A 和 U 在 3.6 秒改变驱动前保持相同历史。两次预测都未用于控制，真实 Actor 更新 0。','',
         '[协议](T1051_FACTOR_PROTOCOL.md) · [先例与反例](T1051_FACTOR_SOURCES.md) · [英文补证](T1052_PAPER_NOTE.md) · [物理收据](../../../runs/t817_direction_control/t1051_factor/LOCAL_READBACK.json) · [预测](../../../runs/t817_direction_control/t1052_response/FORECAST.json) · [逐例记录](../../../runs/t817_direction_control/t1052_response/read/RESULT.json) · [主程序](../../../runs/t817_direction_control/t1052_response/matrix/RESULT.json) · [独立复算](../../../runs/t817_direction_control/t1052_response/scalar/RESULT.json) · [读回](../../../runs/t817_direction_control/t1052_response/LOCAL_READBACK.json)','',
         '## 两道检验','',
         f'第一问比较 A 减 U 的全程最小净空差，对后人加速减去减速取变化量。后人配对有效 {r["n"]}/32，原窗口和更新后的 RMSE 为 {mm(r["base"]["rmse"])} 和 {mm(r["update"]["rmse"])} 毫米。原减更新的 10000 次分层布局重抽 95% 描述区间为 {interval} 毫米。镜像正负侧按前人初始侧别定义。','',
         f'第二问把每臂净空点预测截到非负，放行另扣 T1034 八布局预锁的最大高估 {margin:.3f} 毫米。截零可能改变方向，单独截零的放行与原更新逐项相同。扣留量仅影响放行。该经验值不保证新场景覆盖率。','',
         '![分层误差与达标保留](T1052_BALANCED.png)','',
         '|后人变速或侧别|读出|有效|全程差 RMSE / mm|非平判对|判反|非平判平|真平判对|U 保留 / 误放|A 保留 / 误放|',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,name in [('all','全部'),('slower','减速'),('faster','加速'),('positive','正侧'),('negative','负侧')]:
        for method,title in labels.items():
            z=v[method]['groups'][k]
            text.append(f'|{name}|{title}|{z["valid"]}|{mm(z["rmse"])}|{z["right"]}|{z["opposite"]}|{z["missed"]}|{z["ties"]}/{z["true_ties"]}|'+
                '|'.join(f'{len(z["kept"][j])} / {len(z["unsafe"][j])}' for j in (0,1))+'|')
    text+=['',f'截零后后人配对 RMSE 为 {mm(v["bounded"]["rear_rmse"])} 毫米。特征缺测 {cases(a["meta"]["missing"])}。后人估速成功 {len(a["meta"]["used"])}/64。无支持不作成功解释。','']
    for axis,label in [('rear','后人'),('front','前人')]:
        g=a['pairs'][axis];l,n=g['base'],g['update']
        text+=[f'- {label}反转双中 {l["reverse_both"]} → {n["reverse_both"]}/{g["reverse"]}，同向双中 {l["same_both"]} → {n["same_both"]}/{g["same"]}。正、负侧配对 RMSE 分别由 {mm(l["by_side"][0])}、{mm(l["by_side"][1])} 变为 {mm(n["by_side"][0])}、{mm(n["by_side"][1])} 毫米。']
    for num in [1,2]:
        gates=m['question'+str(num)]
        text+=['',f'第 {num} 问通过 {sum(gates.values())}/{len(gates)}。未通过项为 '+('、'.join(k for k,x in gates.items() if not x) or '无')+'。']
    text+=['','## 放行和原有判断的得失','']
    for method,label in labels.items():
        z=value(method);text+=['- '+label+'，'+row_text(method)+'。U 误放 '+cases(z['unsafe'][0])+'，A 误放 '+cases(z['unsafe'][1])+'。']
    for key0,key1 in [('base','update'),('update','bounded')]:
        for j,arm in enumerate('UA'):
            old=set(value(key0)['kept'][j]);new=set(value(key1)['kept'][j])
            text.append(f'- {labels[key0]} → {labels[key1]}，{arm} 新增保留 {cases(new-old)}，损失 {cases(old-new)}。')
    text+=['','## 固定动作的物理结果','',
       'C 原控制，B 晚增后减，A 早增后减，U 早增不减。到达且全程三人净空至少 50 毫米才达标。','',
       '|臂|到达|达标|前碰|后碰|超时|越界|原后碰转前碰|原后碰转达标|原达标损失|步数|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    phys=a['physical']
    for j,k in enumerate(('center','base','advance','unbraked')):
        w=phys['by_arm'][k]
        text.append('|'+ 'CBAU'[j]+'|'+'|'.join(str(w[l]) for l in ['arrival','clear','front','rear','timeout','boundary'])+'|'+'|'.join(str(len(phys[l][j])) for l in ['rear_to_front','rear_to_safe','safe_loss'])+f'|{w["steps"]}|')
    n=sum(len(z['pauses']) for z in c['ledger'].values())
    text+=['',f'共 {c["totals"]["steps"]:,} 物理步，物理缺测 0。Stage 限 8–15、24–31，暂停及恢复各 {n} 次。GPU 复核{"已用" if a["gpu"]["enabled"] else "未用"}。两服务和 58+40 个登记身份核退出，逐件 SHA-256 核对 {proof[0]["n"]} 与 {proof[1]["n"]} 项。零拟合、零策略更新，无训练后闭环证据。远端未核。']
    text+=['','报告生成说明：原报告脚本在预检时把路径当作数组索引，触发 TypeError。保留原脚本，另用修正版拼接路径并复核清单。仿真、预测、评分和独审原件均未改动，也未重跑。']
    note_text=f"""# A common-prefix test of genuine deceleration

The previous delayed-switch sample contained only increases in rear pedestrian speed. In the new test, each of eight layouts provided two mirrored sides and two front-speed levels. Each stratum contained one actual decrease and one increase in rear speed after an identical one-second prefix. The readouts used only observed inputs and were sealed before physical outcomes were opened for comparison. Both used the same pre-command vehicle state at 3.6 s.

Across {r['n']} eligible pairs, the error in the change of the braking advantage fell or rose from {mm(r['base']['rmse'])} to {mm(r['update']['rmse'])} mm RMSE. The descriptive 95% interval for the paired difference in RMSE was {interval} mm using 10,000 stratified resamples of whole layouts. The prespecified motion-update criterion {'passed' if c['q1'] else 'failed'}. The additional non-negative projection and fixed {margin:.3f} mm empirical allowance {'passed' if c['q2'] else 'failed'} the second criterion.

The allowance was determined from an earlier eight-layout development sample with a different switch time. Its use here does not establish distribution-free coverage. Rear speed, mirror side and the earlier motion phase can interact. Vehicle braking and pedestrian deceleration describe separate interventions. The offline scores did not control the vehicle, and no policy was trained.

[Results by stratum and action](T1052_BALANCED_RESULTS.md) · [Prespecified protocol](T1051_FACTOR_PROTOCOL.md)
""".replace('fell or rose','changed')
    with tempfile.TemporaryDirectory(dir=R,prefix='t1052_mpl_') as dr:
        os.environ['MPLCONFIGDIR']=dr;image=plot(a)
    guard();PAPER.mkdir()
    with pic.open('xb') as f:f.write(image)
    for file,content in [(doc,'\n'.join(text)+'\n'),(note,note_text)]:
        with file.open('x') as f:f.write(content)
    for file in [doc,note]:
        for link in re.findall(r'\]\(([^)]+)\)',file.read_text()):assert (D/link).is_file()
    write(PAPER/'EXIT_AND_HASH.json',dict(proofs=proof,pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),remote=False))
    fs=[Path(__file__).resolve(),Path(__file__).resolve().with_name('t1052_report.py'),PAPER/'EXIT_AND_HASH.json',doc,note,pic,H/'LOCAL_READBACK.json',OUT/'LOCAL_READBACK.json']
    assert sum(p.stat().st_size for p in fs)+proof[1]['bytes']<63*2**20
    t.receipt(fs,PAPER/'LOCAL_READBACK.json');print('SHA',_sha(PAPER/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        render()

