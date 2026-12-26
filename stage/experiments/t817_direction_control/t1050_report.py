import sys,os,fcntl,tempfile,io,re
import numpy as np
from pathlib import Path
import t1050_attribution as q
from t1050_attribution import DEST,R,E,D,guard,read,t,workers,write,_retired,_sha,confirm
with (R/'.stage_writer.lock').open('rb') as fp:
    fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guard();assert workers._resources()[0]==workers.CORES
    t.check_receipt(DEST/'LOCAL_READBACK.json')
    a=read(DEST/'vector/RESULT.json');b=read(DEST/'scalar/RESULT.json')
    for k,v in b.items():confirm(v,a[k])
    for p in [DEST/'CHECK.json',*DEST.rglob('START.json')]:
        r=read(p);assert _retired(r['pid'],r['ticks'])
    assert read(DEST/'CHECK.json')['state']=='AUDIT_PASS'
    assert a['features']['faster']['n']==64 and not a['features']['slower']['n']
    assert sum(x>0 for x in a['layout'])==6
    assert sum(x>0 for x in a['gains'])==22
    assert len(a['leave'])==8 and min(a['leave'])>0
    out=R/'t1050_paper';report=D/'T1050_ATTRIBUTION_RESULTS.md';pic=D/'T1050_ATTRIBUTION.png'
    assert not any(p.exists() for p in [report,pic,out])
    parts=a['phi'];g=a['groups']
    lines=['# 后人变速的误差改善来自哪里？','',
           '**两套独立计算一致。上一批的 64 个起点均为后人加速。** 低速档只表示分叉后比高速档慢。没有一个起点能证明后人真的减速时判断仍有效。观察到的平均提升也没有同时出现在两个镜像侧。','',
           '[预先固定的分解口径](T1050_ATTRIBUTION_PROTOCOL.md) · [T1049 逐例失败](T1049_RESPONSE_RESULTS.md) · [子集计算](../../../runs/t817_direction_control/t1050_attribution/vector/RESULT.json) · [六种顺序逐例复算](../../../runs/t817_direction_control/t1050_attribution/scalar/RESULT.json) · [本地核验](../../../runs/t817_direction_control/t1050_attribution/LOCAL_READBACK.json)','',
           '## 后人速度、横距与交会时间','',
           '旧读出截止在 0.8 秒。更新读出用 1.0 至 1.2 秒的位移估计新速度，再按新速度折回 0.8 秒。下表是绝对误差中位数，括号内为最大值。速度参照分叉后速度，横距参照真实 0.8 秒位置。交会指行人跨过车辆初始中心线，时间从 0.8 秒起算。','',
           '|分组|起点|窗口|速度（毫米/秒）|横距（毫米）|交会时间（毫秒）|',
           '|---|---:|---|---:|---:|---:|']
    for key,label in [('all','全部加速'),('low','低速档'),('high','高速档')]:
        z=a['features'][key]
        for j,name in enumerate(['原','更新']):
            lines.append(f'|{label}|{z["n"]}|{name}|'+ '|'.join(f'{z["median"][j][k]:.3f}（{z["maximum"][j][k]:.3f}）' for k in [1,0,2])+'|')
    lines+=['','更新改善了对新速度与交会时刻的估计，却牺牲了对旧位置的复原。等效横距是模型输入，不能视为 0.8 秒的实测位置。','',
           '## 三个分支各自的作用','',
           '下表为均方误差的下降量，单位是平方毫米。正值表示改善。H 包含两人共同历史净空及历史不足分数，C 是接触报警，F 是在无接触条件下估计的两人未来净空。将三部分从旧输出换成新输出，平均六种顺序的边际变化。各项只解释同一公式，不能据此推荐混合分支。','',
           '|后人变速配对|对数|H|C|F|总改善|','|---|---:|---:|---:|---:|---:|']
    for k,l in [('all','全部'),('positive','正侧'),('negative','负侧'),('front_slow','前人慢档'),('front_fast','前人快档'),('any_front_contact','至少一次前碰'),('no_contact','均无接触')]:
        r=g[k];lines.append(f'|{l}|{r["n"]}|'+ '|'.join(f'{v:.3f}' for v in [*r['parts'],r['mean']])+'|')
    lines+=['',f'32 对中 22 对改善，8 个布局中 6 个改善。去掉任一布局后平均改善仍为 {min(a["leave"]):.3f} 到 {max(a["leave"]):.3f} 平方毫米。变化最大的单对占全部绝对变化的 {a["largest"]:.2%}。正侧的接触报警抵消了连续净空估计带来的改善。分侧比较包含不同的车辆状态和控制响应，不能由此归因为转向机构。','',
           '![按侧别和布局分解的后人变速响应](T1050_ATTRIBUTION.png)','',
           '|分支|全体动作差 MSE 下降（平方毫米）|U 误放减少|A 误放减少|U 保留增加|A 保留增加|','|---|---:|---:|---:|---:|---:|']
    for k,z in zip(['H','C','F','合计'],[*parts,np.sum(parts,axis=0)]):
        lines.append('|'+k+'|'+f'{z[1]:.3f}|'+'|'.join(str(round(y)) for y in z[2:])+'|')
    lines+=['','历史分支让更多实际安全的动作通过，同时撤掉了此前挡住部分危险动作的拒绝。未来连续分支减少了两次误放，也丢了两次安全保留。分摊数值是净变化，不能替代逐例追踪。新增的 L41、L59、L63 均为未来段不足，L10 双碰后两臂的实测差为零，但更新模型外推出负净空。','',
            '## Manuscript addendum','',
            f'The lower and higher post-switch speed levels both represented acceleration in all 64 starts. The delayed update reduced paired mean squared error by {g["all"]["mean"]:.3f} mm² on average. The reductions were {g["positive"]["mean"]:.3f} and {g["negative"]["mean"]:.3f} mm² on the two mirror sides. In a post hoc decomposition, future non-contact clearance contributed {parts[2][0]:.3f} mm², shared history {parts[0][0]:.3f} mm² and the contact branch {parts[1][0]:.3f} mm². The decomposition compares fixed numerical outputs. It cannot identify a causal steering effect, establish performance under deceleration or certify safe control.','',
            '本项没有新增仿真、拟合或策略更新。两端与 T1049 一致。GPU 设备查询失败，CPU 矩阵和标量程序分别完成计算。独立进程均已退出。远端未核。']
    data='\n'.join(lines)+'\n'
    with tempfile.TemporaryDirectory(dir=R,prefix='t1050_mpl_') as temp:
        os.environ['MPLCONFIGDIR']=temp
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.4))
        fig.subplots_adjust(left=.09,right=.98,bottom=.18,top=.76,wspace=.27)
        fig.text(.09,.92,'Where the paired error changed',size=17,weight='bold',color='#173449')
        fig.text(.09,.845,'Reduction in squared error (mm²)    /    Positive values favour the updated window',color='#344e62')
        for j,(k,l,c) in enumerate([('positive','Positive side','#2c557e'),('negative','Negative side','#ec8245')]):
            ax.bar(np.arange(3)+(j-.5)*.36,g[k]['parts'],width=.36,label=l,color=c)
        ax.set(xticks=range(3),xticklabels=['History','Contact','Future'],ylabel='Mean contribution (mm²)',ylim=[-145,280])
        ax.legend(frameon=False,fontsize=8,loc='upper left',ncol=2)
        bx.bar(np.arange(1,9),a['layout'],color=['#217466' if x>=0 else '#b74834' for x in a['layout']])
        bx.set(xticks=range(1,9),xlabel='Independent layout',ylabel='Mean reduction (mm²)')
        for p in [ax,bx]:
            p.spines[['top','right']].set_visible(False);p.axhline(0,color='#476277',lw=.9);p.grid(axis='y',color='#e7eaed');p.set_axisbelow(True)
        buf=io.BytesIO();fig.savefig(buf,format='png',dpi=160);plt.close(fig)
    guard();out.mkdir()
    with report.open('x') as f:f.write(data)
    with pic.open('xb') as f:f.write(buf.getvalue())
    for link in re.findall(r'\]\(([^)]+)\)',data):assert (report.parent/link).is_file(),link
    fs=[Path(__file__).resolve(),report,pic,DEST/'LOCAL_READBACK.json']
    assert sum(x.stat().st_size for x in fs)+read(DEST/'LOCAL_READBACK.json')['bytes']<15*2**20
    t.receipt(fs,out/'LOCAL_READBACK.json')
    print(_sha(out/'LOCAL_READBACK.json'))

