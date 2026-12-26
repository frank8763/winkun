"""Read-only trajectory and terminal comparisons on the same chassis."""
from pathlib import Path
import os,fcntl
import numpy as np
import t905_panel as t
from t905_panel import base,fixed,read,write,guard

src=fixed.RUNS/'t908_same_plant'
out=fixed.RUNS/'t908_evidence'
doc=base.DOC/'T908_SAME_PLANT_RESULTS.md'
rel='../../../runs/t817_direction_control'
def load(rec,key):
    path=fixed.ROOT/rec[key]
    with np.load(path) as z:
        phys=np.fromfile(path.with_name('physics.f64'),dtype='<f8').reshape(-1,9)
        assert len(phys)==z['counts'].sum() and not phys[:-1,3:7].any()
        assert np.array_equal(phys[-1,3:7],z['flags'])
        assert not bool(z['flags'][3]) and (np.abs(phys[:,:2])<=7.5).all()
        event='collision' if z['flags'][0] else 'arrival' if z['flags'][1] else 'timeout'
        assert event==rec['outcome' if key=='trace' else 'stage']
        if key=='trace':
            assert rec['saturation']==(np.abs(z['raw'])>1).sum(0).tolist()
            t.base.equal(z['raw'].clip(-1,1).astype('f4'),z['actions'])
        return phys,z['goal'].copy(),z['poses'][0,:2].copy()
def main():
    guard()
    t.check_receipt(src/'LOCAL_READBACK.json')
    d=read(src/'CHECKED_RESULTS.json')
    assert not doc.exists() and not out.exists()
    out.mkdir()
    os.environ['MPLCONFIGDIR']=str(out/'mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'text.color':'#173247','axes.unicode_minus':False,
                        'axes.edgecolor':'#c7d4da','xtick.color':'#556d79','ytick.color':'#556d79'})
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    fig.subplots_adjust(top=.80,bottom=.15,left=.085,right=.97,wspace=.19,hspace=.47)
    fig.text(.055,.924,'同一 Stage 底盘  /  三次共同碰撞与一次终局差异',size=18,weight='bold')
    fig.text(.055,.864,'前三幅按实测时间显示车体中心偏离原直线的幅度。末幅显示距目标的距离。叉号为碰撞，方块为超时，星号为到达。',size=10.5)
    colors=['#007d75','#b74c33']
    events=dict(collision='碰撞',arrival='到达',timeout='超时')
    rows=[]
    for i,r in enumerate(d['rows']):
        guard()
        a,goal,origin=load(r,'original')
        b,g,o=load(r,'trace')
        assert np.array_equal(g,goal) and np.array_equal(o,origin)
        n=min(len(a),len(b))
        base.equal(a[:n,7:],b[:n,7:])
        rows.append(dict(task=r['task'],stage_s=len(a)*.002,port_s=len(b)*.002,stage_event=r['stage'],port_event=r['outcome'],
                         stage_final_m=float(np.linalg.norm(a[-1,:2]-g)),port_final_m=float(np.linalg.norm(b[-1,:2]-g)),
                         stage_lateral_m=float(a[-1,1]-o[1]),port_lateral_m=float(b[-1,1]-o[1]),
                         saturated=r['saturation'][1],commands=r['decisions']))
        if i not in (0,4,6,7):continue
        ax=axs.flat[(0,4,6,7).index(i)]
        ax.set_title(f'A{i}   '+('正面对向' if i!=7 else '同向前车')+'    T895 '+events[r['stage']]+'   /   移植版'+events[r['outcome']],size=11.5)
        for j,(z,label) in enumerate(((a,r['stage']),(b,r['outcome']))):
            x=np.arange(1,len(z)+1)*.002
            y=100*np.abs(z[:,1]-o[1]) if i!=7 else np.linalg.norm(z[:,:2]-g,axis=1)
            ax.plot(x,y,color=colors[j],lw=2,ls='-' if j==0 else '--')
            ax.scatter(x[-1],y[-1],marker={'arrival':'*','collision':'x','timeout':'s'}[label],s=76,color=colors[j],zorder=5)
        ax.grid(alpha=.25)
        ax.set_xlabel('时间（秒）',size=9)
        ax.set_ylabel('横向偏移绝对值（厘米）' if i!=7 else '距目标（米）',size=9)
        ax.set_ylim(bottom=-.1)
    fig.legend(handles=[Line2D([0],[0],label=l,color=colors[j],ls='-' if j==0 else '--',lw=2) for j,l in enumerate(['Stage T895','SA-CADRL 的 Stage 移植版'])],loc='lower center',bbox_to_anchor=(.5,.025),ncol=2,frameon=False)
    fig.savefig(out/'PAIRED.png',dpi=145)
    plt.close(fig)
    assert d['counts']['stage']==dict(arrival=5,collision=3) and d['counts']['outcome']==dict(arrival=4,collision=3,timeout=1)
    assert [i for i,r in enumerate(rows) if r['port_event']!=r['stage_event']]==[7]
    assert [i for i,r in enumerate(rows) if r['port_event']=='collision']==[0,4,6]
    total=sum(r['commands'] for r in rows)
    sat=sum(r['saturated'] for r in rows)
    lines=['# T908 · 同一 Stage 底盘上的八项双车对照','',
           '**T895 为 5/8，SA-CADRL 的 Stage 移植版为 4/8。两边各 3 次碰撞。** 唯一终局差异来自 A7 同向前车，T895 在 58.040 秒到达，移植版到 106.668 秒时仍距目标 2.593 米。各 0 越界、0 缺测。这一例不足以证明算法领先。','',
           '两边使用相同车体、地图、重置、首包、起终点、对车、决策周期、物理步长、时限和接触规则。每条轨迹的共同时间前缀上，对车的实测位置逐步相同。作者移植版使用两车状态真值与作者原权重，T895 使用局部雷达和本体输入。速度、航向差映射到驱动和转向的转换仅适用于本次移植。','',
           '|预设|T895|用时（秒）|移植版|用时（秒）|移植版转向超限／命令数|','|---|---|---:|---|---:|---:|']
    for i,r in enumerate(rows):
        lines.append(f"|A{i}|{events[r['stage_event']]}|{r['stage_s']:.3f}|{events[r['port_event']]}|{r['port_s']:.3f}|{r['saturated']}/{r['commands']}|")
    lines+=['',f'![失败与差异]({rel}/t908_evidence/PAIRED.png)','',
        f'移植版 {sat:,}/{total:,} 条转向请求超出执行范围（{sat/total:.1%}），驱动请求均未超限。在作者自己的运动和观测模型中，SA-CADRL 为 8/8。更换底盘、时间与表示时，接口本身可能成为瓶颈。两次结果不能解释成同一模型在同等条件下退化的因果证明。','',
        '共同失败全部来自正面对向。A0、A4、A6 接触时 T895 横向位移绝对值依次约 2.3、3.7、3.0 厘米，移植版约 6.6、6.0、1.0 厘米。车辆都未在相遇前形成足够侧向分离。没有验证这些初态在当前运动约束下能否完成无接触绕行。应先做独立的可行性分析，避免将执行限制记作感知或学习失败。','',
        f"作者移植版新增 8 项、{d['physics']:,} 步，T895 复用 T899 原速 8 项。零训练。远端未读回。",'',
        f'[接口与预注册](T908_SAME_PLANT_PROTOCOL.md) · [原实现对照](T906_AUTHOR_RESULTS.md) · [逐项轨迹索引]({rel}/t908_same_plant/CHECKED_RESULTS.json) · [独审 1]({rel}/memory_weighted_fork/t908_same_plant_00/AUDIT.json) · [独审 2]({rel}/memory_weighted_fork/t908_same_plant_01/AUDIT.json) · [读回]({rel}/t908_same_plant/LOCAL_READBACK.json)']
    with doc.open('x') as f:f.write('\n'.join(lines)+'\n')
    write(out/'PAIRED.json',rows)
    t.receipt([Path(__file__).resolve(),doc,src/'LOCAL_READBACK.json',src/'CHECKED_RESULTS.json',out/'PAIRED.json',out/'PAIRED.png'],out/'LOCAL_READBACK.json')
if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
