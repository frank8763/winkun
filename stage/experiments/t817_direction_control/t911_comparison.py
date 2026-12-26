"""Post-hoc display and intersection timing, no model loads or action selection."""
from pathlib import Path
import fcntl, os
import numpy as np
from t905_panel import fixed, base, read, write, guard, receipt, check_receipt
r=fixed.RUNS
out=r/'t911_evidence'
with (r/'.stage_writer.lock').open('rb') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guard()
    parts=('t906_author','t911_rvo','t908_same_plant','t911_port','t899_mit_report')
    inputs=[r/p/'LOCAL_READBACK.json' for p in parts]
    for source in inputs: check_receipt(source)
    a,b,c,d,e=[{j['task']:j for j in read(r/p/'CHECKED_RESULTS.json')['rows']} for p in parts]
    design=base.DOC/'T899_MIT_DESIGN.json'
    cards=read(design)['cards']
    cases=[f'A{i}_source' for i in range(8)]
    assert all(set(q)==set(cases) for q in [a,b,c,d])
    assert all(c[k]['stage']==d[k]['stage']==e[k]['outcome'] and d[k]['author']==b[k]['author'] and c[k]['author']==a[k]['author'] for k in cases)
    matrix=[[q[k][key] for k in cases] for q,key in [(a,'author'),(b,'author'),(c,'outcome'),(d,'outcome'),(e,'outcome')]]
    matrix.append([e[k.replace('source','scaled')]['outcome'] for k in cases])
    # All four pairs of crossing paths intersect at their midpoints.
    timing={}
    for i in (1,2,3,5):
        actions=[]
        for mode in ('source','scaled'):
            tag=f'A{i}_{mode}'
            card=cards[tag]
            u,v=np.array(card['original'])[:,:4].reshape(2,2,2)
            assert np.allclose(u.sum(0),0) and np.allclose(v.sum(0),0) and abs(np.linalg.det([u[0],v[0]]))>1.e-6
            trace=fixed.ROOT/e[tag]['trace']
            with np.load(trace) as f: actions.append(f['actions'][0])
            p=np.fromfile(trace.with_name('physics.f64'),'<f8').reshape(-1,9)
            assert len(p)==e[tag]['steps']
            tc=np.linalg.norm(v[0])/card['motion']['speed']
            step=min(len(p),round(tc*500))
            ego,other=p[step-1,:2],p[step-1,7:]
            np.testing.assert_allclose(other,v[0]*(1-step*.002/tc),atol=1.e-9)
            timing[tag]=dict(outcome=e[tag]['outcome'],end_s=len(p)*.002,other_scheduled_cross_s=float(tc),
                             observed_at_s=step*.002,pre_cross_end=len(p)*.002<float(tc),
                             ego_to_intersection_m=float(np.linalg.norm(ego)),other_to_intersection_m=float(np.linalg.norm(other)))
        np.testing.assert_array_equal(*actions)
    guard()
    out.mkdir()
    write(out/'CROSSINGS.json',dict(post_hoc=True,rows=timing,ordered_rows=parts+('T895_scaled',),outcomes=matrix))
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(out/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import FancyBboxPatch
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,ax=plt.subplots(figsize=(10.3,5.15))
    fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.02)
    ax.set(xlim=(-3.6,8.1),ylim=(-1.2,7.65))
    ax.axis('off')
    def note(x,y,s,size=11,color='#20384c',ha='left'):
        ax.text(x,y,s,fontproperties=font,fontsize=size,color=color,ha=ha,va='center')
    note(-3.42,7.18,'三种方法都在 Stage 底盘的三个对向任务中碰撞',17)
    for x,t in [(1.5,'正面对向'),(5,'交叉穿越'),(7.5,'同向')]:note(x,6.46,t,11,'#496574','center')
    order=[0,4,6,1,2,3,5,7]
    for x,i in enumerate(order): note(x+.5,5.95,f'A{i}',10,'#496574','center')
    names=['MIT   ·   SA-CADRL','MIT   ·   ORCA','Stage   ·   SA-CADRL 移植','Stage   ·   ORCA 移植','Stage   ·   本车 T895','Stage   ·   T895 缩放对车速度']
    for name,row,y in zip(names,matrix,[5.28,4.50,3.47,2.69,1.91,.89]):
        note(-3.42,y,name)
        for x,i in enumerate(order):
            title,fg,bg={'arrival':('到达','#096353','#d7f1e8'),'collision':('碰撞','#a73021','#fce3dc'),'timeout':('超时','#825413','#fcecc7')}[row[i]]
            ax.add_patch(FancyBboxPatch((x+.04,y-.315),.92,.63,boxstyle='round,pad=0,rounding_size=.07',facecolor=bg,linewidth=0))
            note(x+.5,y,title,10,fg,'center')
    note(-3.42,-.01,'每格 1 次。前两行使用 MIT 原接口，中间三行使用同一 Stage 底盘和对车，末行只改变对车速度。',10,'#486175')
    note(-3.42,-.60,'移植版读取两车状态，本车使用局部感知。各组均无缺测。跨平台成绩不能直接排名。',10,'#486175')
    guard()
    fig.savefig(out/'COMPARISON.png',dpi=145)
    receipt([Path(__file__).resolve(),*inputs,design,out/'COMPARISON.png',out/'CROSSINGS.json'],out/'LOCAL_READBACK.json')
