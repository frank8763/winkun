"""Post-hoc label coverage check using actual heading ONLY for scoring."""
from t928_review import *
from types import SimpleNamespace
dest=fixed.RUNS/'t928_alignment'
def diagnose():
    weights=list(map(np.asarray,end('fit')['weights']))
    errors=[];unmatched=0;tracks=0;short=0;cases=[]
    for j in range(8):
        ep=OUT/'test'/f'slot{j}'/'0'
        with np.load(ep/'trace.npz') as z:
            a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
            q=SimpleNamespace(sensor=l.policy.Risk());hist=f.History()
            for i,x in enumerate(z['states']):
                guard();q.packet=x;q.sensor(x)
                for pos,rel,vec,mat in hist.read(q):
                    tracks+=1
                    if 100*i+3000>len(a):short+=1;continue
                    px,py,yaw=z['poses'][i]
                    rot=np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])
                    center=a[i*100-1,7:13].reshape(3,2)
                    dist=np.linalg.norm(center-([px,py]+rel@rot),axis=1)
                    k=int(np.argmin(dist))
                    if dist[k]>.015:unmatched+=1;continue
                    target=(a[i*100+np.array([999,1999,2999]),7+2*k:9+2*k]-center[k])@rot.T
                    nn=forward(vec,weights)[-1].reshape(3,2)
                    old=np.linalg.norm(center[k]-z['goal']-pos)<=.015
                    errors.append([np.linalg.norm(target-p,axis=1) for p in [0,.2*vec[:2]*f.H[:,None],nn]])
                    cases.append(bool(old))
    e=np.asarray(errors);mask=np.asarray(cases)
    def calc(b):
        return dict(n=len(b),mean_m={k:v.tolist() for k,v in zip(ARMS,b.mean(0))})
    return dict(total=tracks,short=short,unmatched=unmatched,all=calc(e),passed_old_match=calc(e[mask]),extra=calc(e[~mask]))
def draw():
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(dest/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    ink='#17334a';gray='#4a6274';green='#00765e';blue='#265ea4';red='#b34426'
    fig=plt.figure(figsize=(12.2,6.2))
    def txt(x,y,v,z=11,c=ink):fig.text(x,y,v,fontproperties=font,fontsize=z,color=c)
    txt(.045,.912,'斜穿两例    |    原策略碰撞前，预测组多向前走了多远？',19)
    txt(.046,.852,'横轴为仿真时间，纵轴为沿初始朝向的位移。阴影标出 14 秒至原策略碰撞时刻，叉号为碰撞，圆点为到达。',11,gray)
    table={}
    for side,j in enumerate([3,7]):
        ax=fig.add_axes([.083+.484*side,.253,.388,.458]);vals=[]
        for i,(arm,name,color,ls) in enumerate(zip(['D',*ARMS],['原策略','当前位置','匀速外推','神经预测'],[red,gray,green,blue],['-','--',':','-'])):
            ep=OUT/'test'/f'slot{j}'/str(i)
            row=read(ep/'DONE.json');assert row['arm']==arm and row['key'].endswith('slant')
            a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
            s=a[:,0]-read(AUTH)['cards'][row['key']]['pose'][0]
            tm=.002*np.arange(1,len(a)+1);vals.append(float(s[6999]))
            if i==0:ax.axvspan(14,tm[-1],color=red,alpha=.16)
            ax.plot(tm,s,color=color,label=name,ls=ls,lw=[2.1,1.9,3.5,1.45][i])
            ax.scatter(tm[-1],s[-1],color=color,marker='X' if row['contacts'] else 'o',s=65,zorder=4)
        txt(.084+.484*side,.754,['左侧斜穿','右侧斜穿'][side]+'    14 秒时神经预测组多前进 %.1f 厘米'%((vals[3]-vals[0])*100),12)
        table[row['key']]=vals
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.16)
        ax.set_xlim(0,30);ax.set_ylim(0,2.85);ax.set_xlabel('时间（秒）',fontproperties=font)
        ax.set_ylabel('前进距离（米）',fontproperties=font)
        if side==0:fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.068),ncol=4,prop=font,frameon=False)
    txt(.046,.031,'两种预测策略的轨迹接近，部分曲线重叠。位移差来自实测闭环，不能据此拆分驱动与转向各自的因果贡献。',10,gray)
    fig.savefig(dest/'SLANT.png',dpi=145)
    return table
if __name__=='__main__':
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        t.check_receipt(OUT/'LOCAL_READBACK.json');t.check_receipt(root/'LOCAL_READBACK.json')
        result=diagnose();dest.mkdir();result['progress_14s']=draw()
        write(dest/'METRICS.json',result)
        t.receipt([Path(__file__),root/'LOCAL_READBACK.json',dest/'METRICS.json',dest/'SLANT.png'],dest/'LOCAL_READBACK.json')
