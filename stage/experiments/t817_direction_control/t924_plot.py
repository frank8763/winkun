"""Post-audit visualization, no new trials or fitting."""
from t924_joint import *
root=fixed.RUNS/'t924_plot'
def draw():
    guard()
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    result=end('audit');assert result['state']=='AUDIT_PASS'
    root.mkdir()
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    ink='#163149';grey='#4b6375';green='#00765e';blue='#265ea4';red='#b34426'
    fig=plt.figure(figsize=(11.6,6.6))
    def title(x,y,v,size=12,color=ink):
        fig.text(x,y,v,fontproperties=font,fontsize=size,color=color)
    title(.042,.92,'双行人留出测试   |   记忆和配对约束各带来什么？',20)
    title(.042,.861,'同一车辆与行人时钟。每组 8 项，含 4 次后人逼近、4 次后人离开。',11,grey)
    names=['T917','A','B','C','D']; labels=['原 T917','A   当前运动','B   加记忆','C   加配对约束','D   两者兼有']
    left=fig.add_axes([.177,.25,.262,.498])
    for j,key in enumerate(names):
        y=4-j
        seq=result['test'][key]
        for x,verdict in enumerate(seq):
            left.scatter(x,y,marker='s',s=330,color={'arrival':green,'collision':red,'timeout':grey,'boundary':ink}[verdict])
        left.text(7.85,y,str(seq.count('arrival'))+'/8',ha='left',va='center',color=ink,weight='bold')
    left.set_ylim(-.6,4.62);left.set_xlim(-.5,9.3);left.set_xticks([.5,2.5,4.5,6.5],['C0','C1','E0','E1'])
    left.set_yticks([4,3,2,1,0],labels,fontproperties=font);left.spines[:].set_visible(False);left.tick_params(length=0,pad=8,colors=ink)
    title(.043,.784,'各组到达情况',13)
    title(.043,.144,'每对左为逼近，右为离开。绿色到达，红色碰撞。',10,grey)
    ax=fig.add_axes([.54,.25,.423,.49])
    title(.536,.784,'C0 逼近   |   沿初始方向的前进距离',13)
    for key,col,label,ls in [('T917',red,'T917','-'),('A',blue,'A','--'),('D',green,'D','-')]:
        j=8*names.index(key)
        ep=OUT/'test'/f'slot{j%8}'/str(j//8)
        row=read(ep/'DONE.json')
        assert row['key']=='c0in' and row['arm']==key
        a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        pos=a[:,0]-read(AUTH)['cards'][row['key']]['pose'][0]
        ts=(np.arange(len(a))+1)*.002
        ax.plot(ts,pos,lw=2.3,color=col,label=label,ls=ls)
        ax.scatter(ts[-1],pos[-1],marker='o' if row['outcome']=='arrival' else 'X',s=65,color=col,zorder=4)
    ax.set_xlabel('仿真时间（秒）',fontproperties=font);ax.set_ylabel('前进距离（米）',fontproperties=font)
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.17);ax.legend(frameon=False)
    title(.535,.144,'圆点表示到达，叉号表示接触。曲线为实际闭环记录。',10,grey)
    title(.044,.048,'C、E 为两种新几何，0、1 为左右镜像。只比较预定的第二轮末参数，未按测试结果挑选模型。',10,grey)
    guard();fig.savefig(root/'JOINT.png',dpi=145)
    t.receipt([Path(__file__),OUT/'audit/RESULT.json',root/'JOINT.png'],root/'LOCAL_READBACK.json')
if __name__=='__main__':
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);draw()
