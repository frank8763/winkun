"""Read-only, reproducible cross-paper figures and audit of five-person case 2."""
from t937_mit import *
root=fixed.RUNS/'t937_report'
def inspect():
    result={}
    for name in ['t930_crowd','t933_crowd','t936_crowd']:
        guard();ep=fixed.RUNS/name/'measure/slot2/2'
        t.check_receipt(ep.parents[2]/'LOCAL_READBACK.json')
        rec=read(ep/'DONE.json')
        with np.load(ep/'trace.npz') as z:
            a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
            assert rec['steps']==len(a)
            idx=np.arange(265,len(z['actions']))
            dist=np.linalg.norm(a[:,7:].reshape(-1,5,2)-a[:,None,:2],axis=2)
            displacement=np.linalg.norm(a[26499:,:2]-a[26499,:2],axis=1) if len(a)>=26500 else np.array([0.])
            item=dict(time=rec['seconds'],outcome=rec['outcome'],contacts=rec['contacts'],min_center=dist.min(0).tolist(),after53=len(idx),brake=int((z['actions'][idx,0]==-1).sum()),positive=int((z['actions'][idx,0]>0).sum()),max_displacement=float(displacement.max()),last_second=float(np.linalg.norm(a[-1,:2]-a[-501,:2])),final_goal_m=float(np.linalg.norm(a[-1,:2]-z['goal'])))
            if rec['contacts']:
                who=int(rec['contacts'][0].split('_')[-1])
                item.update(seen_after53=int((z['ids'][idx]==who).any(1).sum()),hits_final=int((z['ids'][-1]==who).sum()))
            if name=='t936_crowd':
                import t922_memory as memory
                track=memory.Rear()
                saved=np.array([track(x) for x in z['states']])
                item['last_rear_signal_s']=float(np.flatnonzero(saved[:,0]>0)[-1]*.2)
                item['last_hit3_s']=float(np.flatnonzero((z['ids']==3).any(1))[-1]*.2)
                item['brake_since_s']=float((np.flatnonzero(z['actions'][:,0]!=-1.)[-1]+1)*.2)
                assert np.all(z['actions'][248:,0]==-1.) and not (z['ids'][237:]==3).any()
            result[name]=item
    for name,stored in result.items():
        guard()
        ep=fixed.RUNS/name/'measure/slot2/2'
        a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        for j in range(5):
            guard()
            assert abs(min(math.dist(row[:2],row[7+2*j:9+2*j]) for row in a)-stored['min_center'][j])<1.e-10
        assert abs(max(math.dist(row[:2],a[26499,:2]) for row in a[26499:])-stored['max_displacement'])<1.e-10
    return result
def plot():
    t.check_receipt(OUT/'LOCAL_READBACK.json');data=end('audit')
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    ink='#153348';gray='#4c6474';green='#08785e';red='#bb4928';blue='#2c609e'
    fig=plt.figure(figsize=(12,7.1))
    def note(x,y,v,z=11,c=ink):fig.text(x,y,v,fontproperties=font,fontsize=z,color=c)
    note(.04,.924,'MIT 双车固定任务    |    哪些相遇方式仍会碰撞？',19)
    note(.04,.865,'每行均为同样的 8 个起终点。原速与缩速分列，作者原接口的底盘和控制约束与 Stage 不同。',11,gray)
    ax=fig.add_axes([.265,.209,.677,.588])
    groups=[('SA-CADRL  原接口',1,'source'),('ORCA  原接口',3,'source'),('SA-CADRL  同底盘',2,'source'),('ORCA  同底盘',4,'source'),('T895  同底盘',0,'source'),('T934  同底盘',None,'source'),('T895  缩速',0,'scaled'),('T934  缩速',None,'scaled')]
    yy=[8,7,5.65,4.65,3.65,2.65,1.3,.3]
    for y0,(lbl,idx,speed) in zip(yy,groups):
        wins=0
        for i in range(8):
            row=data['rows'][f'A{i}_{speed}']
            val=row['new'] if idx is None else row['old'][baseline[idx]]
            wins+=val=='arrival'
            col,text={'arrival':(green,'达'),'collision':(red,'撞'),'timeout':(gray,'超时'),'boundary':(ink,'越界')}[val]
            ax.text(i,y0,text,ha='center',va='center',color='white',fontproperties=font,fontsize=10,
                bbox=dict(boxstyle='round,pad=.42',facecolor=col,edgecolor='none'))
        ax.text(7.85,y0,str(wins)+'/8',ha='left',va='center',weight='bold',color=ink,fontsize=12)
    ax.set_xticks(range(8),['A0 对向','A1 交叉','A2 交叉','A3 交叉','A4 对向','A5 交叉','A6 对向','A7 同向'],fontproperties=font)
    ax.set_xlim(-.5,8.6);ax.set_ylim(-.3,8.65);ax.set_yticks(yy,[g[0] for g in groups],fontproperties=font)
    ax.tick_params(length=0,pad=10,colors=ink);ax.spines[:].set_visible(False)
    for h in [6.32,1.98]:ax.axhline(h,color=gray,alpha=.24)
    note(.045,.099,'绿色为到达，红色为碰撞，灰色为超时。原接口与移植成绩来自已封存独审，新增运行只有 T934 的原速及缩速。',10,gray)
    note(.045,.045,'论文仓库的固定小样本。行人或对车输入、动作接口及速度范围有所不同，不据此判定普遍优劣。',10,gray)
    fig.savefig(root/'MIT.png',dpi=145);plt.close(fig)
    fig=plt.figure(figsize=(12,6.5))
    note(.043,.915,'五人案例 2    |    三种策略均碰撞，接触对象发生变化',19)
    note(.043,.852,'三条轨迹使用完全相同的行人时钟。终点标记为真实终局，中心距未扣车身和行人半径。',11,gray)
    axs=[fig.add_axes([.075+.312*i,.25,.264,.46]) for i in range(3)]
    for name,lbl,color,ls in [('t930_crowd','T928',gray,'--'),('t933_crowd','T931',red,'-.'),('t936_crowd','T934',blue,'-')]:
        ep=fixed.RUNS/name/'measure/slot2/2'
        a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        z=np.load(ep/'trace.npz');t0=np.arange(1,len(a)+1)*.002
        for i,ax in enumerate(axs):
            if not i:x=np.arange(len(z['actions']))*.2;y0=z['actions'][:,0]
            else:
                k=13 if i==1 else 15;x=t0;y0=np.linalg.norm(a[:,k:k+2]-a[:,:2],axis=1)
            ax.plot(x,y0,color=color,ls=ls,lw=2,label=lbl)
            ax.scatter(x[-1],y0[-1],s=55,marker='X' if a[-1,3] else 'o',c=color,zorder=5)
        z.close()
    end_time=max(read(fixed.RUNS/n/'measure/slot2/2/DONE.json')['seconds'] for n in ['t930_crowd','t933_crowd','t936_crowd'])
    for i,ax in enumerate(axs):
        ax.set_title(['驱动指令','距 3 号中心（米）','距 4 号中心（米）'][i],fontproperties=font,pad=12)
        ax.set_xlim(44,end_time+1);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False);ax.set_xlabel('仿真时间（秒）',fontproperties=font)
        if i:ax.set_ylim(0,3.5)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.067))
    note(.045,.04,'T928 首次预测，T931 每 0.2 秒更新，T934 增加动作评价训练。叉号表示碰撞。不同轨迹在各自终局停止。',10,gray)
    fig.savefig(root/'CROWD.png',dpi=145)
if __name__=='__main__':
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=inspect();root.mkdir();write(root/'CASE2.json',result);plot()
        t.receipt([Path(__file__),OUT/'LOCAL_READBACK.json',root/'CASE2.json',root/'MIT.png',root/'CROWD.png'],root/'LOCAL_READBACK.json')
