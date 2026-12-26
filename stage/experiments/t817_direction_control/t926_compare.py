"""Descriptive comparison on pre-specified case 2, after formal cold audit only."""
from t926_crowd import *
root=fixed.RUNS/'t926_compare'
def compare():
    guard()
    old=fixed.RUNS/'t919_crowd'
    for folder in (OUT,old,p.OUT):t.check_receipt(folder/'LOCAL_READBACK.json')
    assert end('audit')['state']=='AUDIT_PASS'
    root.mkdir()
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,axs=plt.subplots(2,2,figsize=(12,7))
    fig.subplots_adjust(left=.086,bottom=.125,top=.795,right=.962,hspace=.43,wspace=.22)
    ink='#163149';grey='#4b6375';green='#00765e';red='#b34426'
    def note(x,y,v,size=12,col=ink):
        fig.text(x,y,v,fontproperties=font,fontsize=size,color=col)
    note(.048,.916,'五人回放   |   案例 2 的驱动变化与相遇距离',19)
    note(.048,.854,'沿用同一行人时钟。车心距离未扣除车体和行人半径，接触按物理引擎记录。',11,grey)
    fs=np.load(OUT/'audit/features2.npy')
    stat={};arr=[];cmds=[]
    for folder,label,col,ls in [(old,'T917',red,'--'),(OUT,'T924 D',green,'-')]:
        ep=folder/'measure/slot2/2'
        z=np.load(ep/'trace.npz');a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
        n=len(a);ts=np.arange(1,n+1)*.002;tt=np.arange(len(z['actions']))*.2
        arr.append(a);cmds.append(z['actions'])
        axs[0,0].plot(tt,z['actions'][:,0],ls,color=col,label=label,lw=1.9)
        axs[0,1].plot(ts,np.linalg.norm(a[:,:2]-z['goal'],axis=1),ls,color=col,label=label,lw=1.9)
        row=read(ep/'DONE.json')
        record=dict(contact=row['contacts'],outcome=row['outcome'],end_time=n*.002,end_distance=float(np.linalg.norm(a[-1,:2]-z['goal'])))
        for index,j in enumerate((3,4)):
            gap=np.linalg.norm(a[:,7+2*j:9+2*j]-a[:,:2],axis=1)
            axs[1,index].plot(ts,gap,ls,color=col,label=label,lw=1.9)
            hits=tt[(z['ids']==j).any(1)]
            record[str(j)]=dict(min_center=float(gap.min()),last_seen=float(hits[-1]) if len(hits) else None,terminal=float(gap[-1]))
        stat[label]=record
    for pair,k,dt in [(cmds,'first_action',.2),(arr,'first_pose',.002)]:
        m=min(map(len,pair));idx=np.flatnonzero((pair[0][:m,:3]!=pair[1][:m,:3]).any(1))
        stat[k]=float((idx[0]+int(k=='first_pose'))*dt) if len(idx) else None
    m=min(map(len,arr));assert np.array_equal(arr[0][:m,7:],arr[1][:m,7:])
    for key,mask in [('active',fs[:,0]>0),('memory',(fs[:,0]>0)&(fs[:,2]>0))]:
        ix=np.flatnonzero(mask);stat[key]=[int(len(ix)),float(ix[0]/5),float(ix[-1]/5)] if len(ix) else [0,None,None]
    for j,ax in enumerate(axs.ravel()):
        ax.set_title(['驱动指令','距目标（米）','距 3 号行人中心（米）','距 4 号行人中心（米）'][j],fontproperties=font,fontsize=12,color=ink)
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.17)
        ax.set_xlim(40,max(len(v) for v in arr)/500+.4)
        if j>=2:ax.set_xlabel('仿真时间（秒）',fontproperties=font)
    axs[0,0].legend(frameon=False,loc='best')
    note(.05,.025,'曲线从第 40 秒起展示，终止于各自的接触、到达或时限。相同区间曲线重叠。',10,grey)
    guard();fig.savefig(root/'CASE2.png',dpi=135)
    write(root/'COMPARE.json',stat);print(stat)
    t.receipt([Path(__file__),OUT/'audit/RESULT.json',root/'CASE2.png',root/'COMPARE.json'],root/'LOCAL_READBACK.json')
if __name__=='__main__':
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);compare()
