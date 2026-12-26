"""Post-hoc display and visibility counts, with no changes to the paired records."""
import os,fcntl
from pathlib import Path
import numpy as np
import t915_pair as p
from t905_panel import fixed,receipt,check_receipt,read,write
out=fixed.RUNS/'t915_display'
def render():
    check_receipt(p.OUT/'LOCAL_READBACK.json')
    data=p.end('cold_archive')
    assert data['state'] in ('AUDIT_PASS','RECORDS_PASS_COMMANDS_FAIL') and data['measured']==8
    out.mkdir()
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(out/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,axs=plt.subplots(2,2,figsize=(10,11.8))
    fig.subplots_adjust(left=.060,right=.97,bottom=.078,top=.848,hspace=.27,wspace=.15)
    colors=['#00766d','#af510b']
    ink='#132e43'
    fig.text(.055,.942,'五人场景  /  同底盘配对轨迹',fontproperties=font,fontsize=21,color=ink)
    fig.text(.055,.908,'同一案例共用起点、目标和行人轨迹。灰线只画两车共同运行时段，交线不代表碰撞。',fontproperties=font,fontsize=11,color='#475f70')
    labels=['T895','DS-RNN 移植','起点','目标','碰撞','越界']
    keys=[Line2D([],[],color=colors[k],lw=2.5,ls=['-','--'][k]) for k in range(2)]
    for marker in ['o','*','X','s']:
        keys.append(Line2D([],[],ls='',marker=marker,markersize=10 if marker=='*' else 7,
                           color=ink,mfc='white' if marker=='o' else ink))
    fig.legend(keys,labels,prop=font,frameon=False,ncol=6,loc='center left',bbox_to_anchor=(.045,.883),columnspacing=2)
    names=dict(arrival='到达',collision='碰撞',timeout='超时',boundary='越界')
    infos={}
    for i,ax in enumerate(axs.flat):
        p.guard()
        a,b=[data['rows'][str(j)] for j in (i*2,i*2+1)]
        h=np.load(p.OUT/'motion'/f'{i}.npy')
        last=min(a['steps'],b['steps'])*.002*.12/.1
        for track in h[:int(last)+1,:,:2].transpose(1,0,2):
            ax.plot(*track.T,color='#b6c3cc',lw=1.2,zorder=1)
            ax.plot(*track[0],'o',ms=3,color='#95a6b2')
        for k,row in enumerate([a,b]):
            j=i*2+k
            folder=p.OUT/'measure'/f'slot{j}'/str(j)
            with np.load(folder/'trace.npz') as z:
                pos=np.vstack([z['poses'],z['last']]);goal=z['goal']
                ids=z['ids'];u=z['actions']
            ax.plot(*pos[:,:2].T,color=colors[k],lw=2.15,ls=['-','--'][k],zorder=3)
            outcome=row['outcome']
            if outcome!='arrival':
                ax.scatter(*pos[-1,:2],marker={'collision':'X','boundary':'s','timeout':'^'}[outcome],
                           s=92,color=colors[k],edgecolors='white',lw=.9,zorder=7,clip_on=False)
            info=dict(remaining_m=float(np.linalg.norm(pos[-1,:2]-goal)),initial_people=len(set(ids[0])-{-1}),
                      seen=len(set(ids.ravel())-{-1}))
            if row['contacts']:
                person=p.NAMES.index(row['contacts'][0])
                hits=np.flatnonzero((ids==person).any(axis=1))
                center=np.fromfile(folder/'physics.f64',dtype='<f8',offset=(row['steps']-1)*17*8)[7:].reshape(5,2)[person]
                ax.add_patch(Circle(center,h[0,person,4],facecolor=colors[k],alpha=.23,lw=0,zorder=2))
                info.update(person=person,detected_packets=len(hits),first_s=float(hits[0]*.2) if hits.size else None,
                            last_s=float(hits[-1]*.2) if hits.size else None,final_3s_count=int(np.sum(hits*.2>=row['seconds']-3)),
                            last_action=u[-1].tolist(),contact_s=row['seconds'])
            infos[str(j)]=info
        ax.scatter(*pos[0,:2],s=67,color='white',edgecolors=ink,lw=1.7,zorder=6)
        ax.scatter(*goal,s=145,color=ink,edgecolors='white',marker='*',lw=.7,zorder=6)
        ax.set_aspect('equal')
        ax.set(xlim=(-7.5,7.5),ylim=(-7.5,7.5),xticks=[-6,-3,0,3,6],yticks=[-6,-3,0,3,6])
        ax.tick_params(colors='#577083',labelsize=9,length=0,pad=5)
        ax.set_axisbelow(True);ax.grid(color='#eef2f4')
        for spine in ax.spines.values():spine.set_color('#bccbd2')
        ax.set_title(f"案例 {i}    T895 {names[a['outcome']]}   /   移植版{names[b['outcome']]}",fontproperties=font,fontsize=12,pad=10,color=ink)
    note='动作与终局已复核' if data['state']=='AUDIT_PASS' else '终局已核对，移植动作精确复算未通过'
    fig.text(.055,.027,'坐标单位为米。半透明圆表示碰撞时的行人，虚线为移植策略。'+note+'。',fontproperties=font,fontsize=10,color='#475f70')
    p.guard()
    path=out/'PAIRED.png'
    fig.savefig(path,dpi=155);plt.close(fig)
    write(out/'DETAILS.json',dict(source=data['state'],by_slot=infos,extra_physics=0))
    receipt([Path(__file__).resolve(),path,out/'DETAILS.json',p.OUT/'LOCAL_READBACK.json'],out/'LOCAL_READBACK.json')
if __name__=='__main__':
    p.guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        render()
