"""Post-hoc comparisons, no physics and no learned outputs."""
from pathlib import Path
import numpy as np
import t919_crowd as c
from t905_panel import fixed,read,write,check_receipt,receipt,leases
import fcntl,os
from collections import Counter
root=fixed.RUNS/'t919_evidence'
old=c.p.OUT
new=c.OUT
def draw():
    c.guard()
    for d in [old,new,c.panel,c.l.OUT,c.l.y.OUT]:check_receipt(d/'LOCAL_READBACK.json')
    assert c.end('audit')['state']=='AUDIT_PASS'
    root.mkdir()
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    pair=[old/'measure/slot4/4',new/'measure/slot2/2']
    a,b=[np.fromfile(d/'physics.f64','<f8').reshape(-1,17) for d in pair]
    with np.load(pair[0]/'trace.npz') as f:z0=dict(f)
    with np.load(pair[1]/'trace.npz') as f:z=dict(f)
    h=np.load(old/'motion/2.npy');risk=np.load(new/'audit/risk2.npy')
    assert np.array_equal(a[:,7:],b[:len(a),7:])
    idx=int(np.flatnonzero(np.any(z0['actions']!=z['actions'][:len(z0['actions'])],1))[0])
    first=int(np.flatnonzero((a[:,:3]!=b[:len(a),:3]).any(axis=1))[0])+1
    last=int(np.flatnonzero((z['ids']==3).any(1))[-1])
    obs=[]
    for t in (46.8,47.2,47.4,49.,50.,56.74,59.088):
        v=b[round(t*500)-1];y=v[2]
        p=(v[7:].reshape(5,2)-v[:2])@np.array([[np.cos(y),-np.sin(y)],[np.sin(y),np.cos(y)]])
        obs.append(dict(seconds=t,relative_body=p[3:].tolist(),distances=np.linalg.norm(p[3:],axis=1).tolist(),
             bearing_deg=np.degrees(np.arctan2(p[3:,1],p[3:,0]-.48)).tolist()))
    saved=dict(first_action_s=idx*.2,first_pose_s=first*.002,last_3_s=last*.2,
        old_action=z0['actions'][idx].tolist(),new_action=z['actions'][idx].tolist(),people=[3,4],snapshots=obs,
        max_motion_m_after_50=float(np.linalg.norm(b[24999:,:2]-b[24999,:2],axis=1).max()),same_physics=[])
    for j in range(4):
        if fixed.sha(old/f'measure/slot{j*2}/{j*2}/physics.f64')==fixed.sha(new/f'measure/slot{j}/{j}/physics.f64'):saved['same_physics'].append(j)
    summary={}
    for k,v in read(c.panel/'audit/RESULT.json')['rows'].items():
        with np.load(next((c.panel/'measure').glob('slot*/'+k+'/trace.npz'))) as f:rr=f['risk']
        ref=read(c.OLD if hasattr(c,'OLD') else c.side.OUT/'CHECKED_RESULTS.json')['table'][v['task']][v['environment']]['new']
        summary[k]=dict(peak=float(rr.max()),above_half=int((rr>.5).sum()),seconds_delta=(v['steps']-ref['steps'])*.002)
    c.guard()
    write(root/'COMPARISON.json',dict(case2=saved,panel=summary))
    blue='#215b9f';green='#057568';red='#bb422c';ink='#142d43';muted='#496477';gold='#9a5a09'
    fig=plt.figure(figsize=(12.2,7.45))
    fig.text(.052,.923,'五人案例 2   |   停车后，后方行人继续接近',fontsize=21,fontproperties=font,color=ink)
    fig.text(.052,.865,'同一行人时钟、同一底盘。原策略在目标附近接触 4 号，新策略停车后接触 3 号。',fontsize=12,fontproperties=font,color=muted)
    ax=fig.add_axes([.068,.185,.4,.585]);u=fig.add_axes([.572,.55,.385,.21]);v=fig.add_axes([.572,.185,.385,.238])
    def label(ax,x,y,t,color=ink,size=10,**kw):
        ax.text(x,y,t,fontproperties=font,color=color,fontsize=size,**kw)
    for g in (ax,u,v):
        g.set_axisbelow(True);g.grid(True,color='#e3ebee',lw=.8)
        g.tick_params(length=0,pad=5,colors=muted,labelsize=9)
        for sp in g.spines.values():sp.set_color('#c8d5db')
    for g,txt in [(ax,'相遇位置  ·  米'),(u,'车心到目标的距离  ·  米'),(v,'新策略下，车心到行人中心的距离  ·  米')]:
        g.set_title(txt,loc='left',pad=12,fontproperties=font,fontsize=12,color=ink)
    ax.set_aspect('equal',adjustable='datalim')
    ax.set_xlim(-1.2,2.3);ax.set_ylim(-1.7,1.6)
    for arr,color,ls,lbl in [(a,blue,'--','T895'),(b,green,'-','T917')]:
        sl=slice(19999,None,30)
        ax.plot(*arr[sl,:2].T,ls=ls,color=color,lw=2.6,zorder=3)
        ax.scatter(*arr[-1,:2],marker='X',color=color,s=102,zorder=6,edgecolor='white')
        u.plot((np.arange(len(arr))[sl]+1)*.002,np.linalg.norm(arr[sl,:2]-z['goal'],axis=1),ls=ls,lw=2.4,color=color,label=lbl)
        u.scatter(len(arr)*.002,np.linalg.norm(arr[-1,:2]-z['goal']),marker='X',color=color,s=72,zorder=5)
    for person,color,stop in [(3,red,len(b)),(4,gold,len(a))]:
        xy=b[:,7+2*person:9+2*person]
        ax.plot(*xy[19999:stop:25].T,color=color,lw=1.8,alpha=.92)
        ax.annotate('',xy=xy[stop-1],xytext=xy[stop-1500],arrowprops=dict(arrowstyle='->',color=color,lw=2))
        ax.add_patch(Circle(xy[stop-1],h[0,person,4],facecolor=color,alpha=.15,edgecolor=color))
        ax.scatter(*xy[stop-1],color=color,s=18)
        label(ax,*xy[stop-1],f'  {person} 号',color,11,va='bottom')
        v.plot((np.arange(len(b))[sl]+1)*.002,np.linalg.norm(xy[sl]-b[sl,:2],axis=1),color=color,lw=2.25)
    ax.scatter(*z['goal'],marker='*',color=ink,s=145,zorder=6)
    label(ax,*z['goal']+[-.12,-.04],'目标',ink,10,ha='right',va='top')
    label(ax,*a[-1,:2]+[-.11,.015],'T895',blue,10,ha='right')
    label(ax,*b[-1,:2]+[-.13,.045],'T917',green,10,ha='right')
    u.legend(frameon=False,loc='upper right',ncols=2,fontsize=9)
    for g in (u,v):
        g.set_xlim(40,60);g.set_xticks([40,44,48,52,56,60])
    u.set_ylim(0,2.9);u.axvline(46.8,lw=1,ls=':',color=muted)
    label(u,46.5,.38,'46.8 秒开始减速',green,9,ha='center')
    v.set_ylim(.5,4.1);v.axvspan(47.2,60,color='#f5e8e2',alpha=.5)
    label(v,48.2,3.43,'47.2 秒后雷达未再命中 3 号',red,9)
    label(v,54.9,2.20,'4 号',gold,10)
    label(v,53.2,.67,'3 号',red,10)
    v.set_xlabel('仿真时间（秒）',fontproperties=font,fontsize=10,color=muted)
    fig.text(.052,.050,'左图从第 40 秒开始，圆为各自接触时的行人范围，叉号为车心。右图的中心距不等于车身净距。',fontproperties=font,fontsize=10,color=muted)
    c.guard()
    path=root/'CASE2.png';fig.savefig(path,dpi=145);plt.close(fig)
    receipt([Path(__file__).resolve(),path,root/'COMPARISON.json',*[d/'LOCAL_READBACK.json' for d in (old,new,c.panel,c.l.OUT,c.l.y.OUT)]],root/'LOCAL_READBACK.json')
    print(saved['first_pose_s'],saved['same_physics'])
if __name__=='__main__':
    c.guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB);draw()
