"""Display only. Use the six signed traces after completion of the independent audit."""
import fcntl,os
from pathlib import Path
import t910_direct as d
import numpy as np
from t905_panel import fixed,leases,read
root=fixed.RUNS/'t910_display'
with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert os.sched_getaffinity(0)=={14} and 14 in leases.resource_sample()[0]
    d.t.check_receipt(d.OUT/'LOCAL_READBACK.json')
    results=d.endcheck('audit')
    assert results['state']=='AUDIT_PASS'
    root.mkdir()
    os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'cache'))
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.45),sharey=True)
    fig.subplots_adjust(left=.09,right=.97,bottom=.19,top=.75,wspace=.11)
    fig.text(.045,.90,'持续转向比直行多横移了多少？',fontproperties=font,fontsize=17,color='#142d43')
    fig.text(.045,.824,'训练空场  ·  同起点、同驱动命令  ·  实线为转向 +1，虚线为转向 −1  ·  标记为 1、3、5 秒',fontproperties=font,fontsize=10,color='#395066')
    for idx,ax in enumerate(axes):
        sign=1-2*idx
        def y(i):
            return np.r_[0., np.fromfile(d.OUT/'measure'/str(i)/'physics.f64','<f8').reshape(-1,9)[:,1]]*100*sign
        ax.set_xlim(0,5.78)
        ax.set_ylim(-13,13)
        ax.set_xticks(range(6))
        ax.set_yticks([-10,-5,0,5,10])
        ax.grid(axis='y',color='#e0e8ef')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,colors='#395066')
        ax.set_xlabel('起步时间（秒）',fontproperties=font,labelpad=8)
        ax.set_title(['A  朝东','B  朝西'][idx],fontproperties=font,fontsize=11,loc='left',color='#142d43')
        ax.axhline(0,color='#8797a2',lw=1)
        for off,color,ls in [(2,'#00796e','-'),(1,'#b45226','--')]:
            j=idx*3+off
            delta=y(j)-y(idx*3)
            np.testing.assert_allclose(delta[[500,1500,2500]],np.array(results['rows'][str(j)]['relative_y'])*100,atol=1e-10)
            ax.plot(np.arange(2501)/500,delta,ls=ls,lw=2.2,color=color)
            for n in [500,1500,2500]:
                ax.scatter(n/500,delta[n],color=color,s=23,zorder=3)
                if n>500:ax.text(n/500+.085,delta[n]+(-1.35 if n==1500 and off==2 else (1.35 if n==1500 else 0)),f'{delta[n]:+.2f}',fontsize=9,color=color,va='center')
    axes[0].set_ylabel('相对直行的横移（厘米）',fontproperties=font,labelpad=8)
    assert 14 in leases.resource_sample()[0]
    fig.savefig(root/'LATERAL.png',dpi=150)
    d.t.receipt([Path(__file__).resolve(),d.OUT/'LOCAL_READBACK.json',root/'LATERAL.png'],root/'LOCAL_READBACK.json')
