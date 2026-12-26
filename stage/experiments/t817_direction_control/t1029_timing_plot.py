"""Plot the audited margin and drift diagnostics without additional simulation."""
import os,io,tempfile,fcntl
import numpy as np
from t1029_audit import s,D,R,OUT,guard,read
FIG2=D/'T1029_TIMING_AND_DRIFT.png'
def draw():
    a=s.end('check');assert a['state']=='AUDIT_PASS'
    d=read(OUT/'SIDE_AND_MARGIN.json')
    with tempfile.TemporaryDirectory(dir=OUT) as cache:
        os.environ['MPLCONFIGDIR']=cache;os.environ['XDG_CACHE_HOME']=cache
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
        reg=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
        bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
        ink='#132F43';gray='#496778';green='#08796E';orange='#BE491E';blue='#3C6890';line='#DEE6EA'
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'ytick.color':ink,'xtick.color':gray,'axes.unicode_minus':False})
        fig=plt.figure(figsize=(14.4,7.6))
        def text(x,y,v,size=12,col=ink,heavy=False):
            fig.text(x,y,v,fontproperties=bold if heavy else reg,size=size,color=col)
        text(.032,.918,'后方净空何时失守，首拍配平为何仍有前碰？',21,heavy=True)
        text(.033,.859,'I 组    /    冻结控制器    /    事后核对    /    0 个新增仿真步',12,gray)
        text(.033,.777,'A    原后碰起点首次低于 50 毫米的时刻',14,heavy=True)
        text(.527,.777,'B    转向后相对单拍增驱的额外纵移',14,heavy=True)
        text(.033,.726,'先增后减臂，按首次跌破时间排序，单位为秒',10.5,gray)
        text(.527,.726,'2.8 秒时的逐布局差值，单位为毫米。粗线为中位数',10.5,gray)
        l=fig.add_axes([.083,.214,.374,.45]);r=fig.add_axes([.658,.214,.294,.45])
        for ax in [l,r]:
            for sp in ax.spines.values():sp.set_visible(False)
            ax.tick_params(length=0,pad=7);ax.grid(axis='x',color=line,linewidth=.8);ax.set_axisbelow(True)
        v=sorted(d['threshold'],key=lambda x:x['first_lower_s']);n=len(v);q=np.arange(n)
        tt=[x['first_lower_s'] for x in v]
        l.hlines(q,tt,3.6,lw=1.4,color='#EFC9BB');l.scatter(tt,q,s=35,color=orange,zorder=3)
        l.axvline(3.6,lw=1.7,color=green,ls='--')
        l.set(xlim=(3.,3.65),xticks=[3.,3.1,3.2,3.3,3.4,3.5,3.6],ylim=(n-.35,-.65))
        l.set_yticks(q,['I'+str(x['id']) for x in v],size=10)
        for y,x in enumerate(tt):
            l.text(x-.012,y,format(x,'.3f'),ha='right',va='center',size=9,color=orange)
        r.set(xlim=(-5,80),xticks=[0,20,40,60,80],ylim=(3.55,-.55))
        r.axhline(1.5,color=line,lw=1)
        for y,(side,j) in enumerate([(1,2),(1,3),(-1,2),(-1,3)]):
            xs=sorted(z['v'][j][2]-z['v'][1][2] for z in d['rows'] if z['side']==side)
            col=orange if side==1 else blue
            ys=y+np.linspace(-.28,.28,len(xs))
            r.scatter(xs,ys,s=11,color=col,alpha=.47,edgecolors='none')
            mid=np.median(xs)
            r.vlines(mid,y-.29,y+.29,lw=3,color=col)
            r.text(max(xs)+1.5,y,f'{mid:.2f}',va='center',color=col,size=10.3,weight='bold')
        r.set_yticks([0,1,2,3],['正侧出发 · 负转','正侧出发 · 正转','负侧出发 · 负转','负侧出发 · 正转'],fontproperties=reg,size=11)
        text(.033,.115,'虚线为 3.6 秒开始减驱。此时 13 个起点均已低于净空线。',11.1,green,True)
        text(.527,.115,'两种转向分别在正侧组前碰 32/32，在负侧组前碰 0/32。',11.1,orange,True)
        text(.033,.047,'正负侧按前方行人的初始横向位置划分。各侧为独立抽样的 32 个布局，未做逐例镜像。侧别差异用于提出待验问题，不能单独归因为传感器或底盘。',10.6,gray)
        buf=io.BytesIO();fig.savefig(buf,format='png',dpi=150,facecolor='white');plt.close(fig)
        with FIG2.open('xb') as fp:fp.write(buf.getvalue())
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard();draw()
