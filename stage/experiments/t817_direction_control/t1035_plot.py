"""Two figures, from the locked tables only."""
import fcntl,io,os,tempfile
import numpy as np
from t1035_audit import R,D,OUT,s,guard
FIG=D/'T1035_THRESHOLD_EVENTS.png';FIG2=D/'T1035_CHANNELS.png'
NAMES=['原控制','0.8 秒增驱后减驱','0.2 秒增驱后减驱','0.2 秒增驱不减驱']
MODES=['split','direct','blind','constant'];TITLES=['分人取小','直接回归','去速度分人','常量']
def draw(z,save=True):
    assert save
    with tempfile.TemporaryDirectory(dir=OUT) as cache:
        os.environ['MPLCONFIGDIR']=cache;os.environ['XDG_CACHE_HOME']=cache
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
        from matplotlib.patches import Rectangle
        reg=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
        bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
        ink='#142F43';gray='#456574';green='#08796E';orange='#BE491E';blue='#34678F';pale='#B1C9CF';line='#DCE6E9'
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'ytick.color':ink,'xtick.color':gray,'axes.unicode_minus':False})
        def text(x,y,v,size=12,col=ink,heavy=False):
            fig.text(x,y,v,fontproperties=bold if heavy else reg,size=size,color=col)
        def export(path):
            buf=io.BytesIO();fig.savefig(buf,format='png',dpi=145,facecolor='white');plt.close(fig)
            if save:
                with path.open('xb') as f:f.write(buf.getvalue())
            return buf.getvalue()
        def style(ax):
            for sp in ax.spines.values():sp.set_visible(False)
            ax.tick_params(length=0,pad=7);ax.grid(axis='x',color=line,linewidth=.8);ax.set_axisbelow(True)
        def label_y(ax,names):
            ax.set_yticks(range(len(names)),names,fontproperties=reg,fontsize=11)
            ax.invert_yaxis()
        def show(ax,x,y,s,c=ink):
            ax.annotate(s,(x,y),xytext=(5,0),textcoords='offset points',va='center',fontsize=10,color=c)
        fig=plt.figure(figsize=(14.4,7.3))
        e=z['risk']['early'];l=z['risk']['late'];gr=e['group']
        text(.035,.914,'在相同历史下，提前增驱会改变安全结局吗？',21,heavy=True)
        text(.035,.85,'8 个新布局，每个布局两侧各有 4 种速度组合。把同侧的 4 种未来合并成一组，分别检查可能获益和可能失去安全到达的组。',11.6,gray)
        axes=[fig.add_axes([.139,.31,.314,.385]),fig.add_axes([.63,.31,.314,.385])]
        for i,(key,title) in enumerate([('gain','A    提前增驱使原本不安全的起点达标'),('loss','B    提前增驱使原本安全的起点失去达标')]):
            text(.035+i*.49,.745,title,14.6,heavy=True)
            ax=axes[i];style(ax);names=['split','direct','blind','events','unchanged']
            for j,(field,c,lab) in enumerate([('tp',green,'检出'),('fn',pale,'漏报'),('fp',orange,'误报')]):
                xs=[len(gr[k][key][field]) for k in names]
                left=[len(gr[k][key]['tp']) if j==1 else 0 for k in names]
                off=.16 if j==2 else -.16
                ax.barh(np.arange(5)+off,xs,left=left,height=.275,color=c,label=lab)
                for k,x in enumerate(xs):
                    if x:ax.text(left[k]+x*.5,k+off,str(x),ha='center',va='center',fontsize=10,color=ink if j==1 else 'white',weight='bold')
            label_y(ax,['分人净空','直接回归','去显式速度','新增事件监督','始终不变'])
            ax.set_xlim(0,max(5,max(len(gr[k][key][t]) for k in names for t in ['actual','fp']))+.4)
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
            ax.legend(prop=reg,ncol=3,loc='upper center',bbox_to_anchor=(.45,-.13),frameon=False)
            v=gr['events'][key];text(.035+.49*i,.115,f"真实 {len(v['actual'])}/16 组，来自 {v['layouts']} 个布局。事件监督检出 {len(v['tp'])} 组，误报 {len(v['fp'])} 组。",11,heavy=True)
        text(.035,.047,'每个方法上行为真实阳性组的检出与漏报，下行为额外误报。零计数留空。组内事件表示至少一个分支发生相应变化。',10.5,gray)
        first=export(FIG)
        fig=plt.figure(figsize=(14.4,7.3))
        text(.035,.914,'整段通道交换与接触事件监督',21,heavy=True)
        text(.035,.85,'左图比较 2.8 秒时两侧纵移响应差的绝对中位数。右图比较在 3.6 秒判断是否减驱时，两种风险读出的表现。',11.8,gray)
        text(.035,.75,'A    交换驱动或转向后的残差（毫米）',14.5,heavy=True)
        text(.548,.75,'B    分段预测和新增事件监督（例）',14.5,heavy=True)
        ax=fig.add_axes([.123,.29,.331,.39]);style(ax);mech=z['mechanics'];largest=1
        for i,v in enumerate(mech['contrasts']):
            xs=[t['absolute'][1][2] if t['absolute'] else 0. for t in v['blocks']]
            largest=max(largest,max(xs))
            off=(i-1.5)*.158;color=[blue,'#78A3BF',green,'#71B9AE'][i]
            ax.barh(np.arange(4)+off,xs,height=.135,color=color,label=['正侧源 负转','正侧源 正转','负侧源 负转','负侧源 正转'][i])
            for j,x in enumerate(xs):show(ax,x,j+off,f'{x:.1f}' if mech['valid'] else 'NA')
        label_y(ax,['保留本侧','只换驱动','只换转向','两者都换'])
        ax.set_xlim(0,largest*1.23)
        ax.legend(prop=reg,ncol=2,loc='upper center',bbox_to_anchor=(.44,-.12),frameon=False)
        ax=fig.add_axes([.655,.29,.302,.39]);style(ax)
        for i,k in enumerate(['temporal','joint']):
            d=l['metrics'][k];off=(i-.5)*.29;color=[blue,green][i]
            xs=[len(d[j]) for j in ['tied','correct','kept','false_both','unsafe_release']]
            ax.barh(np.arange(5)+off,xs,height=.255,color=color,label=['分段预测','新增事件监督'][i])
            for j,x in enumerate(xs):show(ax,x,j+off,str(x))
        label_y(ax,['真平局识别','真变化判对','双达标保留','双达标误放','A 单臂误放'])
        ax.set_xlim(0,70);ax.set_xticks([0,16,32,48,64])
        ax.legend(prop=reg,ncol=2,loc='upper center',bbox_to_anchor=(.45,-.12),frameon=False)
        text(.035,.065,f"保留 {len(mech['valid'])}/8 个完整布局。条形越短，镜像对应越接近。",10.9,heavy=True)
        text(.548,.065,'前 3 项越多越好，后 2 项越少越好。读出未接入控制。',10.8,heavy=True)
        return first,export(FIG2)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        z=s.end('check');assert z['state']=='AUDIT_PASS'
        draw(z)
