"""Two figures, from the locked tables only."""
import fcntl,io,os,tempfile
import numpy as np
from t1033_audit import R,D,OUT,s,guard
from t1033_accounting import REC,read
FIG=D/'T1033_SPEED_AND_SAFETY.png';FIG2=D/'T1033_STEERING_AND_TIME.png'
NAMES=['原控制','0.8 秒增驱后减驱','0.2 秒增驱后减驱','0.2 秒增驱不减驱']
MODES=['split','direct','blind','constant'];TITLES=['分人取小','直接回归','去速度分人','常量']
def draw(z,save=True):
    assert save
    with tempfile.TemporaryDirectory(dir=REC) as cache:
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
        fig=plt.figure(figsize=(14.4,7.35))
        text(.035,.913,'同一段观测，四种未来',22,heavy=True)
        text(.035,.85,'16 个独立布局 × 2 个镜像侧 × 4 种速度组合。前后行人在 0.5 秒分别切换速度，0.2 秒作出提前增驱判断。',12,gray)
        text(.035,.753,'A    净空差方向随速度翻转',15,heavy=True)
        text(.54,.753,'B    安全到达与碰撞',15,heavy=True)
        sp=z['speed'];risk=z['risk']['early'];q=z['tables']['all']
        mat=np.array(risk['delta_mm'])[sp['groups']].T
        lim=abs(mat).max()
        ax=fig.add_axes([.119,.421,.36,.245])
        from matplotlib.colors import LinearSegmentedColormap
        cm=LinearSegmentedColormap.from_list('balance',[orange,'#FBF7F0',green])
        im=ax.imshow(mat,cmap=cm,vmin=-lim,vmax=lim,aspect='auto',interpolation='nearest')
        for x in range(2,32,2):ax.axvline(x-.5,color='white',lw=1.6)
        ax.set_xticks(np.arange(.5,32,2),[f'{k+1}' for k in range(16)],fontsize=9)
        ax.set_yticks(range(4),['前慢 后慢','前慢 后快','前快 后慢','前快 后快'],fontproperties=reg)
        ax.tick_params(length=0,pad=6)
        for v in ax.spines.values():v.set_visible(False)
        ca=fig.add_axes([.119,.307,.36,.018])
        fig.colorbar(im,cax=ca,orientation='horizontal').ax.tick_params(labelsize=9,length=2)
        text(.119,.218,'A 减 B 的全程最小净空差（毫米）',10.6,gray)
        text(.035,.142,f"32 组中有 {len(sp['reversal'])} 组方向翻转，涉及 {sp['reversal_layouts']} 个布局。",11.5,heavy=True)
        text(.035,.079,f"固定方向至少错 {sp['directional_floor']}/{sp['nonzero']}。每个布局左列为正侧，右列为负侧。",10.4,gray)
        ax=fig.add_axes([.616,.324,.346,.366]);style(ax)
        left=np.zeros(4)
        for key,name,color in [('safe','安全到达',green),('short','到达但净空不足',pale),('front','前碰',orange),('rear','后碰',blue)]:
            arr=np.array(q[key])
            ax.barh(np.arange(4),arr,left=left,height=.60,color=color,label=name)
            for j,x in enumerate(arr):
                if x>=9:ax.text(left[j]+x/2,j,str(x),va='center',ha='center',color=ink if key=='short' else 'white',fontsize=11,weight='bold')
            left+=arr
        label_y(ax,['C 原控制','B 常规增驱','A 提前增驱','U 取消减驱'])
        ax.set_xticks([0,32,64,96,128]);ax.set_xlim(0,128)
        ax.legend(prop=reg,ncol=4,loc='upper center',bbox_to_anchor=(.47,-.14),frameon=False,handlelength=1.1,columnspacing=1.)
        a=z['paired']['1_2'];u=z['tables']['original_rear']
        text(.54,.142,f"B 到 A 新增 {len(a['gain'])} 例达标，损失 {len(a['loss'])} 例，新增 {len(a['extra_front'])} 次前碰。",11.5,heavy=True)
        text(.54,.079,f"原后碰 {u['n']} 例中，B 和 A 分别有 {u['safe'][1]}、{u['safe'][2]} 例达标。每臂共 128 例。",10.4,gray)
        first=export(FIG)
        fig=plt.figure(figsize=(14.4,7.35))
        text(.035,.913,'镜像命令留下多少偏差，分段预测保住多少判断？',21,heavy=True)
        text(.035,.847,'左图只用双方慢速的成对复制短窗。右图用全部速度组合，比较 3.6 秒后减驱相对不减驱的净空变化。',12,gray)
        text(.035,.75,'A    2.8 秒纵移响应差的绝对中位数（毫米）',14,heavy=True)
        text(.556,.75,'B    晚期判断（例）',14,heavy=True)
        ax=fig.add_axes([.123,.292,.339,.39]);style(ax)
        mech=z['mechanics']
        for i,v in enumerate(mech['contrasts']):
            xs=[t['absolute'][1][2] for t in v['blocks']]
            off=(i-1.5)*.158;color=[blue,'#78A3BF',green,'#71B9AE'][i]
            ax.barh(np.arange(4)+off,xs,height=.135,color=color,label=['正侧源 负转','正侧源 正转','负侧源 负转','负侧源 正转'][i])
            for j,x in enumerate(xs):show(ax,x,j+off,f'{x:.1f}')
        label_y(ax,['保留本侧','替换前四拍','仅换干预拍','整段替换'])
        ax.set_xlim(0,101);ax.set_xticks([0,20,40,60,80])
        ax.legend(prop=reg,ncol=2,loc='upper center',bbox_to_anchor=(.44,-.12),frameon=False)
        late=z['risk']['late'];metrics=late['metrics']
        ax=fig.add_axes([.655,.292,.302,.39]);style(ax)
        for i,k in enumerate(['split','temporal']):
            d=metrics[k];off=(i-.5)*.29;color=[blue,green][i]
            xs=[len(d[j]) for j in ['tied','correct','kept','false_both','unsafe_release']]
            ax.barh(np.arange(5)+off,xs,height=.255,color=color,label=['原分人','分段分人'][i])
            for j,x in enumerate(xs):show(ax,x,j+off,str(x))
        label_y(ax,['真平局识别','真变化判对','双达标保留','双达标误放','A 单臂误放'])
        ax.set_xlim(0,120);ax.set_xticks([0,25,50,75,100])
        ax.legend(prop=reg,ncol=2,loc='upper center',bbox_to_anchor=(.45,-.12),frameon=False)
        text(.035,.075,'整段替换通过相对残差条件，逐步严格镜像仍未通过。',11,heavy=True)
        text(.556,.075,'前 3 项越多越好，后 2 项越少越好。读出未接入控制。',10.8,heavy=True)
        return first,export(FIG2)
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        z=read(REC/'RESULT.json');assert z['independent']['passed']
        draw(z)
