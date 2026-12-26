from t905_panel import *
from pathlib import Path
import os,numpy as np,fcntl
src=fixed.RUNS/'t939_escape_trial';dst=fixed.RUNS/'t939_report'
def main():
 check_receipt(src/'LOCAL_READBACK.json');a=read(src/'audit/RESULT.json');assert a['state']=='AUDIT_PASS'
 dst.mkdir();os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(dst/'cache'))
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties
 fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 fig=plt.figure(figsize=(11,6.2))
 def tx(x,y,s,z=11,c='#153348'):fig.text(x,y,s,fontproperties=fp,fontsize=z,color=c)
 tx(.05,.93,'什么时候停车，什么时候继续走？',19)
 tx(.05,.87,'同初态训练探针与 16 个独立留出起点。训练记录不计入成功率。',11,'#4c6474')
 for j,(key,title) in enumerate([('00front','前方横穿'),('00rear','后侧逼近')]):
  ax=fig.add_axes([.08+.47*j,.56,.36,.22]);ax.set_title(title,fontproperties=fp)
  for off,col in [([-1.,0.],'#315d9e'),([1.,0.],'#08785e'),([1.,1.],'#a15a23')]:
   found=next(p.parent for p in (src/'train').glob('slot*/*/DONE.json') if read(p)['key']==key and read(p)['cal']['offset']==off)
   a0=np.fromfile(found/'physics.f64','<f8').reshape(-1,17);y=a0[:,0]-a0[0,0];t=np.arange(len(y))*.002
   ax.plot(t,y,lw=1.8,color=col,label=f'{off} '+('达' if not read(found/'DONE.json')['contacts'] else '撞'))
  ax.set_xlim(0,38);ax.set_ylim(-.2,3);ax.set_xlabel('时间（秒）',fontproperties=fp);ax.set_ylabel('推进（米）',fontproperties=fp);ax.legend(prop=fp,frameon=False,fontsize=8);ax.grid(alpha=.15)
 tx(.07,.41,'16 个留出起点的五组策略',12)
 names=['prior','return_live','return_mem','safe_live','safe_mem'];labels=['冻结 T934','回报·当前','回报·记忆','安全·当前','安全·记忆']
 ax=fig.add_axes([.26,.08,.64,.25]);ax.axis('off')
 keys=sorted(a['items']['prior'],key=lambda k:(k.endswith(('rear','slantR')),k))
 for i,(name,lab) in enumerate(zip(names,labels)):
  ax.text(-.2,4-i,lab,fontproperties=fp,ha='right',va='center')
  for j,k in enumerate(keys):
   v=a['items'][name][k]['outcome'];ax.text(j,4-i,'达' if v=='arrival' else '撞',color='white',ha='center',va='center',fontproperties=fp,bbox=dict(facecolor='#08785e' if v=='arrival' else '#bc4729',edgecolor='none',boxstyle='round,pad=.35'))
  ax.text(15.7,4-i,'16/16',fontproperties=fp,va='center')
 ax.axvline(7.5,color='#4c6474',alpha=.5);tx(.05,.02,'新增记忆在此留出集未改变到达结局。',10,'#4c6474')
 fig.savefig(dst/'ESCAPE.png',dpi=130);plt.close(fig)
 receipt([Path(__file__).resolve(),src/'LOCAL_READBACK.json',dst/'ESCAPE.png'],dst/'LOCAL_READBACK.json')
if __name__=='__main__':
 with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
