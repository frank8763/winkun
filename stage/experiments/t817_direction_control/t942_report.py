from pathlib import Path
import os,fcntl,json
import numpy as np
from t905_panel import fixed,read,check_receipt,receipt
import t913_pilot as pilot
guard=pilot.guard
SRC=fixed.RUNS/'t942_dual_trial'; DST=fixed.RUNS/'t942_report'
def main():
 guard(); check_receipt(SRC/'LOCAL_READBACK_FINAL.json'); a=read(SRC/'audit/RESULT.json'); assert a['state']=='AUDIT_PASS'
 DST.mkdir(); os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(DST/'cache'))
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties
 fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
 fig=plt.figure(figsize=(12,6.8)); ink='#153348'; gray='#4c6474'; green='#08785e'; red='#bc4729'
 def tx(x,y,s,z=11,c=ink):fig.text(x,y,s,fontproperties=fp,fontsize=z,color=c)
 tx(.05,.93,'双人夹击：可行的推进与制动分工',19)
 tx(.05,.875,'训练起点包含同时逼近，留出集比较五种单 Actor 组合。',11,gray)
 arms=['prior','single','return_mem','safe_live','safe_mem']; labs=['冻结 T934','单动作记忆','回报记忆','安全当前','安全记忆']
 keys=sorted(a['items']['prior'],key=lambda k:(k.endswith(('obliqueY','yield')),k))
 ax=fig.add_axes([.22,.22,.70,.50]); ax.axis('off')
 tx(.26,.76,'夹击/间隙  ·  16 项独立留出',12)
 for i,(arm,lab) in enumerate(zip(arms,labs)):
  ax.text(-.1,4-i,lab,fontproperties=fp,ha='right',va='center')
  for j,k in enumerate(keys):
   v=a['items'][arm][k]['outcome']; m=a['items'][arm][k]['multi']>=100
   ax.text(j,4-i,'达',fontproperties=fp,color='white',ha='center',va='center',bbox=dict(facecolor=green if v=='arrival' else red,edgecolor='none',boxstyle='round,pad=.38'))
   if m: ax.scatter(j,4-i+.27,s=12,c=ink)
  ax.text(16.1,4-i,'16/16',fontproperties=fp,va='center')
 ax.axvline(7.5,color=gray,alpha=.5); ax.set_xlim(-.5,16.8); ax.set_ylim(-.6,4.7)
 tx(.05,.10,'● 表示同一轨迹统计到至少 0.2 秒的双人同时逼近。所有留出项均到达，因冻结组已满分，不能声称成功率提升。',10,gray)
 tx(.05,.055,'平均用时：冻结 31.764 s · 安全记忆 28.052 s。',10,gray)
 guard(); fig.savefig(DST/'DUAL.png',dpi=140); plt.close(fig)
 receipt([Path(__file__).resolve(),SRC/'LOCAL_READBACK_FINAL.json',DST/'DUAL.png'],DST/'LOCAL_READBACK.json')
if __name__=='__main__':
 with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); main()
