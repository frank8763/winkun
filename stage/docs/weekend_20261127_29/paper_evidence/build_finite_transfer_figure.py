"""Saved-data only; no policy import, native environment or optimizer."""
from pathlib import Path
import json,hashlib,os,time
os.sched_setaffinity(0,{15})
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
B=Path(__file__).resolve().parent;W=B.parent
read=lambda p:json.loads(p.read_text())
sources=[W/'t754/PAIRED_RESULTS.json',W/'t755/PAIRED_RESULTS.json',W/'t760/SHARED_INFERENCE_RESULTS.json',W/'t761/PAIRED_RESULTS.json',W/'t761/SAVED_MECHANISM_DESCRIPTION.json',W/'t762/NOT_ADMITTED.json']
receipt=dict(epoch=time.time(),source_SHA256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},new_native=0,new_policy_forward=0,new_optimizer=0,new_independent_samples=0,cost='saved-evidence metadata; upper180science reserved once for figure and evidence draft',run_roots_unchanged=True)
a,b,c,d,m,f=map(read,sources)
assert d['arms']['normal']['total_safe']==0 and d['arms']['latched']['total_safe']==1
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,3,figsize=(15,5.6))
x=np.arange(2);width=.33
axes[0].bar(x-width/2,[0,0],width,label='Normal',color='#747b86')
axes[0].bar(x+width/2,[2,1],width,label='Protected option',color='#147d92')
for i,(n,s) in enumerate([(8,2),(4,1)]):
 axes[0].text(i+width/2,s+.10,f'{s}/{n}',ha='center');axes[0].text(i-width/2,.10,f'0/{n}',ha='center')
axes[0].set(xticks=x,xticklabels=['T755: 8 pairs\n4 starts + 2 translated layouts','T761: 4 pairs\nposition/radius changes'],ylim=(0,3.3),ylabel='Safe goals (case counts)',title='A  Small prospective panels')
axes[0].tick_params(axis='x',labelsize=9);axes[0].legend(frameon=False,loc='upper left');axes[0].text(.5,-.35,'Panels are separate; gains remain sector 0.',transform=axes[0].transAxes,ha='center',fontsize=8.5)
axes[1].barh(['Original normal','Protected dual','Protected shared'],np.array([2779660,5567648,2945672])/1e6,color=['#747b86','#d08a45','#147d92'])
axes[1].set(xlim=(0,6.4),xlabel='Unique deployed tensor bytes (millions)',title='B  Measured capacity control')
for i,v in enumerate([2779660,5567648,2945672]):axes[1].text(v/1e6+.07,i,f'{v/1e6:.3f}',va='center',fontsize=9)
axes[1].text(.5,-.35,'Shared is 166,012 B above normal.\n47.09% below dual; no learned merge.',transform=axes[1].transAxes,ha='center',fontsize=8.5)
rows=m['cases'];y=np.arange(4)
for i,row in enumerate(rows):
 end=row['shared_end_time_seconds'];axes[2].barh(i,end,color='#b6bdc6',height=.50)
 if row['recovery_seconds']>0:axes[2].barh(i,row['recovery_seconds'],left=row['first_mode_seconds'],color='#147d92',height=.50)
 axes[2].text(end+1.2,i,'GOAL' if row['shared_safe'] else 'CONTACT',va='center',fontsize=8.5)
axes[2].set(yticks=y,yticklabels=['layout 0 / sector 0','layout 1 / sector 2','layout 2 / sector 4','layout 3 / sector 6'],xlim=(0,105),xlabel='Native elapsed seconds',title='C  T761 actual execution')
axes[2].text(.5,-.35,'Blue: recovery selected 19.482 s.\nOther cases never entered support or signal.',transform=axes[2].transAxes,ha='center',fontsize=8.5)
fig.suptitle('Finite retention and local transfer: evidence and remaining limits',fontsize=13)
fig.tight_layout(rect=(0,.14,1,.94),w_pad=3)
fig.savefig(B/'finite_transfer.svg');fig.savefig(B/'finite_transfer.png',dpi=140)
receipt['artifacts']={p.name:dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in [B/'finite_transfer.svg',B/'finite_transfer.png']}
(B/'FIGURE_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n');print('SAVED_DATA_FIGURE',receipt['artifacts'])
