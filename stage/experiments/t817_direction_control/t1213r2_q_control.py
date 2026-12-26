"""T1213 sealed Q-order audit. No new rows, predictions, fitting, or training."""
from t1178_control import *
from t1165_compare import match
from collections import Counter
import numpy as np

OUT=R/'t1213r2_q_order_audit'
PARENT=R/'t1196_remainder_event'
RISK=R/'t1212_train_first_alert'
DOC=D/'T1213R2_Q_ORDER_AUDIT_CONTINUATION.md'
PRIOR='6541e00b91969d9bf6a193d8d7c4a3547825cb998df75594f774d7548c8f5616'
PREG='46aa69ec641d252c8be1ed88a151b777c741d8206df2816047aa6539ec9e1e33'

def sign(x):
    return int(x>1e-10)-int(x< -1e-10)

def tags():
    p=load(PARENT/'RESULT.json')
    return sorted(p['seven']), sorted(p['groups']['focus_persistent'])

def freeze():
    assert sha(S)==PRIOR and sha(PARENT/'REGISTRATION.json')==PREG
    p=load(PARENT/'RESULT.json')
    assert p['status']=='TRAIN_REMAINDER_EVENT_ONLY'
    assert p['summary']['scores']['groups']['total']['correct'][0]==807
    assert len(p['summary']['scores']['groups']['total']['correct'])==4
    r=load(RISK/'RESULT.json')
    assert r['training_authorized'] is False and r['risk_gate']=='NOT_CLEARED'
    files=[DOC,PARENT/'INDEPENDENT.json',PARENT/'MAIN.json',PARENT/'RESULT.json',
           PARENT/'REPORT.md',PARENT/'RECEIPT.sha256',RISK/'RESULT.json',RISK/'REPORT.md',
           E/'t1165_compare.py']
    pins={rel(p):sha(p) for p in files}
    ids=[]
    for p in [PARENT/'INDEPENDENT.json',PARENT/'MAIN.json',PARENT/'RESULT.json']:
        z=load(p); ids.append((z['pid'],z['ticks']))
    return pins,ids,dict(parent=rel(PARENT),risk=rel(RISK),pairs=858,interactions=143,
                         labels_read=False,development_decoded=0,holdout_rows=0)

def calc(f):
    pairs=f['pairs']; keys=sorted(pairs)
    seven,persist=tags()
    groups={'all':keys,
            'steer':[k for k in keys if k.endswith(('01','23'))],
            'drive':[k for k in keys if k.endswith(('02','13'))],
            'diagonal':[k for k in keys if k.endswith(('03','12'))],
            'low_drive':[k for k in keys if k.endswith('01')],
            'high_drive':[k for k in keys if k.endswith('23')],
            'specified7':seven,'persistent9':persist}
    out={'groups':{},'dominant_error':{},'folds':{},'speed':{},'focus_rows':{}}
    for name,ks in groups.items():
        qacc=[sum(sign(pairs[k]['G'])*sign(pairs[k]['q'][j])==1 for k in ks) for j in range(4)]
        exacc=[sum(sign(pairs[k]['G'])*sign(pairs[k]['exactP'][j])==1 for k in ks) for j in range(4)]
        out['groups'][name]=dict(n=len(ks),correct=qacc,exact_progress_replaced=exacc,
          fix_11_vs_00=qacc[3]-qacc[0],loss_11_vs_00=qacc[0]-qacc[3],
          progress_sensitive=sum(sign(pairs[k]['q'][3])!=sign(pairs[k]['exactP'][3]) for k in ks),
          ties=sum(sign(pairs[k]['q'][3])==0 for k in ks))
    dom=Counter(); wrong=[]
    for k in keys:
        p=pairs[k]
        comps=[p['terms'][0],p['terms'][1],p['terms'][3],p['terms'][5]]
        residual=[p['truth'][i]-comps[i] for i in range(4)]
        if sign(p['G'])*sign(p['q'][3])!=1:
            j=max(range(4),key=lambda i:abs(residual[i])); dom[j]+=1
            wrong.append(dict(pair=k,G=p['G'],q11=p['q'][3],exactP11=p['exactP'][3],
                              residual=residual,dominant=('progress','heading','remainder','collision')[j]))
    out['dominant_error']={'counts':dict(dom),'wrong_pairs':wrong}
    for fold in range(5):
        famfold={n.split('-B')[0]:v['fold'] for n,v in f['arms'].items()}
        ks=[k for k in keys if famfold[':'.join(k.split(':')[:-2])]==fold]
        out['folds'][str(fold)]=dict(n=len(ks),
          correct=sum(sign(pairs[k]['G'])*sign(pairs[k]['q'][3])==1 for k in ks),
          correct00=sum(sign(pairs[k]['G'])*sign(pairs[k]['q'][0])==1 for k in ks))
    for v in ('V1','V2'):
        ks=[k for k in keys if '-'+v+':' in k]
        out['speed'][v]=dict(n=len(ks),
          correct=sum(sign(pairs[k]['G'])*sign(pairs[k]['q'][3])==1 for k in ks))
    focus=sorted(set(seven+persist+['T1097-F0035-V0:0:23','T1097-F0062-V1:31:23']))
    out['focus_rows']={k:{'G':pairs[k]['G'],'q':pairs[k]['q'],'exactP':pairs[k]['exactP'],
      'truth':pairs[k]['truth'],'terms':pairs[k]['terms'],'errors':pairs[k]['errors']}
      for k in focus if k in pairs}
    out['constants']=dict(total=858,seven=len(seven),persistent=len(persist),
      wrong11=len(wrong),q11=sum(sign(pairs[k]['G'])*sign(pairs[k]['q'][3])==1 for k in keys),
      exactP11=sum(sign(pairs[k]['G'])*sign(pairs[k]['exactP'][3])==1 for k in keys))
    return out

def run(role):
    out=start(role)
    if role=='SEAL':
        reg=load(out/'REGISTRATION.json'); verify(reg['pins'])
        finish(out,role,'INPUTS_SEALED',parent=rel(PARENT),risk=rel(RISK),pairs=858,interactions=143)
    elif role=='INDEPENDENT':
        finish(out,role,'CPU_Q_AUDIT',findings=calc(load(PARENT/'INDEPENDENT.json')['findings']),
               read_main=False,device='cpu')
    elif role=='MAIN':
        f=load(PARENT/'MAIN.json')['findings']
        a=np.asarray([f['pairs'][k]['q'] for k in sorted(f['pairs'])],dtype=np.float64)
        assert a.shape==(858,4) and np.isfinite(a).all()
        finish(out,role,'NUMPY_Q_AUDIT',findings=calc(f),read_main=False,device='cpu')
    else:
        a,b=[load(out/(x+'.json')) for x in ('INDEPENDENT','MAIN')]
        assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
        stat=dict(numeric=0,exact=0,max_error=0.)
        match(a['findings'],b['findings'],stat)
        q=a['findings']; s=q['groups']; c=q['constants']
        finish(out,role,'Q_AUDIT_NO_GO',comparison=stat,summary=q,
          q_gate=dict(total=c['q11']>=816,steer=s['steer']['correct'][3]>=272,
            drive=s['drive']['correct'][3]>=284,diagonal=s['diagonal']['correct'][3]>=283,
            specified7=s['specified7']['correct'][3]==7,persistent9=s['persistent9']['correct'][3]==9),
          training_authorized=False,risk_gate='NOT_CLEARED',direction='UNRESOLVED',
          unseen_layouts='NOT_TESTED',Q='ARCHIVE_ONLY')

def register():
    launch('T1213R2',OUT.name,DOC,PRIOR,freeze,
      [[r,'t1213r2_q_control.py'] for r in ['SEAL','INDEPENDENT','MAIN','RESULT']],
      dict(MiB=24,seconds=300,roles=4,pairs=858,interactions=143,TRAIN_only=True,
        decision_decodes=0,tick_decodes=0,optimizer_steps=0,actor_updates=0,tolerance=1e-9,
        training_authorized=False))

if __name__=='__main__':
    if os.environ.get('STAGE_ROLE'): run(os.environ['STAGE_ROLE'])
    elif sys.argv[1:]==['--register-once']: register()
    else: raise SystemExit('use --register-once')
