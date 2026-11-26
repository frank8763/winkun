"""Offline, bounded standard-library postflight; never starts a next experiment."""
from pathlib import Path
import hashlib,json,os,subprocess,time,traceback,gzip
ROOT=Path(__file__).resolve().parents[3];DOC=ROOT/'stage/docs/day_20261126/t733';OUT=ROOT/'stage/runs/t733_first_update_probe'
def read(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    a=read(DOC/'AUTHORIZATION.json');save(DOC/'FINALIZER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    while True:
        s=subprocess.check_output(['systemctl','--user','show','stage-t733.service','-p','MainPID','-p','ActiveState'],text=True)
        if 'MainPID=0' in s and ('ActiveState=inactive' in s or 'ActiveState=failed' in s):break
        if time.time()>a['absolute_all_stop']-20:
            subprocess.run(['systemctl','--user','stop','stage-t733.service'],check=True,timeout=12);break
        time.sleep(2)
    r=read(OUT/'FINAL_REPORT.json');assert r['all_scientific_processes_stopped'] and r['helper_stopped']
    assert all(not Path('/proc',str(p)).exists() for p in r['scientific_pids']+[read(OUT/'DRIVER_STARTED.json')['pid']])
    p=read(OUT/'protocol.json');m=p['_input_manifest'];assert sha(m['path'])==m['sha256'];inputs=read(m['path']);assert all(sha(f)==h for f,h,*_ in inputs)
    panels={}
    for k in ['initial','first64']:
        folder=OUT/k;sm=read(folder/'summary.json') if (folder/'summary.json').exists() else {};au=read(folder/'audit.json') if (folder/'audit.json').exists() else {}
        valid=sm.get('state')=='COMPLETE' and au.get('state')=='PASS'
        panels[k]=dict(verified=valid,total=12,safe=sm.get('success') if valid else None,success_ids=sm.get('success_ids') if valid else None,collision_ids=sm.get('collision_ids') if valid else None,timeout_ids=sm.get('timeout_ids') if valid else None,audit=au.get('state','MISSING'))
        if valid:
            import numpy as np
            rr=[json.loads(x) for x in gzip.open(folder/'cases.jsonl.gz','rt')];measurements=[]
            for row in rr:
                if row.get('exact'):continue
                with np.load(row['path'],allow_pickle=False) as a:
                    xy=np.concatenate([a['poses'][:,:2],a['next_poses'][-1:,:2]])
                    distance=np.linalg.norm(xy-a['task_goal_xy'],axis=1)
                    measurements.append(dict(id=row['job_id'],initial_m=float(distance[0]),closest_m=float(distance.min()),final_m=float(distance[-1]),location_saturation_fraction=(abs(a['locations'])>=.95).mean(0).tolist(),safe=row['success'] and not row['collision'] and not row.get('field_boundary',False)))
            panels[k].update(per_id=measurements,mean_closest_m=float(np.mean([x['closest_m'] for x in measurements])),mean_final_m=float(np.mean([x['final_m'] for x in measurements])))
    prior=read(ROOT/'stage/docs/day_20261126/t732/PAIRED_RESULTS.json');assert prior['complete_all_panels'];panels['final1536_reused']=dict(verified=True,**prior['subsets']['train12'],source='T732 final_exposed174 audit PASS, no repeat native')
    complete=r['state']=='COMPLETE' and all(x['verified'] for x in panels.values())
    save(DOC/'PAIRED_RESULTS.json',dict(state=r['state'],complete=complete,panels=panels,cost=read(OUT/'LEDGER.json'),new_learning=0,retained='T698',no_next_training=True,epoch=time.time()))
    text=['# T733 首个更新块冻结闭环诊断','',f'完整：{complete}。仅固定12个训练原起点；不是泛化或抗遗忘试验。','', '| 模型 | 安全到达 | 审计 |','|---|---:|---|']
    for k,v in panels.items():text.append(f"| {k} | {v['safe']}/12 | {'PASS' if v['verified'] else 'MISSING'} |")
    text+=['','从零与首64步均未学会时，不能声称早期更新使成功率下降；饱和动作的前向证据仍有效。不同策略动作会改变后续状态，不能把含噪轨迹回报当确定性Q真值。没有新训练、恢复旧FAILED、延长截止或自动下一候选。T698保留。']
    (DOC/'FINDINGS.md').write_text('\n'.join(text)+'\n');save(DOC/'FINALIZER_DONE.json',dict(state='STOPPED',actual_science_driver_helper_exit=True,input_count=len(inputs),input_sha_mismatch=0,no_next_science=True,epoch=time.time()))
if __name__=='__main__':
    try:main()
    except BaseException:save(DOC/'FINALIZER_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time()));raise
