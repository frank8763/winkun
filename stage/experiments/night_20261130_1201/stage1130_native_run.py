"""Fixed native feedback or frozen student comparisons with prefix barriers."""
import argparse
import importlib.util
import io
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
import stage1130_support as C
import stage1130_model as M
import stage1130_native as N

spec=importlib.util.spec_from_file_location('stage_stage1130_native_pool',C.ROOT/'stage/experiments/t769_overlap_support_native/run.py')
P=importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
P.C,P.N=C,N


def pool(p, mode, release=None):
    return P.Pool(dict(p,out=str(C.OUT),worker_group='workers_'+mode,
                      native_stop_epoch=float(os.environ['STAGE_NIGHT_ACTION_STOP']),
                      prefix_release=release), mode)


def initial(descriptor):
    if 'initial' in descriptor:
        return descriptor['initial']
    data=M.read_npz(descriptor['path'])
    return dict(packet_hash=descriptor['initial_packet_sha256'],
                native_hash=descriptor['initial_native_sha256'],scene=descriptor['scene_sha256'],
                pose=data['poses'][0].tolist())


def request(p, number, arm, job=None, case='source', barrier=100, probe=False):
    return dict(job=p['job'] if job is None else job,
                initial=initial(p['reference']) if case=='source' else None,
                number=number,arm=arm,case=case,barrier_steps=barrier,cancel_probe=probe)


def preflight(p):
    spec,keep=M.qualifier(p,'preflight')
    C.save(C.OUT/'gate.json',spec)
    active=pool(p,'preflight')
    try:
        result=active.request([request(p,-1,'negative',probe=True),request(p,-2,'positive',probe=True)])
        assert all(r['state']=='CANCEL_PASS' and r['physics']==0 for r in result)
    finally:
        active.close()
    assert not sum(active.counts)
    C.save(C.OUT/'preflight.json',dict(state='PASS',retention=keep,physics=0,commands=active.commands))


def run_group(active, release, groups):
    release.clear()
    total=sum(len(group) for group in groups.values())
    for index,group in groups.items():
        active.pipes[index].send(tuple(group))
        active.commands+=len(group)
    prefix=[]
    for index,group in groups.items():
        for _ in group:
            prefix.append(active.receive(index))
    assert all(r['state']=='PREFIX_PASS' for r in prefix)
    assert len({r['fork_digest'] for r in prefix})==1
    assert len({r['hold_digest'] for r in prefix})==1
    assert len({r['physics'] for r in prefix})==1
    key=min(r['number'] for r in prefix)
    C.save(C.OUT/f'prefix_{key:02d}.json',dict(state='PASS',before_suffix_release=True,
           epoch=time.time(),prefixes=prefix))
    release.set()
    pending={index:len(group) for index,group in groups.items()}
    rows=[]
    while pending:
        for index in list(pending):
            if active.pipes[index].poll(.1):
                row=active.receive(index)
                assert row['complete']
                C.save(C.OUT/f'attempt_{row["number"]:02d}.json',row)
                rows.append(row)
                print(row['case'],row['arm'],row['success'],row['collision'],row['boundary'],flush=True)
                pending[index]-=1
                if not pending[index]:
                    del pending[index]
            else:
                C.guard()
                assert active.workers[index].is_alive()
    assert len(rows)==total
    return sorted(rows,key=lambda r:r['number'])


def native(p):
    release=mp.get_context('spawn').Event()
    active=pool(p,'native',release)
    rows=[]
    try:
        if p['stage']=='feedback':
            rows+=run_group(active,release,{0:[request(p,0,'base'),request(p,1,'drive')],
                1:[request(p,2,'negative'),request(p,3,'positive')]})
            safe=[r for r in rows if r['success'] and not r['boundary']]
            if safe:
                chosen=min(safe,key=lambda r:r['number'])
                repeat=run_group(active,release,{0:[request(p,4,chosen['arm'])]})
                assert repeat[0]['full_payload_digest']==chosen['full_payload_digest']
                rows+=repeat
                C.save(C.OUT/'teacher.json',dict(qualified=True,record=chosen,repeat=repeat[0],
                       arm=chosen['arm'],spec_path=str(C.OUT/'gate.json')))
            else:
                C.save(C.OUT/'teacher.json',dict(qualified=False,reason='No fixed branch safely reached the goal'))
        elif p['stage']=='student':
            rows+=run_group(active,release,{0:[request(p,0,'teacher'),request(p,1,'student')],
                                           1:[request(p,2,'student')]})
            assert rows[0]['full_payload_digest']==p['teacher']['full_payload_digest']
            assert rows[1]['array_digest']==rows[2]['array_digest']
        else:
            rows+=run_group(active,release,{0:[request(p,0,'query',barrier=0)],
                                           1:[request(p,1,'lookup',barrier=0)]})
            for case,number in [('yaw',2),('different_task',6)]:
                job=p['eval_jobs'][case]
                rows+=run_group(active,release,{0:[request(p,number,'base',job,case,0),request(p,number+1,'radial',job,case,0)],
                    1:[request(p,number+2,'query',job,case,0),request(p,number+3,'lookup',job,case,0)]})
            chosen=next((r for r in rows if r['case']!='source' and r['arm']=='query' and r['success'] and not r['boundary']),rows[0])
            job=chosen['job']
            repeat=run_group(active,release,{0:[request(p,10,chosen['arm'],job,chosen['case'],0)]})
            assert chosen['full_payload_digest']==repeat[0]['full_payload_digest']
            rows+=repeat
    finally:
        active.close()
        C.save(C.OUT/'native.json',dict(state='COMPLETE' if rows else 'INCOMPLETE',records=rows,
               physics=sum(active.counts),commands=active.commands))
    assert sum(r['physics'] for r in rows)==sum(active.counts)<=p['max_physics']
    assert len(rows)<=p['max_native_runs']
    assert all(w.exitcode==0 for w in active.workers)


def audit(p):
    main=C.read(C.OUT/'native.json')
    assert main['state']=='COMPLETE'
    q=M.base_actor(p)
    if p['stage']=='feedback':
        spec,retention=M.qualifier(p,'audit')
        assert spec==C.read(C.OUT/'gate.json')
    else:
        rows,protected,cache=M.protection(q,p)
        archive=M.read_npz(p['reference']['path'])
        features,_=M.trace(q,archive)
        protected=torch.cat([protected,M.projection(features[:1],q)])
        arrays=M.read_npz(p['learned']['path'])
        retained=M.Learned(q,p,arrays,protected,'query')
        retention=M.retained(q,p,retained,rows,cache)
    total=0
    for row in main['records']:
        C.guard()
        assert C.sha(row['path'])==row['sha256'] and row['complete']
        data=M.read_npz(row['path'])
        assert M.digest(data)==row['array_digest']
        assert len(data['native_xy'])==int(data['native_counts'].sum())==row['physics']
        assert row['physics']<=row['job']['case']['step_cap']
        assert bool((np.abs(data['native_xy'])>7).any())==row['boundary']
        assert data['end_flags'][-1].tolist()==[row[k] for k in ('collision','success','timeout')]
        assert not data['end_flags'][:-1].any()
        assert np.array_equal(data['native_xy'][np.cumsum(data['native_counts'])-1],
                              np.vstack([data['poses'][1:,:2],data['final_next_pose'][:2]]))
        features,bases=M.trace(q,data)
        if p['stage']=='feedback' or row['arm']=='teacher':
            spec=C.read(Path(p.get('teacher_spec',str(C.OUT/'gate.json'))))
            arm=p['teacher_arm'] if row['arm']=='teacher' else row['arm']
            control=M.Continuation(q,p,spec,arm)
        else:
            arm='query' if row['arm']=='student' else row['arm']
            control=M.Learned(q,p,arrays,protected,arm)
        for i,(feature,base) in enumerate(zip(features,bases,strict=True)):
            actual,gate,correction=control.command(base,feature[None],data['states'][i])
            assert M.same_command(actual,data['actions'][i]),(row['number'],i)
            assert gate==data['gate'][i] and np.array_equal(correction,data['residual'][i])
        if p['stage']=='feedback' and row['arm']=='base':
            old=M.read_npz(p['reference']['path'])
            assert all(np.array_equal(data[key],old[key]) for key in old), 'Frozen reference failed to reproduce'
        total+=len(features)
    C.save(C.OUT/'audit.json',dict(state='PASS',retention=retention,records=len(main['records']),
           replay_decisions=total,physics_added=0,optimizer=0))


def entry():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('preflight','native','audit'))
    mode=parser.parse_args().mode
    os.sched_setaffinity(0,{14 if mode=='audit' else 15})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    try:
        C.guard();C.verify_inputs();C.resources_and_space()
        with torch.no_grad():
            dict(preflight=preflight,native=native,audit=audit)[mode](C.protocol())
        C.guard();C.verify_inputs();C.resources_and_space()
    except BaseException:
        C.save(C.OUT/f'{mode}_failure.json',dict(epoch=time.time(),error=traceback.format_exc()))
        raise


if __name__=='__main__':
    from pathlib import Path
    entry()
