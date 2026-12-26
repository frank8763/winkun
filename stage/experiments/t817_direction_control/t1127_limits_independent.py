"""Independent scalar readback by named actuator and joint. No static forward or stepping."""
from pathlib import Path
import math,json,struct,gzip,hashlib,traceback,statistics
import t1091_r1_exporter as x
from t1091_r1_cold import action
O=x.RUNS/'t1127_mirror'
def main(g):
    import mujoco as mj
    plan=x.read(O/'LIMIT_PLAN.json')
    for k,h in plan['pins'].items():
        g.check()
        assert hashlib.sha256((x.ROOT/k).read_bytes()).hexdigest()==h
    r=x.read(O/'LIMIT.json')
    assert r['plan_sha']==x.sha(O/'LIMIT_PLAN.json')
    mod=mj.MjModel.from_binary_path(str(x.V1/'assets/phase10_original_scene.mjb'))
    motors=['left_front_steer_act','right_front_steer_act','left_rear_wheel_act','right_rear_wheel_act']
    ids=[mod.actuator(s).id for s in motors]
    ranges=[mod.actuator(s).ctrlrange.tolist() for s in motors]
    joints=[mod.joint(side+'_front_steer_joint') for side in ['left','right']]
    indices=[int(j.qposadr[0]) for j in joints]
    assert [j.range.tolist() for j in joints]==r['binary_steer_joint'] and ranges==r['binary_ctrl']
    assert all(int(mod.actuator_trnid[i,0])==j.id for i,j in zip(ids[:2],joints))
    errors=[];summary={};count=0
    for group,folder,offset in [('L','t1109_fork',100),('H','t1124_two',400)]:
        base=x.RUNS/folder
        support=x.read(base/'verify/RESULT.json')['cards']
        assert len(support)==32
        entr=[];end=[];total=beyond=runtime=static=0;episodes=0;peaks=[]
        for i,n in enumerate(sorted(support)):
            g.check()
            lim=support[n]['limits']
            assert lim['actuator_indices']==ids and lim['joint_qpos'][:2]==indices and lim['ctrl']==r['native_ctrl']
            for k,s in enumerate([-.9,.9]):
                a=list(struct.unpack('2f',struct.pack('2f',.76,s)))
                _,unc,v,_=action(a,lim)
                _,_,w,_=action(a,{**lim,'ctrl':ranges})
                for key,vec in [('native',v),('binary',w),('unclipped',unc),('delta',[b-c for b,c in zip(v,w)])]:
                    errors.extend(abs(a-b) for a,b in zip(vec,r['versions'][k][key]))
                if k==0:requested,env,plain=a,v,w
            key=group+'_'+n
            p=base/'physical'/('slot'+str(i%16))/(n+'-B0')/'ticks.jsonl.gz'
            assert str(p.relative_to(x.ROOT))==plan['cases'][key]['path']
            witness=r['rows'][key];first=None;hits=run=bare=0;peak=worst=0.
            with gzip.open(p,'rb') as f:
                for step in range(1,601):
                    z=json.loads(next(f));count+=1
                    assert z['step']==step and abs(z['time']-step*.002)<=1e-10
                    if step<=offset:continue
                    assert z['entered']==requested
                    a,b=[z['qpos'][j] for j in indices]
                    ctrl=z['ctrl']
                    er=max(abs(env[j]-ctrl[j]) for j in range(4))
                    run+=int(er<=1.e-10);worst=max(worst,er)
                    bare+=int(all(abs(plain[j]-ctrl[j])<=1e-10 for j in range(4)))
                    peak=max(peak,abs(b))
                    if not ranges[1][0]<=b<=ranges[1][1]:
                        hits+=1
                        if first is None:first=step-offset
            assert (witness['n'],witness['matches'],witness['beyond'],witness['first'])==(600-offset,dict(native=run,binary=bare),hits,first)
            for v,w in zip([a,b,a-ctrl[0],b-ctrl[1],peak,worst],witness['final_rad']+witness['end_error_rad']+[witness['max_abs_actual_rf'],witness['worst_native_error']]):errors.append(abs(v-w))
            if first is not None:entr.append(first)
            end.append(b);peaks.append(peak)
            total+=600-offset;runtime+=run;static+=bare;beyond+=hits;episodes+=1
        summary[group]=dict(episodes=episodes,steps=total,registered_matches=runtime,bare_matches=static,rf_outside_bare_steps=beyond,
              rf_ever_outside_bare=len(entr),first_step_min_median_max=[min(entr),statistics.median(entr),max(entr)] if entr else [],
              rf_terminal_min_median_max=[min(end),statistics.median(end),max(end)],max_rf_angle_abs=max(peaks))
    assert count==38400 and sum(z['steps'] for z in summary.values())==22400 and max(errors)<=1e-10
    out=dict(status='PASS_LIMIT_RECONSTRUCTION',entry='FAIL_UNCHANGED',summary=summary,max_error=max(errors),old_steps=count,
          result_sha=x.sha(O/'LIMIT.json'),physics=0,resources=g.stats(),**x.identity(),**x.BASE)
    x.write(O/'LIMIT_INDEPENDENT.json',out)
    print(out)
if __name__=='__main__':
    with x.locked():
        g=x.Guard()
        x.write(O/'LIMIT_AUDIT_START.json',dict(result_sha=x.sha(O/'LIMIT.json'),**x.identity()))
        try:main(g)
        except BaseException:
            x.write(O/'FAILED_LIMIT_AUDIT.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
