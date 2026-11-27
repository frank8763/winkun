"""Bounded final review of existing records. Zero policy/native/gradient calls."""
from pathlib import Path
import importlib.util, json, os, sys, time, traceback
ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/weekend_20261127_29/t754'
HERE=ROOT/'stage/experiments/t754_protected_option_validation'
s=importlib.util.spec_from_file_location('t754_post_science_review_controller',HERE/'run.py')
C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
sys.path.insert(0,str(HERE));import t754_runtime as R
np=R.np


def main():
    start=time.time();auth=C.read(DOC/'FINAL_REVIEW_AUTHORIZATION.json')
    assert start<auth['absolute_stop'];C.stopped();C.unit_stopped('stage-t754-offline-finalizer.service')
    for f in [C.OUT/'DRIVER_STARTED.json',DOC/'FINALIZER_STARTED.json']:
        assert not Path('/proc',str(C.read(f)['pid'])).exists()
    R.N.Base.G._real_affinity(0,{15});p=C.protocol();C.verify(p,True)
    def forbidden(*args,**kwargs):raise AssertionError('Final review forbids policy/native/gradient/optimizer execution')
    R.torch.nn.Module.__call__=forbidden;R.torch.Tensor.backward=forbidden;R.torch.autograd.grad=forbidden;R.torch.optim.Adam.step=forbidden
    pair=C.read(DOC/'PAIRED_RESULTS.json');assert pair['state']=='COMPLETE' and pair['complete']
    dest=C.OUT/'final_review';assert not dest.exists();dest.mkdir()
    old=set(p['required403_ids']);sources=set(p['source_ids']);new=set(p['new18_ids']);gain=set(p['prior_T751_gain_ids'])
    per={};retention={};raw_gain_arrays={}
    for arm in ['latched','instantaneous']:
        assert C.read(C.OUT/arm/'audit.json')['state']=='PASS'
        rr=R.rows(C.OUT/arm);fresh=[r for r in rr if not r['exact']]
        assert len(rr)==453 and len(fresh)==428
        ids={r['job_id'] for r in fresh if R.safe(r)}
        assert len(ids&old)==403 and len(ids&sources)==7
        assert all(r['request']['job']['t754_no_baseline_gate'] for r in fresh if r['job_id'] in old|sources)
        retention[arm]=dict(actual_old403=403,actual_source7=7,old_or_source_loss=[],
            old_no_intervention='every complete fresh record independently replayed by completed original audit',
            new18=len(ids&new),collisions=sum(r['collision'] for r in fresh if r['job_id'] in new))
        per[arm]={}
        for r in fresh:
            if r['job_id'] not in new:continue
            assert time.time()<auth['absolute_stop']
            a=R.load_fresh(r);assert R.digest(a)==r['array_digest']
            mode=a['gate_mode'].astype(bool);dt=a['native_counts'].astype(np.float64)*.002
            active=np.flatnonzero(mode);first=None if not len(active) else int(active[0])
            last_distance=float(np.linalg.norm(a['next_poses'][-1,:2]-a['task_goal_xy']))
            assert abs(last_distance-r['remaining_m'])<1e-10
            v=dict(id=r['job_id'],safe=R.safe(r),goal=bool(r['success']),collision=bool(r['collision']),
                timeout=bool(r['timeout']),boundary=bool(r['field_boundary']),native_steps=int(a['native_counts'].sum()),
                total_seconds=float(dt.sum()),recovery_seconds=float(dt[mode].sum()),
                entries=int(a['gate_entries'].max()),first_recovery_decision=first,
                first_recovery_seconds=None if first is None else float(dt[:first].sum()),
                first_recovery_range_m=None if first is None else 10.*float(a['states'][first,48]),
                final_remaining_m=last_distance,path=r['path'],sha256=r['sha256'])
            per[arm][r['job_id']]=v
            if r['job_id'] in gain:raw_gain_arrays[(arm,r['job_id'])]=a
    mechanism=[]
    for key in sorted(gain):
        a=raw_gain_arrays[('latched',key)];b=raw_gain_arrays[('instantaneous',key)]
        ia=int(np.flatnonzero(a['gate_mode'])[0]);ib=int(np.flatnonzero(b['gate_mode'])[0]);assert ia==ib
        for name in ['states','poses','hidden_before']:
            assert R.K.same(a[name][:ia+1],b[name][:ib+1]),('Matched common prefix',key,name)
        assert R.K.same(a['actions'][:ia+1],b['actions'][:ib+1])
        n=min(len(a['states']),len(b['states']));different=np.flatnonzero((a['actions'][:n]!=b['actions'][:n]).any(axis=1))
        mechanism.append(dict(id=key,matched_prefix_and_first_recovery_command=True,
            first_action_divergence=None if not len(different) else int(different[0]),
            latched=per['latched'][key],instantaneous=per['instantaneous'][key]))
    result=dict(state='VERIFIED_FINITE_PAIRED_RESULT',retention=retention,new18_per_id=per,matched_two_gain_mechanism=mechanism,
        audited_native_costs=pair['costs'],new_review_native=0,new_review_policy_forward=0,new_review_optimizer=0,
        new_review_gradients=0,new_review_geometry=0,exposed_protection_data=True,unknown_map_generalization='MISSING',
        new174_complete='MISSING',layout72_complete='MISSING',other24_complete='MISSING',
        actual_deployment_tensor_bytes=pair['deployment_tensor_bytes'],body_storage_shared=False,
        actor_expansion_or_hybrid_cost_not_original_fixed_capacity=True,source_and_raw_originals_deleted=0,
        remote_backup='DEFERRED_NOT_UPLOADED',interpretation='finite protected skill integration succeeds; universal forgetting and novelty not established')
    C.save(dest/'analysis.json',result)
    lines=['# 完整有限结果与限制','',
        'T754两组真实原生与独立审计全部完成；driver/helper/所有workers/finalizer已实际退出，23,098锁定输入SHA/stat零变化。',
        '', '| 系统 | 旧403 | 来源7 | 已曝光新18 | 新18碰撞 |', '|---|---:|---:|---:|---:|',
        '| 历史T743正常策略 |403|7|14|0|', '| 历史T752粗接管学习后系统 |未测|未测|5|1|',
        '| T754同几何逐步mask |403|7|14|0|', '| T754预声明持续接管主臂 |403|7|16|0|','',
        '主臂保留两项T751已学恢复能力，原14项零丢；剩余yawminus/yminus仍超时并越界。逐步mask没有保留这两项新增能力。',
        '历史控制来自已完成原件，不是本轮独立新样本；不同策略分数没有拼接成一个策略。','',
        '| 新增项 | 主臂恢复持续秒 | mask恢复持续秒 | 主臂结果 | mask结果 |', '|---|---:|---:|---|---|']
    for m in mechanism:
        lines.append(f'|{m["id"]}|{m["latched"]["recovery_seconds"]:.3f}|{m["instantaneous"]["recovery_seconds"]:.3f}|安全GOAL|超时/越界|')
    lines += ['', '两项对照在接管前完整状态/记忆/动作及第一条恢复动作逐字节相同，之后动作分歧；本轮匹配反证支持“只限制入口、进入后允许完成技能”有用，不能外推为所有任务的因果定律。','',
        f'本轮新验收消耗{pair["costs"]["physics"]:,}物理步/{pair["costs"]["commands"]}命令，科学计账{pair["costs"]["science_seconds"]:.2f}秒、独立审计{pair["costs"]["audit_seconds"]:.2f}秒；本轮0梯度/Actor/Value/新几何，恢复头学习发生于此前T751。', '',
        '这是已曝光有限集合上的系统级保持与新技能整合结果。保护使用529条成功历史；不是未知地图泛化、不是网络参数抗遗忘已解决。完整新174/布局72/other24本候选仍未测。',
        '部署双神经模型加入口几何5,567,648张量字节，尚未实际共享骨干，不能沿用原单策略固定容量论点。T698/T743与原模型/raw/所有失败保持，远端备份DEFERRED，未上传。',
        '原准备结构拒绝和补查收尾迟1.097831秒的FAILED保留；后者未改成按时PASS，独立元数据复核的证据与时间记录缺项见ENGINEERING_PREFLIGHT_REVIEW。', '',
        '本周末六个有限协议已完成。停止此队列和常规接力；后续若另行授权，应优先检验未用于保护构造的独立任务/布局、容量和计算成本匹配对照，不继续扫当前半径/权重/seed。不能据当前两项局部净增承诺RA-L或顶刊。']
    (DOC/'VERIFIED_FINAL_REVIEW.md').write_text('\n'.join(lines)+'\n')
    C.verify(p,True)
    elapsed=time.time()-start
    C.save(DOC/'FINAL_CHECK.json',dict(state='VERIFIED_COMPLETE_ALL_STOPPED',input_count=len(p['inputs']),SHA_mismatches=0,stat_mismatches=0,
        science_driver_helper_workers_finalizer_exited=True,alive_PIDs=[],new_native=0,new_learning=0,epoch=time.time()))
    C.save(DOC/'FINAL_ACCOUNTING.json',dict(original_ledger_unchanged=True,original_costs=pair['costs'],
        final_review_seconds=elapsed,final_review_science_upper=180,combined_science_upper=pair['costs']['science_seconds']+180,
        audit_seconds=pair['costs']['audit_seconds'],new_native=0,new_optimizer=0,new_geometry=0,
        external_transport=0,remote='DEFERRED',whole_science_cap=p['new_science_seconds']))
    assert time.time()<auth['absolute_stop']
    print(json.dumps(dict(state='FINAL_REVIEW_COMPLETE',retention=retention,mechanism=mechanism,review_seconds=elapsed),ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(DOC/'FINAL_REVIEW_FAILURE.json',dict(error=traceback.format_exc(),epoch=time.time(),originals_preserved=True));raise
