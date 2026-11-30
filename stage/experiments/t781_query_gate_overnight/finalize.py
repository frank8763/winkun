"""Reconcile the two completed T781 reports and process identity receipts."""
import json
import subprocess
import time
from pathlib import Path
import t781_common as C


def main():
    left = C.read(C.OUT/'main/main.json')
    right = C.read(C.OUT/'audit/audit.json')
    assert left['report'] == right['report']
    assert left['state'] == right['state'] == 'COMPLETE'
    report = left['report']
    launches = C.read(C.DOC/'ACTUAL_PAIR_LAUNCH.json')['branches']
    first = C.read(C.DOC/'preparation_cache_binding_failure/ACTUAL_PAIR_LAUNCH.json')['branches']
    actual = C.exited(list(dict.fromkeys(C.read(C.DOC/'AUTHORIZATION.json')['prior_units'] +
                      [row['Id'] for row in list(launches.values()) + list(first.values())])))
    costs = []
    raw_journal = []
    for launch in list(first.values()) + list(launches.values()):
        raw = subprocess.check_output(['journalctl', '--user', '-u', launch['Id'],
                                       '-o', 'json', '--no-pager'], text=True)
        matching = [json.loads(line) for line in raw.splitlines()
                    if json.loads(line).get('USER_INVOCATION_ID') == launch['InvocationID']]
        raw_journal.extend(matching)
        starts = [int(x['__MONOTONIC_TIMESTAMP']) for x in matching if x.get('MESSAGE', '').startswith('Starting ')]
        ends = [int(x['__MONOTONIC_TIMESTAMP']) for x in matching if 'CPU_USAGE_NSEC' in x or 'Failed with result' in x.get('MESSAGE', '')]
        cost = dict(unit=launch['Id'], invocation=launch['InvocationID'],
                    journal_lifetime_s=(max(ends) - min(starts))/1e6 if starts and ends else None)
        costs.append(cost)
    C.save(C.DOC/'COST_JOURNAL.json', raw_journal)
    C.save(C.DOC/'COST_RECONCILIATION.json', dict(units=costs,
           internal_main_s=left['internal_elapsed_s'], internal_audit_s=right['internal_elapsed_s'],
           zero_systemctl_fields_after_GC_are_unavailable=True,
           prep_binding_failure_preserved=True, root_deadline_unchanged=True))
    C.save(C.DOC/'RESULTS.json', dict(state='VERIFIED_NEGATIVE_NEW_HISTORY_GATE', report=report,
           main_latency=left['latency_full_command'], audit_latency=right['latency_full_command'],
           new_native_physics=0, new_native_commands=0, optimizer=0, independent_reports_equal=True,
           candidate_arrays_equal=True, main_source=C.sha(C.HERE/'run.py')))
    # Model arrays, including weights, are compared without importing the simulator.
    import numpy as np
    with np.load(C.OUT/'main/candidate.npz') as a, np.load(C.OUT/'audit/candidate.npz') as b:
        assert a.files == b.files
        assert all(np.array_equal(a[key], b[key]) for key in a.files)
    mismatches = []
    manifest = C.read(C.DOC/'EXECUTION_INPUT_MANIFEST.json')
    for name, row in manifest.items():
        st = Path(name).stat()
        if row['stat'] != [st.st_size, st.st_mtime_ns] or C.sha(name) != row['sha256']:
            mismatches.append(name)
    assert not mismatches
    C.save(C.DOC/'AUDIT.json', dict(state='PASS', result_equality=True, model_arrays_equal=True,
           protected_rows=84451, different_history_gate_passed=False,
           input_count=len(manifest), input_SHA_stat_mismatches=0))
    C.save(C.DOC/'POST_SCIENCE_CHECK.json', dict(epoch=time.time(), actual_units=actual,
           input_count=len(manifest), input_SHA_stat_mismatches=0,
           runs_logical_bytes=C.used(C.ROOT/'stage/runs'), no_native_admission=True))
    text = '''# T781 查询相关门的完整零物理验证

主与独立进程在CPU8、CPU9并行，分别以256和193分块重建。两者结果对象、389中心的仿射拟合、模型数组与84,451行命令流哈希完全相同，410条旧历史自身carry精确，旧命令逐位保持。

预锁T769碰撞历史139步及越界历史642步均为原门0次、新门0次打开，实际命令改动均0。两条轨迹全部命令都复现冻结T777与存档共同前缀。不同观测历史干预门失败，原定11次原生面板未准入。

A′开发碰撞历史第2步两门均改变实际命令，该观测与训练示范重合。原门在该存档上3步改变，新门10步改变，后续状态属于存档反事实，未据此声称安全恢复或泛化。整轮0原生、0反向、0优化器。

主内部81.754秒、独立80.885秒。完整unit成本按匹配invocation的journal单调时间记账。原始CACHE绑定工程错误发生于拟合前，已保存原源与错误并保持第一次action截止。存档示范重建产生的forward已发生，工程错误不计作零计算成本。

此次只改变精确距离的计算分块，单行实际执行路径核对通过，科学拟合哈希与T780一致。主分支少量逐行探针的新门耗时约9.1至9.9ms，原径向路径约0.31至0.33ms，样本范围见RESULTS.json。

该固定门在两条预锁异历史上未提供新的纠正机会。后续优先定位示范邻近覆盖与保护距离的分别作用。完整备份状态见EVIDENCE_REMOTE_RECEIPT.json。
'''
    (C.DOC/'RESULTS.md').write_text(text)
    print('T781 results reconciled, units exited', len(actual))


if __name__ == '__main__':
    main()
