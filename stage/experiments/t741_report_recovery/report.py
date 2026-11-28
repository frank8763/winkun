"""Metadata-only recovery of T741 report; preserves locked code and all originals."""
import collections
import datetime
import hashlib
import json
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / 'stage/runs/t741_stochastic_recovery'
DOC = ROOT / 'stage/docs/overnight_20261126_27/t741'

def read(path):
    return json.loads(pathlib.Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def main():
    start = time.time()
    final = read(OUT / 'FINAL_REPORT.json')
    assert final['state'] == 'COMPLETE'
    for unit in ['stage-t741.service', 'stage-t741-offline-finalizer.service']:
        state = subprocess.check_output(['systemctl', '--user', 'show', unit, '-p', 'MainPID', '-p', 'ActiveState'], text=True)
        assert 'MainPID=0' in state and 'ActiveState=inactive' in state
    ids = final['scientific_pids'] + [read(OUT / 'DRIVER_STARTED.json')['pid'], read(DOC / 'FINALIZER_STARTED.json')['pid']]
    assert not any(pathlib.Path('/proc', str(pid)).exists() for pid in ids)
    p = read(OUT / 'protocol.json')
    ref = p['_input_manifest']
    assert sha(ref['path']) == ref['sha256']
    inputs = read(ref['path'])
    mismatches = sum(sha(row[0]) != row[1] for row in inputs)
    assert mismatches == 0
    ref = p['_study_data']
    assert sha(ref['path']) == ref['sha256']
    p.update(read(ref['path']))
    assert read(OUT / 'training_pair/audit.json')['state'] == 'PASS'
    arms = {}
    for arm in ['nominal_control', 'qualified_augmentation']:
        assert read(OUT / arm / 'audit.json')['state'] == 'PASS'
        arms[arm] = {}
        for key in ['old403', 'exposed174', 'prospective24']:
            folder = OUT / (arm + '_' + key)
            s, a = read(folder / 'summary.json'), read(folder / 'audit.json')
            assert s['state'] == 'COMPLETE' and a['state'] == 'PASS'
            assert len(set(s['success_ids'])) == s['success']
            entry = {k: s[k] for k in ['total', 'success', 'success_ids', 'collision_ids', 'timeout_ids', 'boundary_ids']}
            entry['audit'] = 'PASS'
            if key == 'exposed174':
                entry['training12'] = len(set(s['success_ids']) & set(p['training_ids']))
                entry['development6'] = len(set(s['success_ids']) & set(p['validation_ids']))
            # A file inventory is not a per-model outcome. Do not synthesize baseline success.
            entry['baseline_comparison'] = 'NOT_COMPUTED_IN_THIS_RECOVERY'
            arms[arm][key] = entry
    paired = {}
    for key in ['old403', 'exposed174', 'prospective24']:
        a, b = (arms[arm][key] for arm in arms)
        aa, bb = set(a['success_ids']), set(b['success_ids'])
        paired[key] = {'gained': sorted(bb-aa), 'lost': sorted(aa-bb), 'net': len(bb)-len(aa), 'collision_difference': len(b['collision_ids'])-len(a['collision_ids'])}
    result = dict(state='VERIFIED_SCIENTIFIC_RESULTS_REPORT_RECOVERED', original_finalizer_failure_preserved=True,
        original_finalizer_done=False, all_processes_exited=True, input_count=len(inputs), input_sha_mismatches=mismatches,
        arms=arms, paired=paired, scientific_cost=read(OUT/'LEDGER.json')['totals'], scientific_finished_epoch=final['epoch'],
        new_optimizer=0, new_native=0, network_requests=0, remote_backup='DEFERRED',
        metadata_elapsed_seconds=time.time()-start, retained='T698', epoch=time.time())
    (DOC/'REPORT_RECOVERY.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    text = ['# T741 verified results after metadata report recovery', '',
        'Scientific work COMPLETE; both independent training audits and all six behavior panels PASS. All registered processes and units exited. Original finalizer FAILED with KeyError(success): old403 baseline_rows are file inventory records, not outcome records. Original locked code, error, ledger and scientific outputs are preserved. This independent report uses actual audited arm outcomes and computes only direct arm comparisons.', '',
        '| Arm | old403 | new174 | new collisions | other24 | train12 | dev6 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm, panels in arms.items():
        n = panels['exposed174']
        text.append(f"| {arm} | {panels['old403']['success']} | {n['success']} | {len(n['collision_ids'])} | {panels['prospective24']['success']} | {n['training12']} | {n['development6']} |")
    text += ['', 'Qualified recovery augmentation improves this matched control by 11 old and 4 new successes, with 3 fewer new collisions; other24 is unchanged. Training12 decreases from 8 to 7 and development6 stays 2. This is a small one-seed data-intervention benefit, not solved forgetting, new-map generalization, statistical superiority, or a promoted model. Starting BC policy lacks a complete old403/new174 baseline, so these numbers do not establish before/after forgetting from that policy. T698 remains retained.', '',
        f"All {len(inputs)} locked input SHA256 values verified. No repeated training/native, no new network requests, no original deletion. Original offline finalizer failure remains; remote backup and its unfinished restore index are not claimed complete."]
    (DOC/'RECOVERED_FINDINGS.md').write_text('\n'.join(text)+'\n')
    status = ROOT/'stage/docs/RESEARCH_STATUS.md'
    prefix = '2026-11-27 T741完整科学结果已复核，全部进程退出：名义old260/403、新81/174碰撞45、other8/24；恢复增强old271/403、新85/174碰撞42、other8/24，train12为8→7、dev6为2→2。训练独立与六行为audit均PASS，15375输入SHA0变化。原自动finalizer因旧baseline文件清单缺success字段FAILED，保留原错误；独立metadata-only报告已恢复，无新学习/native、无晋升，T698保留。详见overnight_20261126_27/t741/RECOVERED_FINDINGS.md与REPORT_RECOVERY.json；remote仍DEFERRED，无自动下一实验。\n\n'
    old = status.read_text()
    if not old.startswith(prefix):
        status.write_text(prefix+old)
    print(json.dumps({'state':result['state'], 'input_count':len(inputs), 'sha_mismatches':mismatches, 'elapsed':result['metadata_elapsed_seconds'], 'paired_counts':{k:{'gained':len(v['gained']),'lost':len(v['lost']),'net':v['net']} for k,v in paired.items()}}))

if __name__ == '__main__':
    main()
