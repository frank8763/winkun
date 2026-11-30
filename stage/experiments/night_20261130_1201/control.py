"""Bounded Stage-only CPU admission watchdog and overnight deadline owner."""
from pathlib import Path
import datetime
import fcntl
import json
import os
import subprocess
import time
import traceback
from zoneinfo import ZoneInfo
import stage1130_resources as resources

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT/'stage/docs/night_20261130_1201'


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temporary, path)


def show(unit):
    raw = subprocess.check_output(['systemctl', '--user', 'show', unit,
          '-pMainPID', '-pActiveState', '-pInvocationID', '-pControlGroup'], text=True)
    return dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)


def signal_matching(unit, identity, signal):
    now = show(unit)
    if now['MainPID'] != '0' and now['InvocationID'] == identity:
        subprocess.run(['systemctl', '--user', 'kill', '--kill-whom=all',
                        '--signal=' + signal, unit], check=True)


def main():
    authorization = read(DOC/'AUTHORIZATION.json')
    paused = {}
    with (DOC/'control.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            now = time.time()
            registry = read(DOC/'REGISTERED_UNITS.json')
            units = registry['units']
            owners = registry.get('owners', {})
            state = {unit: show(unit) for unit in units}
            phase = resources.snapshot()
            for unit, current in state.items():
                if current['MainPID'] == '0':
                    paused.pop(unit, None)
                    continue
                owner = owners.get(unit, 'all')
                end = authorization[dict(learning='learning_stop', native='native_stop', all='all_stop')[owner]]
                if now >= end:
                    signal_matching(unit, current['InvocationID'], 'CONT')
                    subprocess.run(['systemctl', '--user', 'stop', unit], check=True)
                    paused.pop(unit, None)
                elif phase['overlap']:
                    if unit not in paused:
                        signal_matching(unit, current['InvocationID'], 'STOP')
                        paused[unit] = current['InvocationID']
                elif unit in paused:
                    signal_matching(unit, paused.pop(unit), 'CONT')
            save(DOC/'CONTROL_STATUS.json', dict(epoch=now,
                 beijing=datetime.datetime.fromtimestamp(now, ZoneInfo('Asia/Shanghai')).isoformat(),
                 units=state, resource_state=phase, paused_stage_units=paused,
                 all_stop=authorization['all_stop']))
            if now >= authorization['all_stop']:
                final = {unit: show(unit) for unit in units}
                assert all(row['MainPID'] == '0' for row in final.values())
                save(DOC/'DEADLINE_DONE.json', dict(epoch=time.time(), units=final,
                     note='Scientific and transport units exited. Agent still owns final handoff and automation deletion.'))
                return
            time.sleep(min(5, max(.1, authorization['all_stop'] - time.time())))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        save(DOC/'CONTROL_FAILURE.json', dict(epoch=time.time(), error=traceback.format_exc()))
        raise
