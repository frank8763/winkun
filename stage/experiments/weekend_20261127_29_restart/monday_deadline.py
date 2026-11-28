"""User-authorized Monday extension control; process metadata only."""
from pathlib import Path
import json
import os
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
WEEK = ROOT / 'stage/docs/weekend_20261127_29'
DOC = WEEK / 'extension_until_monday'


def read(path):
    return json.loads(path.read_text())


def save(name, value):
    path = DOC / name
    temp = path.with_suffix(path.suffix + '.writing')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def props(unit):
    result = subprocess.run(['systemctl', '--user', 'show', unit,
                             '-p', 'MainPID', '-p', 'ActiveState'],
                            capture_output=True, text=True, timeout=10)
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)


def stop(unit):
    assert unit.startswith('stage-') and unit.endswith('.service')
    before = props(unit)
    if before.get('MainPID') == '0' and before.get('ActiveState') == 'inactive':
        return {'unit': unit, 'already_stopped': True, 'stopped': True}
    result = subprocess.run(['systemctl', '--user', 'stop', unit],
                            capture_output=True, text=True, timeout=20)
    after = props(unit)
    return {'unit': unit, 'before': before, 'after': after,
            'returncode': result.returncode,
            'stopped': after.get('MainPID') == '0' and after.get('ActiveState') == 'inactive'}


def main():
    auth = read(DOC / 'AUTHORIZATION.json')
    save('WATCHDOG_STARTED.json', {'pid': os.getpid(), 'epoch': time.time(),
                                  'all_stop': auth['all_stop']})
    done = set()
    while time.time() < auth['all_stop'] and not (DOC / 'USER_STOP.json').exists():
        now = time.time()
        # Old roots retain their original cutoffs; new roots use this extension.
        for folder in [WEEK / 'restart_until_sunday', DOC]:
            limits = read(folder / 'AUTHORIZATION.json')
            for unit, phase in read(folder / 'SCIENTIFIC_OWNER_PHASES.json')['owners'].items():
                cutoff = limits['learning_stop'] if phase == 'learning' else (
                    limits['native_stop'] if phase == 'native' else limits['all_stop'])
                if now >= cutoff and unit not in done:
                    result = stop(unit)
                    save('STOP_' + unit + '.json', result)
                    if result['stopped']:
                        done.add(unit)
        time.sleep(min(10, max(.01, auth['all_stop'] - time.time())))
    units = set(read(WEEK / 'REGISTERED_UNITS.json')['units'])
    units.update(read(DOC / 'REGISTERED_UNITS.json')['units'])
    results = [stop(unit) for unit in sorted(units)]
    results.append(stop('stage-monday-extension-awake.service'))
    save('WATCHDOG_DONE.json', {'epoch': time.time(), 'results': results,
                              'all_stopped': all(row['stopped'] for row in results)})


if __name__ == '__main__':
    main()
