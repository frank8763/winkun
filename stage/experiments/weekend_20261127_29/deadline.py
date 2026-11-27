"""Single local deadline watchdog; no model, physics, training or network imports."""
from pathlib import Path
import datetime
import json
import os
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / 'stage/docs/weekend_20261127_29'


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    temp = path.with_suffix(path.suffix + '.writing')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def main():
    auth = read(DOC / 'AUTHORIZATION.json')
    save(DOC / 'WATCHDOG_STARTED.json', dict(pid=os.getpid(), epoch=time.time(),
        absolute_all_stop=auth['absolute_all_stop'], native=0, learning=0))
    # A restart never launches science. Only units explicitly registered by this chat
    # may be stopped. The independent unit RuntimeMaxSec also bounds this process.
    while time.time() < auth['absolute_all_stop']:
        if (DOC / 'FINISH_EARLY.json').exists():
            break
        time.sleep(min(10, max(.01, auth['absolute_all_stop'] - time.time())))
    registry = read(DOC / 'REGISTERED_UNITS.json')
    results = []
    for unit in registry['units']:
        assert unit.startswith('stage-') and unit.endswith('.service'), unit
        result = subprocess.run(['systemctl', '--user', 'stop', unit],
            capture_output=True, text=True, timeout=15)
        status = subprocess.run(['systemctl', '--user', 'show', unit,
            '-p', 'MainPID', '-p', 'ActiveState'], capture_output=True, text=True)
        results.append(dict(unit=unit, returncode=result.returncode,
            status=status.stdout, stopped='MainPID=0' in status.stdout))
    save(DOC / 'WATCHDOG_DONE.json', dict(epoch=time.time(), results=results,
        all_registered_units_stopped=all(x['stopped'] for x in results),
        early=(DOC / 'FINISH_EARLY.json').exists(), learning=0, native=0))


if __name__ == '__main__':
    main()
