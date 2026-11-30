"""Start only this authorized night's deadline and awake controls."""
from pathlib import Path
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT/'stage/docs/night_20261130_1201'
HERE = Path(__file__).resolve().parent


def show(unit):
    raw = subprocess.check_output(['systemctl', '--user', 'show', unit, '-pId', '-pMainPID',
          '-pActiveState', '-pInvocationID', '-pAllowedCPUs', '-pMemoryMax'], text=True)
    return dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)


def main():
    a = json.loads((DOC/'AUTHORIZATION.json').read_text())
    assert a['storage_expansion_approved'] and time.time() < a['all_stop']
    assert not (DOC/'CONTROL_LAUNCH.json').exists()
    remaining = a['all_stop'] - time.time()
    receipts = {}
    for unit, command in [
        (a['control_units'][0], ['/usr/bin/python3', str(HERE/'control.py')]),
        (a['control_units'][1], ['systemd-inhibit', '--what=sleep:idle', '--mode=block',
         '--who=Stage overnight', '--why=Authorized bounded Stage overnight experiment',
         '/usr/bin/sleep', str(remaining)])]:
        assert show(unit)['MainPID'] == '0'
        subprocess.run(['systemd-run', '--user', '--quiet', '--unit=' + unit,
             '-p', 'Type=exec', '-p', 'AllowedCPUs=15', '-p', 'CPUAffinity=15',
             '-p', 'CPUQuota=10%', '-p', 'Nice=19', '-p', 'MemoryMax=128M',
             '-p', 'MemorySwapMax=0', '-p', f'RuntimeMaxSec={remaining+10}',
             '-p', 'KillMode=control-group',
             '-p', f'StandardOutput=append:{DOC/"control.log"}',
             '-p', f'StandardError=append:{DOC/"control.log"}', *command], check=True)
        row = show(unit)
        if row['MainPID'] != '0':
            proc = Path('/proc', row['MainPID'])
            row.update(startticks=(proc/'stat').read_text().rsplit(')', 1)[1].split()[19],
                       cgroup=(proc/'cgroup').read_text())
        receipts[unit] = row
    (DOC/'CONTROL_LAUNCH.json').write_text(json.dumps(dict(epoch=time.time(), controls=receipts), indent=2)+'\n')
    print(json.dumps(receipts), flush=True)


if __name__ == '__main__':
    main()
