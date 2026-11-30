"""Read process metadata and stop only registered Stage units on CPU overlap."""
from functools import lru_cache
from pathlib import Path
import json
import os
import subprocess

STAGE_CPUS = tuple(range(8, 16))
STAGE_ROOT = Path(__file__).resolve().parents[3]
PHASE_PARENT = Path('/home/linghu/Documents/Codex/2026-10-31/new-chat')


@lru_cache(maxsize=None)
def physical_core(cpu):
    topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    return tuple((topology / name).read_text().strip()
                 for name in ('physical_package_id', 'core_id'))


def ancestors():
    found = set()
    pid = os.getpid()
    while pid > 1 and pid not in found:
        found.add(pid)
        try:
            # comm can contain spaces, so split fields after its closing parenthesis.
            fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
            pid = int(fields[1])
        except (FileNotFoundError, PermissionError, ValueError):
            break
    return found


def phase_path(value):
    path = Path(value)
    return path.is_absolute() and str(path).startswith(str(PHASE_PARENT) + '/phase-')


def snapshot():
    excluded = ancestors()
    ours = {physical_core(cpu) for cpu in STAGE_CPUS}
    found = []
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name) in excluded:
            continue
        try:
            args = (process / 'cmdline').read_bytes().split(b'\0')
            paths = [arg.decode(errors='replace') for arg in args if arg.startswith(b'/')]
            try:
                paths.append(str((process / 'cwd').readlink()))
            except (PermissionError, FileNotFoundError):
                pass
            if not any(phase_path(path) for path in paths):
                continue
            allowed = set()
            for thread in (process / 'task').iterdir():
                try:
                    allowed.update(os.sched_getaffinity(int(thread.name)))
                except ProcessLookupError:
                    pass
            overlap = sorted(cpu for cpu in allowed if physical_core(cpu) in ours)
            found.append(dict(pid=int(process.name), allowed_cpus=sorted(allowed),
                              stage_physical_overlap=overlap))
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
    return dict(stage_cpus=list(STAGE_CPUS), phase_process_metadata_only=found,
                overlap=any(row['stage_physical_overlap'] for row in found))


def require_available():
    state = snapshot()
    if state['overlap']:
        raise RuntimeError('Stage admission waits for physically separate CPU resources')
    return state


if __name__ == '__main__':
    print(json.dumps(require_available(), indent=2))
