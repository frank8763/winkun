"""Resource metadata only: isolate Stage from other workspace compute jobs."""
from pathlib import Path
import os
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/night_20261130_1201'))
import stage1130_resources as Phase

def snapshot():
    base=Phase.snapshot(); ours={Phase.physical_core(c) for c in range(8,16)}
    rows=[]; excluded=Phase.ancestors(); user=os.getuid()
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) in excluded: continue
        try:
            if p.stat().st_uid!=user: continue
            group=(p/'cgroup').read_text().strip()
            if 'stageovernight.slice' in group: continue
            # Browser/UI shells may carry a process-wide affinity mask over
            # every CPU while doing no experiment work.  The scope is
            # explicitly metadata-only for research processes, so exclude
            # desktop application cgroups before computing overlap.
            if any(token in group for token in (
                    'app-org.chromium.Chromium-',
                    'app-org.mozilla.firefox-',
                    'app-org.gnome.',
                    'app-org.kde.')):
                continue
            cwd=str((p/'cwd').readlink()); args=(p/'cmdline').read_bytes().split(b'\0')
            exe=os.path.basename(os.fsdecode(args[0])); paths=[os.fsdecode(x) for x in args if x.startswith(b'/')]+[cwd]
            project=any(x.startswith('/home/linghu/Documents/Codex/') and not x.startswith(str(ROOT)) for x in paths)
            # UI/browser bridges are not experiment launchers; inspect actual
            # compute/shell workers and all named research service descendants.
            named_service=any(x in group.lower() for x in ('phase-','experiment','research','train-'))
            compute=exe.startswith(('python','julia','matlab','Rscript','mpirun','bwrap','bash','sh'))
            if not named_service and not (project and compute): continue
            cpus=set(); tids=[]
            for t in (p/'task').iterdir():
                try:
                    mask=os.sched_getaffinity(int(t.name)); cpus.update(mask)
                    tids.append(dict(tid=int(t.name),cpus=sorted(mask)))
                except (FileNotFoundError,ProcessLookupError): pass
            overlap=[c for c in sorted(cpus) if Phase.physical_core(c) in ours]
            rows.append(dict(pid=int(p.name),startticks=(p/'stat').read_text().rsplit(')',1)[1].split()[19],
                executable=exe,cgroup=group,threads=tids,physical_overlap_cpus=overlap))
        except (PermissionError,FileNotFoundError,ProcessLookupError): continue
    return dict(stage_cpus=list(range(8,16)),stage_physical_cores=sorted(ours),
                other_compute_metadata=rows,phase_snapshot=base,
                overlap=base['overlap'] or any(x['physical_overlap_cpus'] for x in rows),
                scope='Workspace compute processes and research services; no research content; UI applications excluded')

def require_available():
    value=snapshot()
    if value['overlap']: raise RuntimeError('Other research line overlaps Stage physical cores')
    return value
