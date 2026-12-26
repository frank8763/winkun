"""Pause only the tracked Stage children until the reserved cores clear."""

from contextlib import contextmanager
import json
import signal
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def pause_on_overlap(runner, run):
    supervisor = runner.supervisor
    subprocess = runner.subprocess
    children = []

    def start(*args, **kwargs):
        child = subprocess.Popen(*args, **kwargs)
        children.append(child)
        return child

    def check():
        conflicts = supervisor.overlapping_pids()
        if not any(conflicts.values()):
            return
        active = [child for child in children if child.poll() is None]
        for child in active:
            child.send_signal(signal.SIGSTOP)
        progress = runner.core.read(run / "PROGRESS.json")
        stop = progress["roles_deadline_epoch"]
        with (run / "RESOURCE_PAUSES.jsonl").open("a") as stream:
            stream.write(json.dumps({"event": "pause", "conflicts": conflicts, "deadline": stop,
                                     "pids": [child.pid for child in active]}) + "\n")
        isolated_for = supervisor.wait_for_clear_cores(stop)
        for child in active:
            if child.poll() is None:
                child.send_signal(signal.SIGCONT)
        with (run / "RESOURCE_PAUSES.jsonl").open("a") as stream:
            stream.write(json.dumps({"event": "resume", "isolation_seconds": isolated_for}) + "\n")

    with patch.object(runner, "subprocess", SimpleNamespace(Popen=start, check_output=subprocess.check_output)):
        with patch.object(supervisor, "check_resources", check):
            yield
