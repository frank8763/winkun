"""Independently check the two T827 resets in a fresh worker directory."""

import json
import os
from pathlib import Path
import resource
import time

import supervise_model_validation as supervisor
import t827_prospective_resets as experiment


def run():
    experiment.DOC /= "audit_recovery"
    experiment.RUN = experiment.RUN.with_name("t827_prospective_resets_audit_recovery")
    auth = experiment.read(experiment.DOC / "AUTHORIZATION.json")
    original = experiment.read(experiment.ROOT / auth["original_main"])
    experiment.RUN.mkdir()
    resource.setrlimit(resource.RLIMIT_FSIZE, (auth["max_file_bytes"], auth["max_file_bytes"]))
    progress = dict(state="INCOMPLETE", native_physics_steps=0, optimizer_steps=0, roles={})
    started = time.time()
    pid = os.getpid()
    stat = Path(f"/proc/{pid}/stat").read_text()
    progress["roles"]["audit"] = dict(pid=pid, startticks=stat.rsplit(")", 1)[1].split()[19])
    try:
        supervisor.RUN = experiment.RUN
        progress["runs_bytes_before"] = supervisor.verify_admission(auth)
        locked = experiment.read(experiment.DOC / "RESET_DRAFT.json")
        assert locked == experiment.build()
        jobs = {"tasks": {name: {"job": job} for name, job in locked["tasks"].items()}}
        with (experiment.RUN / "INPUT_CONTRACT.json").open("x") as stream:
            json.dump(jobs, stream, indent=2, allow_nan=False)
            stream.write("\n")
        result = experiment.measure(audit=True)
        with (experiment.RUN / "audit_result.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        timing = {"elapsed_seconds", "isolation_sampled_seconds"}
        assert {k: v for k, v in original.items() if k not in timing} == {
            k: v for k, v in result.items() if k not in timing
        }
        progress.update(state="INDEPENDENT_AUDIT_PASS", scientific_state=result["state"])
    except BaseException as error:
        progress["error"] = str(error)
        raise
    finally:
        progress["roles"]["audit"]["elapsed_seconds"] = time.time() - started
        with (experiment.RUN / "PROGRESS.json").open("x") as stream:
            json.dump(progress, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    run()
