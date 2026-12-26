"""Reuse the Stage gate fault injections and seal the earlier geometry contract."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import memory_weighted_east_extension_12100_signed_steer as entry
import memory_weighted_east_extension_12100_signed_steer_audit as cold
import memory_weighted_east_extension_13900_signed_steer_check as prior

core, cycle = entry.core, entry.cycle
FORK_ERRORS = prior.FORK_ERRORS | {"fork_clock": "integral_12100"}
RESUME_ERRORS = prior.RESUME_ERRORS | {"resume_integral_clock": "integral_12200"}


def check_role(role, deadline):
    root, source, _, _, _ = entry.source_inputs()
    cold.zero_geometry_contract(root, source)
    with patch.multiple(prior, entry=entry, cold=cold, __file__=__file__, D=entry.DECISION,
                        FORK=entry.FORK, RESUME=entry.RESUME, FORK_ERRORS=FORK_ERRORS, RESUME_ERRORS=RESUME_ERRORS):
        prior.check_role(role, deadline)


def verify():
    resources = entry.RESOURCES
    cycle.quiet()
    assert not any(path.exists() for path in (entry.PREP, entry.DOC, entry.RUN))
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().removeprefix("0::").lstrip("/")
    assert int((group / "memory.max").read_text()) == resources["memory_max_bytes"]
    assert int((group / "memory.swap.max").read_text()) == resources["swap_max_bytes"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    used = int(subprocess.check_output(["du", "-sb", str(core.supervisor.RUNS)]).split()[0])
    assert used + resources["run_bytes_max"] + resources["disk_reserve_bytes"] < resources["global_guard_bytes"]
    assert shutil.disk_usage(cycle.ROOT).free > resources["min_free_bytes"]
    start = time.time()
    seconds = core.supervisor.wait_for_clear_cores(start + resources["admission_limit_s"])
    entry.PREP.mkdir()
    try:
        for role, cpu in resources["role_cpus"].items():
            deadline = min(start + resources["total_computation_limit_s"], time.time() + resources["role_limit_s"])
            subprocess.run(["taskset", "-c", str(cpu), sys.executable, str(Path(__file__).resolve()),
                            role, str(deadline)], check=True, timeout=max(1., deadline-time.time()))
        first, second = (entry.PREP / f"{role}_result.json" for role in ("main", "audit"))
        assert first.read_bytes() == second.read_bytes(), "independent_zero_physics_disagreement"
        result = cycle.read(first)
        pins = result.pop("inputs_sha256")
        cycle.write(entry.LOCK, dict(state="EAST_12100_INPUTS_LOCKED", inputs_sha256=pins,
                                    runtime_versions=result["runtime_versions"]))
        cycle.write(entry.VERIFICATION, dict(state="EAST_12100_ZERO_PHYSICS_PASS", **result,
                    main_cold_byte_identical=True, role_result_sha256=cycle.file_sha(first),
                    input_lock_sha256=cycle.file_sha(entry.LOCK), pinned_paths=len(pins), smt_isolation_seconds=seconds))
        entry.locked_contract()
        for registration in (entry.REGISTRATION, entry.DRAFT):
            with patch.object(entry, "REGISTRATION", registration):
                try:
                    entry.locked_contract(allow_launch=True)
                except entry.ContractViolation as exc:
                    assert str(exc) == "separate_native_authorization_required"
                else:
                    raise AssertionError("Native contract accepted missing authorization")
        cycle.quiet()
        assert all(not path.exists() for path in (entry.DOC, entry.RUN))
    except BaseException:
        cycle.write(entry.PREP / "FAILED_PREFLIGHT.json", dict(
            state="FAILED_ZERO_PHYSICS", native_initializations=0, native_physics_steps=0,
            failure=traceback.format_exc()))
        raise
    print(f"ZERO_PHYSICS_PASS {len(pins)} pins, {(len(FORK_ERRORS)+len(RESUME_ERRORS))*2} blocked dispatch cases")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify()
    else:
        role, cutoff = sys.argv[1:]
        check_role(role, float(cutoff))
