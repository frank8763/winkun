"""Run the original frozen endpoints once on the audited southeast wide root."""

import argparse
import inspect
import os
from pathlib import Path
from unittest.mock import patch

import memory_weighted_diagonal_cross_endpoint as prior
from memory_weighted_north_suffix_path_alignment_resource_recovery import supervise_role


CORE = prior.core
DOC = CORE.DOC/"wide_southeast_endpoints"
RUN = CORE.BASE_RUN/DOC.name
SUPERVISOR = CORE.supervisor
wait_for_isolation = SUPERVISOR.wait_for_clear_cores


def solve(auth, role, gate):
    source = CORE.read(CORE.ROOT/auth["zero_step"][role])
    root = CORE.read(DOC/"ROOT.json")
    assert source["qualified"] and source["root"]==root["id"]
    assert source["wide_identity"]==auth["identity"]
    baseline_open = prior.OPEN_SESSION
    gate_available = True

    def first_gate(deadline):
        nonlocal gate_available
        if gate_available:
            gate_available = False
            if not any(SUPERVISOR.overlapping_pids().values()):
                return gate["sampled_seconds"]
        return wait_for_isolation(deadline)

    def open_wide(session_type, worker, job, check, charge):
        session = baseline_open(session_type,worker,job,check,charge)
        try:
            env = session.env
            assert CORE.inspect_reset(session)==source["narrow_identity"]
            assert CORE.sha(inspect.getsource(env._policy_to_commands).encode())==source["command_source_sha256"]
            module = worker["module"]
            native = worker["owner"].E.N.K
            before = native.R.integration(env).copy()
            check()
            module.ACTIVE["circle_shift_x_m"] = auth["explicit_shift_m"]
            session.obs = module.widen(env,worker["wrapper"])
            session.scene = native.C.model_hash(env)
            assert CORE.same(native.R.integration(env),before)
            assert CORE.inspect_reset(session)==auth["identity"]
            return session
        except BaseException:
            session.close()
            raise

    with patch.multiple(prior,DOC=DOC,RUN=RUN,OPEN_SESSION=open_wide), patch.object(
            SUPERVISOR,"wait_for_clear_cores",first_gate):
        result=prior.solve(auth,role=="audit")
    assert result["native"]==2 and result["native_commands"]==auth["max_commands"]
    counts=dict(arrival=0,collision=0,timeout=0,boundary=0,missing=0)
    for arm in result["row"]["endpoints"]:
        counts["arrival"]+=int(arm["safe"])
        counts["collision"]+=int(arm["contact"])
        counts["timeout"]+=int(arm["timeout"])
        counts["boundary"]+=int(arm["boundary"])
    result.update(state="FROZEN_WIDE_SOUTHEAST_ENDPOINTS_COMPLETE",outcomes=counts,same_prefix_terminal_pairs=0)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise",action="store_true")
    modes.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    auth=CORE.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY=DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE=auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP=True
        with patch.object(SUPERVISOR,"run_once",supervise_role):
            SUPERVISOR.main()
    else:
        role="audit" if args.audit else "main"
        progress=CORE.read(RUN/"PROGRESS.json")
        gate=progress["role_isolation"][role]
        assert progress["supervisor_pid"]==os.getppid()
        assert gate["sampled_seconds"]>=30 and auth["start_epoch"]<=gate["end_epoch"]<auth["stop_epoch"]
        CORE.write(RUN/f"{role}_result.json",solve(auth,role,gate))
