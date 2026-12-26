"""Evaluate two frozen endpoints on a fixed training-only right-hand approach."""

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import memory_weighted_alternate_goal_source_qualification as qualify
import memory_weighted_approach_transfer_support as transfer
import memory_weighted_endpoint_qualification as endpoints
import memory_weighted_fork as core
import memory_weighted_right_side_approach_identity_recovery as identity
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "right_side_approach_endpoint"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)
    guard = make_guard(deadline-5,audit=audit)
    assert core.read(identity.DOC/"EXECUTION.json")["state"]=="INDEPENDENT_AUDIT_PASS"
    assert core.read(identity.DOC/"BACKUP_READBACK_RECEIPT.json")["state"]=="FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    ready = core.read(identity.RUN/"main_result.json")
    root = core.read(identity.original.DOC/"ROOT.json")
    reset = ready["reset"]
    assert ready["arc"]["qualified"] and ready["root"]==root["id"] and root["split"]=="training_only"
    assert root["fork_decision"]==0 and auth["max_physics"]==2*root["cap"]==69394
    assert auth["identity"]==reset and auth["max_native"]==2

    jobs = core.jobs
    open_session = core.open_session

    def fixed_jobs(config):
        job, = jobs(config)
        job["fullfield_start_pose"] = [*root["start"],root["start_yaw_rad"]]
        yield job

    def fixed_session(session_type, worker, job, check, charge):
        session = open_session(session_type, worker, job, check, charge)
        try:
            assert core.inspect_reset(session)==reset
            assert session.steps==session.env.step_count==session.env.data.time==0
            assert not session.env._collision() and session.cap==session.env.max_steps==root["cap"]
            return session
        except BaseException:
            session.close()
            raise

    from g_seed0_pressure import modules

    _,logic,_,factory = modules()
    keep,adapt,backbone = core.load_models(logic,auth)
    mix = core.Mixture(logic.L.torch,keep,adapt)
    with patch.object(core,"intended_weight",endpoints.whole_episode_weight), patch.object(endpoints,"RUN",RUN):
        if audit:
            logic.Native.start = logic.Native.collect = core.forbid
        else:
            with patch.object(core,"jobs",fixed_jobs), patch.object(core,"open_session",fixed_session):
                endpoints.collect(logic,factory,dict(roots=[root]),mix,auth,guard,deadline)
        observed, = core.read(RUN/"RESET_CHECKS.json")["resets"]
        assert observed==dict(reset,root=root["id"])
        paired = endpoints.compare(logic,(keep,adapt),mix,root,observed,audit,guard)
    assert (RUN/"ATTEMPTS.txt").read_text().splitlines()==[f"{root['id']} 0",f"{root['id']} 1"]
    span_lo,span_hi = auth["northeast_heading_range_deg"]
    sources = []
    for arm, row in enumerate(paired["endpoints"]):
        assert not row["timeout"] or row["physics"]==root["cap"]
        if row["safe"]:
            archive = RUN/f"{root['id']}_{arm}.npz"
            source = dict(path=str(archive.relative_to(core.ROOT)),sha256=row["file_sha256"],
                          role=("T501","T786")[arm],safe=True,physics=row["physics"],
                          scene_sha256=reset["scene_sha256"],goal=reset["goal_xy"],
                          reset_sha256=reset["integration_sha256"],initial120_sha256=reset["initial120_sha256"])
            hints, headings = transfer.readout(source,audit)
            longest = qualify.longest_run([span_lo<=theta<=span_hi for theta in headings],audit)
            sources.append(dict(hints,heading_range_deg=[min(headings),max(headings)] if headings else None,
                                longest_match=longest,eligible=longest>=qualify.MIN_RUN))
    assert [keep.phash(),adapt.phash()]==auth["policies"]
    guard()
    return dict(state="FROZEN_RIGHT_SIDE_APPROACH_ENDPOINT_COMPLETE",row=paired,sources=sources,
                qualifying_families_total=1+int(paired["qualifies_safe_vs_nonarrival"]),same_prefix_terminal_pairs=0,
                native=2,native_commands=5,native_physics_steps=sum(row["physics"] for row in paired["endpoints"]),
                optimizer_steps=0,missing=0,policies=auth["policies"],backbone_sha256=backbone,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
