"""Recover the two offline audits without replaying any native physics."""

from pathlib import Path
import os
import subprocess
import sys
import time
from unittest.mock import patch

import memory_weighted_north_wall_12100_approach_steer as entry
import memory_weighted_north_wall_12100_approach_steer_audit as cold


cycle, core, require = entry.cycle, entry.core, entry.require
CODE = Path(__file__).resolve()
UNIT = "stage-north-wall-12100-audit-recovery.service"
AUTH = entry.DOC/"AUDIT_RECOVERY_AUTHORIZATION.json"
LAUNCH = entry.DOC/"AUDIT_RECOVERY_LAUNCH.json"
WORK = entry.RUN/"audit_recovery"


def checked():
    auth=cycle.read(AUTH)
    require(auth["state"]=="AUDIT_ONLY_REGISTERED" and auth["unit"]==UNIT
            and auth["native_initializations"]==auth["native_physics_steps"]==auth["optimizer_updates"]==0
            and auth["entry_sha256"]==cycle.file_sha(CODE),"audit_only_contract")
    entry.base.shared.verify_pins(auth["originals_sha256"])
    return auth


def supervise():
    auth=checked()
    require(os.sched_getaffinity(0)=={14} and not WORK.exists(),"audit_recovery_single_supervisor")
    expires=time.time()+10
    while not LAUNCH.exists() and time.time()<expires:
        time.sleep(.05)
    launch=cycle.read(LAUNCH)
    require(launch["unit"]==UNIT and launch["pid"]==os.getpid()
            and launch["startticks"]==cycle.service.startticks(os.getpid()),"audit_recovery_service_identity")
    isolated=core.supervisor.wait_for_clear_cores(time.time()+120)
    WORK.mkdir()
    stop=time.time()+125
    roles={}
    for role,cpu in auth["role_cpus"].items():
        with (WORK/f"{role}.stdout").open("xb") as stdout,(WORK/f"{role}.stderr").open("xb") as stderr:
            child=subprocess.Popen(["taskset","-c",str(cpu),sys.executable,"-B",str(CODE),role,str(stop)],
                                   cwd=cycle.ROOT,stdout=stdout,stderr=stderr)
            ticks=cycle.service.startticks(child.pid)
            try:
                returncode=child.wait(timeout=max(.1,stop-time.time()))
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
            roles[role]=dict(cpu=cpu,pid=child.pid,startticks=ticks,returncode=returncode)
            require(returncode==0 and cycle.service.startticks(child.pid)!=ticks,"audit_recovery_role:"+role)
    require((WORK/"main_result.json").read_bytes()==(WORK/"audit_result.json").read_bytes(),"audit_recovery_agreement")
    checked()
    cycle.write(WORK/"EXECUTION.json",dict(state="AUDIT_ONLY_RECOVERY_PASS",roles=roles,
        supervisor_pid=os.getpid(),supervisor_startticks=launch["startticks"],smt_isolation_seconds=isolated,
        native_initializations=0,native_physics_steps=0,optimizer_updates=0,main_and_cold_byte_identical=True,
        result_sha256=cycle.file_sha(WORK/"main_result.json")))


def calculate(role,deadline):
    gate=checked()
    require(os.sched_getaffinity(0)=={gate["role_cpus"][role]},"audit_role_cpu")
    auth,root,contexts=entry.locked_contract(allow_launch=True)
    _,logic,_,_=entry.crossover.registered.modules()
    entry.replay.install_offline_guard(logic)
    entry.north.setup=entry.north.open_root=core.forbid
    torch=logic.L.torch
    torch.optim.Optimizer.__init__=core.forbid
    require(torch.get_num_threads()==1 and not torch.cuda.is_initialized(),"audit_frozen_cpu_only")
    guard=cycle.runner.front.make_guard(deadline,audit=True)
    original=entry.base_audit.audit_arm

    def corrected(auth,role,root,context,logic,actor,guard):
        return original(auth,role,root,context,actor,logic.L.torch,guard)

    guard()
    with patch.object(entry.base,"RUN",entry.RUN),patch.object(entry.base_audit,"audit_arm",corrected):
        result=cold.audit_pair(auth,root,contexts,role,logic,guard)
    guard()
    require(result["native_physics_steps"]==gate["archived_physics_steps"],"no_added_physics")
    cycle.write(WORK/f"{role}_result.json",result)


def register_and_launch():
    cycle.quiet()
    require(not any(p.exists() for p in (AUTH,LAUNCH,WORK)),"unique_audit_recovery")
    failed=cycle.exited(cycle.read(entry.DOC/"LAUNCH.json"))
    progress=cycle.read(entry.RUN/"PROGRESS.json")
    require(failed["Result"]=="exit-code" and progress["state"]=="INCOMPLETE"
            and all(role["exited"] and role["returncode"]==1
                    and cycle.service.startticks(role["pid"])!=role["startticks"] for role in progress["roles"].values()),
            "exited_original_science_roles")
    require(all("t792_frozen_scientific_loop" in (entry.RUN/f"{role}.stderr").read_text()
                and "has no attribute 'phash'" in (entry.RUN/f"{role}.stderr").read_text()
                for role in ("main","audit")),"recovery_matches_call_error")
    original=[*(entry.RUN.glob("arm_*/*")),*(entry.RUN/name for name in
        ("PROGRESS.json","NATIVE_DONE.json","main.stderr","audit.stderr","main.stdout","audit.stdout")),
        *(entry.DOC/name for name in ("AUTHORIZATION.json","NATIVE_LAUNCH_AUTHORIZATION.json","LAUNCH.json"))]
    require(all(p.is_file() for p in original),"preserved_native_originals")
    spent=sum((entry.RUN/f"arm_{arm}"/"PHYSICS_COUNT.u8").stat().st_size for arm in (1,2))
    require(spent==30_196,"completed_two_native_arms")
    cycle.write(AUTH,dict(state="AUDIT_ONLY_REGISTERED",unit=UNIT,entry_sha256=cycle.file_sha(CODE),
        role_cpus=dict(main=14,audit=15),native_initializations=0,native_physics_steps=0,optimizer_updates=0,
        archived_physics_steps=spent,reason="Correct the inherited audit call to pass the frozen actor and torch runtime.",
        originals_sha256={entry.pair.relative(p):cycle.file_sha(p) for p in original}))
    cycle.service.launch(UNIT.removesuffix(".service"),"14-15",250,(CODE,"supervise"),LAUNCH)


if __name__=="__main__":
    if sys.argv[1:]==["launch"]:
        register_and_launch()
    elif sys.argv[1:]==["supervise"]:
        supervise()
    else:
        role,deadline=sys.argv[1:]
        calculate(role,float(deadline))
