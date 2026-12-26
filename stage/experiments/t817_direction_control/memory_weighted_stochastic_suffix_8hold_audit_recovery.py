"""Independently finish the offline audit of four completed frozen continuations."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_stochastic_suffix_8hold as original
from g_seed0_pressure import modules


cycle, core = original.cycle, original.core
DOC = original.DOC.with_name(original.DOC.name+"_audit_recovery")
RUN = original.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()


def register():
    state = cycle.verified_close(original.DOC)
    assert state["state"] == "INCOMPLETE" and state["roles"]["main"]["returncode"] == 0
    assert state["roles"]["audit"]["returncode"] != 0 and len(state["available_physics_rows"]) == 4
    auth = cycle.read(original.DOC/"AUTHORIZATION.json")
    inputs = {cycle.ROOT/row["path"] for row in cycle.read(original.DOC/"RESTORE_INDEX.json")["members"]}
    inputs.update(cycle.verified_index(original.DOC, inputs))
    assert auth["seeds"] == original.SEEDS and auth["fork_decision"] == original.FORK
    for name, digest in auth["inputs_sha256"].items():
        assert not any(item in name for item in cycle.FORBIDDEN)
        path = cycle.ROOT/name
        assert cycle.file_sha(path) == digest, name
        inputs.add(path)
    cycle.register(DOC,RUN,ENTRY,"stage-stochastic-suffix-8hold-audit-recovery",
                   dict(original_registration=str((original.DOC/"AUTHORIZATION.json").relative_to(cycle.ROOT))),
                   inputs)


def solve(auth, role):
    import mujoco
    guard = cycle.worker_guard(RUN,auth,role)
    _,logic,_,_=modules()
    logic.Native.start = logic.Native.collect = core.forbid
    mujoco.mj_step = mujoco.mj_step1 = mujoco.mj_step2 = core.forbid
    original_auth = cycle.read(cycle.ROOT/auth["original_registration"])
    keep,actor,backbone = core.load_models(logic,original_auth)
    os.sched_setaffinity(0, {auth["role_cpus"][role]})
    guard = cycle.worker_guard(RUN,auth,role)
    rows = [original.verify(original_auth,role,owner,seed,actor,logic.L.torch,guard)
            for owner,seeds in original_auth["seeds"].items() for seed in seeds]
    assert [keep.phash(),actor.phash()] == original_auth["policies"]
    expected = cycle.read(original.RUN/"main_result.json")
    steps = sum(row["physics"] for row in rows)
    draws = sum(row["sampled_holds"] for row in rows)
    assert rows == expected["arms"] and len(rows) == expected["native_attempts"] == 4
    assert steps == expected["native_physics_steps"] <= original_auth["max_physics"]
    assert draws == expected["sampling_calls"] <= original_auth["max_sampling_calls"]
    assert backbone == expected["backbone_sha256"]
    assert os.sched_getaffinity(0) == {auth["role_cpus"][role]}
    return dict(state="STAGE_STOCHASTIC_SUFFIX_8HOLD_RECOVERY_AUDITED", arms=rows, archived_physics_steps=steps,
                archived_sampling_calls=draws, native_physics_steps=0, native_initializations=0,
                optimizer_steps=0, sampling_calls=0, eight_hold_qualification_pairs_added=0)


def findings(result,status):
    if result is None:
        status["qualification_state"]="AUDIT_RECOVERY_INCOMPLETE"
        return "# 八持有随机续行冷审恢复缺测\n\n原生原件和两轮执行日志保留。 [执行](EXECUTION.json)\n"
    text=original.findings(dict(result,native_physics_steps=result["archived_physics_steps"]),status)
    status.update(qualification_state="STOCHASTIC_DIAGNOSTIC_INDEPENDENTLY_VERIFIED",
                  archived_physics_steps=result["archived_physics_steps"])
    return text+"原科学块的四条轨迹在新主冷进程逐条复算一致，恢复块新增原生步和初始化均为零。\n"


if __name__=="__main__":
    mode,=sys.argv[1:]
    with patch.object(cycle,"READBACK",original.pair.volume.ENTRY):
        if mode=="register":
            register()
        elif mode=="close":
            cycle.close(DOC,RUN,ENTRY,findings)
        elif mode=="recover_backup":
            cycle.archive(DOC,RUN,ENTRY,recovery=True)
        else:
            cycle.run_worker(DOC,RUN,ENTRY,mode,solve)
