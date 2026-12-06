"""Use the first historically registered training stream exactly once off axis."""

import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from three_arm_backup import RECEIPT_STATE, sync
import t884_off_axis_t786_training_nominal as nominal


ROOT = nominal.ROOT
DOC = nominal.DOC.with_name("t886_off_axis_fixed_old_training_stream")
RUN = nominal.RUN.with_name(DOC.name)
supervisor, wide = nominal.supervisor, nominal.wide
TASK = nominal.TASKS[0]
ORDER = ROOT/"stage/docs/day_20261130/t791/PAIRED_NOISE_INPUTS.json"
FIRST = ROOT/"stage/docs/day_20261201/t792/completion_003/startup_repair/seed0_evidence/isolated"


def seed_record(auth):
    original = sync.read(FIRST/"SEED0_AUDIT.json")
    assert sync.read(FIRST/"EVIDENCE_REMOTE_RECEIPT.json")["state"] == RECEIPT_STATE
    assert original["state"] == "PASS" and original["task"] == TASK
    assert original["seed"] == auth["seed"] == sync.read(ORDER)["seeds"][0]["seed"]
    assert original["policy_hash"] == auth["t786"]["policy_sha256"]
    assert original["candidate_sha256"] == auth["t786"]["file_sha256"]
    files = [row for row in original["raw_files_checked"] if row["path"].endswith("/episode_00.npz")]
    assert len(files) == 1
    path = ROOT/files[0]["path"]
    assert sync.file_sha(path) == files[0]["sha256"]
    return path


def solve(auth,audit):
    isolated = supervisor.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s"] if audit else auth["main_limit_s"]
    deadline = min(auth["stop_epoch"],time.time()+limit)

    def guard():
        wide.prior.guarded(deadline)

    def forbid(*_args, **_kwargs):
        raise RuntimeError("The frozen training control has no optimizer or audit physics")

    assert sync.read(nominal.DOC/"EXECUTION.json")["audit_pass"]
    assert sync.read(nominal.DOC/"REMOTE_HEAD.json")["backup"] == RECEIPT_STATE
    previous = sync.read(nominal.RUN/"main_result.json")
    assert not previous["missing"] and not previous["qualified"]
    assert previous["rows"][0]["task"] == TASK and not previous["rows"][0]["safe"]
    assert previous["rows"][1]["safe"]
    reference = seed_record(auth)
    contract,narrow = nominal.contracts(auth)
    contract = dict(tasks={TASK:contract["tasks"][TASK]})
    narrow = {TASK:narrow[TASK]}
    job = contract["tasks"][TASK]["job"]
    assert job["id"] == TASK and job["case"]["step_cap"] == auth["max_physics"] == 23334
    panel,logic,_,factory = wide.prior.study.modules()
    learner,torch,np = logic.L,logic.L.torch,logic.np
    torch.autograd.grad = torch.Tensor.backward = torch.optim.Adam.step = forbid
    actor,stored = wide.prior.load_actor(learner,wide.prior.PARENT,auth["t786"])
    actor.requires_grad_(False)
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    runtime = factory.install(logic)
    seed = auth["seed"]
    path = RUN/"episode_00.npz"
    weights = stored["adapters"]
    if audit:
        assert sync.read(RUN/"INPUT_CONTRACT.json") == contract
        assert sync.read(RUN/"RUNTIME_CONTRACT.json") == runtime
        logic.Native.start = logic.Native.collect = forbid
    else:
        sync.save(RUN/"INPUT_CONTRACT.json",contract)
        sync.save(RUN/"RUNTIME_CONTRACT.json",runtime)
        guard()
        logic.Native.start(6,deadline)
        try:
            logic.Native.worker["actor"].requires_grad_(False)
            owner,original_session = nominal.parent.install_reset(logic,narrow,auth)
            try:
                assert panel.collect(logic,actor,TASK,job,0,deadline,cancel=True,
                                     check_resources=guard,record_slot=auth["record_slot_bytes"]) == "ZERO_STEP_PASS"
                sync.save(RUN/"COLLECTION.json",dict(task=TASK,seed=seed,zero_step=True,attempted=True))
                guard()
                with patch.multiple(logic.P,OUT=RUN,SLOT=auth["record_slot_bytes"]):
                    logic.collect(0,seed,weights,deadline)
            finally:
                owner.Session = original_session
        finally:
            assert logic.Native.close() == os.getpid()
    assert sync.read(RUN/"COLLECTION.json") == dict(task=TASK,seed=seed,zero_step=True,attempted=True)
    record = logic.load(path)
    outcome = logic.verify(actor,record,seed,dict(initial_contract=job["initial_contract"]),deadline)
    assert record["task"].item() == TASK and record["policy"].item() == actor.phash()
    assert record["seed"].tolist() == seed and record["stochastic"].all() and not record["ownership"].any()
    old = logic.load(reference)
    assert old["task"].item() == TASK and old["policy"].item() == actor.phash()
    assert old["seed"].tolist() == seed and old["stochastic"].all() and not old["ownership"].any()
    assert old["scene"].item() == auth["narrow_scene_sha256"] and record["scene"].item() == auth["scene_sha256"]
    assert logic.same(old["initial"],record["initial"]) and logic.same(old["goal"],record["goal"])
    common = min(len(old["innovations"]),len(record["innovations"]))
    assert common and logic.same(old["innovations"][:common],record["innovations"][:common])
    assert logic.same(record["innovations"],np.random.default_rng(seed).normal(size=record["innovations"].shape))
    assert 0 < outcome["physics"] <= auth["max_physics"]
    guard()
    return dict(state="OFF_AXIS_FIXED_TRAINING_STREAM_MEASURED",task=TASK,seed=seed,
                policy_sha256=actor.phash(),scene_sha256=auth["scene_sha256"],outcome=outcome,
                record_sha256=sync.file_sha(path),reference_sha256=sync.file_sha(reference),
                matched_common_innovation_rows=common,training_root_qualified=outcome["safe"],
                native_physics_steps=outcome["physics"],optimizer_steps=0,
                duration_contract=dict(native=1,physics=outcome["physics"],commands=4),
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    auth = sync.read(DOC/"AUTHORIZATION.json")
    if args.supervise:
        supervisor.DOC,supervisor.RUN,supervisor.ENTRY = DOC,RUN,Path(__file__).resolve()
        supervisor.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        supervisor.PAUSE_ON_OVERLAP = True
        supervisor.main()
    else:
        result = solve(auth,args.audit)
        role = "audit" if args.audit else "main"
        with (RUN/f"{role}_result.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
