"""Pair the independently qualified seed-2 policies on the four locked starts."""

import argparse
import os
import time

from preflight import CPU, ROOT
import resource_isolation


RUN = ROOT / "stage/runs/t817_direction_control/seed2_autonomous_panel"
DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/seed2_autonomous_panel"
BOX = RUN.with_name("seed2_command_box")
BOX_DOC = DOC.with_name("seed2_command_box")
ARMS = ("ppo_control", "rescue")
REPORT_KEYS = {"ppo_control": "ppo_only_control", "rescue": "rescue"}


def check_resources():
    assert os.sched_getaffinity(0) == {CPU}
    resource_isolation.require_available()


def no_learning(*_args, **_kwargs):
    raise AssertionError("Frozen autonomous evaluation permits no learning")


def prepare(panel, logic, independent_stress, continual):
    p, learner = panel.P, logic.L
    torch = learner.torch
    learner.torch.autograd.grad = learner.torch.optim.Adam.step = no_learning
    if continual:
        from continual_validation import prepare as prepare_continual

        return prepare_continual(panel, logic)
    candidate_report = p.read(BOX / "main.json")
    assert candidate_report["state"] == "JOINT_WITNESS_AND_CONTROL_PASS"
    assert p.read(BOX_DOC / "EXECUTION.json")["independent_model_audit_pass"]
    assert p.read(BOX_DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    inputs = panel.contract()
    archived_d = None
    if independent_stress:
        from independent_stress_validation import prepare_references

        w_state, archived, archived_d = prepare_references(panel, logic, inputs)
    else:
        checkpoint, sha = panel.margin.projection.WEIGHTED
        w_state = torch.load(p.checked(dict(path=checkpoint, sha256=sha)), map_location="cpu", weights_only=False)
    w = learner.make_actor()
    learner.set_adapters(w, w_state["adapters"])
    assert w.phash() == candidate_report["policy_w"] == w_state["policy_hash"]
    origin = torch.nn.utils.parameters_to_vector(learner.M.L.variables(w)).detach()
    actors = {}
    for name in ARMS:
        file = BOX / f"{name}_parameters.npy"
        data = logic.np.load(file, allow_pickle=False)
        assert p.sha(data.tobytes()) == candidate_report[name + "_parameters_sha256"]
        actor = learner.make_actor()
        learner.set_adapters(actor, w_state["adapters"])
        params = learner.M.L.variables(actor)
        vector = torch.from_numpy(data.copy())
        assert vector.shape == origin.shape == (11906,) and vector.dtype == origin.dtype
        panel.margin.copy_vector(torch, params, vector)
        actor.requires_grad_(False)
        assert actor.phash() == candidate_report[REPORT_KEYS[name]]["policy_sha256"]
        assert learner.M.L.fixed_hash(actor) == learner.M.L.fixed_hash(w)
        assert p.sha((vector-origin).numpy().tobytes()) == candidate_report[name + "_delta_sha256"]
        actors[name] = actor

    if not independent_stress:
        archived = panel.prior_panel()
        base = panel.E.INITIAL_DOC / "isolated_resume"
        archived_contract = p.read(base / "INPUT_CONTRACT.json")["tasks"]
        for index, (task, row) in enumerate(zip(panel.TASKS, archived, strict=True), 8):
            old = logic.load(p.checked(dict(path=f"stage/runs/t792_two_arm_replay_resumed/episode_{index:02d}.npz",
                                            sha256=row["raw_sha256"])))
            assert archived_contract[task] == inputs["tasks"][task]
            readback = learner.verify(w, old, task, None, inputs)
            assert all(row[k] == value for k, value in readback.items())
    return actors, inputs, archived, archived_d


def solve(audit, independent_stress, continual):
    check_resources()
    isolation_start = time.monotonic()
    while time.monotonic() - isolation_start < 30:
        time.sleep(1)
        check_resources()
    started = time.monotonic()
    import autonomous_margin_panel as panel
    import frozen_native_setup

    panel.OUT = RUN
    logic = panel.R.load_logic()
    p = panel.P
    auth = p.read(DOC / "AUTHORIZATION.json")
    actors, inputs, archived, archived_d = prepare(panel, logic, independent_stress, continual)
    sizing = panel.capacity(logic)
    witness = frozen_native_setup.install(logic)
    frozen = dict(actors={name: actor.phash() for name, actor in actors.items()},
                  scope="four fixed autonomous development resets", capacity=sizing, factory=witness)
    logic.C.OUT = logic.C.DOC = RUN
    end = min(auth["stop_epoch"], time.time() + max(0, auth["main_limit_s"]-(time.monotonic()-started)))
    started_native = False
    rows, resets = [], []
    try:
        if audit:
            assert frozen == p.read(RUN / "CANDIDATE_PREFLIGHT.json")
            assert inputs == p.read(RUN / "INPUT_CONTRACT.json")
            assert p.read(RUN / "RESET_PREFLIGHT.json") == list(panel.TASKS)
        else:
            p.save(RUN / "CANDIDATE_PREFLIGHT.json", frozen)
            p.save(RUN / "INPUT_CONTRACT.json", inputs)
            logic.Native.start(CPU - 8, end)
            started_native = True
        for i, task in enumerate(panel.TASKS):
            check_resources()
            job = inputs["tasks"][task]["job"]
            if started_native:
                assert panel.collect(logic, actors[ARMS[1]], task, job, 0, end, cancel=True,
                                     check_resources=check_resources) == "ZERO_STEP_PASS"
                resets.append(task)
            for j, name in enumerate(ARMS):
                index = len(ARMS)*i+j
                actor = actors[name]
                if started_native:
                    panel.collect(logic, actor, task, job, index, end, check_resources=check_resources)
                result = panel.read_episode(logic, actor, RUN/f"episode_{index:02d}.npz", task, job)
                rows.append(dict(result, arm=name, policy_sha256=actor.phash()))
                if started_native:
                    p.save(RUN/f"completed_{index:02d}.json", rows[-1])
        if started_native:
            p.save(RUN / "RESET_PREFLIGHT.json", resets)
    finally:
        if started_native:
            assert logic.Native.close() == os.getpid()

    arms = {}
    for name in ARMS:
        results = [row for row in rows if row["arm"] == name]
        arms[name] = dict(old_safe=sum(row["safe"] for row in results[:2]),
                          recent_safe=sum(row["safe"] for row in results[2:]),
                          lost_old=[row["task"] for row in results[:2] if not row["safe"]],
                          gains_vs_w=[r["task"] for r, w in zip(results, archived, strict=True) if r["safe"] and not w["safe"]],
                          losses_vs_w=[r["task"] for r, w in zip(results, archived, strict=True) if w["safe"] and not r["safe"]])
    rescue, control = arms[ARMS[1]], arms[ARMS[0]]
    fewer = len(control["lost_old"])-len(rescue["lost_old"])
    passed = rescue["old_safe"] == rescue["recent_safe"] == 2 and fewer >= 1
    out = dict(state="AUTONOMOUS_RETENTION_GATE_PASS" if passed else "AUTONOMOUS_RETENTION_GATE_FAIL",
               arms=arms, rows=rows, reference_w=archived, fewer_old_losses=fewer,
               native_runs=len(rows), native_physics_steps=sum(row["physics"] for row in rows),
               additional_audit_physics_steps=0, optimizer_steps=0, accounting_commands=14)
    if independent_stress:
        out["reference_d"] = archived_d
    if continual:
        out["reference_stage"] = "common_4of4_before_both_ppo_batches"
    assert out["native_runs"] == auth["max_native"] == 8
    assert out["native_physics_steps"] <= auth["max_physics"]
    check_resources()
    out.update(elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=started-isolation_start)
    p.save(RUN / ("audit_result.json" if audit else "main_result.json"), out)


def main(independent_stress=False, continual=False):
    global RUN, DOC, BOX, BOX_DOC, ARMS
    if continual:
        RUN = RUN.with_name("continual_autonomous_panel")
        DOC = DOC.with_name("continual_autonomous_panel")
        ARMS = ("ordinary", "protected")
    elif independent_stress:
        RUN = RUN.with_name("independent_stress_panel")
        DOC = DOC.with_name("independent_stress_panel")
        BOX = BOX.with_name("independent_stress_polished")
        BOX_DOC = BOX_DOC.with_name("independent_stress_polished")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    solve(parser.parse_args().audit, independent_stress, continual)


if __name__ == "__main__":
    main()
