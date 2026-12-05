"""Evaluate both audited mixed initialization candidates on the locked starts."""

import argparse
import os
import time

from g_seed0_pressure import CPU, PRIOR, ROOT, check_resources, modules


RUN = ROOT / "stage/runs/t817_direction_control/g_pressure_cross_panel"
DOC = ROOT / "stage/docs/day_20261205/t817_direction_control/pressure_initialization_followup/native"
FACTORIAL = RUN.with_name("g_pressure_initialization_followup")
ARMS = ("t786__wprime", "common__t786")
OLD = ("dev_task6_21", "hold_task6_06")
RECENT = ("t502_field_sector2_offset1", "t502_field_sector5_offset1")


def no_learning(*_args, **_kwargs):
    raise RuntimeError("Frozen autonomous evaluation cannot update parameters")


def solve(audit):
    isolation = time.monotonic()
    while True:
        check_resources()
        if time.monotonic() - isolation >= 30:
            break
        time.sleep(0.5)
    started = time.monotonic()
    panel, logic, _, frozen = modules()
    p, learner = panel.P, logic.L
    torch = learner.torch
    torch.autograd.grad = torch.optim.Adam.step = torch.Tensor.backward = no_learning
    auth = p.read(DOC / "AUTHORIZATION.json")
    parent = p.read(FACTORIAL / "main_result.json")
    assert p.read(FACTORIAL / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert p.read(DOC.parent / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    assert parent["state"] == "FOUR_CORNERS_RECONSTRUCTED"
    corner_hashes = [row["policy_sha256"] for row in parent["results"].values()]
    assert len(set(corner_hashes)) == len(corner_hashes) == 4
    aligned = p.read(DOC.parent.parent / "pressure_evidence_audit/ARCHIVE_ALIGNMENT.json")
    for task in OLD:
        assert aligned["rows"][task]["initial_state_scene_goal_and_cap_match"]
    assert not aligned["rows"][OLD[0]]["historical_safe"] and aligned["rows"][OLD[0]]["current_safe"]
    assert aligned["rows"][OLD[1]]["historical_safe"] and aligned["rows"][OLD[1]]["current_safe"]
    actors = {}
    for arm in ARMS:
        row = parent["results"][arm]
        path = p.checked(dict(path=str(FACTORIAL / f"{arm}.npy"), sha256=row["vector_file_sha256"]))
        vector = torch.from_numpy(logic.np.load(path, allow_pickle=False))
        actor = learner.make_actor()
        params = learner.M.L.variables(actor)
        assert vector.shape == (11906,) and vector.dtype == params[0].dtype
        panel.margin.copy_vector(torch, params, vector)
        actor.requires_grad_(False)
        assert actor.phash() == row["policy_sha256"]
        actors[arm] = actor
    inputs = panel.contract()
    assert inputs == p.read(PRIOR / "INPUT_CONTRACT.json")
    assert [inputs["tasks"][task]["job"]["case"]["step_cap"] for task in OLD+RECENT] == [23334]*2+[34697]*2
    panel.OUT = logic.C.OUT = logic.C.DOC = RUN
    witness = dict(actors={key: value.phash() for key, value in actors.items()},
                   capacity=panel.capacity(logic), factory=frozen.install(logic))
    deadline = min(auth["stop_epoch"], time.time() + max(0, auth["main_limit_s"]-(time.monotonic()-started)))
    rows, resets = [], []

    def reset(task, arm):
        if not audit:
            assert panel.collect(logic, actors[arm], task, inputs["tasks"][task]["job"], 0, deadline,
                                 cancel=True, check_resources=check_resources) == "ZERO_STEP_PASS"
        resets.append(task)

    def evaluate(task, arm):
        check_resources()
        job = inputs["tasks"][task]["job"]
        index = len(rows)
        if not audit:
            panel.collect(logic, actors[arm], task, job, index, deadline, check_resources=check_resources)
        record = RUN / f"episode_{index:02d}.npz"
        row = panel.read_episode(logic, actors[arm], record, task, job)
        rows.append(dict(row, arm=arm, policy_sha256=actors[arm].phash()))
        if not audit:
            p.save(RUN / f"completed_{index:02d}.json", rows[-1])

    if audit:
        assert witness == p.read(RUN / "CANDIDATE_PREFLIGHT.json")
        assert inputs == p.read(RUN / "INPUT_CONTRACT.json")
    else:
        p.save(RUN / "CANDIDATE_PREFLIGHT.json", witness)
        p.save(RUN / "INPUT_CONTRACT.json", inputs)
        logic.Native.start(CPU - 8, deadline)
    try:
        for task in OLD:
            reset(task, ARMS[0])
            for arm in ARMS:
                evaluate(task, arm)
        old_pass = [arm for arm in ARMS if all(row["safe"] for row in rows if row["arm"] == arm)]
        if len(old_pass) == 1:
            for task in RECENT:
                reset(task, old_pass[0])
                evaluate(task, old_pass[0])
    finally:
        if not audit:
            assert logic.Native.close() == os.getpid()
    if audit:
        assert resets == p.read(RUN / "RESET_PREFLIGHT.json")
    else:
        p.save(RUN / "RESET_PREFLIGHT.json", resets)
    physics = sum(row["physics"] for row in rows)
    commands = len(rows) + len(resets) + 2
    assert len(rows) <= auth["max_native"] and physics <= auth["max_physics"]
    assert commands <= auth["max_commands"]
    check_resources()
    summary = dict(state="MIXED_INITIALIZATION_PANEL_COMPLETE", native_runs=len(rows),
        native_physics_steps=physics, accounting_commands=commands, optimizer_steps=0,
        extra_audit_physics_steps=0, rows=rows, old_2of2_arms=old_pass,
        elapsed_seconds=time.monotonic()-started, isolation_sampled_seconds=started-isolation)
    p.save(RUN / ("audit_result.json" if audit else "main_result.json"), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    solve(parser.parse_args().audit)
