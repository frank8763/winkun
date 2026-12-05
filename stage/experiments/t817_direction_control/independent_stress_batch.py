"""Load the independently archived PPO batch with an exactly repeated old loss."""

from preflight import HOLD_TASK, ROOT


DOC = ROOT / "stage/docs/day_20261201/t792/fixed_batch_gate"
RUN = ROOT / "stage/runs/t792_fixed_batch_gate"
TASKS = ("dev_task6_21", HOLD_TASK, "t502_field_sector2_offset1", "t502_field_sector5_offset1")
PARENT_ROWS = (4, 5, 7, 8)


def evidence(p):
    result = p.read(RUN / "main.json")
    assert p.read(DOC / "INDEPENDENT_RECORD_CHECK.json")["state"] == (
        "INDEPENDENT_FULL_RECORD_AND_SAVED_MODEL_CHECK_PASS"
    )
    assert p.read(DOC / "EVIDENCE_REMOTE_RECEIPT.json")["state"] == (
        "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    )
    assert result["w_first_loss_exact"] and result["w_lost"] == ["dev_task6_21"]
    assert [result["rows"][i]["task"] for i in PARENT_ROWS] == list(TASKS)
    assert [result["rows"][i]["safe"] for i in PARENT_ROWS] == [False, True, True, True]
    assert result["rows"][4]["raw_sha256"] == result["rows"][6]["raw_sha256"]
    left, repeat = (checked(p, result["rows"][i]) for i in (4, 6))
    assert left.read_bytes() == repeat.read_bytes()
    return result


def checked(p, row):
    return p.checked(dict(path=str((RUN / row["record"]).relative_to(ROOT)), sha256=row["raw_sha256"]))


def checkpoint(logic, result, p):
    path = p.checked(dict(path=str((RUN / "after_W_prime.pt").relative_to(ROOT)),
                          sha256=result["w_checkpoint"]["file_sha256"]))
    state = logic.L.torch.load(path, map_location="cpu", weights_only=False)
    assert logic.L.M.digest(state) == result["w_checkpoint"]["state_sha256"]
    return state


def prepare_training(logic, base, value, original):
    import autonomous_margin_panel as panel

    p = original.P
    result = evidence(p)
    jobs = p.read(DOC / "INPUT_CONTRACT.json")["tasks"]
    unlocked = ("t502_field_sector0_offset1", "t502_field_sector7_offset2")
    rows = result["rows"][:4]
    assert [row["seed"] for row in rows] == list(range(2026120101, 2026120105))
    assert [row["task"] for row in rows] == [unlocked[0]] * 2 + [unlocked[1]] * 2
    records, outcomes = [], []
    for row in rows:
        task = row["task"]
        job = jobs[task]["job"]
        record = checked(p, row)
        result_row = panel.read_episode(logic, base, record, task, job,
                                        record_slot=2**20, policy_seed=row["seed"])
        assert all(row[key] == item for key, item in result_row.items())
        records.append(panel.restore_record(logic, logic.load(record)))
        outcomes.append(row)
    groups = original.experiment.common_batch(logic.L, base, value, records, outcomes)
    assert logic.L.M.digest([row[-1] for row in groups]) == p.read(RUN / "UPDATE_TRACE.json")["advantages_sha256"]
    state = checkpoint(logic, result, p)
    hold_row = result["rows"][5]
    hold = panel.restore_record(logic, logic.load(checked(p, hold_row)))
    contract = dict(tasks={HOLD_TASK: jobs[HOLD_TASK]})
    compact = logic.compact(hold)
    assert hold["seed"].tolist() == [-1, -1]
    compact.update(task=hold["task"], policy=hold["policy"], seed=logic.np.int64(-1),
                   max_abs_xy=hold["max_abs_xy"])
    return state, groups, compact, hold_row, contract
