"""Recheck W-prime and the historical D-prime under the same four exact resets."""

from independent_stress_batch import DOC, PARENT_ROWS, RUN, TASKS, checked, checkpoint, evidence


def prepare_references(panel, logic, inputs):
    p, learner = panel.P, logic.L
    report = evidence(p)
    w_state = checkpoint(logic, report, p)
    w = learner.make_actor()
    learner.set_adapters(w, w_state["adapters"])
    assert w.phash() == w_state["policy_hash"]
    archived_jobs = p.read(DOC / "INPUT_CONTRACT.json")["tasks"]
    assert all(archived_jobs[task] == inputs["tasks"][task] for task in TASKS)

    d_file = p.checked(dict(path=str(RUN / "D_prime.pt"), sha256=report["d_checkpoint"]["file_sha256"]))
    d_state = learner.torch.load(d_file, map_location="cpu", weights_only=True)
    assert learner.M.digest(d_state) == report["d_checkpoint"]["state_sha256"]
    d = learner.make_actor()
    learner.set_adapters(d, d_state["adapters"])
    assert d.phash() == d_state["policy"]

    def verify_rows(actor, indices):
        rows = [report["rows"][i] for i in indices]
        assert tuple(row["task"] for row in rows) == TASKS
        for record in rows:
            task = record["task"]
            result = panel.read_episode(logic, actor, checked(p, record), task, inputs["tasks"][task]["job"])
            assert all(record[key] == item for key, item in result.items())
        return rows

    return w_state, verify_rows(w, PARENT_ROWS), verify_rows(d, range(9, 13))
