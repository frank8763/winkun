"""Export the two distinct policies by exactly reconstructing their audited traces."""

import argparse
import hashlib
import io
import json

import numpy as np

import new_skill_update_preflight as pilot


DOC = pilot.DOC.with_name("new_skill_pair_checkpoints")
RUN = pilot.RUN.with_name("new_skill_pair_checkpoints")
ARMS = ("U", "command_only")


def read(path):
    return json.loads(path.read_text())


def solve(audit, *, output=RUN, authorization_dir=DOC, retain_actor_adam=False):
    reference = read(pilot.RUN / "main_result.json")
    assert reference["state"] == "MATCHED_ARMS_ALIAS_AFTER_FOUR_STEPS"
    assert read(pilot.RUN / "PROGRESS.json")["state"] == "INDEPENDENT_AUDIT_PASS"
    assert read(pilot.DOC / "BACKUP_READBACK_RECEIPT.json")["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
    vectors = {}

    def capture(name, data):
        assert data.shape == (11906,) and np.isfinite(data).all()
        vectors[name] = data.copy()

    def save_matched(name, extension, data):
        canonical = output / f"{name}.{extension}"
        path = output / f"{name}_audit.{extension}" if audit else canonical
        with path.open("xb") as f:
            f.write(data)
        if audit:
            assert data == canonical.read_bytes()
        return hashlib.sha256(data).hexdigest()

    adam_files = {}

    def save_adam(name, state):
        import torch

        buffer = io.BytesIO()
        torch.save(state, buffer)
        adam_files[name] = save_matched(name, "pt", buffer.getvalue())

    result = pilot.solve(audit, selected_arms=ARMS, authorization_dir=authorization_dir, capture=capture,
                         capture_adam=save_adam if retain_actor_adam else None)
    assert result["state"] == "TWO_DISTINCT_NONZERO_ACTOR_UPDATES"
    assert result["accepted"] == dict.fromkeys(ARMS, 4)
    assert result["behavior_advantages_sha256"] == reference["behavior_advantages_sha256"]
    assert result["final_policy_sha256"] == {name: reference["final_policy_sha256"][name] for name in ARMS}
    normalized = json.loads(json.dumps(result["trace"], allow_nan=False, default=pilot.primitive))
    assert normalized == [row for row in reference["trace"] if row["arm"] in ARMS]
    files = {}
    for name, data in vectors.items():
        buffer = io.BytesIO()
        np.save(buffer, data, allow_pickle=False)
        files[name] = save_matched(name, "npy", buffer.getvalue())
    result = dict(result, state="SAVED_PAIR_MATCHES_PRIOR_TRACE", parameter_files_sha256=files)
    if retain_actor_adam:
        assert set(adam_files) == set(ARMS)
        result["adam_files_sha256"] = adam_files
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    audit = parser.parse_args().audit
    result = solve(audit)
    with (RUN / ("audit_result.json" if audit else "main_result.json")).open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False, default=pilot.primitive)
        output.write("\n")
