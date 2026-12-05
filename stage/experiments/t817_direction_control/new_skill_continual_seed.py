"""Reconstruct and independently check the two current actors and Adam moments."""

import argparse
import json

import new_skill_pair_checkpoints as pair


DOC = pair.DOC.with_name("new_skill_continual")
RUN = pair.RUN.with_name("new_skill_continual_seed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    audit = parser.parse_args().audit
    result = pair.solve(audit, output=RUN, authorization_dir=DOC, retain_actor_adam=True)
    prior = pair.read(pair.RUN / "main_result.json")
    assert result["parameter_files_sha256"] == prior["parameter_files_sha256"]
    assert result["final_policy_sha256"] == prior["final_policy_sha256"]
    with (RUN / ("audit_result.json" if audit else "main_result.json")).open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False, default=pair.pilot.primitive)
        output.write("\n")
