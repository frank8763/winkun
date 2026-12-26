"""Fresh-process CPU14 audit; preserve the CPU15 import-guard rejection."""
from pathlib import Path
from unittest.mock import patch
import json
import os
import sys

import t904_policy_equivalence as check


if __name__ == "__main__":
    assert os.sched_getaffinity(0) == {14} and 14 in check.leases.resource_sample()[0]
    old = check.OUT
    target = old.with_name("t904_policy_equivalence_cold")
    assert not target.exists()
    assert not (old/"audit.json").exists()
    with patch.object(check,"OUT",target), patch.object(sys,"argv",[__file__,"main"]):
        check.main()
    main = check.base.read(old/"main.json")
    assert main == check.base.read(target/"main.json")
    result = dict(state="COLD_AUDIT_PASS",traces=80,decisions=main["decisions"],new_physics=0,
                  main_sha256=check.fixed.sha(old/"main.json"),cold_sha256=check.fixed.sha(target/"main.json"),
                  cpu=14,prior_cpu15_attempt="Stopped at post-import affinity guard before replay",
                  source_sha256=check.fixed.sha(Path(__file__)), remote_readback=False)
    with (target/"AUDIT.json").open("x") as stream:
        json.dump(result,stream,indent=2);stream.write("\n")
    files=[*sorted(p for p in old.rglob("*") if p.is_file()),*sorted(target.glob("*.json")),
           Path(__file__).resolve(),Path(check.__file__).resolve()]
    members=[dict(path=check.base.pin(p),sha256=check.fixed.sha(p),bytes=p.stat().st_size) for p in files]
    with (target/"LOCAL_READBACK.json").open("x") as stream:
        json.dump(dict(state="LOCAL_SHA256_READBACK_PASS",members=members,remote_readback=False),stream,indent=2)
        stream.write("\n")
    for row in members:
        assert check.fixed.sha(check.fixed.ROOT/row["path"])==row["sha256"]
    print(json.dumps(result),flush=True)
