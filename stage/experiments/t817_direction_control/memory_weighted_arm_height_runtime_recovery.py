"""Recover arm readings using the loaded Stage runtime code objects for provenance."""

import dis
import marshal
from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_arm_height_audit as original

DOC = original.DOC.with_name("arm_height_runtime_recovery")
RUN = original.RUN.with_name(DOC.name)


def method_record(method):
    code = method.__code__
    instructions = list(dis.get_instructions(code))
    return dict(path=code.co_filename, function=method.__qualname__,
                loaded_code_sha256=original.core.sha(marshal.dumps(code)),
                name_references=list(code.co_names),
                state_access_operations=[i.opname for i in instructions if i.opname in (
                    "STORE_SUBSCR","STORE_ATTR","DELETE_SUBSCR","DELETE_ATTR")])


if __name__ == "__main__":
    auth = original.core.read(DOC/"AUTHORIZATION.json")
    role, = sys.argv[1:]
    with patch.multiple(original.previous,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role == "supervise":
            original.previous.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            with patch.object(original,"method_record",method_record):
                original.core.write(RUN/f"{role}_result.json",original.solve(auth,role))
