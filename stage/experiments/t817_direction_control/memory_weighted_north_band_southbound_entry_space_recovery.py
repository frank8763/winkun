"""Use the locked four-record prefix with the earlier eight-record Stage loader."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_band_southbound_entry_space as original

runner, core = original.runner, original.core
DOC = runner.DOC.with_name("north_band_southbound_entry_space_recovery")
RUN = runner.RUN.with_name(DOC.name)
original_audit_sources = original.previous.audit_sources


def audit_sources(auth, guard, audit):
    initial = auth["telemetry"]
    later = auth["additional_telemetry"]
    assert len(initial) == 4 and len(later) == 6
    a,b,edges,length2,boxes,starts = original_audit_sources(
        dict(auth,telemetry=initial+later[:4]),guard,audit)
    half_open = sum((row["physics"]+99)//100 for row in initial)
    assert half_open==1241
    assert boxes.shape[1] == half_open+sum((row["physics"]+99)//100 for row in later[:4])
    return a,b,edges,length2,boxes[:,:half_open],starts


if __name__=="__main__":
    auth=core.read(DOC/"AUTHORIZATION.json")
    role,=sys.argv[1:]
    with patch.multiple(runner,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
        if role=="supervise":
            runner.supervise(auth)
        else:
            assert role in auth["role_cpus"]
            with patch.object(original,"RUN",RUN),patch.object(original.previous,"audit_sources",audit_sources):
                result=original.solve(auth,role)
            result["state"]="STAGE_NORTH_BAND_SOUTHBOUND_ENTRY_SPACE_RECOVERED"
            core.write(RUN/f"{role}_result.json",result)
