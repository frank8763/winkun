"""Register one bounded endpoint retry after a clear Stage resource window."""

from pathlib import Path
import time
from unittest.mock import patch

import memory_weighted_northwest_reserve_same_side_box_post_endpoints as first
import memory_weighted_southwest_apron_driver as driver
from memory_weighted_parallel_stage_pause import pause_on_overlap

SOURCE="northwest_reserve_same_side_box_post_endpoints"
KEY=SOURCE+"_recovery2"
DOC=driver.DOC/KEY
RUN=driver.RUN/KEY
ENTRY=Path(__file__).resolve()

def register():
    original=driver.read(driver.DOC/SOURCE/"AUTHORIZATION.json")
    previous=driver.read(driver.DOC/(SOURCE+"_recovery")/"EXECUTION.json")
    assert previous["original_attempt"]=="INCOMPLETE" and previous["original_scientific_steps"]==0
    base=dict(original)
    base.update(state="REGISTERED_STAGE_NORTHWEST_RESERVE_SAME_SIDE_BOX_POST_ENDPOINTS_RECOVERY2",
               unit="stage-memory-weighted-northwest-reserve-same-side-box-post-endpoints-recovery2.service")
    now=time.time(); base.update(start_epoch=now,scout_wait_stop_epoch=now+120,stop_epoch=now+520)
    files={Path(k):v for k,v in original["inputs_sha256"].items()}
    DOC.mkdir(parents=True,exist_ok=True)
    (DOC/"PROTOCOL.md").write_text("Recovery2 reuses the locked endpoint contract and adds no new source or seed.\n")
    fileset=set(files)
    fileset.update({DOC/"PROTOCOL.md",ENTRY,driver.CODE/"memory_weighted_parallel_stage_pause.py",
                  driver.CODE/"memory_weighted_southwest_apron_single_post_release_endpoints.py",
                  driver.CODE/"memory_weighted_northwest_reserve_same_side_box_post_zero_step.py",
                  driver.DOC/SOURCE/"EXECUTION.json",driver.DOC/SOURCE/"FINDINGS.md",
                  driver.DOC/(SOURCE+"_recovery")/"EXECUTION.json"})
    base["inputs_sha256"]={str(p):driver.file_sha(p) for p in sorted(fileset)}
    base["recovery_of"]=SOURCE
    (DOC/"AUTHORIZATION.json").write_text(__import__("json").dumps(base,indent=2)+"\n")
    (DOC/"PROTOCOL.md").write_text(Path(driver.DOC/SOURCE/"PROTOCOL.md").read_text()+
                 "\nRecovery2 uses same zero-step inputs and the original 69,394-physics-step cap. It records the prior admission failure and creates no additional seed or task.\n")
    print("REGISTERED", DOC, base["unit"])

if __name__=="__main__":
    register()
