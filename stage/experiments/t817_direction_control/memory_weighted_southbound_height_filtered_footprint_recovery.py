"""Recover a zero-step height-filtered footprint after source-field repair."""
import sys
from pathlib import Path
from unittest.mock import patch
import memory_weighted_southbound_height_filtered_footprint as original
core=original.core
DOC=original.DOC.with_name('southbound_height_filtered_footprint_recovery')
RUN=original.RUN.with_name(DOC.name)
if __name__=='__main__':
 role=sys.argv[1]
 auth=core.read(DOC/'AUTHORIZATION.json')
 with patch.multiple(original,DOC=DOC,RUN=RUN,ENTRY=Path(__file__).resolve()):
  if role=='supervise': original.runner.supervise(auth)
  else: core.write(RUN/f'{role}_result.json',original.runner.solve(auth,role))
