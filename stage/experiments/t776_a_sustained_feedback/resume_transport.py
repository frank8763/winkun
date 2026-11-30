"""Resume the one T776 transport before its original cutoff."""
import importlib.util
from pathlib import Path
import time

import t776_common as C


def main():
    d=C.DOC/'evidence_sync'
    assert time.time()<C.read(d/'AUTHORIZATION.json')['transport_stop']
    assert not (d/'REMOTE_INDEX_RECEIPT.json').exists()
    # Keep the original failure intact while keeping the retry's error separate.
    (d/'FAILURE.json').rename(d/'INITIAL_FAILURE.json')
    entry=Path(__file__).with_name('transport.py')
    spec=importlib.util.spec_from_file_location('t776_resume',entry)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__=='__main__':
    main()
