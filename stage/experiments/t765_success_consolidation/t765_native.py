"""Reuse the audited compact native runner with this study's actor and bounds."""
import sys
import t765_common as C
import t765_actor as A

sys.path.insert(0, str(C.ROOT / 'stage/experiments/t764_correlated_ppo'))
import t764_native as Shared


def configure():
    # Each worker or audit runs in its own process with one actor implementation.
    Shared.C = C
    Shared.A = A


def worker(pipe, protocol, counts, abort):
    configure()
    Shared.worker(pipe, protocol, counts, abort)


def inspect(protocol, arrays, row, model):
    configure()
    assert row['seed'] is None
    return Shared.inspect(protocol, arrays, row, model)
