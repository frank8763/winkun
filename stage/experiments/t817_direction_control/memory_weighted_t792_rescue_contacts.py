"""Recover recognized static obstacle names when the other contact geom is unnamed."""

import argparse
import json
from pathlib import Path
import struct
import time
from zipfile import ZipFile

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard


DOC = core.DOC / "t792_rescue_contacts"
RUN = core.BASE_RUN / DOC.name
SUPERVISOR = core.supervisor


def read_terminal(path, audit):
    if audit:
        with ZipFile(path) as archive:
            raw = archive.read("terminal_json.npy")
        assert raw[:8] == b"\x93NUMPY\x01\x00"
        header_bytes, = struct.unpack_from("<H", raw, 8)
        return json.loads(raw[10 + header_bytes:])
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(archive["terminal_json"].tobytes())


def verify(auth, audit):
    isolated = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    start = time.monotonic()
    role = "audit" if audit else "main"
    guard = make_guard(min(auth["stop_epoch"], time.time() + auth[f"{role}_limit_s"]) - 5, audit=True)
    prior = core.read(core.ROOT / auth["prior"][role])
    atlas = core.read(core.ROOT / auth["geometry"][role])
    assert atlas["identity"]["scene_sha256"] == auth["scene_sha256"]
    obstacles = atlas["obstacles"]
    result = []
    for relative, prior_contacts, outcome in zip(auth["records"], prior["terminal_contact_records"],
                                                  prior["original_outcomes"], strict=True):
        guard()
        terminal = read_terminal(core.ROOT / relative, audit)
        assert terminal["complete"] and terminal["physics_steps"] == outcome["physics"]
        assert terminal["collision"] == outcome["collision"] and terminal["success"] == outcome["reached"]
        rows = terminal["terminal_contacts"]
        assert len(rows) == prior_contacts["contact_record_rows"]
        observed = {}
        for contact in rows:
            a, b = contact["geom1"], contact["geom2"]
            assert (a is None or isinstance(a, str)) and (b is None or isinstance(b, str))
            if audit:
                named = {key for key in obstacles if a == key or b == key}
            else:
                named = {a, b} & obstacles.keys()
            for key in named:
                group = observed.setdefault(key, dict(rows=0, unnamed_partner_rows=0))
                group["rows"] += 1
                group["unnamed_partner_rows"] += int(a is None or b is None)
        result.append(dict(physics=outcome["physics"], obstacle_matches=[
            dict(name=name, **observed[name], geometry=obstacles[name]) for name in sorted(observed)]))
    return dict(state="T792_RESCUE_CONTACT_NAMES_CHECKED", arms=result, path_metrics_reused=True,
                native=0, native_physics_steps=0, model_calls=0, sampling_calls=0, optimizer_steps=0,
                elapsed_seconds=time.monotonic()-start, isolation_sampled_seconds=isolated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supervise", action="store_true")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC / "AUTHORIZATION.json")
    SUPERVISOR.DOC, SUPERVISOR.RUN, SUPERVISOR.ENTRY = DOC, RUN, Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN / f"{role}_result.json", verify(auth, args.audit))
