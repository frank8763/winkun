"""Extract the first audited causal history window of each training episode."""

import argparse
from pathlib import Path
import time

import numpy as np

import memory_weighted_fork as core
from memory_weighted_hold_guard import make_guard
from memory_weighted_pair_ingestion_preflight import HISTORY, floats


DOC = core.DOC / "south_inner_passage_training_windows"
RUN = core.BASE_RUN / DOC.name
ENDS = core.DOC / "south_inner_passage_endpoints"
COVERAGE = core.DOC / "south_inner_passage_coverage"
SUPERVISOR = core.supervisor


def read_window(root, coverage, index, anchor, audit):
    path = core.BASE_RUN / ENDS.name / f"{root['id']}_{index}.npz"
    assert core.sha(path.read_bytes()) == coverage["archive_sha256"]
    with np.load(path, allow_pickle=False) as data:
        states, commands, counts = (data[key] for key in ("states", "actions", "native_counts"))
        selected = slice(anchor-HISTORY, anchor)
        assert states.dtype == commands.dtype == np.dtype("<f4")
        assert states.shape == (len(counts),120) and commands.shape == (len(counts),2)
        assert data["goal"].tolist() == root["goal"] and root["split"] == "training_only"
        assert not data["end_flags"][:-1].any() and data["end_flags"][-1].tolist() == [0,1,0]
        assert (data["weights"]==float(index)).all() and (counts[selected]==100).all()
        assert core.same(states[1:,117:119], commands[:-1]) and not states[0,117:119].any()
        assert all(r["actual_command"]==commands[r["decision"]].tolist()
                   for r in coverage["rows"][anchor-HISTORY:anchor+1])
        assert np.isfinite(states[anchor-HISTORY:anchor+1]).all()
        assert np.isfinite(commands[anchor-HISTORY:anchor+1]).all()
        if audit:
            history = b"".join(floats(packet,120,"observation") + floats(command,2,"command")
                                for packet,command in zip(states[selected],commands[selected],strict=True))
            query = history + floats(states[anchor],120,"observation")
            label = floats(commands[anchor],2,"command")
        else:
            history = np.column_stack((states[selected],commands[selected]))
            query = history.tobytes() + states[anchor].tobytes()
            label = commands[anchor].tobytes()
        first_step = int(counts[:anchor-HISTORY].sum())
        anchor_step = int(counts[:anchor].sum())
        assert anchor_step-first_step == 100*HISTORY
    assert len(query)==4*(HISTORY*122+120) and len(label)==8
    return query,label,first_step,anchor_step


def solve(auth, audit):
    isolation = SUPERVISOR.wait_for_clear_cores(auth["stop_epoch"])
    started = time.monotonic()
    limit = auth["audit_limit_s" if audit else "main_limit_s"]
    guard = make_guard(min(auth["stop_epoch"],time.time()+limit),audit=True)
    for source in (ENDS,COVERAGE):
        assert core.read(source/"EXECUTION.json")["state"] == "INDEPENDENT_AUDIT_PASS"
        receipt = core.read(source/"BACKUP_READBACK_RECEIPT.json")
        assert receipt["state"] == "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"
        assert core.sha((source/"RESTORE_INDEX.json").read_bytes()) == receipt["restore_index"]["sha256"]
    root = core.read(ENDS/"ROOT.json")
    role = "audit" if audit else "main"
    cover = core.read(core.BASE_RUN/COVERAGE.name/f"{role}_result.json")
    results,queries = [],[]
    for index,policy in enumerate(("T501","T786")):
        guard()
        item = cover["summaries"][index]
        assert item["policy"]==policy and item["eligible"]
        hits = [row["matched"] for row in item["rows"]]
        first = next(i for i in range(len(hits)-HISTORY) if all(hits[i:i+HISTORY]))
        anchor = first + HISTORY
        assert anchor < item["exit_decision"]
        query,label,first_step,anchor_step = read_window(root,item,index,anchor,audit)
        queries.append(query)
        query_path, label_path = (RUN/f"{policy}.{kind}.f32" for kind in ("query","label"))
        for path,payload in ((query_path,query),(label_path,label)):
            if audit:
                assert path.read_bytes()==payload
            else:
                with path.open("xb") as stream:
                    stream.write(payload)
        results.append(dict(policy=policy,first_decision=first,anchor_decision=anchor,
                            first_physics=first_step,anchor_physics=anchor_step,query_sha256=core.sha(query),
                            label_sha256=core.sha(label),archive_sha256=item["archive_sha256"]))
    guard()
    return dict(state="SOUTH_INNER_PASSAGE_TRAINING_WINDOWS_VERIFIED",family=root["family"],
                parent_reset=root["parent_reset"],goal_lineage=root["goal_lineage"],split=root["split"],
                records=results, exact_common_query=queries[0]==queries[1],paired_terminal_records=0,
                native=0,native_physics_steps=0,model_calls=0,optimizer_steps=0,
                elapsed_seconds=time.monotonic()-started,isolation_sampled_seconds=isolation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervise", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    auth = core.read(DOC/"AUTHORIZATION.json")
    SUPERVISOR.DOC,SUPERVISOR.RUN,SUPERVISOR.ENTRY = DOC,RUN,Path(__file__).resolve()
    if args.supervise:
        SUPERVISOR.SCOUT_WAIT_DEADLINE = auth["scout_wait_stop_epoch"]
        SUPERVISOR.PAUSE_ON_OVERLAP = True
        SUPERVISOR.main()
    else:
        role = "audit" if args.audit else "main"
        core.write(RUN/f"{role}_result.json",solve(auth,args.audit))
