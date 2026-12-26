"""Resume the unissued window trials using the archived native reset pose."""

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

import dynamic_t502_window as window

fixed, leases, reference = window.fixed, window.leases, window.reference
ENTRY = Path(__file__).resolve()
PROTOCOL = window.PROTOCOL.with_name("DYNAMIC_T502_WINDOW_PREFLIGHT_RECOVERY.md")
FAILED = window.BLOCKS[4]
original_entry = window.ENTRY
original_folder = window.folder
original_unit = window.unit
original_authorization = fixed.authorization
original_register = window.register
original_summarize = window.summarize


def recovery_name(name):
    return name + "_recovery" if name == FAILED else name


def folder(name):
    if name == FAILED:
        return fixed.RUNS / recovery_name(name)
    return original_folder(name)


def register(name):
    assert window.BLOCKS.index(name) >= window.BLOCKS.index(FAILED)
    failed = original_folder(FAILED)
    prior = original_authorization(FAILED)
    progress = fixed.read(failed / "PROGRESS.json")
    assert progress["state"] == "INCOMPLETE" and progress["native_attempts"] == progress["steps_recorded"] == 0
    assert not (failed/"GO.json").exists()
    window.small.checked_members(failed/"LOCAL_READBACK.json")
    original_hash = fixed.read(prior)["inputs"][window.pinned(original_entry)]
    assert fixed.sha(original_entry) == original_hash

    paths = (original_entry, PROTOCOL, prior, failed/"PROGRESS.json", failed/"LOCAL_READBACK.json")
    verify_inputs = leases.verify_inputs

    def verify_recovery(config):
        config["inputs"].update({window.pinned(p): fixed.sha(p) for p in paths})
        verify_inputs(config)

    with patch.object(leases, "verify_inputs", verify_recovery):
        original_register(name)


def worker(name, slot, cpu, deadline):
    _, rows, slots = window.plan(name)
    i, = slots[slot]
    row = rows[i]["window"]
    before = row["large"]
    original_exposure = reference.exposure
    with ExitStack() as stack:
        if before:
            archive = stack.enter_context(np.load(fixed.ROOT / before["raw"], allow_pickle=False))
            reset = stack.enter_context(np.load(fixed.ROOT / row["static"]["source"], allow_pickle=False))
            for key in ("initial", "goal", "scene"):
                window.compare_exact(reset[key], archive[key])
            window.compare_exact(reset["poses"][0,:2], archive["start_pose"][:2])
            start_pose = reset["poses"][0]
            physical = window.saved_physics(fixed.ROOT / before["physics"])
            states, actions, hits = archive["states"], archive["actions"], archive["hit_beams"]

        def exposure(post):
            ranges, rays = original_exposure(post)
            step = post.env.step_count
            if before and step <= row["start"]:
                idx = step // 100
                window.compare_exact(ranges, states[idx,:48])
                window.compare_exact(rays, hits[idx])
                pose = physical[step-1,4:7] if step else start_pose
                window.compare_exact(np.asarray(post.env._pose()[:3]), pose)
                if idx:
                    window.compare_exact(post.env.prev_action, actions[idx-1])
            return ranges, rays

        stack.enter_context(patch.object(reference, "exposure", exposure))
        stack.enter_context(patch.object(reference, "motion_xy", window.motion_xy))
        stack.enter_context(patch.object(reference, "phase_checks", window.phase_checks))
        reference.worker(name, slot, cpu, deadline)


def summarize():
    original_summarize()
    report = window.REPORT.read_text()
    report = report.replace(f"/{FAILED}/AUDIT.json", f"/{recovery_name(FAILED)}/AUDIT.json")
    extra = ("\n第 5 批零步预检停发已保留，恢复用已审原生首位姿进行逐位核验。"
             f" [工程接续]({PROTOCOL.name}) · "
             "[两重点任务轨迹](../../../runs/t817_direction_control/dynamic_t502_window_report/T502_WINDOW_FOCUS.png)\n")
    temp = window.REPORT.with_suffix(".new")
    temp.write_text(report + extra)
    temp.replace(window.REPORT)


def main():
    window.ENTRY = ENTRY
    window.folder = folder
    window.unit = lambda name: original_unit(recovery_name(name))
    fixed.authorization = lambda name: original_authorization(recovery_name(name))
    window.register = register
    window.worker = worker
    window.summarize = summarize
    window.main()


if __name__ == "__main__":
    main()
