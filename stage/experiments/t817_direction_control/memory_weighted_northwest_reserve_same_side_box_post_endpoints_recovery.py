"""Resume untouched endpoint roles following an isolation-only admission failure."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import memory_weighted_northwest_reserve_same_side_box_post_endpoints as first

runner, core, endpoints = first.runner, first.core, first.endpoints
DOC = first.DOC.with_name(first.DOC.name + "_recovery")
RUN = first.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()


def schedule():
    import memory_weighted_southwest_apron_driver as driver
    import supervise_model_validation as supervisor

    previous = first.DOC.relative_to(driver.ROOT)
    doc = DOC.relative_to(driver.ROOT)
    auth = driver.read(previous / "AUTHORIZATION.json")
    entry = driver.read(previous / "LAUNCH.json")
    state = driver.read(first.RUN / "PROGRESS.json")
    final = driver.properties(entry["unit"], ("MainPID", "Result", "ActiveState"))
    assert final == dict(MainPID="0", Result="exit-code", ActiveState="failed")
    assert (entry["pid"], entry["startticks"]) == (state["supervisor_pid"], state["supervisor_startticks"])
    assert driver.startticks(entry["pid"]) != entry["startticks"]
    assert not state["roles"] and state["native_physics_steps"] == 0
    assert "No continuously isolated" in state["error"]
    state.update(systemd_final=final, identities_exited_verified=True, native_attempts=0,
                 native_initializations=0, qualified_families=1, qualified_prefix_pairs=0)
    driver.write(previous / "EXECUTION.json", state)
    (previous / "FINDINGS.md").write_text(
        "# 首入口未通过隔离准入\n\n"
        "120 秒内未取得连续 30 秒物理核隔离。未启动两角色，零原生初始化、回合、物理及学习。"
        "保存缺测，在原绝对截止内仅一次隔离恢复。 [执行](EXECUTION.json)\n")
    extend = {doc/"PROTOCOL.md", ENTRY.relative_to(driver.ROOT), previous/"EXECUTION.json",
              previous/"FINDINGS.md", first.RUN.relative_to(driver.ROOT)/"PROGRESS.json"}
    assert all(driver.file_sha(Path(path)) == digest for path, digest in auth["inputs_sha256"].items())
    stop = min(time.time()+90, auth["stop_epoch"]-100)
    overlap_seen = False
    began = time.time()
    while time.time() < stop:
        busy = any(supervisor.overlapping_pids().values())
        if not busy and (overlap_seen or time.time()-began >= 10):
            break
        overlap_seen |= busy
        time.sleep(.2)
    else:
        driver.write(doc/"SCHEDULING.json", dict(state="NO_CLEAR_SAMPLE", wall_s=time.time()-began))
        return
    now = time.time()
    driver.write(doc/"SCHEDULING.json", dict(state="CLEAR_FOR_ADMISSION", wall_s=now-began))
    extend.add(doc/"SCHEDULING.json")
    unit = auth["unit"].removesuffix(".service") + "-recovery"
    auth.update(state="REGISTERED_STAGE_NORTHWEST_RESERVE_SAME_SIDE_BOX_POST_ENDPOINTS_RECOVERY",
                unit=unit+".service", recovery_epoch=now,
                scout_wait_stop_epoch=min(now+120, auth["stop_epoch"]-50))
    assert auth["scout_wait_stop_epoch"] > now + 30
    auth["inputs_sha256"].update({str(path): driver.file_sha(path) for path in sorted(extend)})
    driver.write(doc/"AUTHORIZATION.json", auth)
    driver.launch(unit, "14-15", int(auth["stop_epoch"]-now)+5, (ENTRY, "supervise"), doc/"LAUNCH.json")


if __name__ == "__main__":
    role, = sys.argv[1:]
    if role == "schedule":
        schedule()
    else:
        auth = core.read(DOC/"AUTHORIZATION.json")
        with patch.multiple(runner, DOC=DOC, RUN=RUN, ENTRY=ENTRY), patch.multiple(
                endpoints, DOC=DOC, RUN=RUN, zero=SimpleNamespace(open_training_session=first.open_qualified_session),
        ), patch.multiple(endpoints.pair, DOC=DOC, RUN=RUN):
            if role == "supervise":
                with first.pause_on_overlap(runner, RUN):
                    endpoints.pair.supervise(auth)
            else:
                assert role in endpoints.ROLE_WEIGHT
                result = endpoints.solve(auth, role)
                result["state"] = "STAGE_NORTHWEST_RESERVE_SAME_SIDE_BOX_POST_ENDPOINTS_RECOVERY_AUDITED"
                with patch.object(first.prior, "RUN", RUN):
                    result["progress_readback"] = first.prior.describe_progress(auth)
                core.write(RUN/f"{role}_result.json", result)
