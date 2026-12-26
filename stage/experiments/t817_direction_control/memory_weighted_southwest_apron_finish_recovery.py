"""Close the recovered reset and dispatch its bounded readback."""

import memory_weighted_southwest_apron_driver as driver
from memory_weighted_southwest_apron_recovery_driver import REPAIR


def close():
    doc, run = driver.DOC / REPAIR, driver.RUN / REPAIR
    entry = driver.CODE / ("memory_weighted_" + REPAIR + ".py")
    identity = driver.read(doc / "LAUNCH.json")
    final = driver.properties(identity["unit"], ("MainPID", "Result", "ActiveState"))
    assert final["MainPID"] == "0" and final["ActiveState"] in ("inactive", "failed"), final
    status = driver.read(run / "PROGRESS.json")
    assert (identity["pid"], identity["startticks"]) == (status["supervisor_pid"], status["supervisor_startticks"])
    pids = [(identity["pid"], identity["startticks"]),
            *((row["pid"], row["startticks"]) for row in status["roles"].values())]
    assert all(driver.startticks(pid) != ticks for pid, ticks in pids)
    status.update(systemd_final=final, identities_exited_verified=True)
    if status["state"] == "INDEPENDENT_AUDIT_PASS":
        main = run / "main_result.json"
        assert main.read_bytes() == (run / "audit_result.json").read_bytes()
        result = driver.read(main)
        status.update(result_sha256=driver.file_sha(main), qualified=result["qualified"])
        summary = (f"原生零步资格：{result['qualified']}。每角色一次初始化，零物理步和学习。"
                   f"首包整车场界余量 {result['boundary_m']:.6f} 米。")
        if not result["qualified"]:
            summary += " 失败门为 " + "、".join(key for key, value in result["gates"].items() if not value) + "。"
    else:
        summary = f"恢复块未完成。执行状态为 `{status['state']}`。保留全部记录。"
    driver.write(doc / "EXECUTION.json", status)
    with (doc / "FINDINGS.md").open("x") as stream:
        stream.write("# 西南外缘西向单柱原生零步恢复\n\n" + summary +
                     "\n\n主算和独审各绑一颗物理核。 [合同](PROTOCOL.md) · [执行](EXECUTION.json)\n")
    unit = identity["unit"].removesuffix(".service") + "-backup"
    transfer = driver.ROOT / driver.CODE / "memory_weighted_block_readback.py"
    driver.launch(unit, "14", 195, (transfer, driver.ROOT / doc, driver.ROOT / run,
                                    driver.ROOT / entry, "supervise"), doc / "TRANSPORT_LAUNCH.json")


if __name__ == "__main__":
    close()
