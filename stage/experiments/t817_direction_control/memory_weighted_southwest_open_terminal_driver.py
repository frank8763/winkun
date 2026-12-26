"""Close and advance this fixed southwest run through the existing Stage driver."""

from pathlib import Path
import sys
from unittest.mock import patch

import memory_weighted_north_apron_right_then_left_driver as prior


d = prior.driver
SOURCE = "southwest_apron_open_terminal_box_post"
PREVIOUS_SOURCE = prior.SOURCE
ENTRY = Path(__file__).resolve().relative_to(d.ROOT)


def start_backup(doc, run, entry, auth):
    name = auth["unit"].removesuffix(".service") + "-backup"
    tool = d.ROOT / d.CODE / "memory_weighted_block_readback.py"
    d.launch(name, "14", 195, (tool, d.ROOT / doc, d.ROOT / run, d.ROOT / entry, "supervise"),
             doc / "TRANSPORT_LAUNCH.json")


def close_static():
    doc, run = d.DOC / SOURCE, d.RUN / SOURCE
    entry = d.CODE / f"memory_weighted_{SOURCE}.py"
    auth, launch = (d.read(doc / file) for file in ("AUTHORIZATION.json", "LAUNCH.json"))
    progress = d.read(run / "PROGRESS.json")
    service = d.properties(launch["unit"], ("MainPID", "ActiveState", "Result"))
    assert service["MainPID"] == "0" and service["ActiveState"] in ("inactive", "failed")
    assert (progress["supervisor_pid"], progress["supervisor_startticks"]) == (launch["pid"], launch["startticks"])
    assert d.startticks(launch["pid"]) != launch["startticks"]
    assert all(d.startticks(row["pid"]) != row["startticks"] for row in progress["roles"].values() if "pid" in row)
    data = run / "main_result.json"
    lines = ["# 西南开放末段固定根静态结果", ""]
    if progress["state"] == "INDEPENDENT_AUDIT_PASS":
        assert data.read_bytes() == (run / "audit_result.json").read_bytes()
        result = d.read(data)
        failed = [name for name, passed in result["gates"].items() if not passed]
        lines.extend([
            f"静态资格 **{'通过' if not failed else '失败'}**。"
            f"{sum(result['gates'].values())}/{len(result['gates'])} 项门通过。"
            f"{'未过门为 ' + '、'.join(failed) + '。' if failed else ''}",
            f"覆盖 {result['route_count']} 条、{result['coverage_boxes']:,} 个覆盖盒，"
            f"{result['out_of_bounds_exclusions']} 条越界仅作排重。"
            f"早晚路线下界 {result['route_witnesses']['early']['margin_m']:.6f}／"
            f"{result['route_witnesses']['late']['margin_m']:.6f} 米。",
            f"计倾斜的末段全车净空 {result['minimum_body_m']['terminal'][0]:.6f} 米，"
            f"全车场界下界 {result['margins_m']['field']:.6f} 米。"
            "箱柱均在早段原束可见，两个晚探均退离。",
            "主冷逐字节一致，零初始化、物理步、回合、前向和学习。"
        ])
        progress["result_sha256"] = d.file_sha(data)
    else:
        lines.append(f"静态块提前退出，状态 {progress['state']}。保留原执行证据。")
    d.write(doc / "EXECUTION.json", dict(progress, systemd_final=service, identities_exited_verified=True))
    with (doc / "FINDINGS.md").open("x") as stream:
        stream.write("\n".join(lines + ["", "[合同](PROTOCOL.md) · [执行](EXECUTION.json)", ""]))
    start_backup(doc, run, entry, auth)


def findings(result, suffix):
    if suffix == prior.ZERO:
        box, post = result["early_box_return"], result["early_post_return"]
        failed = [name for name, passed in result["gates"].items() if not passed]
        return ("# 西南开放末段固定根原生零步\n\n"
                f"零步资格 **{'通过' if result['qualified'] else '失败'}**。"
                f"{sum(result['gates'].values())}/{len(result['gates'])} 项门通过。"
                f"{'未过门为 ' + '、'.join(failed) + '。' if failed else ''}"
                f"箱体第 {box['ray']} 束实测 {box['measured_m']:.8f} 米，"
                f"圆柱第 {post['ray']} 束实测 {post['measured_m']:.8f} 米。"
                f"实车场界余量 {result['boundary_m']:.8f} 米。"
                "零步首包与完整积分逐字节一致。两次初始化，零物理步、完整回合与学习。 [执行](EXECUTION.json)")
    return original_findings(result, suffix).replace("北侧外带东向双柱", "西南开放末段")


original_findings = prior.terminal_findings


def register(suffix):
    write = d.write

    def pin(path, value):
        if path.name == "AUTHORIZATION.json":
            value["inputs_sha256"][str(ENTRY)] = d.file_sha(ENTRY)
            if suffix == prior.ZERO:
                north = d.RUN / f"{PREVIOUS_SOURCE}_zero_step" / "main_result.json"
                prior.verify_archive(d.DOC / f"{PREVIOUS_SOURCE}_zero_step")
                identity = d.read(north)["reset"]
                value["known_scenes"] = sorted({*value["known_scenes"], identity["scene_sha256"]})
                value["known_integrals"] = sorted({*value["known_integrals"], identity["integration_sha256"]})
                value["inputs_sha256"][str(north)] = d.file_sha(north)
            else:
                template = d.read(d.DOC / f"{prior.EAST}_endpoints" / "AUTHORIZATION.json")
                for name, sha in template["inputs_sha256"].items():
                    if name.endswith(".pt.gz"):
                        assert d.file_sha(Path(name)) == sha
                        value["inputs_sha256"][name] = sha
        write(path, value)

    with patch.object(prior, "SOURCE", SOURCE), patch.object(d, "write", pin):
        prior.register(suffix)


if __name__ == "__main__":
    action, block = sys.argv[1:]
    if block == "static":
        assert action == "close"
        close_static()
    else:
        assert block in (prior.ZERO, prior.ENDPOINTS)
        if action == "register":
            register(block)
        else:
            assert action == "close"
            with patch.object(prior, "SOURCE", SOURCE), patch.object(prior, "terminal_findings", findings):
                prior.close(block)
