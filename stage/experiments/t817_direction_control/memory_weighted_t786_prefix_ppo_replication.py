"""One prelocked paired training-seed replication; no selection or seed sweep."""

from contextlib import ExitStack
from pathlib import Path
import os
import sys
import time
from unittest.mock import patch

import memory_weighted_t786_prefix_ppo_recovery as repair

prior, cycle = repair.prior, repair.cycle
DOC = prior.DOC.with_name("t786_prefix_ppo_replication_02")
RUN = prior.RUN.with_name(DOC.name)
ENTRY = Path(__file__).resolve()
UNIT = "stage-t786-prefix-ppo-replication-02"
SEED = 2026121030
OLD_DOC = prior.DOC
OLD_JUDGMENT = prior.judgment


def judgment(arms):
    result = OLD_JUDGMENT(arms)
    result["original_pilot_gate_pass"] = result["pilot_pass"]
    result["north_gain_replicated"] = "north" in result["unique_deterministic_prefix_gains"]
    result["pilot_pass"] = result["pilot_pass"] and result["north_gain_replicated"]
    return result


def register():
    cycle.quiet()
    assert os.sched_getaffinity(0) == {14}
    assert not RUN.exists() and not (DOC / "AUTHORIZATION.json").exists()
    assert cycle.verified_close(repair.DOC)["qualification_state"] == "PILOT_PASS"
    cycle.verified_close(OLD_DOC)
    auth = cycle.read(OLD_DOC / "AUTHORIZATION.json")
    sources = set()
    for name, digest in auth["inputs_sha256"].items():
        assert not any(word in name for word in cycle.FORBIDDEN)
        path = cycle.ROOT / name
        assert cycle.file_sha(path) == digest, name
        sources.add(path)
    for doc in (OLD_DOC, repair.DOC):
        sources.update((doc / "AUTHORIZATION.json", doc / "EXECUTION.json",
                        doc / "RESTORE_INDEX.json", doc / "BACKUP_READBACK_RECEIPT.json"))
    old_result = repair.RUN / "main_result.json"
    sources.update((old_result, *cycle.verified_index(repair.DOC, [old_result])))
    sources.update((ENTRY, DOC / "PROTOCOL.md", DOC / "PREFLIGHT.json", DOC / "LITERATURE.md",
                    DOC / "PRIOR_ERRATUM.md", prior.pair.volume.ENTRY, cycle.READBACK))
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name and name.endswith(".py"):
            path = Path(name).resolve()
            if path.is_relative_to(cycle.ROOT):
                sources.add(path)
    names = sorted(str(path.relative_to(cycle.ROOT)) for path in sources)
    assert not any(word in name for word in cycle.FORBIDDEN for name in names)
    train, evaluate = prior.schedule()
    old_train = auth["train"]
    assert not {j["seed"] for b in train for j in b} & {j["seed"] for b in old_train for j in b}
    assert evaluate == auth["evaluate"]
    preflight = cycle.read(DOC / "PREFLIGHT.json")
    assert preflight["state"] == "PASS" and preflight["seed"] == SEED
    assert preflight["entry_sha256"] == cycle.file_sha(ENTRY)
    now = time.time()
    auth.update(unit=UNIT + ".service", inputs_sha256={name: cycle.file_sha(cycle.ROOT/name) for name in names},
                train=train, evaluate=evaluate, training_seed=SEED, replication_index=2,
                start_epoch=now, stop_epoch=now+770, scout_wait_stop_epoch=now+120,
                max_native_attempts=36, primary_gate="north_gain_and_original_pilot_gate",
                predecessor_result_sha256=cycle.file_sha(old_result))
    cycle.write(DOC / "AUTHORIZATION.json", auth)
    cycle.service.launch(UNIT, "14-15", 775, (ENTRY, "supervise"), DOC / "LAUNCH.json")


def solve(auth, role):
    result = prior.solve(auth, role)
    result.update(state="T786_PREFIX_PPO_REPLICATION_02_AUDITED", training_seed=SEED, replication_index=2)
    return result


def findings(result, status):
    text = prior.findings(result, status)
    if result is not None:
        status["qualification_state"] = "REPLICATION_PASS" if result["pilot_pass"] else "REPLICATION_GATE_NOT_MET"
    return text.replace("# T786 八持有续行与普通重置 PPO 小试", "# T786 配对 PPO 第二训练随机流复验") + (
        "\n本块从原冻结 T786 独立初始化，只改变训练随机流及 Value 初始化种子。"
        "主门要求再次获得北墙确定性八持有独有收益并通过原配对保持门。"
        "与前一训练实例共享已见根和验收随机流；不是新场景泛化或独立验收样本。"
        "冻结 T501/T786 八持有仍为 0/2；新正式资格计数为零；安全强化学习为零，心跳停止。\n"
    )


def bindings():
    stack = ExitStack()
    engine = prior.native.south.endpoints.pair
    stack.enter_context(patch.multiple(prior, DOC=DOC, RUN=RUN, ENTRY=ENTRY, UNIT=UNIT, SEED=SEED,
                                      judgment=judgment, open_session=repair.open_session))
    stack.enter_context(patch.object(prior.extended, "check_row", repair.adapted_row))
    stack.enter_context(patch.object(cycle, "READBACK", prior.pair.volume.ENTRY))
    stack.enter_context(patch.multiple(engine, DOC=DOC, RUN=RUN))
    return stack


if __name__ == "__main__":
    mode, = sys.argv[1:]
    with bindings():
        if mode == "register":
            register()
        elif mode == "close":
            cycle.close(DOC, RUN, ENTRY, findings)
        elif mode == "recover_backup":
            cycle.archive(DOC, RUN, ENTRY, recovery=True)
        else:
            cycle.run_worker(DOC, RUN, ENTRY, mode, solve, supervise=prior.native.south.endpoints.pair.supervise)
