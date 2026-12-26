# T1311 派发前准入冲突记录

2026-12-26。原 [T1311 预注册](T1311_FAILURE_SCOPE.md) 与三份代码保留不变。首次调用原控制器准入时，目录未创建，无登记、无科学角色、无采集或训练。保留本次错误原文核心。

    File "stage/experiments/t817_direction_control/t1311_control.py", line 46, in launch
        assert not list(R.glob(name.lower()+'*')) and not list(D.glob(name+'*FAIL*'))
    AssertionError

原协议文件名 T1311_FAILURE_SCOPE.md 本身含 FAIL。五锁内核对该模式唯一命中为此协议且原协议 SHA 仍等于登记常量，确认 runs 无同号目录。仅将命中检查改为唯一命中预注册文件，保留其他失败保护。新增固定原控制器和本说明的散列。原预算、阶段数、独审与主算次序、方案、数据、指标和门均不变，t1311a_control 仅用于该次首次实际登记和派发。禁止再调用旧入口。