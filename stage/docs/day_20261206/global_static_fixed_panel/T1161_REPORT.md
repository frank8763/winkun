# T1161 T1158 分支与并集冲突只读独审报告

## 决定

独审确认 T1158 原协议同时包含两层要求。A 的两个快档由“或”给出两个冻结时间区间，八格表可以按 A 并集加 B 组成。协议第 22 行又明确要求“各快档分支分开”构造最多 3×4 个凸包，并要求逐格差异不超过 `1e-9`。

T1160 的原件彼此一致。A 并集八格是 8/8 数值和临界见证通过，分支分开口径是 11/12，A 主 `W4_100_600` 失败。并集结果不能替代原协议的分支条款，除非先正式修改协议。当前结论是 `AUDIT_CONSISTENT_PROTOCOL_NO_GO`，Actor 继续 `NO-GO`。

## 独审核对

- T1158 第 15 行确认两个 A 快档区间均属于冻结定义。
- T1158 第 18 行要求合法异档、两端正负等幅和精确界见证。
- T1158 第 22 行要求各快档分支分开、最多 3×4 凸包和 `1e-9` 门。
- T1158 第 24 行保持零训练和 Actor `NO-GO`。
- T1160 八格并集数值和临界见证为 8/8。
- T1160 分支分开数值为 11/12，临界条件也未全过。
- T1159 和 T1160 的失败原件、SHA 和运行登记均存在且一致。
- 没有重跑 T1159/T1160，没有仿真、真实行、策略查询、拟合、优化器步或 Actor 更新。

## 失败原件

T1161 首次审计因引用了错误的父 SHA 而失败，原件保留为 `INDEPENDENT_AUDIT_V1_FAILURE.json`。V2 改用 T1158 自身 `PROTOCOL_AUDIT.json` 的协议 SHA，审计一致通过，但科学门仍是协议 NO-GO。

原件：

- [T1161 协议](T1161_PROTOCOL_SEMANTIC_AUDIT.md)
- [V2 独审](../../../runs/t817_direction_control/t1161_semantic_audit/INDEPENDENT_AUDIT_V2.json)
- [V1 失败](../../../runs/t817_direction_control/t1161_semantic_audit/INDEPENDENT_AUDIT_V1_FAILURE.json)
- [汇总](../../../runs/t817_direction_control/t1161_semantic_audit/RESULT.json)
- [运行登记](../../../runs/t817_direction_control/t1161_semantic_audit/RUN_LEDGER.json)
