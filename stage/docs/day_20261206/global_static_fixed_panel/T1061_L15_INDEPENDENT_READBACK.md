# T1061　L15 漏保与唯一安全动作互换的独立读回

**日期**　2026-12-17  
**性质**　只读复算与投稿材料核对，不是新实验。

## 1. 输入和边界

本次复算直接读取 T1059 封存的 `CASES.json`、预测独审 `RESULT.json` 和两份本地读回收据。没有读取或修改冻结模型、物理轨迹、预测文件，也没有训练、拟合、改阈值、补发起点或更新 Actor。Stage 当前无 T1059/T1060 在途服务，远端状态未核。

输入 SHA-256 如下。

|文件|SHA-256|
|---|---|
|`stage/runs/t817_direction_control/t1059_paper/CASES.json`|`01c0a506f06730caf3a1fe409a166e76de7a8b028bac0cdde5deac25ae54fa5f`|
|`stage/runs/t817_direction_control/t1059_response/FORECAST.json`|`c81034f9361df25ac9ffe07ea53376853b5c975328d0c30e22ad45138fdd1b91`|
|`stage/runs/t817_direction_control/t1059_response/check/RESULT.json`|`a9d5dd648c5f95f7589cf64ed09b8a75a89f4547a9a998fa056bd7b8497ab5fc`|
|`stage/runs/t817_direction_control/t1059_response/LOCAL_READBACK.json`|`d59caac1a3b02b76c8e10b75b526354b4e4bab47b940668a8dc7d99a363ebdf8`|
|`stage/runs/t817_direction_control/t1059_paper/LOCAL_READBACK.json`|`eb0b422475455c2ff621d8eedea61a5ea589645c14493baf7d2de985e639c18a`|

## 2. L15 独立计算

从 `held_out.errors` 逐项读取四个漏保。L15 U 的原始值为

- 实测最小净空 `50.8028525770 mm`
- 分项点预测 `50.5977852160 mm`
- 单侧留量 `2.1095610829 mm`
- 下界 `48.4882241331 mm`

四舍五入后为 50.803、50.598、2.110 和 48.488 mm。实测值高于 50 mm 仅 0.803 mm，而下界低于阈值 1.512 mm，因此 L15 是零误放约束下的保守漏保。`contact` 为 `None`。其余三个漏保为 L50 A、L54 A 和 L55 U，独立读回的实测净空为 52.814、52.647 和 53.492 mm，均无接触。

## 3. 唯一安全动作互换复算

`held_out.pairs.rear` 共 32 对，其中 `condition == "swap"` 仅有一对，索引 13→15、布局编号 1。实测允许集合为

```text
[[False, True], [True, False]]
```

预测允许集合为

```text
[[False, True], [False, False]]
```

因此严格集合命中为 0/1。该对的排序方向仍判对，说明净空排序改善和唯一安全动作许可是两个不同门槛。`condition == "stable"` 的八对中七对集合逐项相等，但投稿主文报告的是预先定义的 28 对同向排序保持率，不能用八对子类替换该统计。

独立批的许可计数为 U 19/21、A 34/36，逐条比较没有误放。审计 `RESULT.json` 的 `gates` 为 `complete=true`、`zero=true`、`retention=true`、`rank_support=true`、`rank_reverse=true`、`rank_same=true`、`rank_rmse=true`，而 `unique_support=false`、`unique_correct=false`、`strict=false`，`actor_updates=0`、`fit=0`、`physics=0`。因此联合科学门槛未通过，不能写成唯一安全动作选择已验证，也不能推出闭环收益。

## 4. 投稿口径和最小验证

投稿版保留以下已通过结果。三批整批轮留 U 63/66、A 115/121，误放均为 0。独立压力批 U 19/21、A 34/36，误放均为 0。后人单变速的四个排序反转全部判对，28 个同向对全部保持，配对 RMSE 25.677→2.985 mm。

投稿版同时保留以下未通过结果。唯一安全动作互换仅一对、一个布局，严格许可集合 0/1。双人同时变速的四对不能替代后人单变速主检验。Actor 更新为 0，未获得预测驱动的闭环安全收益证据。

最小可证伪验证仍为两个全新布局族，每族做后人单变速和镜像配对。模型系数、50 mm 阈值、留量和续行必须冻结，预测先封存后读取物理结局。事前要求至少 2/2 严格许可集合命中、零误放和至少 90% 保留。若失败，保留失败原件并固定“排序改善、唯一动作证据不足”的结论，不调留量、不补发、不用结果选布局。
