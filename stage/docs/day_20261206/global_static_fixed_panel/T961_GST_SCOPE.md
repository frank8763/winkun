# Liu 等人群预测导航 · 来源与原接口小样本范围

2026-12-15。按多论文对照授权先确认一手资产。参考 [Intention Aware Robot Crowd Navigation with Attention-Based Interaction Graph](https://arxiv.org/abs/2203.01821)、[作者测试入口](https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph/blob/390773137be04ed14e27620dc5fd7c5e1a5b1f62/test.py)和[本地来源核查](COMPARISON_CROWD_SOURCES_20261215.md)。仅取随机行人版 41665 和随附 GST epoch 100、参数、源码、许可证，按作者固定提交 Git blob 与三件独立 SHA-256 验证。配置用 pickletools 限定原始类型解读，禁止执行序列化对象，两个网络只加载权重，GST 附带的 NumPy 损失标量仅在固定散列和类型白名单下读取。禁止下载或运行 ROS、场景清理命令或其他方法的控制器。来源阶段 0 环境步，不产生成功率。

只在适配经过核查和独立登记后考虑原作者 20 人全向小样本。优先核实官方发布的轨迹预测与策略联动，原始 500 容量不变，预选计数器 0–15 各一次，重置不依赖可视化，不用自动重置，逐一核对实际随机种子与首态。每例至多 200 个 0.25 s 环境步，总计至多 3,200 个作者环境步，保留全部异常和失败。对作者原接口的有限复核没有 Stage 条件下的优势含义。无新增 Stage 仿真、无训练、无选参、无晋升。只有 T960 完成后才能运行新的实测块。
