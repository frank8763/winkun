# T1128　转向限位来源与碰撞许可复核

**裁决为 FAIL_FACTORY_WITNESS。** 原生工厂在构造环境前已选择另一份模型，解释了 [T1127 的限位差](T1127_MIRROR_REPORT.md)。原生双向转向目标均未裁切。原定几何字段一致性检查仍失败，独立复算确认了这项失败。事后核对显示，差异没有改变本组模型的任何一对原始碰撞许可。尚未测量双向转向的避碰效果。

## 1　限位在什么时候不同

按[主协议](T1128_FACTORY_PROTOCOL.md)与[登记](../../../runs/t817_direction_control/t1128_factory/REGISTRATION.json)，只为已见 TRAIN 卡 T1109-F0003-W0-V0 做一次零积分装配。[工厂记录](../../../runs/t817_direction_control/t1128_factory/TRACE.json)和 [10 个事件](../../../runs/t817_direction_control/t1128_factory/events.jsonl)显示，Stage 的 native_env.py 通过 native_factory_utils.py 中的 selected_binary_factory 在基类构造前选择 reference.mjb。所选模型和基类构造后模型的内存重序列化 SHA-256 均与 [T430 指纹](../../../runs/t430_full_body_contact/protocol.json)一致。控制范围差 0.0735987756 rad 在此时已存在。

| 比较对象 | 前轮控制范围（rad） | 前轮增益 | 文件或快照步长（s） |
|---|---:|---:|---:|
| 原场景裸文件，负对照 | ±0.4500000000 | 1200 | 0.010 |
| [工厂所选](../../../runs/t817_direction_control/t1128_factory/selected.mjb)及[基类构造后](../../../runs/t817_direction_control/t1128_factory/base.mjb) | ±0.5235987756 | 6800 | 0.002 |
| [静态装配后、摆卡前](../../../runs/t817_direction_control/t1128_factory/patched.mjb) | ±0.5235987756 | 2400 | 0.002 |
| [摆卡后](../../../runs/t817_direction_control/t1128_factory/final.mjb) | ±0.5235987756 | 2400 | 0.002 |

原生转向关节范围为 ±π/6。静态补丁将前轮增益从 6800 改为 2400，负偏置系数同步变化。前轮限力保持 ±500，后驱增益 35、限力 ±120。地面与四轮的接触维数也从 6 变成 3。旧[几何复核器一](../../../experiments/t817_direction_control/t1091_r1_export_audit.py)和[复核器二](../../../experiments/t817_direction_control/t1096_geometry_audit.py)均在加载后将步长设为 0.002 s。不能从裸文件的 0.010 s 推断旧轨迹用了错误时钟。

[零帧](../../../runs/t817_direction_control/t1128_factory/FRAME.json)与原卡首帧一致，观测和场景散列各自相符，时间、步号均为零。T1109 与 T1124 两份存档各 32 张卡的限位均匹配，来自同一组卡，不计作 64 个独立布局。装配后、摆卡前快照与 [T444 存档](../../../runs/t444_paired_retention/geometry.mjb.gz)解压后逐字节相同，后者仅作事后来源旁证。

## 2　同驱动下能确认哪些转向差异

按 float32 输入驱动 0.76，转向取 −0.90 或 +0.90。只在临时缓冲区做命令转换。前轮列为目标角，后轮列为目标角速度。

| 转向 | 左前（rad） | 右前（rad） | 左后（rad/s） | 右后（rad/s） |
|---|---:|---:|---:|---:|
| −0.90 | −0.335905 | −0.470909 | 5.315451 | 2.428549 |
| +0.90 | 0.470909 | 0.335905 | 2.428549 | 5.315451 |

中心转角为 ±0.392699 rad，后轮平均目标为 3.872 rad/s。[独立解析式](../../../runs/t817_direction_control/t1128_factory/INDEPENDENT.json)的最大误差为 0。裸模型在两个方向都会将相应内轮目标截短 0.020909 rad。原生模型两侧均不裁切。尚不能推断实际轮角、纵向位移相等，或正转能够消除后碰转前碰。

## 3　为什么几何门仍失败

按[比较登记](../../../runs/t817_direction_control/t1128_factory/COMPARE_PLAN.json)计算四种模型各 26 个车体碰撞件，每件 728 个局部单位方向，合计 75,712 个[支撑值](../../../runs/t817_direction_control/t1128_factory/SUPPORT.npy)。GPU 双精度计算跨模型最大差为 0，CPU 独审最大数值差 1.11×10⁻¹⁶ m。[主结果](../../../runs/t817_direction_control/t1128_factory/RESULT.json)的 12 项中仅几何门失败。预设结构比较内唯一非零差异为 geom_conaffinity，最大绝对差 2。有限方向下的形状相符不能替代逐字段一致性。

发现差异后，按[补充说明](T1128_MASK_NOTE.md)与[补充登记](../../../runs/t817_direction_control/t1128_factory/MASK_PLAN.json)分别用[双向按位运算](../../../runs/t817_direction_control/t1128_factory/MASKS.json)和[独立位集合交集](../../../runs/t817_direction_control/t1128_factory/MASKS_INDEPENDENT.json)复算。每种模型有 53 件、1,378 个无序对，四种共 5,512 对。与裸模型相比，静态障碍 ID 1–21 的接收掩码由 1 变为 3，各几何体类型掩码仅取 0 或 1，新增位没有对应类型。每对许可逐一相同，无增删，显式配对和排除表均为空。

| 每模型的配对分层 | 原始许可数 / 候选数 |
|---|---:|
| 车与五柱 | 130 / 155 |
| 车与地面 | 26 / 31 |
| 车体内部 | 325 / 465 |
| 车与其余静态件 | 416 / 496 |
| 静态件之间 | 231 / 231 |

车上 31 件中 26 件参与五柱许可，故 26 × 5 = 130。上述计数仅涉及原始许可位，不包含全部引擎过滤、窄相位接触或接触力求解。接触维数、阻尼、惯量或增益差异仍可影响运动。补充通过不追溯改变 T1127 或 T1128 失败。

## 4　防止再次混用模型

新增[只读加载检查](../../../experiments/t817_direction_control/t1128_guard.py)。独立静态审计须使用装配后、摆卡前的整件字节，核验固定指纹及 T444 解压原件。负对照中裸文件、尚未装配的工厂文件、摆卡后的文件和一位散列错误全部被拒。摆卡后另查 [54 项非布局配置](../../../runs/t817_direction_control/t1128_factory/ASSEMBLY_CONTRACT.json)以及五柱位置、半径。最终卡通过，裸模型和未装配模型分别有 10 项、3 项配置不符。区分整件来源与摆卡后配置可以防止用一份正确的转向范围掩盖错误装配。

**下一候选尚未登记。** 以封存的装配模型为基准，逐卡对齐同族原卡与反射卡在原生环境中的模型身份、限位、几何、120 维零帧及双向控制。通过独审后才另行登记同卡、同前 100 步、同分叉历史的固定驱动双向物理对照，优先复用满足条件的已存负转。分报前后碰撞、全程双人 50 mm 净空、原达标保留、慢快唯一安全动作互换、真实回报 G 和终止时长。无运行时选臂。

## 5　训练与资源边界

[T1091-R1](T1091_MIN_REV1_PROTOCOL.md)及后续硬门有效。[风险头完整窗后碰检出](T1098_GATE_REPORT.md)为 1/6，[分解 Q 排序](T1119_RECOVERY_REPORT.md)为 884/972，门槛为 924/972。旧行为 44/837 超距，真实回报偏向碰撞动作、[后碰转前碰](T1126_PREFIX_REPORT.md)和慢快唯一安全动作互换仍待解决。训练维持 NO-GO。无新增物理积分、策略前向、辅助拟合或优化器步，真实 Actor 更新为 0，新策略闭环收益未测。未访问独立留出。

管理核 14，同胞核 30。GPU 仅做局部支撑值计算，记录峰值分配 3,355,648 字节。八个前序阶段的资源采样均无等待。按 64 MiB 总上限、其中补充 4 MiB 和每阶段 210 秒执行。见[本地读回](../../../runs/t817_direction_control/t1128_factory/LOCAL_READBACK.json)和[逐件 SHA-256](../../../runs/t817_direction_control/t1128_factory/SHA256.txt)。

远端未核。
