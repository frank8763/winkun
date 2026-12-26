# 第 11 格资格的证据依据

2026-12-10 核阅 Lynch 与 Park 的空间坐标指数积讲义、MuJoCo 3.9.0 的作者源码和 Wang 等人的连续碰撞基准论文及作者实现说明。指数积支持按关节祖先组织刚体姿态。沿用 Stage 已审姿态域的逐轴弦长扣量和条件下沿。MuJoCo 将位置级前向与积分步分列，零时间接触探针只核碰撞树及该姿态。Wang 等人的基准展示了连续判定的漏检和保守假阳性，支持分别保存投影重叠、竖向分离和原生接触。其三角网格连续方法不进入本块，使用已有轴对齐墙、原 26 项几何和有域条件证书，所有候选证据仍限定在训练来源。 [Lynch 与 Park](https://modernrobotics.northwestern.edu/nu-gm-book-resource/4-1-1-product-of-exponentials-formula-in-the-space-frame/) · [MuJoCo 3.9.0 源码](https://github.com/google-deepmind/mujoco/blob/3.9.0/src/engine/engine_forward.c) · [连续碰撞论文](https://continuous-collision-detection.github.io/tight_inclusion/CCD-benchmark-paper.pdf) · [作者实现](https://github.com/Continuous-Collision-Detection/Tight-Inclusion)

本块检验北墙类候选是否同时具有同一墙剖面的连续全车净空和独立训练路线。旧北墙原成功臂跨轴，两种早期接管在墙东碰撞。第 11 格只锁一个平移布局，静态和零步失败单列。通过只证明预锁走廊和初态的资格条件。 [旧端点](../north_wall_exit_geometry_contrast/FINDINGS.md) · [接管结果](../north_south_early_handoff_020/FINDINGS.md) · [高度条件](../arm_drive_height_domain/PROTOCOL.md)
