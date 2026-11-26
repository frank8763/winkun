# T736：监督结束与RL更新后的固定模型同起点诊断

2026-11-26，用户要求“继续推进吧”。仅这一项零学习诊断，无自动下一试验。原T735真实FAILED、原error/raw/SEALED及训练独立audit缺测均保留；不复活过期action，不重演任何优化器或补做原训练audit。

## 固定问题

T735三轮带噪训练为17/24、0/24、2/24，但模型和噪声seed同时变化。新诊断回答：同起点、确定性部署下，从监督结束到第一次和第三次RL块之后，真实安全到达是否下降？它可识别这些保存checkpoint的总体行为变化，不能单独诊断Actor/Value、优势、Adam、GRU或示范项的因果贡献。

三份模型事前固定，不按新结果选点：

| arm | 原保存点 | 累计正式Actor更新 | 原保存时间 |
|---|---|---:|---|
| bc | T735 train/bc_model.pt.gz | 256 BC | 17:43:41 |
| first_rl | train/model_0.pt.gz | 256 BC+4 PPO | 17:48:31 |
| third_rl | train/model_2.pt.gz | 256 BC+12 PPO | 17:58:57 |

上表为T735 live/shadow日志与原保存文件的定位，不替代独立训练重建认证。三份完整model SHA/policy hash在本协议manifest锁定，T735训练独立audit保持MISSING。新原生评估只认证这些固定权重的行为。

## 原生执行与验证

原12训练起点，沿用T735登记顺序每ID第一次出现，原reset/scene/native初态/目标/观测/剩余horizon与float64 CPU动作语义，不强制prefix、不换初态、不调整任务。所有部署关闭探索噪声、从该模型自己的零carry开始；输入120/GRU64/原架构不变。

每arm12fresh+12完整exact，三arm顺序bc→first_rl→third_rl，共36fresh+36exact，exact不增加独立样本量。每case完整NPZ/初态/奖励/native clock/实际float32命令/owncarry/终态/边界/sourceSHA独立审计；预检真实worker加载取消0native、helper隔离，以及旧完整载荷正/腐坏反例。新鲜36条部署轨迹均此前未执行，不重复T735随机rollout或已有确定性验收。

原B0同ID基线仅复用原完整审计来源，必须逐ID初态/scene/goal/初始history一致；没有可匹配原件的项明确missing，不为补基线重新运行。预检选择来源只为语义核验，不能把旧训练17/24等当确定性B0。

## 结果

主结果逐IDsafe-GOAL及BC→first_rl、BC→third_rl的paired gain/loss，分别collision/timeout/boundary；边界与其它终态允许重叠。另报训练后总体模型变化的描述：最近/最终距离、首次动作差、相同native累计时点首次1cm XY偏移（时间交集无偏移则missing/none），不把更近等同成功。

如果BC确定性会而first_rl丢失，支持第一RL块产生闭环退化；不据此证明是唯一算法模块。若BC自身确定性也失败，说明17/24带噪成功不能证明确定性能力已学会。若仅third_rl退化，定位在第2/3块合计范围，不事后追加中间checkpoint或噪声seed去救结论。12是已曝光训练起点，无未知地图/旧403遗忘/新174整体门结论。无新模型晋升。

## 资源与成本

0Actor/Value/Critic/optimizer/梯度，0新RL；只冻结模型前向和新的诊断physics。每arm600main+180audit+60收尾，prep180+本地source180+final180，整轮最坏约50分钟。root沿用最新授权22:00停止native/22:30全停，注册时再取现在+完整最坏的更早root/job时限；原T735已过期action不变。

36fresh+36exact的physics上界由固定12原step_cap求和×6；管理cmd每arm14、共114cmd。own128MiB/child48MiB，global9.5GiB准入+128MiBmargin/10GiB硬/free40GiB，原件0删除。准备180science一次独立账，实际science/audit/physics/commands按原账增量计；不增加旧Actor4096或transportcap。

CPU8..15八physical/800%/Nice19/RAM8GiB/noSwap，7nativeworker8..14、CPU部署1thread、管理15，不用GPU。Phase仅进程资源metadata，有物理核冲突仅本注册Stage组让步，不动他人、deadline照走。全历史强guard扩T735failed/所有helper/unit/source与T736；历史PID复用原证明不改。

仅一个本机driver顺序science→audit→下一arm，网络不依赖；精确本地Git tree锁定后唯一launch，remote source/backup DEFERRED/0请求0transport。活跃时仅read进度/资源/inputSHA，不改锁源或外写runs。最终finalizer先等真实science/driver/helper/workers/unit退出再落paired结论；任何缺测保持missing，0自动接力其它科学任务。文献解释范围见[PRIMARY_REVIEW.md](PRIMARY_REVIEW.md)。
