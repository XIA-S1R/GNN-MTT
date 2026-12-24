# Newthoughts.md —— 当前代码设计与原论文的差异及设计原因

> 更新：2026-12-22 · 范围：`mate/env.py`、`mate/multicamera.py`、`mate/constants.py`、`mate/wrappers.py`、`mate/algorithms/model.py`、`mate/algorithms/ppo.py`、`mate/algorithms/train.py`、`analysis/replay_deterministic_eval.py`
> 本文档聚焦**“当前代码相对 `paper.pdf`（及原版 MATE）改动了什么、为什么要这么改”**，用于论文方法章节对齐与实验设计说明。

---

## 1. 环境与动作空间：从“固定云台”到“可移动无人机 + 非终止安全机制”

| 维度 | 原论文 / 原版 MATE | 当前代码实现 | 所在文件 |
|---|---|---|---|
| **动作空间** | 仅 2 维云台动作（`pan` + `zoom`），相机位置固定 | **4 维动作**：保留 25 类离散云台动作（`policy_head`），新增 25 类离散移动动作 `Δx, Δy`（`movement_head`，索引 `i+5j`，联合空间 625） | `mate/algorithms/model.py`、`mate/algorithms/actions.py` |
| **碰撞响应** | 碰撞即终止回合，并冻结相关实体 | **不终止回合**；单机事件驱动扫掠硬停（只截断发生碰撞的 UAV，保留已停机二次碰撞检测） | `mate/env.py` |
| **边界处理** | —（无移动动作） | 几何位置 `clamp` 到 `±(TERRAIN_SIZE - camera_radius)`（保留沿边界切向滑移），并叠加 `BOUNDARY_SAFE_MARGIN = 60.0` 内的 $C^1$ 有界二次边界距离势能（`BOUNDARY_CLEARANCE_WEIGHT = 0.15`）+ 溢出代价 `BOUNDARY_OVERFLOW_COST` | `mate/env.py` |
| **回合结束信号** | 单一 `done` | 拆分为 `terminated`（货物全部送达）与 `truncated`（达到 `max_episode_steps`）；仅 `truncated` 用重置前快照的 `final_observation` 与 `final_state` 做 GAE bootstrap | `mate/env.py`、`mate/multicamera.py`、`mate/algorithms/ppo.py` |
| **场景视野配置** | `MATE-4v8-9.yaml`（`max_sight_range: 1500.0`, `min_viewing_angle: 30.0`, `transmittance: 0.1`） | 新增移动局部观测场景 `mate/assets/MATE-4v8-9-mobile.yaml`（`max_sight_range: 650.0`, `min_viewing_angle: 45.0`, `transmittance: 0.0`），4 机总视场仅占全场 ~16.6% | `mate/assets/MATE-4v8-9-mobile.yaml` |
| **空地异高目标遮挡（2026-12-21）** | `obstruct_steps()` 将 `camera_location` 拼入地面目标遮挡圆，导致 UAV 在地上形成半径 `40.0` 的隐形立柱，小车靠近时切向滑移绕开、重合时甚至 `-steps` 反向弹飞 | 移除 `camera_location` 与 `_camera_radii` 拼接，地面小车 `obstruct_steps()` 仅与静态 `obstacle_location` 碰撞，与 `_move_cameras` 的空地异高假设严格对称（`placement.py` 保持不变以维持随机布局可比性） | `mate/env.py` |

### 为什么这么改？
1. **研究任务升级**：将固定节点相机监控扩展为**可移动 UAV 集群协同跟踪**，需要网络同时决策云台朝向缩放与空间机动。
2. **避免早期策略退化为“原地不动”**：在 `MATE-4v8-9` 中无人机初始位置距边界或障碍较近，若保留“碰撞/越界即终止回合”，随机探索策略平均数十步内必死，导致移动的期望回报为负，最优策略退化为原地自旋扫视、图退化为全连接。
3. **防止全局连坐冻结**：早期批量实现中曾用全队最小碰撞时间 `first_time` 乘到全部 4 架 UAV 上，导致 1 机贴障冻结其余 3 机空旷队友。改为逐机硬停后，未碰撞队友可正常飞行。
4. **消除超时截断的价值低估**：原单一 `done` 会直接掐断 600 步超时回合的未来回报估计，使 Critic 系统性低估状态价值；拆分 `terminated` / `truncated` 并在 `truncated` 时用 `final_observation` 补全 bootstrap 才符合严格 MDP 定义。

---

## 2. 奖励结构与信用分配：混合口径 + 逐机安全归因 + 双路分头更新

| 维度 | 原论文 / 原版 MATE | 当前代码实现 | 所在文件 |
|---|---|---|---|
| **任务奖励 vs 安全代价** | 团队标量广播（四机相同）；曾用 `-0.5/step` 密集碰撞惩罚与 `-0.1/step` 越界惩罚 | **混合口径**：任务跟踪奖励 `task_rewards`（默认每步反重复覆盖 + `TASK_COMPLETION_BONUS`；可选启用 `--pbrs-reward` 势能塑形及 `--pbrs-anneal-start/end` Dense→PBRS 退火调度直接面向 `success_rate`）仍团队共享；安全代价 `agent_safety_cost` **逐机独立扣除**（`reward = task_rewards - safety_costs`），绕过 `AuxiliaryCameraRewards` 的团队平均 | `mate/env.py`、`mate/multicamera.py` |
| **安全代价构成** | 单一密集步惩罚 | 拆为五项：`COLLISION_HIT_COST = 0.5`（首次接触事件脉冲）、`COLLISION_STICK_COST`（默认 `0.05`，v3 实验基准 `0.30`；持续贴障代价）、`CLEARANCE_COST_WEIGHT`（默认 `0.15`，基准 `0.20`）与 `CLEARANCE_SAFE_MARGIN`（默认 `40.0`，基准 `80.0`）内的 $C^1$ 有界二次障碍/友机势能场、`BOUNDARY_OVERFLOW_COST = 0.1`（按越界溢出比例计费；基准 `0.4`）、`BOUNDARY_CLEARANCE_WEIGHT = 0.15`（`BOUNDARY_SAFE_MARGIN = 60.0` 内的 $C^1$ 有界二次边界距离势能场，计入 `agent_boundary_cost`） | `mate/env.py`、`mate/algorithms/train.py` |
| **Critic 结构** | 论文结构图暗示 centralized critic；原伪代码为单输出 `V(m_t)` | **正统 CTDE 独立非对称双分支 `CentralizedCritic`**：与纯 Actor `CommunicationPolicy` 零参数共享，双优化器独立反传与裁剪；`V_task` 接归一化全局 `StatePipeline(env.state())` → **2 层 256 维 MLP** + **256 维 `task_gru`**（`--critic-task-hidden-dim 256`，团队广播），`V_cost` 保持局部 `obs_i` → 单层 128 维 + 128 维 `cost_gru`（`--critic-cost-hidden-dim 128`，逐机输出），支持 `evaluate_sequence` 批处理加速 | `mate/algorithms/model.py`、`mate/algorithms/ppo.py`、`mate/constants.py`、`mate/wrappers.py` |
| **Actor 优势归因** | 单一联合优势驱动单头/联合头 | **分头归因**：`policy_head`（云台）仅使用标准化后的 `adv_cam = norm(A_task)`；`movement_head`（移动）使用先相减再标准化的 `adv_mov = norm(A_task - beta_cost * A_cost)` | `mate/algorithms/ppo.py` |

### 为什么这么改？
1. **治好“避险躺平”与跨机连坐**：旧版 `-0.5/step` 密集全队连坐惩罚下，1 机擦障导致 4 机同扣分，累计扣分占总回报约 31%，诱发策略“少动少撞”。改成“首次碰撞脉冲 + 轻贴障 + 软安全裕度 + 逐机归因”后，只有撞机的那架 UAV 在对应 `(obs, action)` 上吃到负 Advantage，不污染队友。
2. **避免任务尺度与安全尺度互相淹没**：将 `V_task` 与 `V_cost` 拆成双分支并通过双路 `ValueNorm` 仅对 Critic 回归目标作归一化，GAE 全程工作在原始物理单位下；Actor 侧在原始尺度先计算 `A_task - beta_cost * A_cost` 再整批标准化，可防止后期避障成熟、`A_cost` 缩到 `O(1e-3)` 时若单独标准化把微弱数值抖动放大成 `O(1)` 惩罚。
3. **云台与移动的物理因果解耦**：云台旋转和缩放无法改变无人机与障碍物的物理距离，因此安全优势只反馈给 `movement_head`，不给 `policy_head` 注入无关噪声。
4. **CTDE 独立双分支解耦局部视野盲区与通信拓扑梯度**：在 `MATE-4v8-9-mobile.yaml`（总视场仅 ~16.6%）下，`V_task` 输入归一化全局 `env.state()` 可填补单机视野外的信息盲区；而 `V_cost` 仅依赖自机局部几何，只接 `obs_i`。同时将 `CentralizedCritic` 从 `CommunicationPolicy` 中彻底剥离、使用独立 `critic_optimizer` 并行反传与裁剪，使 Critic 梯度尖峰和方差永不泄漏进 `GraphScheduler` 或压扁 Actor 步长。
5. **用边界距离势能堵死“零代价贴墙滑移”漏洞**：此前地形边界只有越界 `overflow` 惩罚而无距离势能，无人机停在 `±960` 墙面或做纯切向滑移时 `overflow = 0` 导致贴墙完全免费；650 轮长训回放显示贴墙（`≥959`）高达 `40.1%`（其中 `9.4%` 为零溢出滑墙）。在 `_compute_safety_costs` 中补充与障碍势能同款的 $C^1$ 有界二次边界距离势能（`BOUNDARY_CLEARANCE_WEIGHT = 0.15`、`BOUNDARY_SAFE_MARGIN = 60.0`）并配合提高 `--boundary-overflow-cost` 后，200 轮试训回放将贴墙比例压降至 `6.3%`，场内（`≤600`）占比从 `10.0%` 提升至 `31.2%`。
6. **引入任务完成即时奖励 `TASK_COMPLETION_BONUS = 3.0` 消除“只刷覆盖不封顶”错位**：此前仅靠每步 `+1.0` 密集跟踪分驱动，攒满 `Ψ_m = 40` 步时反而因任务关闭而立刻断掉每步收益，而失败惩罚 `-10.0` 延迟至送达仓库结算且被多目标混在团队标量里。对照显示 PPO 的 `coverage_rate`（`0.311`）已追平 5×5 离散启发式（`0.315`），但因单次平均跟踪步数少 3 步（`26.8` vs `29.9`）导致 `success_rate` 落后 14%。在 `threshold_reached` 处给予一次性 `--task-completion-bonus`（仅作训练奖励塑形，不改评估指标口径），可将策略与“完成 40 步任务”对齐。

---

## 3. 通信图结构与信息聚合：GATv2 动态编码 + 去自环 + `[h_i, x_i]` 拼接 + 无二次归一化

| 维度 | 原论文 / 早期实现 | 当前代码实现 | 所在文件 |
|---|---|---|---|
| **局部观测编码器（`observation_encoder`）** | 单层裸线性映射 `Linear(obs_dim, 128)` 直接送入 `GRUCell` | v3 起为两层归一化 MLP（`LayerNorm -> Linear(128) -> ReLU -> Linear(128) -> ReLU`）；**v4 默认升级为置换不变 `EntityCentricEncoder`（见 §7）**，旧扁平 MLP 保留为 `--encoder-type mlp` 消融基线 | `mate/algorithms/model.py` |
| **建图前置编码器（`FullGraphAttention`）** | 无残差单头全连接 GATv1（`LeakyReLU(a_l^T W h_i + a_r^T W h_j)`） | 升级为 **GATv2 动态注意力 + 自状态残差 `self.skip`**：先 `left + right` 再过 `LeakyReLU` 并点乘 `attention` 向量，输出 `F.elu(aggregated) + self.skip(hidden)` | `mate/algorithms/model.py` |
| **邻接矩阵自环** | 建图后强制加上单位阵对角线 `g_ii = 1` | **严格非对角矩阵**（`g_ii = 0`，无自环），`GraphScheduler` 仅预测 12 条有向跨机边 | `mate/algorithms/model.py` |
| **MaskedSelfAttention** | `softmax(scores) * graph / normalizer.clamp_min(1e-8)`（掩码后二次重归一化） | 先对角填 `-inf` 做 `softmax`，再直接 `soft_weights * graph`（**不做二次归一化**） | `mate/algorithms/model.py` |
| **决策头输入特征** | 仅输入聚合结果 `m_t`（128 维） | 拼接自身状态与邻居消息 **`[h_i, x_i]`**（默认 `--hidden-dim 256` 下为 **512 维**；旧 128 维配置为 256 维），`h_i` 为自身 GRU 隐状态，`x_i` 为纯邻居消息 | `mate/algorithms/model.py` |

### 为什么这么改？
1. **消除孤立节点梯度爆炸与单邻居梯度消失**：旧版 `gated / normalizer.clamp_min(1e-8)` 在某架无人机全断边时，会把 `d m_i / d g_ij` 放大到 `~1e8`；而用 `where` 遮罩又会彻底杀死断边梯度导致边再也学不回来；二次归一化还会把单邻居权重强行拉成常数 `1`，消掉 `query/key` 梯度。去掉自环并直接做 `soft_weights * graph` 后（对齐 G2ANet Eq. 9），孤立节点输出精确为 `0`，且任何拓扑下边梯度都有界非零。
2. **解耦自机表征与通信拓扑**：采用 `[h_i, x_i]` 后，前半段 `h_i` 完全不依赖通信拓扑，断边时仅使纯队友分量 `x_i = 0`，既让策略在稀疏/断边时平滑退化为单机决策，也防止通信惩罚顺手破坏自机观测表征。
3. **解决 GATv1 静态注意力过平滑导致的“全亮/全灭总开关”退化**：原无残差 GATv1 在 `LeakyReLU` 线性区内分数对 `i, j` 可加分离，过 `softmax_j` 后分子分母约去接收者因子，使 4 机输出退化为同一个全局池化向量（650 轮回放实测机间离散度从 `h_t = 0.7681` 坍缩 815 倍至 `gat(h_t) = 0.000942`），导致 `GraphScheduler` 的 12 条有向边概率完全同质化（`0.55`），整局只出现 `0.0` 与 `1.0` 两档密度。改用 GATv2 动态注意力与残差投影 `self.skip` 后，200 轮试训回放中 `gat(h_t)` 离散度恢复至 `0.6456`，确定性回放出现了 `0/12 ~ 12/12` 全部 13 种中间稀疏密度，12 条有向边平均开边率分化为 `0.16 ~ 0.28`。
4. **增强 Actor 局部几何方位表征**：观测向量中前 4 维实体计数（`[4, 8, 9, idx]`）不经缩放直接进入网络，且判断目标相对云台朝向的左右偏角涉及朝向向量与位移向量的非线性叉积交互；改用 `LayerNorm + 2 层 ReLU MLP` 后，可以在进入 `GRUCell` 前先完成跨维度尺度对齐与几何非线性特征提取。

---

## 4. 可微通信稀疏约束与拓扑防塌缩：CMDP 预算 + 预热冻结 + 软限幅 + 独立低学习率

| 维度 | 原论文 / 早期实现 | 当前代码实现 | 所在文件 |
|---|---|---|---|
| **图稀疏激励** | 无显式通信成本，导致 `deterministic=True` 下 `graph_density ≡ 1.000` | 新增可选 CMDP 预算约束 `--comm-budget`：Loss 端加 `comm_lambda * F.relu(expected_density - comm_budget)`，迭代间按 rollout 密度做对偶上升更新 `comm_lambda` | `mate/algorithms/model.py`、`mate/algorithms/ppo.py`、`mate/algorithms/train.py` |
| **期望密度求导路径** | — | 用无 Gumbel 噪声的独立前向 `edge_mlp(edge_features.detach())` 计算精确概率均值 `expected_density` | `mate/algorithms/model.py` |
| **优化器参数组** | 全网共用同一学习率（`5e-3`） | 当存在 `scheduler` 时，将 `policy.scheduler` 拆为独立 Adam 参数组（默认 `--scheduler-lr 2e-4`、`--scheduler-weight-decay 1e-4`），主干默认 `5e-3`（v3 实验基准 `--learning-rate 2e-3 → 4e-4`，cosine） | `mate/algorithms/ppo.py`、`mate/algorithms/train.py` |
| **全连接预热冻结** | 全程同步放开端到端训练 | 新增 `--freeze-graph-iterations`（默认 `0`）；前 $N$ 轮 `GraphScheduler.freeze_full_graph = True`，直接短路输出全 1 非对角矩阵、不执行 `edge_mlp`（Adam 零动量残留），同时跳过 `comm_loss` 与 `comm_lambda` 对偶上升 | `mate/algorithms/model.py`、`mate/algorithms/ppo.py`、`mate/algorithms/train.py` |
| **Logits 软限幅** | 无界 logits（或未中心化直接 `tanh` 导致同号饱和成 `[-3, -3]` 平局） | `GraphScheduler.logit_clamp = 3.0`，先零中心化 `logits - logits.mean(-1, keepdim=True)` 再施加 `3.0 * torch.tanh(centered / 3.0)`，严格保持对称区间 `[-3, 3]`，每条边概率锁在 `[0.0025, 0.9975]` | `mate/algorithms/model.py` |

### 为什么这么改？
1. **零方差无偏约束且不污染主干表征**：通信预算针对的是期望边密度 $E[\text{density}] = \bar{p}$，直接用无噪声 `softmax(logits)[..., 1]` 计算比绕经 Gumbel STE 方差更低且严格无偏；对 `edge_features` 做 `.detach()` 可防止网络为了省通信而刻意破坏共享 GRU/GAT 特征。
2. **防止单轮 `update` 内图密度塌到 `0`**：主干网络在 sweep 中需要 `lr=5e-3`，但 Adam 对梯度尺度近似不变（`Δθ ≈ -lr · sign(g)`），在 3 层宽 `edge_mlp`（`512 -> 256 -> 128 -> 2`）上连跑 5 个 PPO epoch 会直接把 logits 踹穿到饱和区；为 `scheduler` 单独设置 `2e-4` 学习率并把线性惩罚改为单边 `F.relu(expected_density - comm_budget)`（达标即停手），可在保留上限约束语义的同时防止多 epoch 过冲死锁。
3. **抑制 `[h_i, x_i]` 早期“死分支塌缩”并修复未中心化限幅平局陷阱**：在 `[h_i, x_i]` 拼接下，训练早期队友隐状态 $h_j$ 与 `MaskedSelfAttention` 尚未学出有效表征，门控引入的 $x_i$ 等价于随机噪声；通过 `--freeze-graph-iterations` 先在全连接图下把通信表征育苗成熟再解冻可避免通道被提前掐死。此外，1050 轮长训诊断发现：若直接对 `edge_mlp` 输出施加 `3.0 * tanh(logits / 3.0)` 而未先零中心化，两类原始输出同号漂移（如 `[-26, -55]`）会双双饱和至 `[-3, -3]`，导致 `softmax = [0.5, 0.5]`（`eval_expected_density = 0.413` 假象）而确定性 `argmax` 平局恒选 `0`（`eval_graph_density = 0.000`）。先做零中心化 `logits - mean` 再 `tanh`，并配 `--scheduler-weight-decay 1e-4`，可使两类差值永远保持对称、彻底消除同号漂移死锁。

---

## 5. 训练数值稳定性与评估指标对齐

1. **双路无偏 EMA `ValueNorm` + 独立双优化器 + 解释方差监控**：退役旧版全局回报缩放，改用 `task_value_norm`（`decay=0.99, min_std=1e-2`）与 `cost_value_norm`（`decay=0.99, min_std=0.1`）仅在 Critic 损失端把目标规整到 $\mathcal{N}(0, 1)$（`value_normalization` **默认启用**，`--no-value-normalization` 可关闭），GAE 与所有日志全程保留原始物理单位（`ReturnScaler` 仅作历史接口兼容保留）；Actor 与 Critic 分离优化器并分别按 `max_grad_norm` 裁剪，同时在日志中记录 `explained_variance_task` 与 `explained_variance_cost` 以直观看护价值拟合质量。
2. **非负 KL 早停与 Epoch 末均值检查（仅停 Actor）**：采用 Schulman `k3` 估计器 `((ratio - 1) - log_ratio).mean()` 配合可选 `--target-kl`，相对 rollout 采样初始的 `old_log_probs` 计算当前策略偏离（保证信任域不被多步连续更新悄然累积突破）。对照 CleanRL 惯例，KL 检查放在**每个完整的 PPO epoch 结束时按该 epoch 内各 minibatch 均值判断**，避免因单个小 minibatch 波动在 epoch 中途丢弃其余环境样本；触发早停时仅跳过后续 Actor epoch，**`CentralizedCritic` 仍继续跑完剩余 epoch/minibatch**，防止价值拟合随 Actor 早停一起停滞。
3. **环境维 Minibatch 与匹配的步长/KL 退火**：新增 `--num-minibatches`（`train.py` 默认 `4`，`PPOTrainer` 默认 `1` 兼容单测；正式实验配为 `--num-minibatches 2`、主干 `--learning-rate 2e-3 -> 4e-4`（`--lr-schedule cosine --lr-end 4e-4 --lr-decay-iterations <iterations>`）、`--target-kl 0.06`），在保持完整 600 步 GRU 时序不被时间切分的前提下沿并行环境维切分。此前 250 轮 r1 检疫（`lr=5e-3, mb=4, target_kl=0.03`）验证了 `eval_graph_density` 稳定在 `0.57–0.75` 且 `ev_c=0.947`，但也暴露 `mb=4` 叠高学习率在 epoch 中途卡死双头合计 `0.03` 阈值导致连续 200 轮早停的问题；将 KL 移至 epoch 末并把步长与 minibatch 次数对齐即可解除该制约。
4. **`tracking_progress` 与 `success_rate` 截断尾修正**：
   - `tracking_progress` 分母由上界 `attempts * Ψ_m` 改为每次尝试实际拥有的跟踪步数 $\min(\Psi_m, \text{elapsed})$，使指标严格处于 `[0, 1]`；
   - `success_rate` 分母排除回合第 600 步截断时仍未满 `Ψ_m = 40` 步的在途短尾尝试（实测移动场景中占 `7.3%`，此前导致 100% 全知 Oracle 天花板被压到 `0.9277`），调整后 Oracle 严格达到 `1.0000`；同时在 `info['raw_success_rate']` 与 `eval_raw_success_rate` 保留原口径以便对照历史曲线。
5. **仍需在论文/后续实验中对齐的已知差异**（原 Critic 集中式与否的不一致已通过 `CentralizedCritic` 解决，其余详见 `HANDOVER.md` §3.4 P2）：
   - `TRACKING_DECAY_COEF` 代码为 `0.2` vs 论文 Table I 为 `-0.02`；
   - `consecutive_tracked_steps` 语义为“累计跟踪步数”而非连续未中断步数；
   - PPO 更新保持全序列时序完整（仅沿环境维切分 minibatch，不做 TBPTT 时间切分）且 `MATE-8v8-9.yaml` 回合上限为 `800`（vs `4v8-9` 为 `600`）。
6. **评估指标清理（2026-12-16）**：删除 6 个饱和/失真指标（`eval_mean_length`、`eval_termination_rate`、`eval_instant_coverage_rate`、`eval_collision_rate`、`eval_obstacle_collision_rate`、`eval_boundary_crossing_rate`），新增 `eval_agent_obstacle_step_rate`（单机 (agent, step) 贴障率）与 `eval_agent_obstacle_hits`（单机每局障碍新撞击次数，`info['agent_obstacle_hit']` 来自 env 障碍接触上升沿）；`evaluate_policy` 现返回 17 个 `eval_*` 键。

---

## 6. 2026-12-16 零精度损失工程提速与实验基线开关

1. **融合 cuDNN `nn.GRU` 替换 600 步 Python `GRUCell` 循环**（[model.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/model.py)）：
   - `CommunicationPolicy.gru` 与 `CentralizedCritic.task_gru / cost_gru` 由 `nn.GRUCell` 改为 `nn.GRU`，并通过 `_run_gru_sequence` 按 `dones[:-1]` 中真实 reset 边界切段执行（无中途 reset 时整段 600 步单核走完 cuDNN），在保持逐步等价（与多步精确梯度）的同时消除了 600 次 Python 循环与 CUDA kernel 启动开销（远端单 GRU `20 次 × 600 步` 实测从 `987.9 ms` 降至 `34.0 ms`，约 **29×** 提速）。
2. **`obstruct_steps()` 全圆并行向量化 + 极罕见多圆回退**（[geometry.py](file:///c:/XIA_SIR/研二资料/matev2/mate/geometry.py)）：
   - 对 13 个遮挡圆（9 障碍 + 4 UAV）一次广播求解接触几何；单步命中 `≤1` 圆直接向量化返回（误差 `0.00e+00`），仅当极少数步命中 `≥2` 圆时自动回退 `_obstruct_steps_sequential` 顺序循环，保证 100% 等价且提速约 **7.7×**。
3. **环境与采样/评估去同步（消除隐式 `cudaStreamSynchronize`）**（[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py)、[multicamera.py](file:///c:/XIA_SIR/研二资料/matev2/mate/multicamera.py)、[actions.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/actions.py)、[ppo.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/ppo.py)、[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py)）：
   - `TorchMultiCamera` 传 `compute_target_obs=False` 跳过从不被消费的 `target_obs` 与 3 个 `target_*_view_mask`，并合并 `cam->target` 与 `cam->cam` 为单次 `camera_visibility`；评估环境传 `include_state=False` 跳过全局 `state()`；
   - `_assign_goals` 合并 `arrived_any` 与 `process_all` 为单次小张量同步，跳过仅离开仓库、未交货/装货目标的 Python 循环；`_move_cameras` 复用静态缓冲并跳过第 0 轮无效同步；
   - `GraphScheduler` 预缓存 `int64` 非对角索引替代布尔掩码同步，并在无梯度或 `comm_budget is None` 时跳过冗余的第二遍 `edge_mlp` 前向（顺带减半训练态 `edge_mlp` 显存占用）；
   - `discrete_camera_actions(..., validate=False)` 与 `evaluate_policy` / `PPOTrainer` 内部去除逐帧 `.any()` / `float()` 同步，并在 CUDA 上启用 `Adam(..., fused=True)`。
   - **消除 `torch.multinomial` CUDA 同步阻塞**：`cProfile` 显示原 `greedy.act`、`_choice_uniform` 与 `Categorical.sample()` 在 600 步采样中调用 `2,361` 次 `torch.multinomial`（占 rollout 总耗时 `2.363s` / ~33%）。现改为等价零同步 GPU 原语：均匀掩码随机分数 `argmax`（`env._choice_uniform`、`greedy.act`）与向量化精确 Gumbel-Max 采样（`logits - Exp(1).log()`，`CommunicationPolicy._decode_distributions`）。
4. **实验基线开关 `--graph-mode {learned,full,zero}` 与 `--swanlab` 规范**（[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py)、[experiments/README.md](file:///c:/XIA_SIR/研二资料/matev2/experiments/README.md)）：
   - 新增 `--graph-mode`（`learned` 稀疏学习图 / `full` 常通全连接 / `zero` 零通信孤立策略）用于阶段二消融对照；所有正式实验脚本统一收口在 `experiments/` 下，强制开启 `--swanlab` 同步数据至云端。

---

## 7. 2026-12-16 v4 结构性升级：$\Psi/\Psi_m$ 补齐 + Entity-Centric Cross-Attention + PID-Lagrangian 双约束

| 维度 | v3 实现 / 诊断瓶颈 | v4 当前代码实现 | 所在文件 |
|---|---|---|---|
| **目标公开跟踪进度 $\Psi/\Psi_m$** | `_target_states_public` 仅含 `[x, y, sight, is_loaded, is_active_task]`（5 维），无人机无法分辨“快到 40 步封顶”与“刚起步”的目标 | `TARGET_STATE_DIM_PUBLIC` 增至 `6`（`TARGET_STATE_DIM_PRIVATE = 16`），新增第 6 维 `(consecutive_tracked_steps / checking_step_threshold).clamp(0, 1) * is_active_task`（边界 `[0.0, 1.0]`） | `mate/constants.py`、`mate/env.py` |
| **观测编码器（`--encoder-type`）** | 扁平 2 层 MLP 拼接固定槽位；不可见实体经 `ObservationPipeline` 缩放变为非零常数偏置 `-1.0`，9 个障碍权重不共享（实测单局每机 `hits=0.94` 却 `step_rate=0.276` 粘滞 ~165 步） | 默认 `--encoder-type entity` 启用 `EntityCentricEncoder`：拆分为 `self_mlp` + 分类型独立 4 头 `_EntityCrossAttention`（targets / obstacles / teammates），每类附加始终可见的**可学习 `null_token`**，保留 `--encoder-type mlp` 用于消融 | `mate/algorithms/model.py`、`mate/algorithms/train.py`、`mate/algorithms/smoke.py`、`analysis/replay_deterministic_eval.py` |
| **安全代价拆分与 PID-Lagrangian** | 固定大权重 `beta_cost = 3.0` + 高 `clearance`（margin 80）将 `movement_head` 锁定在 `923.6 px` 外圈用 `<=46°` 长焦 snipe | `_compute_safety_costs()` 拆分 `agent_hard_cost`（`hit + stick + boundary_overflow`）与 `agent_soft_cost`（`clearance + boundary_clearance`）；启用 `--safety-budget` 时，`V_cost` 仅拟合 `hard_costs`，由 `PIDLagrangian` 按 `agent_obstacle_step_rate` 动态调节 `safety_lambda`，`soft_costs` 独立按固定小权重 `--soft-cost-weight` 减去且支持 `--clearance-cost-weight-end` 线性退火 | `mate/env.py`、`mate/algorithms/ppo.py`、`mate/algorithms/train.py` |

### 关键实现细则与防踩坑保障
1. **$\Psi/\Psi_m$ 完成瞬间防脏值泄漏**（[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py)）：
   - `consecutive_tracked_steps` 在目标达标瞬间（`threshold_reached`）仅将 `active_tracking_tasks` 置 `False`，自身要到送达仓库交货时才清零；因此第 6 维特征必须乘以 `is_active_task` 并先按 `[0.0, 1.0]` 限幅，防止已完成目标持续显示 `1.0` 误导策略重复锁定。
2. **`EntityCentricEncoder` 防全掩码 `NaN` 与物理尺度重构**（[model.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/model.py)）：
   - **可学习 `null_token`**：局部视野下常出现 `0` 可见目标/`0` 障碍/`0` 队友帧，`_EntityCrossAttention` 在 Key/Value 末尾拼接 `mask=True` 的可学习 `null_token`，保证 softmax 永不遭遇全 `-inf` 行（避免前向与反向 `0.0 * NaN` 梯度爆炸）。
   - **分类型独立注意力 + 自机掩码**：targets、obstacles、teammates 各自独立做 Cross-Attention，避免近障权重压扁目标权重；teammates 分支利用观测首段 `preserved[:, 3]`（自身索引）显式屏蔽自机槽位。
   - **物理单位 `gap` 与最近障显式分支**：对障碍物先按 `ObservationPipeline` 缩放逆推物理位移 `(dx_phys, dy_phys)`、障碍半径 `r_phys` 与自机半径 `cam_r_phys`，再计算精确欧氏表面净距 `gap_phys`、单位法向 `(nx, ny)`、近距非线性压缩 `exp(-gap/100)` 与 `1/(1+gap/40)`，并额外拼接“全可见障碍最小净距”隐式极值分支（由 `has_obs` 门控），弥补软注意力在对称夹击下的均值稀释。
3. **Strict Cost Decomposition 与 PID-Lagrangian 落地三律**（[ppo.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/ppo.py)、[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py)）：
   - **受约束成本与势场解耦**：`PIDLagrangian` 仅围绕硬违规 `hard_costs` 调压，`soft_costs`（如 `--clearance-cost-weight 0.10 -> 0.02`、`--clearance-safe-margin 50.0`）使用无偏 `compute_gae(..., values=0, gae_lambda=1.0)` 扣减常数权重优势后单独加入 `mov_adv`，不随 `safety_lambda` 放大，从而既保留防贴墙/贴障势能底线，又防止早期高 $\lambda_{\text{safe}}$ 把内区通道封死。
   - **PID 三重阻尼保障**：采用 Stooke et al. (ICML 2020) 单边比例/微分项（`kp * max(0, delta)`、`kd * max(0, ema - prev_ema)`，EMA 衰减 `0.8` 抑噪）、积分抗饱和（`integral` 自身独立截断至 `[lambda_min, lambda_max]`）及非零热启动（`--safety-lambda-init 1.0`、`--safety-warmup-iterations 30`）；检查点完整保存与恢复 `safety_pid` 状态。
   - **延长运动探索窗口**：将正式 Stage 1（[experiments/stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh)）中的 `--entropy-decay-iterations` 由 `200` 延后至 `400`，避免移动头在避障尚未成型前过早枯竭探索。
4. **v4b 路线 A：近距全向友机防撞解耦与成本/监控口径统一（2026-12-17）**（[config.py](file:///c:/XIA_SIR/研二资料/matev2/mate/config.py)、[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py)、[model.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/model.py)、[ppo.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/ppo.py)、[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py)）：
   - **背景**：`v4a` 250 iter 实测将 `eval_agent_obstacle_step_rate` 从 `0.4227` 压低至 `0.0494`（`hits: 1.67 -> 0.14`），但因 `camera_camera_view_mask` 仅靠窄锥 FOV 可见，进中场后盲区友机突袭导致 `eval_inter_uav_collision_rate` 升至 `0.438`、`EV_cost` 跌至 `0.506`。
   - **近距全向防撞广播**：新增 `camera_safety_sense_range = 400.0`（[MATE-4v8-9-mobile.yaml](file:///c:/XIA_SIR/研二资料/matev2/mate/assets/MATE-4v8-9-mobile.yaml) 显式配置，`CAMERA_DEFAULTS` 兜底 `400.0`），`_compute_view_masks` 将 `camera_camera_view_mask` 扩展为 `FOV 可见 OR 欧氏距离 < 400.0`（不改 `obs_dim`，`GraphScheduler` 与 `state()` 均不依赖它）。
   - **统一 9 维防撞几何编码**：`EntityCentricEncoder` 新增 `_build_collision_tokens`，将静态障碍（`is_teammate=0.0`）与可见友机（`is_teammate=1.0`）按相同物理反归一化构造 9 维 `(dx, dy, r, nx, ny, gap_lin, prox_near, prox_close, is_teammate)` token 后合并输入 `obstacle_attn` 与 `nearest_obs_proj`（兼容 `num_obstacles == 0`）；原 `teammate_attn` 保持不变。
   - **严格成本拆解（方案 A）与步率评估**：`agent_hard_cost = hit_cost`（仅障碍+机间碰撞），`agent_soft_cost = clearance_cost + boundary_cost`（`boundary_overflow` 归入恒定 `soft_cost`，防止 $\lambda_{\text{safe}} \to 0$ 时顶墙惩罚归零）；`PIDLagrangian` 改监控全碰撞步率 `agent_collision_step_rate`；评估新增 `eval_agent_inter_uav_step_rate` 区分单步率与回合级 `eval_inter_uav_collision_rate`。
5. **进度二次收割奖励塑形与干净热启动微调（2026-12-18）**（[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py)、[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py)、[replay_deterministic_eval.py](file:///c:/XIA_SIR/研二资料/matev2/analysis/replay_deterministic_eval.py)、[stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh)）：
   - **动机**：回放分析显示累计口径下策略会演化出“象限走廊踱步 + $45^\circ$ 单向雷达扫视”均衡（`avg_steps_to_40` 达 `128–142` 步），部分目标在攒满 40 步前抵达仓库导致漏检失分。
   - **保底 + 向上叠加公式**：[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py) 的 `_apply_tracking_side_effects()` 新增可配置权重 `--tracking-base-reward`（默认 `1.0`）与 `--tracking-progress-reward`（默认 `0.0`），单步跟踪奖励改为 $(w_0 + w_2 \rho_i^2) \cdot \exp(-\varepsilon(N_i - 1))$（$\rho_i = \text{clamp}(\Psi_i / \Psi_m, 0, 1)$）。实验推荐配比 `0.8 + 0.8 * rho^2 + bonus=15.0`：既保留起步梯度不被安全代价压死，又使满 40 步收割总收益（`58.07`）显著高于两半成品半途扫视（`45.52`），驱动无人机在发现高进度目标后持续伴飞收尾。
   - **干净热启动微调开关 `--init-weights`**：区别于 `--resume` 会继承旧 `iteration` / `entropy_schedule_step` / `task_value_norm` 与 `best_eval_return`，`--init-weights` 仅加载 Actor 权重，让 Critic、双路 `ValueNorm`、学习率与探索熵从第 0 轮按新奖励尺度重新标定（配置于 `STAGE1_PHASE=v4_harvest_ft`）。
6. **`EntityCentricEncoder` 剥离绝对实体计数与自机编号（2026-12-18）**（[model.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/model.py)）：
   - 将 `self_mlp` 输入裁去 `preserved[:, 0:4]`（`[num_c, num_t, num_o, self_idx]`，`self_dim` 由 `23` 降为 `19`），仅保留相对仓库等几何特征与 `camera_private`；`preserved[:, 3]` 仅在外部用于 `is_self` 遮罩计算，消除跨规模 OOD 常数偏置。
7. **非对称扩容 `CentralizedCritic`（`V_task`）与 Actor GRU / 通信带宽（2026-12-21）**（[model.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/model.py)、[ppo.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/ppo.py)、[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py)、[smoke.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/smoke.py)、[replay_deterministic_eval.py](file:///c:/XIA_SIR/研二资料/matev2/analysis/replay_deterministic_eval.py)）：
   - **`CentralizedCritic` `V_task` 扩容**：`state_encoder` 由单层 `128` 升级为 **2 层 `256` 维 MLP**（`LayerNorm -> Linear(256) -> ReLU -> Linear(256) -> ReLU`），`task_gru` 扩至 **`256` 维**（`--critic-task-hidden-dim 256`），提升长时程收割与跨机进度接力的价值估计与信用分配精度；`V_cost` 保持 `128` 维（`--critic-cost-hidden-dim 128`），避免在已达 `EV_cost = 0.97+` 的局部安全分支上引入无谓过拟合。参数量：`V_task` `126,369 → 514,721`（`V_cost` 维持 `117,919`），Critic 总量 `244,288 → 632,640`（`2.59×`）。
   - **Actor `GRU` 与消息通道扩容**：新增 `--hidden-dim`（默认由 `128` 升至 **`256`**），同步拓宽 `EntityCentricEncoder.fusion (288→256)`、`nn.GRU (256→256)`、`FullGraphAttention` 输入端、`MaskedSelfAttention (256→256)` 通信消息带宽以及双输出头输入 `[h_i, x_i] (512→25)`，在不增加手工特征的前提下为“目标短时记忆 + 跨机进度接力”提供更大隐空间容量；Actor 参数量 `563,802 → 1,187,802`（`2.11×`）。
   - **向后兼容**：`analysis/replay_deterministic_eval.py` 自动从 checkpoint 的 `gru.weight_hh_l0` 与 `gat.proj_value.weight` 推断 `hidden_dim` / `gat_dim`，确保旧 128 维权重仍可直接回放加载；`experiments/stage1_v3_base.sh` 中的历史 `v4_harvest_ft` 分支显式保留 `HIDDEN_DIM=128`。
8. **面向 `success_rate` 的 Dense → PBRS 课程退火塑形（2026-12-22）**（[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py)、[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py)、[replay_deterministic_eval.py](file:///c:/XIA_SIR/研二资料/matev2/analysis/replay_deterministic_eval.py)、[stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh)）：
   - **动机**：漏斗诊断显示 `0.8 + 0.8ρ² + bonus=15.0` 存在“20–39 步半成品套利”错配，而从 0 直接使用纯 PBRS（$B=40.0$）会因早期 `mean_task_reward` 连续为负与安全惩罚相对放大 $3.6\times\text{–}6.8\times$ 诱发四角对称破缺塌缩；因此改为先密集冷启动、再按 `B=80.0` 对齐尺度平滑退火至纯 PBRS。
   - **退火调度与 PBRS 定义**：保留 `--pbrs-reward`、势能 $\Phi(s_t) = \sum_{k \in \mathcal{G}_{\text{active}}(t)} \alpha B \cdot \rho_{k,t}$ 与无 `-10` 异常交割罚分的 $R_{\text{PBRS}}(t) = B \cdot \Delta N_{\text{succ}}(t) + \gamma \Phi(s_{t+1}) - \Phi(s_t)$（调大为 **$B=80.0, \alpha=0.5, \gamma=0.99$** 使整局尺度与 `task_value_std` 对齐密集奖励及 `safety_cost`），并在环境层引入混合权重 `pbrs_blend`（默认 `1.0`）与训练端线性退火 `--pbrs-anneal-start` / `--pbrs-anneal-end`：
     - $R_{\text{task}}(t) = (1 - \beta_{\text{iter}}) R_{\text{dense}}(t) + \beta_{\text{iter}} R_{\text{PBRS}}(t)$，其中 $\beta_{\text{iter}} = \text{clip}((\text{iter} - 250)/(650 - 250), 0, 1)$；
     - `iter 1–250`（$\beta=0$）：用 `0.8 + 0.8ρ² + bonus=15.0` 完成四角分散与避障破缺；`iter 251–650` 线性过渡并配合 `--entropy-decay-iterations 700` 匹配 `ValueNorm` 追踪；`iter 651–1400`（$\beta=1$）严格回归纯 PBRS（单步 `+0.990 → +0.610`、第 40 步 `+41.0`、满 40 步折扣总净分 $\gamma^{39}B=54.06$、任意半途烂尾折扣净回报严格 `0.0`）。
   - **防踩坑实现与配套入口**：[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py) 在 `auto_reset` 覆写 `done_rows` **之前** 计算 $\Phi(s_{t+1})$ 防截断假负脉冲；[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py) 在单次 600 步 rollout 内保持 $\beta$ 恒定、断点 `--resume` 按绝对 `iteration` 自动对齐，并在 `eval_safety_kwargs`（及 [replay_deterministic_eval.py](file:///c:/XIA_SIR/研二资料/matev2/analysis/replay_deterministic_eval.py)）始终固定 `pbrs_blend = 1.0`，保证评估与 `checkpoint_best.pt` 选优口径全程一致；正式入口为 [stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh) 中的 `STAGE1_PHASE=v4_pbrs_anneal`（配置 A：`128` 维 Actor + `256` 维 `V_task` Critic + `128` 维 `V_cost` Critic、`1400` iter、`--safety-lambda-min 0.25`）。
9. **v5 三项 P0 架构升级与 Critic 方案 A（2026-12-23）**（[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py)、[multicamera.py](file:///c:/XIA_SIR/研二资料/matev2/mate/multicamera.py)、[model.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/model.py)、[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py)、[replay_deterministic_eval.py](file:///c:/XIA_SIR/研二资料/matev2/analysis/replay_deterministic_eval.py)、[stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh)）：
   - **背景**：在修复扫掠碰撞浮点死锁与贴墙裁剪穿障物理 Bug（`777e56b`）并完成强非学习基线消融后确认，MARL 与上限（`ORACLE_V2`：`0.816`）的核心差距并非 Actor GRU 容量或纯奖励错配，而是 **① 目标缺乏相对机头光轴极坐标几何特征、② 纯团队标量奖励导致逐机信用分配噪声过大、③ `25+25` 联合分类头耦合探索与瞄准**。
   - **P0-1：目标极坐标/光轴夹角特征与活跃主目标直通支路**：`EntityCentricEncoder` 新增 `_build_target_tokens()`，将单目标 token 由 `6` 维扩至 **`14` 维**（补充单位指向 `(ux, uy)`、归一化距离 `d/650`、视距余量 `(R-d)/650`、无断崖光轴有符号夹角 `(cosΔθ, sinΔθ)`、视锥边缘紧迫度 `|Δθ|/(FOV/2)` 及 `active*prog`，含 `(0,0)` 防 `atan2` 反向 `NaN` 保护）；并新增仅在 `target_mask & is_active` 上按 `2.0 + 1.5*prog - dist_norm` 选主的 `primary_target_proj` 直通支路，避免已完成废车稀释关注（融合维 `4*embed_dim + 2*nearest_dim = 320`）。权重仍与实体数完全无关，保持置换不变性。
   - **P0-2：守恒型逐机混合任务归因 + 方案 A Agent-Conditioned `V_task(s, o_i)`**：[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py) 新增 `task_local_weight`（CLI `--task-local-weight`，默认 `0.0`，`v5_p0` 启用 `0.7`），在 `_apply_tracking_side_effects()` 中按 `1 / N_k` 守恒分摊每目标单步跟踪与完成奖励给覆盖机，经 `TorchMultiCamera.step()` 注入零均值逐机差值（严格守恒 `agent_task_reward.mean(-1) == task_reward`，且天然惩罚多机扎堆抢单）；`CentralizedCritic` 新增独立于 `V_cost` 的 `task_obs_encoder` 与 `task_fusion`，拼接全局 `task_gru` 隐状态与本机局部编码输出逐机 `V_task(s, o_i)`，与 `V_cost` 保持 100% 梯度隔离。
   - **P0-3：`4 × 5` 因子化离散动作头**：`CommunicationPolicy` 新增 `factorized_actions=True`（CLI `--action-head-mode factorized|joint`，默认 `factorized`），保持 $5^4 = 625$ 离散物理动作空间不变，将 `policy_head`/`movement_head` 输出由 `25+25` 拆为 **`(pan 5 + zoom 5)` 与 `(dx 5 + dy 5)`**（`out_features=10`），消除 `zoom` 收敛至 `45°` 后锁死 `pan` 探索的问题；`PolicyOutput.logits` 输出精确重构的 `25` 维联合 log-prob 张量以兼容既有评估接口，[replay_deterministic_eval.py](file:///c:/XIA_SIR/研二资料/matev2/analysis/replay_deterministic_eval.py) 自动从权重形状兼容加载旧 `25+25` 与新 `4×5` 检查点。
   - **配套实验入口**：[stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh) 支持 `CONFIG` 环境变量覆盖（默认 `MATE-4v8-9-mobile.yaml`，可选 `MATE-4v8-9-mobile-rand.yaml`）并新增 `STAGE1_PHASE=v5_p0`（`128` 维 Actor + `256` 维 `V_task` / `128` 维 `V_cost` Critic、`lr: 1e-3 -> 2e-4`、`0.8 + 0.8ρ² + bonus=15.0`、`--task-local-weight 0.7`、`--action-head-mode factorized`）；后续进一步参数化 `SAFETY_BUDGET`（默认 `0.02`）、`SAFETY_LAMBDA_INIT`（默认 `1.5`）、`SAFETY_LAMBDA_MIN`（默认 `0.5`）、`COLLISION_HIT_COST`（默认 `0.5`）及 `HIDE_OBS_PROGRESS`（默认 `0`）。
10. **非对称 CTDE 观测端去累计进度开关 `--hide-obs-progress`（2026-12-24）**（[env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py)、[train.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/train.py)、[replay_deterministic_eval.py](file:///c:/XIA_SIR/研二资料/matev2/analysis/replay_deterministic_eval.py)、[stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh)）：
    - **背景**：专家审查指出，在目标公开观测第 6 维暴露累计跟踪进度 $\Psi/\Psi_m \in [0, 1]$ 等价于免费提供一个全局同步任务进度黑板——即便断网（`--graph-mode zero`），接手无人机也能直接读取队友已完成步数。在 `MATE-4v8-9-mobile-rand.yaml` 保留 $\Psi/\Psi_m$ 基线（`v5-stage1-p0-rand-r1`，`succ=0.738`，`learned - zero = +0.027 succ / +81.6 ORIG`）完成后，新增单变量消融开关用于检验去掉观测端 $\Psi/\Psi_m$ 后通信图增益与性能表现。
    - **实现**：`TorchMultiAgentTracking` 新增 `hide_obs_progress`（常量 `HIDE_OBS_PROGRESS = False`，CLI `--hide-obs-progress` 接入 `safety_kwargs` 以保证训练/评估/回放配置完全一致）。开启时，仅在 `_observe()` 组装 `camera_obs`（含截断快照 `info['final_observation']`）前将目标公开特征第 6 维（`tracking_progress`）置为 `0.0`（`ObservationPipeline` 缩放至 `-1.0`，与不可见槽位一致），同时**完整保留第 5 维 `is_active_task`**（待核查 1-bit 清单标志），并**保持 `target_obs` 与 `env.state()` / `final_state` 完全不变**——即 Actor 不可见 $\Psi/\Psi_m$，`CentralizedCritic` 依然可见真实全局 $\Psi/\Psi_m$（标准非对称 CTDE），无需更改观测维度或模型权重结构。
    - **与 `EntityCentricEncoder` 的自然协同**：置零后目标 token 的 `active_prog` 自动为 `0.0`，`primary_target_proj` 的优先级 `2.0 + 1.5*prog - dist_norm` 自然退化为 `2.0 - dist_norm`（优先锁定最近活跃可见目标）。
    - **配套实验入口**：[stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh) 中设置 `HIDE_OBS_PROGRESS=1` 即可启用 `--hide-obs-progress`，用于开展 `mobile-rand` 严安全（`COLLISION_HIT_COST=2.0, SAFETY_BUDGET=0.003`）下的单变量消融 `v5-stage1-p0-rand-noprog-r1-1200iter-seed0`。
