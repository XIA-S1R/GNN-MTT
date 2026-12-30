# consider.md —— 考虑过但没实施的设计选项

**定位**：存档"讨论过、判断过、最后决定不做"的方案。和 `HANDOVER.md` 分开，因为后者是**待办清单**（要做的），这里是**已否决/已搁置清单**（不做的）。目的是防止同一件事被反复讨论，也防止接手人误以为漏做了。

每条统一四段：**当初的问题 → 候选方案 → 为什么当时不做 → 什么条件下重启**。

---

## 1. COMA 式反事实 baseline（2026-12-09 讨论，搁置）

### 1.1 当初的问题

PPO 需要 baseline 来算优势。当时的 critic 是 `value_head(m_t)`，输入只有本机的聚合消息 `m_i^t`，而奖励是**团队标量**（`AuxiliaryCameraRewards` 把 4 机奖励降维成同一个数）。

> 现状注（2026-12-14）：critic 已改为独立 `CentralizedCritic`（`V_task` 吃全局 `env.state()`、`V_cost` 吃本机 `obs_i`），安全代价已逐机归因；以下 §1.1–§1.5 保留当时的问题与判断。

于是每架飞机拿到的奖励序列完全相同，优势的差异只来自各自 `m_i` 不同导致 `V` 不同，**不来自"各机贡献不同"**。这就是信用分配问题：团队成功了，但不知道是谁的功劳。

### 1.2 当时提的疑问

> "我们用集群奖励来约束价值网络，问题是价值网络的输入是各机自己的 `m_t`，所以会要求大相径庭的输入映射到相同的输出，这似乎不太合理。"

**核对结论：这个担心在 baseline 合法性层面不成立。**

baseline 的合法性只要求**与动作无关**，即 `V(s)` 不能偷偷依赖 `a`。`V(m_i)` 满足这一点，它近似的是 `E[R | m_i]`——四架飞机的 `m_i` 不同、`V` 不同，是完全正常的条件期望，不存在"要求不同输入映射到同一输出"。

所以真正的问题不是"critic 输入不同"，而是**奖励里没有单机可分离的成分**。这两件事要分开。

### 1.3 候选方案

COMA（Foerster et al., 2018）的反事实 baseline：

```
A_i = Q_i(·, a) − Σ_{a_i'} π_i(a_i' | m_i) · Q_i(·, (a_{-i}, a_i'))
```

直觉：不问"这次回报比平均好多少"，而问"**如果我当时换一个动作，回报会差多少**"——队友的动作固定当作背景，差额只由"我的动作"造成，这才是我该领的功劳。

对本项目有两种实现，差别很大，必须分清：

| 版本 | critic 输入 | 消除了什么 | 与论文的一致性 |
|---|---|---|---|
| **局部版** `Q_i(m_i, a_i)` | 只加本机动作，head 输出 25 维 | 只消除"**自己**动作的边际效应" | 与当时 `v_i = V_φ(m_i)` 写法接近；现为 `CentralizedCritic`，改 `task_head`/`cost_head` 即可 |
| **集中式版** `Q(τ, a)` | 全队观测 + 全队动作 | 队友影响也一并归因 | 与当时论文的 local critic 写法冲突（论文/代码现已改 CTDE，不再冲突） |

**一处更正**：`memory/2026-12-09.md` 写的"对 25 个离散动作各前向一次"不准确。实现上 head 直接输出 25 维，**一次前向**就拿到所有 `a_i'` 的 Q 值；真实成本是 head 从 1 维变 25 维，以及集中式版需要把队友动作编码进 critic 输入。

### 1.4 为什么当时不做

1. **优先级不对。** 当时的结论是"图稀疏性完全失效"是 P0，信用分配不影响这个结论——即使功劳分得再准，拓扑该塌还是塌。
2. **局部版收益有限。** `Q_i(m_i, a_i)` 看不到队友动作，只能消掉自己动作的那一份，而团队奖励的噪声主要来自队友行为。想完整解决就得上集中式版，而集中式版与论文写的 local critic 矛盾（论文/代码一致性的第 5 条）。
3. **与论文绑定。** 论文伪代码 `v_i^t = V_φ(m_i^t)` 与当时的代码逐行一致；改 COMA 就得改论文式子。
4. **分头 PPO 让它更贵。** 2026-12-10 之后动作拆成 camera / movement 两个 25 类头、优势也分头算，COMA 要做两套反事实（或在两个头上各扩 25 维），复杂度翻倍。

### 1.5 什么条件下重启

- 成功率长期卡住，且诊断出**搭便车行为**（例如某机 `movement` 动作退化为静止、`mode_share≈1`，而全队指标仍靠其余机器撑住）；
- 或者论文决定把"信用分配"写成贡献之一，需要一条可对照的 baseline。

### 1.6 若现在做，落点

当前结构（2026-12-14 CTDE 改造后）：Actor 仍为 `joint_features = [h_i ‖ x_i]`（256 维）→ `policy_head` / `movement_head`（`256 → 25`）；**Critic 已从 Actor 中剥离为独立的 `CentralizedCritic`，`CommunicationPolicy` 上的 `value_task_head` / `value_cost_head` 已删除**：

- `V_task`：输入为独立于观测的**全局 `env.state()`**（`StatePipeline` 归一化，4v8-9 下 200 维）→ `state_encoder` → `task_gru` → `task_head`（输出 1 维，团队广播给 4 机）；
- `V_cost`：输入为本机局部 `obs_i` → `observation_encoder` → `cost_gru` → `cost_head`（逐机输出）。

（2026-12-10 版曾为 `value_task_head: 256 → 1` 接 `[h_i ‖ x_i]`、`value_cost_head: 128 → 1` 仅接 `h_i`，均已删除。）

- 局部版 COMA：把 `CentralizedCritic` 的 `task_head` / `cost_head` 分别从输出 `1` 维改成输出 `25` 维（或每条动作通道各自 25 维），优势计算换成 `Q(a) − Σ π Q`；
- **`V_cost` 通道值得单独考虑**：它的反事实 baseline 恰好是"我这个动作自身造成的安全代价"，比现在用 `V_cost(obs_i)` 作 baseline 更贴合安全约束的语义。这条是文档里唯一我认为**有独立价值**的点。

### 1.7 另一条相关但未定的候选：per-agent task reward

- 做法：每机只领自己视野内的覆盖奖励，而不是团队降维。
- 风险：直接诱导"只盯自己那块视野"，与协作目标冲突；而且 MATE 的 coverage 是**全局指标**，往单机上分解本来就不唯一（同一份覆盖可以由不同机器完成）。
- 现状（供对照）：**风险已经是逐机归因**（`agent_safety_cost`，2026-12-10 实施），**收益仍是团队降维**。所以现在是"混合口径"：出事各算各的，干好算大家的。这个不对称本身是有意的（安全代价可分离、任务收益不可分离），但写论文时要说清，别被当成疏漏。

---

## 2. STE 软代理去噪（2026-12-09 讨论，搁置）

### 2.1 当初的问题

图是硬的 0/1，梯度传不过去，所以用 STE：`sampled = hard − soft.detach() + soft`，斜率借 `soft`。

但 `soft = softmax((l + g) / τ)` 的**自变量里含噪声 g**。这意味着拿去当斜率的那条曲线，是"这一次抽样"的实现，而不是"概率"本身。

### 2.2 两个不同的量

| 量 | 表达式 | 有噪声 | 有 τ |
|---|---|---|---|
| 抽样分布（概率口径） | `P(A=1) = σ(δ)` = `softmax(l)` | 否（已对 g 取期望） | 否 |
| 代码里的 `soft`（斜率的来源） | `σ((δ + g0 − g1) / τ)` | **是** | 是 |

`sigmoid` 是凹-凸的，卷积会把它抹平：`E_g[soft] ≠ σ(δ)`，只在 `δ=0` 或 `g0=g1` 处相等。

### 2.3 定量偏差

`δ=0`、`τ=1` 时，`p(1−p) = f(ε)`（`f` 为 Logistic 密度），于是

```
E[p(1−p)] = ∫ f² dε = 1/6 ，  真梯度 σ'(0) = 1/4  →  比值 2/3
```

所以"τ=1 时代理就是真梯度"只对**无噪声**的 `softmax(l)` 成立。

### 2.4 候选方案

把 `GraphScheduler` 的 Gumbel 采样前向（现 `mate/algorithms/model.py` 的 `_decode_distributions`）一行换成

```python
soft = torch.softmax(logits, dim=-1)      # 替换 softmax((logits + gumbel_noise) / self.temperature)
```

前向完全不变（`sampled` 数值仍恒等于 `hard`），只有斜率变。收益：τ=1 时代理严格等于真梯度、梯度方差更低、与 λ 的 `p̄` 同一口径。

### 2.5 为什么当时不做

1. **可比性。** 含 g 的写法与 torch `F.gumbel_softmax(tau, hard=True)`、MAGIC 逐行等价；改了之后，出问题时无法再靠"我们和基线一致"排除变量。
2. **偏差是尺度常数。** 2/3 在 Adam 的逐参数归一化 + ratio clip 面前几乎无感；真正会杀死学习的是 `p(1−p)` 随 τ↓ 的指数衰减，与 2/3 差着数量级。
3. **g 有一个用处（我们用不上，也无害）**：让 `p>0.5 ⇔ hard=1` 逐样本对齐，斜率大的位置正好是"这次判决最接近翻转"的位置。这是 VAE 类 per-sample 重参数化需要的语义。
4. **不算创新点。** 用户明确判断这属于 baseline 的已知变体，不值得进论文；也确实没有性能层面的新东西。

### 2.6 什么条件下重启

- **若开启温度退火**（`HANDOVER.md` §3.6），这条必须一起改。否则退火退的是"含噪斜率"的尺度，等于"用偏置换定型"，无法判断收益来自哪一边。
- 或做消融表时作为独立一行（建议加开关 `--noiseless-edge-proxy`，默认关，而不是改默认行为）。

### 2.7 与 λ 的关系

**无关，互不影响。** λ 的 `p̄` 走的是独立的无噪声前向（`GraphScheduler` 的无噪声前向：`edge_mlp(edge_features.detach())` → `softmax(l)`），本来就是精确的 `E[density]`。所以 §2 改不改，λ 那条链的口径都不变。

---

## 3. `ValueNorm`（MAPPO 风格）与折扣回报标准差缩放（2026-12-10 讨论；**2026-12-14 已落地并默认启用**）

> **2026-12-14 更新（与下文 §3.3/§3.4 的"搁置"结论相反，本项已重启并采纳）**
> CTDE 改造时 `ValueNorm` 被正式采用，现为**默认启用**的双路 MAPPO 风格实现（另见 `Newthoughts.md` §5.1）：
> - `PPOTrainer` 维护 `task_value_norm = ValueNorm(decay=0.99, min_std=1e-2)` 与 `cost_value_norm = ValueNorm(decay=0.99, min_std=0.1)`，`value_normalization=True` 默认开启，`--no-value-normalization` 可关闭；
> - 只在 Critic 回归目标端做 `normalize(returns)`；GAE 与全部日志全程保持原始物理单位（GAE 用**更新前**的统计量 `denormalize` 还原 `V_task / V_cost` 做 bootstrap）；
> - `ReturnScaler` 退役、不再参与任何缩放（仅保留类与 checkpoint 字段作历史接口兼容）；
> - 两套统计随 checkpoint 存取（`task_value_norm` / `cost_value_norm`）；日志新增 `task_value_std` / `cost_value_std` 与 `explained_variance_task` / `explained_variance_cost`。
> - 重启原因：旧 `value_head` 与 Actor 共享编码器，critic 梯度会污染 actor（`grad_norm` 常驻 `2.5e4` 撞 `clip 0.5`），且 `V_cost` 被 `V_task` 淹没（`value_loss_cost → 1e-4`）；拆出独立 `CentralizedCritic` + 双优化器 + 双路 `ValueNorm` 后，`value_loss_cost` 稳定在 `O(0.01–0.1)`，actor / critic 梯度完全脱钩。
> - 仅采用候选方案 1；候选方案 2（SB3 `VecNormalize` 式折扣回报标准差缩放）未采纳。

### 3.1 当初的问题

当前 `ReturnScaler`（`mate/algorithms/ppo.py`）统计的是**无折扣回合净回报 $G_{\text{raw}}$**（600 步全长）的滑动标准差，并且只做尺度缩放（除以 $\sigma$）、不减均值 $\mu$。

但严格按强化学习定义，Critic 拟合的 `Value` 是折扣累积回报，其有效时间视野由 $\gamma$ 决定（$\frac{1}{1-\gamma} = 100$ 步），与回合总步数 $T$ 无关。如果未来回合拉长（如几千步），无折扣总回报的标准差会远大于 100 步折扣 Value 的尺度，导致 `target Value` 被过度缩小。

### 3.2 候选方案

1. **MAPPO 风格 `ValueNorm`**：环境 `reward` 不做缩放，用原始尺度跑完 GAE 得到 `returns_raw`，仅为 Critic 输出维护滑动 $(\mu, \sigma)$——算 GAE 时把网络输出还原为 $V_{\text{raw}} = \mu + \sigma \tilde{V}$，算 `ValueLoss` 时把目标压回 $\tilde{R} = \frac{\text{returns}_{\text{raw}} - \mu}{\sigma}$。
2. **SB3 `VecNormalize` 风格折扣回报标准差**：维护随步进递推的折扣回报 $R_t = r_t + \gamma(1-d_t)R_{t-1}$，用它的滑动标准差缩放 `reward`，使缩放尺度严格对齐 $\gamma$ 视野。

### 3.3 为什么当时不做（2026-12-10 的判断；2026-12-14 已推翻，见文首更新）

1. **当前场景量级恰好匹配，不是瓶颈。** 在 `MATE-4v8-9`（600 步）下，不同局之间的 $G_{\text{raw}}$ 标准差正好落在 100 步折扣 Value 的同量级，且未减均值未造成异常，`ReturnScaler` 已稳定将 Critic 目标压在 $O(1)$。
2. **改造成本高、易引入新变量。** 当前模型是双输出 Critic（`V_task`, `V_cost`），改用 `ValueNorm` 需要维护两套 $(\mu, \sigma)$、改动 `RolloutBuffer`、checkpoint 存取与相关单测，在当前 P0（建图稀疏性）未完全收口前不划算。

### 3.4 什么条件下重启（已于 2026-12-14 触发并落地）

- 扩展到更长回合或变长回合场景（如 `MATE-8v8-9` 800 步及以上），观察到 `ValueLoss` 尺度失衡或 `ReturnScaler` 过度缩放；
- 或者任务回报整体存在较大的**非零常数偏置**（只除 `std` 不减 `mean` 导致 `target Value` 长期偏离 $O(1)$）。

---

## 4. `GraphScheduler` 边熵正则（2026-12-10 讨论，暂不采纳）

> 已执行的改动（`logit_clamp` 软限幅及零中心化修复）记在 `Newthoughts.md` §4，本节只保留尚未执行的候选。

### 4.1 当初的问题

在一次 `update` 的 5 个 PPO epoch 内，`edge_mlp` 的 logits 容易被推到极小值（如 $<-10$），使 $p = \sigma(\delta)$ 进入饱和死锁区。

### 4.2 候选方案

**对解析概率 `p` 增加极小边熵正则（未执行）**：`- edge_entropy_coef * H(p).mean()`，在拉格朗日惩罚下提供向 `0.5` 回拉的微弱弹簧。

（曾考虑的 `logit_clamp` 软限幅已于 2026-12-11 采纳，含 2026-12-15 的零中心化修复，见 `Newthoughts.md` §4，此处不再重复。）

### 4.3 为什么边熵正则暂不做

- 已有防塌缩组合（`--freeze-graph-iterations` 预热 + `logit_clamp` 居中软限幅 + `--scheduler-lr 2e-4` / `--scheduler-weight-decay 1e-4` + 单边 `F.relu(expected_density - comm_budget)` 刹车，见 `Newthoughts.md` §4），先在不引入额外边熵超参的前提下验证能否保住动态稀疏拓扑；
- 边熵正则会主动惩罚明确建边（把 `p` 拉向 `0.5`），可能与追求低确定性评估误差冲突，因此作为下一顺位备选保留。

### 4.4 什么条件下重启

- 若在 `--freeze-graph-iterations` + `logit_clamp = 3.0` + `--scheduler-lr 2e-4` + 单边 `F.relu` 刹车下，解冻后依然频繁出现"非 0 即 1"剧烈震荡或退化为全 0.51 假稀疏，则开启极小边熵正则（或改用 Gumbel-Rao 降低梯度方差）。

---

## 5. 其他已存档项（索引，不在此重复）

| 项 | 记录位置 | 状态 |
|---|---|---|
| 温度 τ 退火（区间 / 节奏 / 验收 / 必须先改 `argmax(l+τg)`） | `HANDOVER.md` §3.6 | 已决策不做，方案完整存档 |
| 不做 TBPTT 时间切分（环境维 minibatch 已于 2026-12-16 落地，见 `Newthoughts.md` §5.3） | `HANDOVER.md` §3.4 P2 | 仅 TBPTT 仍不做 |
| λ 只有上界、对 0 密度无效，需补下界 `ρ_min` | `memory/2026-12-10.md` | **未做**，仍为图密度塌 0 时的备选 |
| 通信约束改平方误差 `(p_bar - rho)^2`（强迫等式靶心） | 对话讨论（2026-12-10） | 不做，现保留线性上限语义并改用单边 `F.relu` 刹车 |
| Gumbel-Rao 条件期望降方差 | 对话讨论（2026-12-10） | 备选，仅当 `edge_mlp` 出现剧烈震荡时启用 |
| 碰撞代价是否需要事件型 | 已被 2026-12-10 的逐机 `agent_safety_cost` 取代 | 关闭（hit 脉冲已是事件型） |

---

## 6. 局部-全局混合任务奖励 / HAPPO 信用分配（暂缓）

- **来源与动机**：专家指出当前 `task_rewards` 为四机共享标量，而 `agent_safety_cost` 逐机扣除，理论上若安全权重较大可能放大“外圈搭便车”效应；建议备选为 $r_i^{\text{task}} = (1 - \alpha) r_{\text{team}} + \alpha r_{\text{local}, i}$（$\alpha \in [0.1, 0.2]$）或改用 HAPPO 顺序优势更新。
- **当前暂缓原因**：对 `v3-stage1-base-r3-800iter-seed0`（`it=800`）的 32 局分层诊断实测显示，4 架无人机单步覆盖贡献分别为 `0.445 / 0.495 / 0.447 / 0.418`，分布高度均衡，并非个别无人机“躺平”所致；根因在于观测缺少 $\Psi/\Psi_m$、扁平 MLP 对实体缺乏置换不变性以及静态大安全权重 + 高 `clearance` 导致全队移动头偏向外圈 snipe。
- **重启条件**：若 v4（`EntityCentricEncoder` + `PIDLagrangian` + $\Psi/\Psi_m$）跑通进入内场后，仍出现个别无人机滞留外圈搭便车、或任务成功率卡在 0.55 左右无法突破，再考虑引入低权重局部覆盖塑形或 HAPPO 顺序更新。

---

## 7. 障碍物切向滑移物理改写（暂缓）

- **来源与动机**：原环境为严格扫掠硬停（`obstruct_steps` 碰到圆即停），缺乏切向滑移，模型一旦靠 MLP 学会外推容易在障碍表面反复碰撞停滞。
- **当前暂缓原因**：专家与源码评审确认，更改碰撞物理为切向滑移会改变环境动力学公平性（偏离原 MATE 物理定义）。现先通过 `EntityCentricEncoder` 的真实物理 `gap`、单位法向 `(nx, ny)`、近距非线性压缩与最近障碍 `min_gap` 显式分支从表征层学出切向绕障，并结合 `PIDLagrangian` 剥离弱化的 `soft_cost`（`clearance`），保留原汁原味的硬停物理验证其避障上限。
- **重启条件**：若完成 v4 全套表征与对偶控制后，`eval_agent_obstacle_hits` 已显著下降但极少数表面接触仍长期死锁且启发式基线亦无法避免，再评估物理接口层面的温和容错。

---

## 8. 近距防撞广播队友的云台朝向严格屏蔽（暂缓）

- **来源与动机**：v4b 路线 A 将 `camera_camera_view_mask` 扩展为 `FOV 可见 OR 欧氏距离 < 400.0`（模拟短距 UWB/ADS-B 防撞广播）。理论上可附加“严密项”：对仅靠近距广播可见、不在 FOV 内的队友将 `(dir_x, dir_y, angle)` 置零，并在 `EntityCentricEncoder` 中对 `teammate_attn` 用 `angle_norm > -0.95` 隔离，防止视野外队友云台朝向泄漏。
- **当前暂缓原因**：当前优先验证近距全向防撞解耦对机间碰撞与 `EV_cost` 的修复效果，保持 `env.py` 与 `teammate_attn` 逻辑简洁，暂不引入额外特征分支。
- **重启条件**：若后续论文审稿或 Stage 2 通信归因消融需要严格证明“短距防撞广播未向任务协同分支泄漏队友云台朝向”，再按此方案补齐屏蔽。

---

## 9. 纯通信图（GATv2）学习机间避撞，友机不进全向局部观测（2026-12-17 讨论，搁置）

### 9.1 当初的问题

v4a（`EntityCentricEncoder`）在 250 轮将碰障率 `step_rate` 从 `0.423` 压到 `0.049`，无人机敢进入内场，但机间碰撞 `inter_uav` 升至 `0.438`（中段 `0.725`），且 `EV_cost` 从 `0.968` 跌至 `0.620`。根因是原版 MATE 的 `camera_camera_view_mask` 仅限狭窄扇形 FOV，背靠背/侧向交汇的队友在局部观测中完全隐身。

### 9.2 候选方案（路线 B）

不扩大局部观测中的友机感知范围，完全依靠动态通信图学习机间避撞（两机接近时鼓励 GATv2 / `GraphScheduler` 建边并传递避碰信息）：

1. 在边 $(i, j)$ 上显式注入相对几何边特征 $e_{ij} = (p_j - p_i, \text{gap}_{ij}, n_x, n_y)$，同时喂给 `GraphScheduler` 与 `MessageAggregator`（EGNN / InforMARL 范式）；
2. 将 `CentralizedCritic` 的 `V_cost` 分支输入补上全队 UAV 相对位置，修复局部 `obs_i` 失明导致的 `EV_cost` 下跌；
3. 在通信预算约束下处理安全与稀疏性的权衡（如对近距边豁免预算惩罚，或汇报低预算下的安全-通信权衡）。

### 9.3 为什么当时不做

1. **实测已表明纯隐状态通信难以直接学出几何避碰。** v4a 在 iter 51–200 期间图密度 `g_dens` 高达 `0.73–0.89`（几乎全通），但 `inter_uav` 仍高达 `0.66–0.73`；必须改 GATv2 与调度器引入显式边特征 $e_{ij}$ 才可能奏效，改动面较大。
2. **污染 Stage 2（`zero` 基线）与 Stage 3（低 `--comm-budget`）的实验归因。** 若避撞完全绑在通信图上，`--graph-mode zero` 会因彻底盲撞大幅丢分，审稿人易质疑 `learned > zero` 的收益来自“蒙眼防撞”而非多目标追踪协同；Stage 3 压低通信预算（`0.15/0.30`）时 Gumbel 采样断边也会直接引发盲撞。
3. **物理与工程上路线 A 更简洁自洽。** 采用“近距全向防撞感知（独立半径如 `400`，对应 UWB/ADS-B 信标）并入 `EntityCentricEncoder` 避障支路 + 远距 GNN 专注任务追踪协同”，改动极小且能立刻恢复 `EV_cost`。

### 9.4 什么条件下重启

- 若后续论文决定把**“同一张动态稀疏图同时涌现远距协同边与近距避碰边”**作为核心卖点，且愿意在 Stage 3 中明确分析“极低通信预算 $\leftrightarrow$ 机间碰撞率”的硬权衡；
- 重启时须同步改造：① `GATv2` / `GraphScheduler` 接入显式边特征 $e_{ij}$；② `V_cost` 接入全队 UAV 位置消除 Critic 盲区。

---

## 10. 跨无人机/目标规模零样本迁移与泛化改造（2026-12-18 讨论，暂未执行）

- **现状基础**：当前 Actor（`CommunicationPolicy` + `EntityCentricEncoder`）的全部可学习权重矩阵均已独立于实体数量 $(N_c, N_t, N_o)$（`self_mlp` / `target_attn` / `obstacle_attn` / `teammate_attn` / `fusion` / `gru` / `gat` / `scheduler` / `message_aggregator` / 双输出头均只绑定单实体特征维度），原则上只需按目标场景的 `entity_layout` 重建模型并 `load_state_dict(ckpt['policy'])` 即可零参数丢弃加载。
- **待改动的未执行方法（三项）**：
  1. **消除 `preserved[:, 0:4]` OOD 数值陷阱（已于 2026-12-18 落地）**：[model.py](file:///c:/XIA_SIR/研二资料/matev2/mate/algorithms/model.py) 已将 `self_mlp` 输入裁去 `preserved[:, 0:4]`（仅保留仓库坐标等物理空间特征，而 `is_self` 屏蔽仍继续外部使用），可通过单测验证 `obs[..., 0:3]` 不变性。
  2. **放开推理/回放脚本的 `obs_dim` 静态绑定**：将评估、回放脚本中由 `ckpt['arguments']` 决定的实体数校验改为按目标环境 `(N_c', N_t', N_o')` 实例化 `CommunicationPolicy` 再加载权重。
  3. **跨规模继续微调时重建 `CentralizedCritic.state_encoder`**：Actor 可零样本直接迁移评估；若需在新规模下继续跑 PPO 微调，因 `V_task` 的全局 `state_encoder` 第一层输入维度随 `state_dim(N_c, N_t, N_o)` 变化，须重建并重新热身 Critic 的 `state_encoder`（`V_cost` 若保留局部实体结构则可衔接或轻量微调）。
---

## 11. 进阶非学习强基线与同底座通信 MARL 扩展基线（2026-12-21 讨论，暂不复现）

### 11.1 当初的问题

当前对照体系中，5×5 纯观测启发式因缺少短时记忆与跨机去重分工（多机扎堆盯同一目标且无效覆盖已完成目标）导致 `net` 偏低（`~732–742`），而 `OMNISCIENT_ORACLE` 依赖全局真值与连续动作，更适合作为物理上界（Upper Bound）而非同等条件竞争基线。需明确后续论文横向对比所需的同等条件强基线清单。

### 11.2 候选方案

1. **进阶非学习强基线（严格同局部观测 + 同 5×5 离散动作）**：
   - **短时记忆 + 局部去重拍卖 + APF（Tracklet + Local Auction / CBBA + APF）**：单机维护 10–15 步恒速外推轨迹记忆表，机间仅交换可见未完成目标列表做贪心去重分配（跳过已完成目标），动作映射回 5×5 离散网格并叠加 APF 避障；
   - **离散前瞻 MPC（1–2 步 Lookahead）**：在 $25+25$ 解耦离散动作上做短步运动学前向推演，最大化局部预期跟踪增益减避障势能。
2. **同底座通信 MARL 基线（共享 `EntityCentricEncoder` + `CentralizedCritic` + `PID-Lagrangian`，仅替换通信模块）**：
   - **IPPO**（无通信 + 去中心化局部 Critic，对齐 `paper.pdf` 基线 1）；
   - **MAPPO-NoComm（`zero`）**（剥离 CTDE 与在线通信贡献）；
   - **CommNet**（全连接均值广播，对齐 `paper.pdf` 基线 2）；
   - **IC3Net**（单机二值门控广播，只学何时发）与 **TarMAC**（全连接软注意力，无硬剪枝）；
   - **k-NN / Distance Graph**（按物理距离连最近 $k$ 机，对齐到与 `learned` 相同图密度，验证语义动态建图优于几何邻近建图）；
   - **Branching-QMIX**（双 25 维分支 Q 头，可选值分解对照）。

### 11.3 为什么当时不做

当前首要矛盾是先打通本方法自身的 `succ_rate` 瓶颈（`v4-harvest-r1` 在 32/64 局上 `succ = 0.543–0.552`，距 `OMNISCIENT_ORACLE` `0.756–0.765` 仍有明显提升空间），此时并行复现大量外部基线会分散算力与研发重心。

### 11.4 什么条件下重启

- 主方法在新物理下完成表征/Critic/训练长度升级并锁定最终 Stage 1 底座后，进入论文 Stage 2 横向主表搭建阶段时，按需逐项启用上述基线。

---

## 12. 事件触发脉冲通信与解耦门控消息记忆（Pulse-and-Hold Memory）（2026-12-23 讨论，暂缓实施）

### 12.1 当初的问题

在审视观测端是否应保留全局累计进度 $\Psi / \Psi_m$ 时，提出一种贴近真实去中心化无人机集群的交接机制：无人机 A 在丢失异常目标（或交汇分工）的关键瞬间触发 1 帧脉冲广播，由邻近队友记住并在后续多步内完成拦截接力。

核对当前网络结构（`mate/algorithms/model.py` L694–709）发现，现有数据流为 `encoded -> GRU -> h_i(t)`，聚合邻居得到瞬时消息 `x_i(t)` 后直接拼接 `[h_i(t), x_i(t)]` 输入决策头——接收方**无跨步保存队友消息的记忆机制**。若某条通信边仅开 1 帧、下一帧即断开，`x_B(t+1)` 会立刻归零，导致低通信预算下无法实现“发 1 帧脉冲 → 断边持续执行 10–15 步”的稀疏交接。

### 12.2 为什么否决“直接把 `x_i(t-1)` 回流进 `self.gru`”

直接将 `self.gru` 输入改为 `[encoded_t, x_i(t-1)]` 存在 3 个隐藏硬伤：

1. **速度与梯度二选一的死结**：现有 `evaluate_actions_sequence` 依靠 `self.gru` 单次融合 cuDNN kernel 跑完 600 步，再将 `steps * batch` 展平并行计算 `gat -> scheduler -> message_aggregator`。若让 `h(t)` 依赖 `x(t-1)`：
   - 严格展开 600 步串行 BPTT 会使训练慢 `5×–15×`，且跨全队 600 步耦合反传极易梯度爆炸；
   - 若将缓存的 `prev_message`（detached）当静态输入喂给 `GRU`，则 $t \sim t+15$ 步靠记住信息获得的收割优势梯度完全无法反传回 $t-1$ 步的 `GraphScheduler` 与 `message_aggregator`，发信方根本学不会“为了未来交接而在当前帧开边”。
2. **破坏 `h_i` 单机纯粹性与信息回声室**：`model.py` 刻意设计了 `h_i` 拓扑无关、`x_i` 纯队友信息。将 `x_i(t-1)` 灌入 `h_i(t)` 后，下一帧 `h_i(t)` 会经 `GAT` 广播回原发信方形成 `A → B → A` 回声室；且通信密度变化（如 `--comm-budget` 退火或切 `zero` 图）会直接污染 `h_i` 分布，削弱单机退化鲁棒性。
3. **控制面 vs 数据面的审稿界定提醒**：现有 `GraphScheduler` 依赖前置全连接 `FullGraphAttention`（G2ANet 原设计）给边打分。后续在论文中阐述“事件触发脉冲通信”时，需明确界定 `--comm-budget` 约束的是**数据面高维特征消息传递**（`MaskedSelfAttention` 的有效边），而非宣称控制面零元数据断网（若后续追求彻底去中心化控制面，再考虑将打分器改为纯局部相对几何门控）。

### 12.3 候选方案

#### 方案 A（推荐主升级）：接收端解耦门控消息记忆（Pulse-and-Hold Memory）

保持原有 `obs → GRU → h_i → GAT → Scheduler → x_i` **100% 一次性并行计算不变**，在接收端新增一条与 `h_i` 完全解耦的一阶线性消息暂存支路 `mem_i(t)`（维度同 `x_i`）：

1. **入边脉冲指示**：记接收方 $i$ 在第 $t$ 步是否收到至少一条邻居边：
   $$u_i(t) = \operatorname{clamp}\!\left(\sum_{j \neq i} g_{ij}(t),\, 0,\, 1\right)$$
2. **脉冲写入与缓释保持**：
   $$\alpha_i(t) = u_i(t) \cdot \sigma\!\left(W_z [h_i(t), x_i(t)] + b_z\right), \qquad \gamma_i = \sigma(w_\gamma) \in (0, 1)$$
   $$\text{mem}_i(t) = (1 - \alpha_i(t)) \cdot \left(\gamma_i \odot \text{mem}_i(t-1)\right) \cdot (1 - \text{reset}_t) + \alpha_i(t) \cdot x_i(t)$$
   - 收到脉冲边时（$u_i = 1$）：按门控 $\alpha_i(t)$ 将新消息 $x_i(t)$ 写入/刷新到 `mem_i(t)`；
   - 断边静默时（$u_i = 0$）：$\alpha_i(t) = 0$，记忆按 $\gamma_i$ 缓释保持（$\gamma \approx 0.90$ 时 1 帧脉冲自然覆盖 ~10–15 步交接窗口）。
3. **决策头输入**：以 `[h_i(t), mem_i(t)]` 替代 `[h_i(t), x_i(t)]`。

**核心优势与实现细节**：
- **零破坏 cuDNN 并行**：主干完全并行，最后仅对已算好的 `x_i(1..T)` 做极轻量的逐元素一阶线性递推（毫秒级，必要时可用 $O(\log T)$ 并行前缀扫描消除 Python 循环）。
- **跨步信用梯度完整打通**：$t+k$ 步靠记住信息完成的收割优势，梯度沿 $\gamma^k$ 直接反传回 $t$ 步的 `g_ij(t)` 与 `x_i(t)`（当 $\ge 2$ 条入边同时打开、`u_i` 饱和时，`x_i(t)` 仍对每条开启的边保留直接梯度；单边稀疏脉冲态下两条链路均畅通）。
- **零回声室 + 严格兼容 `zero` 图**：`h_i` 始终只记录自机历史；`--graph-mode zero` 时 `mem_i(t) ≡ 0`，退化行为与原模型完全一致。
- **初始化与边界防坑**：必须乘 `(1 - reset_t)` 在回合边界清零记忆；建议将 $w_\gamma$ 偏置初始化为 `+2.2`（初始 $\gamma \approx 0.90$）、$b_z$ 初始化为 `+1.0`（初期乐于写入新消息），避免默认 0 初始化导致 1 步衰减过半。
- **论文可视化价值**：可绘制双轨图——上轨为稀疏 `g_ij(t)` 脉冲尖峰，下轨为 `||mem_i(t)||` 的“充电 → 缓释衰减”锯齿曲线，配合交接回放直观展示事件触发机制。

#### 方案 B（仅作工程对照，不作主方法）：显式丢锁广播协议

在环境中硬编码“丢锁瞬间广播 `(lost_pos, vel_dir, tracked_steps)`”并作为 `handoff_token` 喂入 `EntityCentricEncoder`。虽易于学习且不依赖观测端 $\Psi/\Psi_m$，但会直接架空 `GraphScheduler` 与 `GATv2` 的核心可学习通信贡献，仅保留为可选的强先验工程对照。

### 12.4 正交配套升级（与方案 A 互补、可独立或叠加启用）：目标世界坐标 + 4-head `MaskedSelfAttention`（已于 2026-12-24 实施并完成 `orth-r1` 验证）

方案 A 解决的是“稀疏断边后的跨步记忆（时间维度）”，而以下两项零手工协议改动解决的是“跨机坐标系对齐与多邻居消息不混叠（空间与聚合维度）”，两者目标不同、完全不互斥，可按需独立启用或直接叠加：

1. **目标归一化世界坐标 `(abs_x, abs_y)`**：在 `EntityCentricEncoder._build_target_tokens()` 中，由本机局部观测直接算出 `(x_i + dx, y_i + dy) / TERRAIN_SIZE` 拼入目标 token（零额外信息量、零目标 ID、保持置换不变性）。各机眼中的同一物理目标天然对齐到共享世界坐标系，显著降低跨机防抢单去重与接力定位的隐式坐标转换负担。
2. **多头 `MaskedSelfAttention`（4-head）**：将当前单头硬掩码注意力升级为 4 头，避免高连边密度下多队友绝对位置线性平均相互抵消，使不同头可自然分工（如分别聚焦抢单冲突的近邻队友与空洞补位/快速散开方向），几乎不增加参数或推理耗时。

### 12.5 为什么当前暂不做

1. **当前首要阻塞项在安全与随机出生主表**：`v5_p0` 已在新物理下打通 `0.816`，现阶段优先在 `MATE-4v8-9-mobile-rand.yaml` 上压低轻擦撞障次数（`hits: 1.24–1.66 → < 0.2`），并跑齐现有架构下的 `learned` vs `zero` vs `full` 与去观测端 $\Psi/\Psi_m$ 基线。
2. **未加稀疏预算前瞬时消息尚未成为瓶颈**：`eval_tracklet_auction_5x5.py` 消融表明当前场景下通信最大收益来自实时去重分工，在开启 `--comm-budget` 强稀疏压缩前无需提前增加架构复杂度。

### 12.6 什么条件下重启

- 进入 `MATE-4v8-9-mobile-rand.yaml` 的 Stage 2/3 **稀疏通信预算实验**（`--comm-budget 0.2–0.35`）后，若观察到低密度下策略因“断边即遗忘队友信息”导致 `succ` 或 `ovl` 显著劣于 `full` 图，则立即启用**方案 A（Pulse-and-Hold Memory）**，并在回放中验证稀疏脉冲与记忆缓释的涌现效果。
- **已于 2026-12-24 完成验证（`orth-r1`）**：`v5-stage1-p0-rand-noprog-orth-r1-1200iter-seed0` 将障碍接触步率压降 `59%`（`ag_obs: 0.0073 → 0.0030`）、单机撞障降 `32%`（`hits: 0.79 → 0.54`）、机间碰撞归零（`uav_ep = 0.000`），并打通跨机空间表征（Linear Probe #3 未见目标世界坐标 `R²: -0.057 → +0.232`, `gain=+0.268`；4-head 两两 L1 `1.291/2.0`, `TV=0.645`，无死头）。但线性动作头瓶颈（`cat(h_i, x_i)` 直连 `nn.Linear(256, 10)`，Linear Probe #5 增益仅 `+0.006`，2 层 MLP Probe #5 升至 `+0.017`）限制了 `ovl` 下降；对应 **Post-Comm 残差非线性融合层**已于 2026-12-28 移入 [Newthoughts.md](file:///c:/XIA_SIR/研二资料/matev2/Newthoughts.md) §7.12 实施验证。

---

## 13. 动态图规划深化与 Stage 2/3 实验规划（2026-12-28 专家复盘与底座冻结后路线）

`orth-mlp-r1`（`v5-stage1-p0-rand-noprog-orth-mlp-r1-1200iter-seed0`）已达成 `succ = 0.753`（`ORIG=1261.1, PBRS80=1935.5`；`best@960` `hits=0.45, cost=1.72, mobile=0.769`），且在零通信预算下自发剪边至 `g = 0.569–0.612` 并在 `best@960` 反超 `full`（`+1.3 pp`）。**Stage 1 底座（`2487b36`）正式冻结**。以下 Stage 2 对照开关已于 2026-12-28 移入 [Newthoughts.md](file:///c:/XIA_SIR/研二资料/matev2/Newthoughts.md) §7.13 实现，16d 轻信标与 §12.3 脉冲记忆仍保留待稀疏预算阶段按需启用：

### 13.1 同底座从零训练对照规范（开关已就绪，首轮启动 `MAPPO-NoComm`）

为严格隔离“图通信机制”的净增益，不混入工程技巧差异，`IPPO`、`MAPPO-NoComm`、`CommNet`、`Full-Graph`、`k-NN` 与 `Random` 必须**完全继承**冻结底座与超参（`MATE-4v8-9-mobile-rand.yaml`、`--hide-obs-progress`、16d 目标世界坐标、`EntityCentricEncoder`、128d `GRU`、4-head `MaskedSelfAttention`、完全一致的 Post-Comm 残差融合层、`4×5` 因子化动作头、`task_local_weight=0.7`、`hit=2.5, clr_end=0.05`、`1200 iter` 与同种子）：

- `IPPO`：`--graph-mode zero --critic-mode local`（无通信 + 去中心化 `V_task(o_i)`）；
- `MAPPO-NoComm`：`--graph-mode zero --critic-mode centralized`（$g_{ij} \equiv 0 \Rightarrow x_i \equiv 0$，仍保留相同 Post-Comm 残差层深度与参数量）；
- `CommNet`：`--graph-mode full --comm-agg mean`（全连接非对角等权 `1/(N-1)` 均值广播）；
- `Full-Graph`：`--graph-mode full --comm-agg attention`（$g_{ij} \equiv 1, i \neq j$，固定全连接 + 4-head 注意力）；
- `k-NN` / `Random`：`--graph-mode knn|random --fixed-graph-density <ρ>`（同密度静态稀疏图 + 4-head 注意力）；
- `Ours (Dynamic Graph)`：可学习 `GraphScheduler` + `--comm-budget`（及后续控制面轻信标版本）。

### 13.2 主线 A：`4v8` 稀疏通信预算 Pareto 曲线

- 因无预算已自发收敛至 `g ≈ 0.57–0.61`，直接开启强稀疏 **`--comm-budget 0.3`**（可选补 `0.5`），配合 `--freeze-graph-iterations 150 --comm-warmup-iterations 150` 先育苗稳定语义再加压剪枝；
- 与已就绪的同密度 **`k-NN (0.3)` / `Random (0.3)`**、`Full-Graph` 及 `MAPPO-NoComm` 共同绘制 `succ / ovl / ag_obs` vs 通信密度 Pareto 曲线，证明动态图能选出“非最近但最关键”的跨区交接与防冲突连边；
- 若低预算（如 `0.3`）断边后暴露跨步遗忘，立即启用 **§12.3 方案 A（Pulse-and-Hold Memory）** 并绘制 `g_ij(t)` 脉冲与 `||mem_i(t)||` 缓释双轨图。

### 13.3 轻信标控制面带宽消融（回应“控制面全连接开销”审稿质疑）

- **核心洞察**：无线链路上的控制面带宽只取决于每机对外广播的信标维度，而不取决于收到信标后的本地计算方式。
- **待测架构**（主线 A 验证动态图优势后单独做消融，不与底座升级混跑）：
  ```text
  h_i (128d)
    ├─ [控制面广播 8/16d] -> b_i = LayerNorm(Linear(128, 16)(h_i))
    │                        -> 本地 FullGraphAttention(16, 64)
    │                        -> GraphScheduler(64, hidden=64) -> g_ij
    └─ [数据面按 g_ij 传输 128d] -> MaskedSelfAttention(128, heads=4) -> x_i
  ```
- **三重收益**：① 对外控制面广播压缩 **8×–16×**、零额外无线开销；② 本地仍保留 `FullGraphAttention` 提供的第三方上下文（优于纯两两 MLP）；③ 保留 `edge_mlp` 非线性逻辑切分能力（相比纯点积更不易欠拟合或饱和）。注意：`b_i` 投影层应走主学习率（或适中独立学习率），避免并入极小 `scheduler_lr=2e-4` 导致欠拟合。

### 13.4 主线 B：大编队去噪扩展（`8v16`）

- [MATE-8v16-9-mobile-rand.yaml](file:///c:/XIA_SIR/研二资料/matev2/mate/assets/MATE-8v16-9-mobile-rand.yaml) **已创建**（并通过 `4v8 → 8v16` 零样本权重兼容单测）；待 Stage 2 `Full-Graph` / `budget=0.3` 训完后，直接对 `4v8` 最优权重做**零样本跨规模迁移评测**（低成本检验大编队下 `Full-Graph` 是否出现注意力稀释与噪声拖累），再决定是否用 `--init-weights` 微调或从零训练。
- **进展更新（2026-12-28，`S0 MAPPO-NoComm` 实测与 `S6` 切换）**：在原 `S0`（`4v8-rand, R=650, s=400`）上，`MAPPO-NoComm`（`rezw828q`）达成 `succ=0.738, ORIG=1222.4, hits=0.20, KL>0.06=0/1200`（`orth-mlp-r1` 为 `0.753, ORIG=1261.1, hits=0.45–0.79, KL>0.06=549/1200`），且 `8v16 R=650` 零样本过度饱和（`nocomm=0.857`）。经 `S0–S8` 零训练灵敏度摸底证实 `400 px` 防撞雷达与 `R=650` + 中心刷怪给了 `NoComm` 过大隐形捷径，**Stage 2 六配置同底座主表正式切换至 `S6`（[MATE-4v8-9-mobile-hard.yaml](file:///c:/XIA_SIR/研二资料/matev2/mate/assets/MATE-4v8-9-mobile-hard.yaml)：`4v8, R=450, s=180, 基地起飞 [-250,250]², 全图刷目标 [-750,750]²`，统一 `LR 7e-4 → 1.5e-4`）**，`S8`（`8v16, R=360, s=180`）留作后续大编队压轴战场。

---

## 14. 通信表征扩充与优化稳定性储备（2026-12-28 宏观讨论，2026-12-29 分步实施）

`S0` 与 `S6` 的诊断（`S6 Full-Graph` `x_i` 编码未见目标世界坐标 `R²=+0.314` 却被 `||z-h||=34.29` 淹没至 `+0.063`，`freeze=30` 引爆 `KL>0.06=151/1200` 与双象限塌缩）表明，**必须先疏通通信表征与融合管道、打穿 `S6` `Full-Graph` 相对 `NoComm (0.549)` 的净增益，再以无预算动态图（`freeze=150–200`）自发涌现双峰稀疏图**。

- **已于 2026-12-29 Step 1 落地并验收通过（移入 [Newthoughts.md](file:///c:/XIA_SIR/研二资料/matev2/Newthoughts.md) §7.15）**：
  1. **空间维度：边条件相对位姿注意力**（5 维 $e_{ij} = [\Delta x_{ij}, \Delta y_{ij}, d_{ij}, u_{x,ij}, u_{y,ij}]$ 注入 `MaskedSelfAttention` Key/Value，断边 $g_{ij}=0$ 前硬掩码清零，并同步接入 `GraphScheduler`）。
  2. **优化维度：同构单机残差 + `LN` 对齐 ReZero 门控融合**（`NoComm` 与 `Full` 共享 `h_base = LN(h + f_self(LN(h)))`，通信支路 `delta_comm = LN(f_comm([LN_h(h), LN_x(x)]))` 由可学习门控 `alpha` 初始化 `0.1` 与 `has_msg_i` 接入，避免 `||z-h||` 膨胀淹没 `x_i`）。
  - **Step 1 同构双跑结果（`S6`, `64 局, seed=200000`）**：`Full-v6` (`9kwclu4y`) `best@1150 ORIG=1160.9, succ=0.656` / `latest@1200 succ=0.661, ovl=3.7%`（达 `ORACLE_V2 1187.3` 的 **`97.8%`**）vs `NoComm-v6` (`r4iwgq39`) `best@1170 ORIG=955.2, succ=0.560` / `latest@1200 succ=0.552`，同构净增益 **`+9.6 ~ +10.9 pp / +205.7 ~ +216.7 ORIG`**；`Full-v6` 推理断网暴跌 `-18.8 pp / -400.2 ORIG`，高分通过验收。
- **已于 2026-12-29 Step 2 落地并完成三连发（移入 [Newthoughts.md](file:///c:/XIA_SIR/研二资料/matev2/Newthoughts.md) §7.16–§7.17）**：
  3. **时间维度：接收端解耦门控脉冲记忆（§12.3 方案 A，Pulse-and-Hold Memory）**：`Full-v6-mem latest@1200`（`ofyoffo2`）刷新 `S6` 最高纪录 **`ORIG=1185.2`（`ORACLE_V2 1187.3` 的 `99.82%`）**、**`succ=0.674`**、`cost=2.70`、`hits=0.14`、`2.2%` 随机脉冲仍胜 `zero` `+7.8 pp`。针对动态图暴露的两大梯度根因（`Ours-v6-mem` $O(g^2)$ 死锁塌缩 + `Ours-v6` `comm_x_norm` 欧拉齐次零和抵消），已于 2026-12-30 落地 **`v6.1` 修复**（`u_decay = has_msg.detach() * write_gate`, `write_gate * message` + `SoftRMSNorm(c=1.0)`）并启动 Option 1 双连发验真。
- **下一步大编队扩展里程碑**：在 `v6.1` `S6` 闭环完成后，落地 **`S8`（`8v16, R=360, s=180`）**（7 邻居 > 4 头，56 条有向边）验证稀疏动态图对 `Full-Graph` 的去噪反超。
- **仅作通用储备（`S6` 暂无需启用）**：
  4. **零人工语义辅助后手：CTDE 价值对齐辅助头**：因纯 RL 在 `S6 Full-v6-mem` 上已达 `0.674`（`99.82%` Oracle `ORIG`），未触发“表征–策略死锁”；保留为其他强局部观测任务（如 `S8 8v16`）的通用储备。
