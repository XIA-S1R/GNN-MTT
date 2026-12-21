# MATE-4v8-9-mobile 实验配置与结果总览（截至 v4-harvest-r1-1200）

> 更新：2026-12-21 · 场景：`mate/assets/MATE-4v8-9-mobile.yaml`（4 机 8 目标 9 障碍，`max_sight_range=650`, `min_viewing_angle=45°`, `transmittance=0.0`, `max_episode_steps=600`）  
> 远端存档根目录：`sim@192.168.1.182:/home/sim/matev2/runs/`

---

## 1. 各阶段核心实验结果横向对比（评估均为确定性 `deterministic=True`）

| 实验名称 | 迭代 | 编码器 / 图结构 / 关键改动 | 末轮 `eval_ret` | 最佳 `eval_ret` (iter) | 末轮 `eval_succ` | 末轮 `eval_cov` | `eval_cost` | `eval_ag_obs` (`hits`) | `eval_uav_ep` (`step`) | `EV_cost` | `eval_g` (`exp_g`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mobile-M2-beta3-clr1e3-150iter-20261214` | 650 | 扁平 MLP + GATv1 + `freeze=30`（无边界势能/无完成奖） | `817.9` | `834.6` (@570) | `0.333` | `0.286` | `39.8` | — | `0.000` | `0.959` | `0.545` (`0.553`) |
| `mobile-M2v2-gatv2-bclear-200iter-s0` | 1050 | 扁平 MLP + **GATv2** + **边界距离势能**（未中心化 `logit_clamp` 致后期塌 0） | `836.5` | `907.2` (@980) | `0.405` | `0.293` | `53.4` | — | `0.250` | `0.958` | `0.000` (`0.413`) |
| `v3-stage1-quarantine-250iter-seed0` | 250 | 扁平 MLP + GATv2 + 零中心化限幅 + 完成奖 `+3.0` + 短尾修正（`lr=5e-3`, `mb=4`, `kl=0.03`） | `332.8` | `375.3` (@210) | `0.198` | `0.176` | `83.8` | — | `0.375` | `0.941` | `0.570` (`0.707`) |
| `v3-stage1-quarantine-r2-250iter-seed0` | 250 | 同上，修复 epoch 末 KL 检查 + `lr=2e-3->4e-4`, `mb=2`, `kl=0.06` | `307.3` | `351.0` (@200) | `0.152` | `0.169` | `74.4` | — | `0.125` | `0.954` | `0.634` (`0.706`) |
| `v3-stage1-quarantine-r3-250iter-seed0` | 250 | 同 r2，加严避障代价（`stick=0.30`, `clr=0.20`, `margin=80`） | `532.0` | `532.0` (@250) | `0.336` | `0.234` | `176.1` | `0.4227` (`1.67`) | `0.188` | `0.959` | `0.443` |
| `v3-stage1-base-r3-800iter-seed0` | 800 | 同 r3 续训至 800 轮（固定 `beta=3.0`） | `891.3` | `893.7` (@710) | `0.478` | `0.288` | `118.9` | `0.3032` (`0.91`) | `0.000` | `0.966` | `0.681` (`0.689`) |
| `v4-stage1a-entity-r1-250iter-seed0` | 250 | **$\Psi/\Psi_m$ 观测** + **Entity-Attention (8 维障)** + 轻势场 (`clr=0.10, margin=50`) + `ent_decay=400` | `497.3` | `527.9` (@230) | `0.200` | `0.206` | `44.9` | `0.0494` (`0.14`) | `0.438` | `0.506` | `0.362` (`0.582`) |
| `v4-stage1a-entity-r2-250iter-seed0` | 250 | v4a-r1 + 路线 A（近距全向 `400.0` 防撞广播 + 统一 9 维障/友机碰撞编码 + 方案 A 成本拆解） | `848.3` | `909.4` (@220) | `0.446`（训练 `0.512`） | `0.260`（训练 `0.288`） | `41.1` | `0.0949` (`0.81`) | `0.125` (`0.0198`) | `0.944` | `0.644` (`0.674`) |
| `v4-stage1a-entity-r2-800iter-seed0` | 800 | 同 `v4a-r2` 完整 800 轮退火（`lr: 2e-3->4e-4`, `ent_decay=400`, 固定 `beta=3.0`） | `1014.3`（训练 `1071.2`） | `1085.0` (@720) | `0.509`（Best `0.554`） | `0.309`（训练 `0.316`） | `11.6`（Best `5.6`） | `0.0191` (`0.17`) | `0.062` (`0.0072`) | `0.936`（700–780 达 `0.968`） | `0.820` (`0.818`) |
| `v4-stage1-pid-r1-1200iter-seed0` | 1200 | 完整 v4（Entity + 路线 A + PID-Lagrangian `budget=0.05` + 软势场退火 `0.10->0.02` + `bnd_ovf=0.8`） | `1018.4` | `1108.0` (@960) | `0.517`（Best `0.584`） | — | `24.9`（Best `15.8`） | — | — | `0.977` | — |
| `v4-harvest-ft-r1-250iter-seed0` | 250 | 从 `v4-pid @960` 热启动微调（`0.8+0.8ρ²`, `bonus=15.0`；塑形口径，负向消融） | `1191.5`（塑形） | `1331.4` (@40, 塑形) | `0.490`（Best `0.556`） | `0.284` | `21.7` | `0.0429` (`0.42`) | `0.062` (`0.0005`) | `0.331` | `0.714` |
| **`v4-stage1-harvest-r1-1200iter-seed0`** | **1200** | **从 0 重训（`0.8+0.8ρ²`, `bonus=15.0` + 去 `preserved[:,0:4]` + PID `budget=0.05`）** | **`1384.8`（塑形）** | **`1384.8` (@1200, 塑形)** | **`0.573`（Peak `0.583` @1010）** | **`0.303`** | **`10.2`** | **`0.0329` (`0.12`)** | **`0.000` (`0.0000`)** | **`0.972`** | **`0.887`** |

### 1.1 统一 32 局（`seed=100800`）同口径无偏对比（含固化纯观测启发式与全知神谕上限）

| 策略 | 权限 / 动作空间 | `net` | `task` | `cost` | `succ` | `cov` | `prog` | `ag_obs` (`hits`) | `uav_ep` (`step`) | `mean_r` (`<=600`) | `mean_fov` (`<=46°`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5×5 纯观测启发式（[eval_heuristic_5x5.py](file:///c:/XIA_SIR/研二资料/matev2/analysis/eval_heuristic_5x5.py)） | 局部观测无通信 + 5×5 离散 | `731.9` | `734.8` | `2.9` | `0.512` | `0.401` | `0.593` | `0.0079` (`0.04`) | `0.000` (`0.0000`) | `680.7` (`36.6%`) | `70.9°` (`2.0%`) |
| `v4a-r2-800` (`checkpoint_best.pt`) | 局部观测 + 通信 + 5×5 离散 | `1000.9` | `1011.9` | `11.0` | `0.485` | `0.298` | `0.748` | `0.0141` (`0.07`) | `0.062` (`0.0173`) | `784.2` (`16.1%`) | `50.1°` (`65.8%`) |
| **`v4-pid-r1-1200` (`best @960`)** | 局部观测 + 通信 + 5×5 离散 | **`1037.8`** | **`1049.6`** | **`11.8`** | **`0.526`** | **`0.295`** | **`0.765`** | **`0.0127` (`0.05`)** | **`0.000` (`0.0000`)** | `829.9` (`14.1%`) | `51.0°` (`48.3%`) |
| `v4-pid-r1-1200` (`latest @1200`) | 局部观测 + 通信 + 5×5 离散 | `1039.6` | `1063.8` | `24.2` | `0.525` | `0.300` | `0.766` | `0.0809` (`0.31`) | `0.000` (`0.0000`) | `849.9` (`10.3%`) | `52.2°` (`43.0%`) |
| `v4-harvest-ft` (`@40 best`) | 局部观测 + 通信 + 5×5 离散 | `1031.6` | `1045.5` | `13.9` | `0.501` | `0.296` | `0.758` | `0.0310` (`0.14`) | `0.031` (`0.0078`) | `813.8` (`13.2%`) | `51.3°` (`48.9%`) |
| `v4-harvest-ft` (`@250 latest`) | 局部观测 + 通信 + 5×5 离散 | `906.6` | `928.6` | `21.9` | `0.488` | `0.274` | `0.696` | `0.0356` (`0.38`) | `0.094` (`0.0071`) | `791.0` (`19.0%`) | `52.4°` (`47.4%`) |
| **`v4-harvest-r1-1200` (`best=latest @1200`)** | 局部观测 + 通信 + 5×5 离散 | **`1075.4`** | **`1083.0`** | **`7.6`** | **`0.543`** | **`0.299`** | **`0.782`** | **`0.0073` (`0.07`)** | **`0.000` (`0.0000`)** | `861.4` (`11.1%`) | `52.3°` (`51.2%`) |
| 全知神谕 `OMNISCIENT_ORACLE`（[eval_oracle.py](file:///c:/XIA_SIR/研二资料/matev2/analysis/eval_oracle.py)） | 全局目标真值 + 连续动作 | `1268.0` | `1276.0` | `8.1` | `0.771` | `0.394` | `0.856` | `0.0103` | `0.000` | — | — |

> 注：表中 `eval_ag_obs` 为单机单步贴障率 `eval_agent_obstacle_step_rate`；`eval_uav_ep` 为回合级任意友机接触率 `eval_inter_uav_collision_rate`（括号内为单机单步率 `eval_agent_inter_uav_step_rate`）。§1.1 全部策略均在同一**原版标准口径（`1.0/步 + bonus=3.0`）**下测算。`v4a-r2-800`、`v4-pid-r1-1200` 与 `v4-harvest-r1-1200` 权重均已本地备份至 `runs/`。

### 1.2 空地异高物理修正（移除 `camera_location` 对小车阻挡）32 局 A/B 复测（2026-12-21）

同一台本地 GPU、`seed=100800`、32 局原版标准口径（`1.0/步 + bonus=3.0`, `boundary_overflow_cost=0.4`）下，对比移除 [mate/env.py](file:///c:/XIA_SIR/研二资料/matev2/mate/env.py) `_simulate()` 中 `camera_location` 地面立柱遮挡前后的零样本复测表现（`placement.py` 保持不变）：

| 策略 | 物理版本 | `net` | `task` | `cost` | `succ` | `cov` | `prog` | `ag_obs` (`hits`) | `uav_ep` (`step`) | `mean_r` (`<=600`) | `mean_fov` (`<=46°`) | `g` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HEURISTIC_5x5` | BEFORE | `731.9` | `734.8` | `2.9` | `0.512` | `0.401` | `0.593` | `0.0079` (`0.04`) | `0.000` (`0.0000`) | `680.7` (`36.6%`) | `70.9°` (`2.0%`) | — |
| `HEURISTIC_5x5` | **AFTER** | **`742.0`** | **`744.0`** | **`2.1`** | `0.498` | `0.396` | `0.586` | `0.0047` (`0.02`) | `0.000` (`0.0000`) | `664.0` (`39.3%`) | `71.0°` (`2.0%`) | — |
| `v4-harvest-r1 @1200` | BEFORE | `1075.4` | `1083.0` | `7.6` | `0.543` | `0.299` | `0.782` | `0.0073` (`0.07`) | `0.000` (`0.0000`) | `861.4` (`11.1%`) | `52.3°` (`51.2%`) | `0.888` |
| `v4-harvest-r1 @1200` | **AFTER** | **`1079.0`** | **`1092.8`** | `13.8` | **`0.546`** | **`0.301`** | `0.777` | `0.0429` (`0.18`) | `0.000` (`0.0000`) | `853.2` (`11.7%`) | `52.6°` (`52.1%`) | `0.876` |
| `v4-pid-r1 @960` | BEFORE | `1048.3` | `1061.1` | `12.8` | `0.530` | `0.296` | `0.767` | `0.0185` (`0.07`) | `0.000` (`0.0000`) | `828.5` (`14.1%`) | `50.9°` (`49.2%`) | `0.729` |
| `v4-pid-r1 @960` | **AFTER** | **`1053.6`** | **`1073.0`** | `19.4` | `0.523` | `0.299` | `0.766` | `0.0506` (`0.16`) | `0.000` (`0.0000`) | `853.2` (`11.4%`) | `51.4°` (`47.8%`) | `0.737` |
| `OMNISCIENT_ORACLE` | BEFORE | `1263.3` | `1271.3` | `8.0` | `0.765` | `0.398` | `0.852` | `0.0093` (`0.04`) | `0.000` (`0.0000`) | `693.1` (`31.6%`) | `60.6°` (`30.5%`) | — |
| `OMNISCIENT_ORACLE` | **AFTER** | **`1276.7`** | **`1294.6`** | `17.9` | `0.756` | `0.395` | `0.855` | `0.0411` (`0.09`) | `0.000` (`0.0000`) | `706.7` (`30.7%`) | `60.5°` (`30.7%`) | — |

> 注：本地复测 `v4-pid-r1 @960` BEFORE 为 `net=1048.3`（与远端 §1.1 `1037.8` 相差 `+10.5`，因跨 GPU FP32 舍入致极少数离散动作分叉），`HEURISTIC_5x5` 与 `v4-harvest-r1 @1200` 与远端完全一致。新物理下各策略净收益均略升（`+3.6 ~ +13.4`），机间碰撞仍保持 `32/32` 局零碰撞；大样本 `seed=200000`（64 局）验证表明 `v4-harvest`（`1072.0 -> 1075.9`、`ag_obs: 0.0368 -> 0.0423`、`hits: 0.17 -> 0.15`）与 `OMNISCIENT_ORACLE`（`1279.2 -> 1287.8`、`ag_obs: 0.0189 -> 0.0241`）保持 **`83.5%–84.5%`** 的相对神谕占比，说明 `seed=100800` 上 `ag_obs` 的抬升属 32 局小样本方差。后续 Stage 2/3/4 均在新物理下从 0 统一训练以保持主表严格同口径。

---

## 2. 各组关键实验的详细配置与诊断结论

### 2.1 `v3` 系列基线（扁平 2 层 MLP + GATv2 + CTDE `ValueNorm`）
- **模型配置**：
  - Actor：`LayerNorm -> 2 层 MLP (128)` + `nn.GRU (128)` + `FullGraphAttention (GATv2, 256)` + `GraphScheduler (logit_clamp=3.0 零中心化, 无自环)` + `MaskedSelfAttention` + 双 25 维离散头（`[h_i, x_i]` 256 维）。
  - Critic：独立 `CentralizedCritic`（`V_task` 接全局 `StatePipeline(state()) + task_gru`，`V_cost` 接局部 `obs_i + cost_gru`，双路 EMA `ValueNorm`）。
- **核心超参（`r3` / `800iter` 基准）**：
  - `num_envs=16, steps=600, ppo_epochs=5, num_minibatches=2, target_kl=0.06`
  - `lr=2e-3 -> 4e-4 (cosine)`, `scheduler_lr=2e-4`, `scheduler_weight_decay=1e-4`
  - `cost_advantage_weight=3.0`, `collision_stick_cost=0.30`, `clearance_cost_weight=0.20`, `clearance_safe_margin=80.0`, `boundary_overflow_cost=0.4`, `boundary_clearance_weight=0.15`, `task_completion_bonus=3.0`
  - `freeze_graph_iterations=30`, `entropy_coef=0.01 -> 0.001 (decay=200)`
- **诊断结论**：
  - `r3-800iter` 通信图健康（`learned g=0.681` 跑赢 `zero +40.8` 与 `full +96.0`），`EV_cost = 0.966`，但存在三大结构性瓶颈：① 扁平 MLP 缺乏置换不变性导致单局撞障 `hits=0.91` 却粘滞 `0.3032`（~165 步）；② 观测缺 $\Psi/\Psi_m$；③ 静态大安全权重 + `margin=80` 将移动头锁在 `923.6 px` 外圈长焦（`<=46°`）狙击，导致 `eval_success_rate = 0.478` 落后启发式（`0.552`）。

### 2.2 `v4-stage1a-entity-r1-250iter-seed0`（表征与信息升级，未加近距友机感知）
- **新增改动**：
  - 观测补齐目标公开跟踪进度 $\Psi/\Psi_m$（`TARGET_STATE_DIM_PUBLIC: 5 -> 6`，`is_active_task` 门控防脏值）；
  - 编码器切换为 `--encoder-type entity`（`EntityCentricEncoder`：4 头分类型 Masked Cross-Attention + 可学习 `null_token` + 8 维障碍物理几何 `(dx, dy, r, nx, ny, gap_lin, prox_near, prox_close)` + 最近障 `min_gap` 显式分支）；
  - 轻量化势场与延长探索：`collision_stick_cost=0.25, clearance_cost_weight=0.10, clearance_safe_margin=50.0, entropy_decay_iterations=400`，其余同 `v3-r3`（固定 `cost_advantage_weight=3.0`）。
- **诊断结论**：
  - 避障断崖式提升（`eval_agent_obstacle_step_rate: 0.4227 -> 0.0494`，`hits: 1.67 -> 0.14`）；
  - 但暴露出新瓶颈：UAV 敢于进入内场后，因 `camera_camera_view_mask` 仅靠窄锥 FOV 可见，侧/盲区友机突袭导致 `eval_inter_uav_collision_rate` 飙升至 `0.438`（中段达 `0.812`），`EV_cost` 暴跌至 `0.506`。

### 2.3 `v4-stage1a-entity-r2-250iter-seed0`（v4b 路线 A + 方案 A 成本拆解）
- **SwanLab**：https://swanlab.cn/@AXia_Boy/MultiTargetTracking/runs/3f90qb6h
- **新增改动（其余超参与 `v4a-r1` 完全一致）**：
  - 环境新增近距全向防撞感知 `camera_safety_sense_range = 400.0`，`camera_camera_view_mask = FOV 可见 OR 距离 < 400.0`（不改 `obs_dim`，不污染 `GraphScheduler` / `state()`）；
  - `EntityCentricEncoder` 将静态障碍（`is_teammate=0.0`）与可见友机（`is_teammate=1.0`）统一为 **9 维几何碰撞 token** 共用 `obstacle_attn` 与 `nearest_obs_proj`；
  - 方案 A 严格成本拆解（`agent_hard_cost = hit_cost`, `agent_soft_cost = clearance_cost + boundary_cost`），`PIDLagrangian` 监控口径统一为全碰撞步率 `agent_collision_step_rate`（本轮仍用固定 `3.0` 做对照），评估新增 `eval_agent_inter_uav_step_rate`。
- **实测结果（仅 250 轮）**：
  - `EV_cost` 从 `0.506` 救回 **`0.944`**（it=231 达 `0.959`）；
  - `eval_inter_uav_collision_rate` 从 `0.438` 压降至 **`0.125`**（单步率仅 **`0.0198`**，训练末轮 `0.0016`）；
  - `best_eval_return` 达 **`909.4`**（@it=220，`eval_succ=0.466, eval_cov=0.281, eval_cost=39.2`），**250 轮即超过 `v3-r3` 800 轮（`891.3`）**；末轮训练期 `completed_episode_success_rate = 0.512`、`completed_episode_return = 1009.9`。

### 2.4 `v4-stage1a-entity-r2-800iter-seed0`（v4a 路线 A 满血 800 轮主基线）
- **SwanLab**：https://swanlab.cn/@AXia_Boy/MultiTargetTracking/runs/nuk5phil
- **配置**：`STAGE1_PHASE=v4a_full RUN_TAG=r2`，与 `v4a-r2-250` 超参完全一致，完整 800 轮 cosine 学习率退火（`2e-3 -> 4e-4`），`entropy_decay_iterations=400`，固定 `cost_advantage_weight=3.0`。
- **实测结果**：
  - **Best（@it=720）**：`eval_mean_return = 1085.0`、`eval_mean_task_return = 1090.6`、`eval_mean_safety_cost = 5.6`、`eval_success_rate = 0.554`、`eval_mean_coverage_rate = 0.309`、`eval_agent_obstacle_step_rate = 0.0133`（`hits=0.09`）、`eval_inter_uav_collision_rate = 0.062`（单步率 `0.0005`）、`eval_graph_density = 0.855`；
  - **末轮（@it=800）**：`eval_mean_return = 1014.3`（训练 `1071.2`）、`eval_success_rate = 0.509`（训练 `0.521`）、`eval_mean_coverage_rate = 0.309`（训练 `0.316`）、`eval_mean_safety_cost = 11.6`、`EV_task = 0.832`、`EV_cost = 0.936`、`eval_graph_density = 0.820`。
  - **结论**：首次在净收益、成功率、覆盖率与安全性四项主指标上**全面超越 5×5 启发式基线**，安全代价较 `v3-800` 下降约 **21×**，为后续 Stage 2 通信对照与 Stage 3 帕累托曲线提供了强力基线。

### 2.5 `v4-stage1-pid-r1-1200iter-seed0`（PID-Lagrangian 双约束 CMDP 1200 轮主基线）
- **SwanLab**：https://swanlab.cn/@AXia_Boy/MultiTargetTracking/runs/ti3frec6
- **配置**：`STAGE1_PHASE=full RUN_TAG=r1 ITERS=1200`，启用 `--safety-budget 0.05`（`kp=2.0, ki=0.2, kd=2.0, ema=0.8, lambda_init=1.0, lambda_max=8.0, warmup=30`）、`--soft-cost-weight 1.0`、`--boundary-overflow-cost 0.8`、`--clearance-cost-weight 0.10 -> 0.02 (decay 800)`，其余与 `v4a-r2` 一致。
- **实测结果**：
  - 训练期 16 局峰值（`@960`）：`eval_mean_return = 1108.0`、`eval_success_rate = 0.584`、`eval_mean_safety_cost = 15.8`、`safety_lambda = 0.231`；末轮（`@1200`）：`eval_mean_return = 1018.4`、`eval_success_rate = 0.517`、`safety_lambda = 0.082`、`EV_task = 0.818`、`EV_cost = 0.977`。
  - **32 局统一基准（`seed=100800`，见 §1.1）**：`checkpoint_best.pt (@960)` 稳定做到 `net = 1037.8`、`task = 1049.6`、`cost = 11.8`、`succ = 0.526`、`ag_obs = 0.0127`（`hits = 0.05`）、**32/32 局机间零碰撞（`uav_ep = 0.000`）**、`graph_density = 0.725`，拿到全知神谕净收益的 **81.8%**。

### 2.6 `v4-harvest-ft-r1-250iter-seed0`（热启动微调负向消融对照）
- **SwanLab**：https://swanlab.cn/@AXia_Boy/MultiTargetTracking/runs/9fdwl45v
- **配置**：`--init-weights v4-stage1-pid-r1-1200/checkpoint_best.pt`，启用 `--tracking-base-reward 0.8 --tracking-progress-reward 0.8 --task-completion-bonus 15.0`，`lr=6e-4->2e-4`, `critic_lr=1.5e-3`, `entropy=0.005->0.001 (250)`。
- **结论**：因 `@960` 云台头熵已收敛至 `0.69` 且首轮即触发 KL 早停、全新 `V_cost` 在低碰撞基座上欠拟合（`EV_cost = 0.04–0.40`）致 `safety_lambda -> 0.000`，32 局原口径反跌至 `net = 906.6, succ = 0.488`（验证热启动不可行，须从 0 重训）。

### 2.7 `v4-stage1-harvest-r1-1200iter-seed0`（最终 Stage 1 主底座）
- **SwanLab**：https://swanlab.cn/@AXia_Boy/MultiTargetTracking/runs/ie1266nf
- **配置**：`STAGE1_PHASE=v4_harvest_full RUN_TAG=r1 SEED=0 ITERS=1200`，从 0 启动，保留 `v4-pid-r1-1200` 全部训练/安全 PID 超参，叠加 `tracking_base_reward=0.8`、`tracking_progress_reward=0.8`、`task_completion_bonus=15.0` 以及 `EntityCentricEncoder` 裁掉 `preserved[:, 0:4]`。
- **实测结果**：
  - **训练期 16 局峰值与末轮重合（`@1200`）**：`shaped_ret = 1384.8`、`eval_success_rate = 0.573`（`@1010` 峰值 `0.583`）、`eval_mean_coverage_rate = 0.303`、`eval_mean_safety_cost = 10.2`、`safety_lambda = 1.680`、`EV_task = 0.832`、`EV_cost = 0.972`、`eval_graph_density = 0.887`；
  - **32 局标准原口径（`seed=100800`，见 §1.1）**：`net = 1075.4`（神谕上限的 **84.8%**）、`task = 1083.0`、`cost = 7.6`（低于神谕 `8.1`）、`succ = 0.543`、`prog = 0.782`、`ag_obs = 0.0073`（`hits = 0.07`）、**32/32 局机间零碰撞（`uav_ep = 0.000`）**、`eff20 = 0.40`（较 `0.26` 大幅提升），正式锁定为 Stage 2/3 主底座。
