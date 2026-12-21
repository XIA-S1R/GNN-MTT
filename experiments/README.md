# MATEv2 正式实验目录（4 阶段路线图）

> **状态：已整理待审，未经用户批准不得启动任何正式训练！**
> 所有脚本均针对远端 GPU 主机（`sim@192.168.1.182:~/matev2`，RTX 4070 Ti 12GB，`~/venvs/mate_swanlab_20261201/bin/python`），并**强制开启 `--swanlab`**（`project=MultiTargetTracking`，`workspace=AXia_Boy`，`mode=online`）以同步云端实验数据。

---

## 执行规范与硬件约束

1. **必须启用 `--swanlab`**：所有脚本已默认传 `--swanlab --swanlab-project MultiTargetTracking --swanlab-workspace AXia_Boy --swanlab-mode online`，并用 `--swanlab-name` 明确标识阶段与种子。
2. **并发控制（单卡 RTX 4070 Ti）**：同一时间最多并行 **1–2 个进程**（推荐 1 个独占以获得最高单轮速度；最多 2 个可重用 Stage 2 的不同 seed）。严禁同时跑 3+ 个进程导致 CUDA queue 饱和。
3. **评估对齐**：正式训练默认 `--eval-every 10 --eval-episodes 16 --eval-envs 16`（1 批并行即完成 16 局完整评估，无尾批浪费）。
4. **v4 统一基线超参（`v4_harvest_full`：Entity Attention + $\Psi/\Psi_m$ + 进度二次收割奖励 + 双约束 PID-Lagrangian CMDP，`1200 iter`）**：
   - `--encoder-type entity`（按 `self / target / obstacle / teammate` 语义分组的 Masked Cross-Attention + `null_token` + 最近障碍显式 `min_gap`；`self_mlp` 已裁去 `preserved[:, 0:4]`）
   - `--hidden-dim 256 --critic-task-hidden-dim 256 --critic-cost-hidden-dim 128`（Actor GRU/消息维度扩至 256；`CentralizedCritic` 的 `V_task` 升级为 2 层 256 维 MLP + 256 维 `task_gru`，`V_cost` 保持 128 维）
   - `--tracking-base-reward 0.8 --tracking-progress-reward 0.8 --task-completion-bonus 15.0` + 观测 `_target_states_public` 补齐 `consecutive_tracked_steps / checking_step_threshold`
   - 严格代价拆解 + PID-Lagrangian 安全约束：`--safety-budget 0.05 --safety-pid-kp 2.0 --safety-pid-ki 0.2 --safety-pid-kd 2.0 --safety-pid-ema 0.8 --safety-lambda-init 1.0 --safety-lambda-max 8.0 --safety-warmup-iterations 30`
   - 轻柔可退火势场引导：`--collision-stick-cost 0.25 --clearance-safe-margin 50.0 --clearance-cost-weight 0.10 --clearance-cost-weight-end 0.02 --clearance-decay-iterations 800 --soft-cost-weight 1.0 --boundary-overflow-cost 0.8`
   - `--scheduler-lr 2e-4 --scheduler-weight-decay 1e-4`
   - `--num-minibatches 2 --target-kl 0.06`（epoch 末按 epoch 均值检查，对标 CleanRL）
   - `--learning-rate 2e-3 --lr-end 4e-4 --lr-schedule cosine --lr-decay-iterations 1200`
   - `--entropy-decay-iterations 400`（防止云台头过早锁死 `45°` 长焦）
   - `--freeze-graph-iterations 30`（用于 `--graph-mode learned` 早期特征育苗）

---

## 四阶段实验总览

| 阶段 | 脚本 | 实验内容 | 关键目的 / 通过门槛 |
|---|---|---|---|
| **Stage 1** | [stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh) | 支持分步检疫与完整基线：<br>1. `STAGE1_PHASE=v4a_entity`（250 iter：只开 Entity Attention + $\Psi/\Psi_m$）；<br>2. `STAGE1_PHASE=v4b_pid`（250 iter：叠加 PID-Lagrangian + 轻势场退火）；<br>3. `STAGE1_PHASE=full`（1200 iter PID 基线）；<br>4. `STAGE1_PHASE=v4_harvest_full`（1200 iter 从 0 进度收割奖励 + PID 最终主底座） | 1. 250 iter 检疫：`eval_agent_obstacle_step_rate` < `0.15`，`early_stopped` < 10%，`eval_graph_density` 处于 `[0.15, 0.85]`；<br>2. 1200 iter 收敛：32 局原口径全面超越 5×5 启发式基线（`net=731.9, succ=0.512`） |
| **Stage 2** | [stage2_main_comparison.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage2_main_comparison.sh) | **3-Seed 主实验对照**：`zero`（No-Comm）、`full`（Full-Comm）、`learned`（Ours），各跑 `seed=0,1,2` × `1200 iter`（统一 `v4_harvest_full` 配置） | 论文核心主表（Mean ± Std）：验证在局部视野 `MATE-4v8-9-mobile.yaml` 下，动态通信优于 `zero` 和 `full`，并全面优于启发式基线 |
| **Stage 3** | [stage3_comm_pareto.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage3_comm_pareto.sh) | **通信预算帕累托扫描**：在 `--graph-mode learned` 上扫 `--comm-budget ∈ {0.50, 0.30, 0.15}` × `1200 iter`（含 `--comm-warmup-iterations 50 --comm-lambda-lr 0.02 --comm-lambda-max 5.0`） | 绘制 `eval_graph_density` vs `eval_success_rate / eval_mean_coverage_rate` 帕累托曲线，形成双约束 CMDP（通信+安全）完整评估 |
| **Stage 4** | [stage4_ablations.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage4_ablations.sh) | **关键组件消融 + 动态拓扑回放可视化**（默认 `1200 iter`）：<br>1. `mlp_encoder`（对比 Entity Attention 收益）<br>2. `static_safety`（固定 `beta=3.0` 对比 PID-Lagrangian 收益）<br>3. `no_harvest`（回退 `1.0/步 + bonus=3.0`，对比收割奖励收益）<br>4. `no_freeze`（`--freeze-graph-iterations 0`）<br>（另保留 `no_bonus` 兼容分支）<br>5. 调用 `analysis/replay_deterministic_eval.py` 导出确定性轨迹与有向边拓扑图 | 量化每个结构性改进的边际贡献，并产出论文定性图（动态拓扑连边可视化 + 内场绕障轨迹） |

---

## 启动示例（批准后执行）

```bash
# Stage 1 最终主底座：1200 iter 从 0 训满 v4_harvest_full
STAGE1_PHASE=v4_harvest_full bash experiments/stage1_v3_base.sh

# Stage 2：3-Seed 通信基线对照（zero / full / learned × 1200 iter）
MODES="zero full learned" SEEDS="0 1 2" bash experiments/stage2_main_comparison.sh

# Stage 3：通信预算帕累托扫描（1200 iter）
BUDGETS="0.50 0.30 0.15" SEED=0 bash experiments/stage3_comm_pareto.sh

# Stage 4：关键组件消融（1200 iter）
ABLATIONS="mlp_encoder static_safety no_harvest no_freeze" SEED=0 bash experiments/stage4_ablations.sh
```
