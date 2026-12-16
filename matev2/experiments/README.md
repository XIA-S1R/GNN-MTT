# MATEv2 正式实验目录（4 阶段路线图）

> **状态：已整理待审，未经用户批准不得启动任何正式训练！**
> 所有脚本均针对远端 GPU 主机（`sim@192.168.1.182:~/matev2`，RTX 4070 Ti 12GB，`~/venvs/mate_swanlab_20261201/bin/python`），并**强制开启 `--swanlab`**（`project=MultiTargetTracking`，`workspace=AXia_Boy`，`mode=online`）以同步云端实验数据。

---

## 执行规范与硬件约束

1. **必须启用 `--swanlab`**：所有脚本已默认传 `--swanlab --swanlab-project MultiTargetTracking --swanlab-workspace AXia_Boy --swanlab-mode online`，并用 `--swanlab-name` 明确标识阶段与种子。
2. **并发控制（单卡 RTX 4070 Ti）**：同一时间最多并行 **1–2 个进程**（推荐 1 个独占以获得最高单轮速度；最多 2 个可重用 Stage 2 的不同 seed）。严禁同时跑 3+ 个进程导致 CUDA queue 饱和。
3. **评估对齐**：正式训练默认 `--eval-every 10 --eval-episodes 16 --eval-envs 16`（1 批并行即完成 16 局完整评估，无尾批浪费）。
4. **安全与奖励超参（v3 统一基准）**：
   - `--task-completion-bonus 3.0`（完成 `Psi_m=40` 步脉冲奖励）
   - `--boundary-overflow-cost 0.4`（配合内置 `boundary_clearance_weight=0.15, boundary_safe_margin=60`）
   - `--collision-stick-cost 0.30`（持续贴障 0.30 + 0.20 = 0.50/步，与顶墙 0.55/步 拉平）
   - `--clearance-safe-margin 80.0`（障碍预警区 40 → 80，约 4 步平滑绕障）与 `--clearance-cost-weight 0.20`（近障斥力 0.15 → 0.20）
   - `--cost-advantage-weight 3.0`
   - `--scheduler-lr 2e-4 --scheduler-weight-decay 1e-4`
   - `--num-minibatches 2 --target-kl 0.06`（epoch 末按 epoch 均值检查，对标 CleanRL，确保每次至少完整遍历全部 16 个环境）
   - `--learning-rate 2e-3 --lr-end 4e-4 --lr-schedule cosine`（与 2-minibatch 的 2× 梯度步匹配；r1 250 轮检疫用 `5e-3 + mb=4 + kl=0.03` 时因步幅过猛导致 100% 轮早停，特调顺为此组）
   - `--freeze-graph-iterations 30`（用于 `--graph-mode learned` 早期特征育苗）

---

## 四阶段实验总览

| 阶段 | 脚本 | 实验内容 | 关键目的 / 通过门槛 |
|---|---|---|---|
| **Stage 1** | [stage1_v3_base.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage1_v3_base.sh) | `V3-Base`：先 `250 iter` 短跑检疫，通过后再运行 `800 iter` 完整基线（`--freeze-graph-iterations 30`, 无预算限制） | 1. 250 iter 检疫：`early_stopped` < 25%，`explained_variance_task` > 0.7，`eval_graph_density` 处于 `[0.15, 0.85]` 且无 `[-3, -3]` 塌缩；<br>2. 800 iter 收敛：`eval_success_rate` 超过旧 `M2v2`（`0.443` raw / `~0.48` eligible），向 5×5 启发式基线（`0.583` raw / `~0.629` eligible）逼近 |
| **Stage 2** | [stage2_main_comparison.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage2_main_comparison.sh) | **3-Seed 主实验对照**：`zero`（No-Comm）、`full`（Full-Comm）、`learned`（Ours，不加预算与适度预算），各跑 `seed=0,1,2` × `800 iter` | 论文核心主表（Mean ± Std）：验证在局部视野 `MATE-4v8-9-mobile.yaml` 下，动态通信优于 `zero`，且 `learned` 动态稀疏建图优于或匹配 `full` 常通图 |
| **Stage 3** | [stage3_comm_pareto.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage3_comm_pareto.sh) | **通信预算帕累托扫描**：在 `--graph-mode learned` 上扫 `--comm-budget ∈ {0.70, 0.50, 0.30, 0.15}`（含 `--comm-warmup-iterations 50 --comm-lambda-lr 0.02 --comm-lambda-max 5.0`） | 绘制 `eval_graph_density` vs `eval_success_rate / eval_mean_coverage_rate` 帕累托曲线，验证稀疏通信下的精度保持率 |
| **Stage 4** | [stage4_ablations.sh](file:///c:/XIA_SIR/研二资料/matev2/experiments/stage4_ablations.sh) | **关键组件消融 + 动态拓扑回放可视化**：<br>1. `no_completion_bonus`（`--task-completion-bonus 0.0`）<br>2. `no_graph_freeze`（`--freeze-graph-iterations 0`）<br>3. `no_lr_decay`（固定 `lr=2e-3`）<br>4. 调用 `analysis/replay_deterministic_eval.py` 导出确定性轨迹与有向边拓扑图 | 量化每个核心工程/算法改进的边际贡献，并产出论文定性图（动态拓扑连边可视化 + 贴边率对比） |

---

## 启动示例（批准后执行）

```bash
# Stage 1 第一步：先跑 250 iter 短检疫（约 15-20 分钟）
STAGE1_PHASE=quarantine bash experiments/stage1_v3_base.sh

# 检疫通过后跑 800 iter 完整 V3-Base（约 55 分钟）
STAGE1_PHASE=full bash experiments/stage1_v3_base.sh
```
