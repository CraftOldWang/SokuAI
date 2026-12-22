# Idea 1：屏蔽因果泄露打破 BC 复读捷径

## 核心 Idea

宁可牺牲离线单步预测准确率，也在特征加载与推理期直接将上一帧自身输入 `prevEgoWord`（`self[19:29]`）置零。

通过彻底切断自回归“复读上一帧按键”的因果捷径（Causal Shortcut），强迫策略仅依据角色物理状态、动作状态机与敌我态势做决策。

## 为什么做

- **离线虚高与闭环瘫痪的巨大反差**
  - `youmu_bc_v0` 在验证集取得 `dir9_acc = 94.26%`、`exact_word_acc = 90.43%`、`btn_macro_f1 = 0.8328`（`youmu_bc_v0_metrics.json`）；
  - 放入真实闭环评测 `eval_vs_lua_v0.json` 对战 Lua AI 时却 **`0 / 10` 胜、场均仅打出 `49` 点伤害**（`avgDmgTaken = 9,570`）。
- **因果泄露根因定位**
  - 核查 `features.mjs` 的 `extractSelfFeatures` 发现，`self[19:29]`（索引 `19..28`）编码了上一帧自身 10 个按键位 `prevEgoWord`。
  - 人类操作具有极强帧间惯性（数据集中 `repeat_last_dir9_acc = 94.19%`），网络只需复制 `prevEgoWord` 即可刷高离线指标；一旦进入闭环，第 0 帧输出空键或轻微偏差就会触发连续惯性发呆，完全无视敌我距离。
  - 外加 `v0` 采用 `delayFrames = 20` 帧输入延迟，进一步放大反应滞后。
- **方案权衡**：
  - 放弃与离线导出强耦合的 DAgger / Scheduled Sampling（难以根治平稳帧偷懒依赖）；
  - 直接在消费端屏蔽 `self[19:29]`，并辅以动作转换与攻击起手加权弥补起手学习。

## 改了什么

- **全链路统一掩码（`maskPrevInput`）**
  - 训练端 `train_bc.py`、`train_bc_gru.py` 在加载特征时将 `self[19:29]` 归零，无需重导 1.03M 帧数据集；
  - 仿真与推理端 `rl-env-worker.mjs`、`rl-env-worker-batch.mjs` 及 `policy-runtime.mjs` 同步对齐置零。
- **消除延迟与起手加权（`youmu_bc_v01`）**
  - 将 `delayFrames` 从 `20` 降至 `0`，历史窗口加密为 `[0, 1, 3, 7, 15]`；
  - 在训练损失中对动作转换帧与攻击起手帧施加更高权重（实现见 `train_bc.py`）。

## 关键实证结果

| 模型版本 | 关键特征配置 | 离线 `dir9_acc` | 闭环胜率 vs Lua | 场均输出 / 承伤 | 活跃动作数 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `youmu_bc_v0` | 保留 `prevEgoWord`, `delay=20` | `94.26%` | `0 / 10` (0%) | `49 / 9,570` | `53` |
| `youmu_bc_v01` | **屏蔽 `self[19:29]`**, `delay=0` | `66.24%` *(挤干水分)* | **`1 / 10` (10%)** | **`4,317 / 9,393`** | **`91`** |

- 核对 `youmu_bc_v01_metrics.json` 与 `eval_vs_lua_v01.json`：
  - **挤干离线水分**：`trans_dir9_acc = 42.57%`，`btn_macro_f1 = 0.3828`（对照 `v0` 虚高 `0.8328`）；
  - **闭环能力质变**：场均输出暴涨约 **88 倍**（`49 → 4,317`）并首次击败 Lua AI（`1/10`）；
  - **长期沿用**：后续全部 GRU 与 PPO 模型均沿用 `maskPrevInput = true` 与 `delayFrames = 0` 范式。
