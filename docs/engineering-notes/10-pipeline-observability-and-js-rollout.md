# 10 · 管线全链路可观测、JS 本地 Rollout 与懒惰掩码

承接 [09 基础设施实测](09-infra-speedup-and-parallel-rivals.md)，维持每轮 36 个环境 × 256 宏步（9,216 步）。
本轮先消除指标写盘放大并补齐 100% 可加和遥测，再依次落地通用掩码提速、JS 本地 Rollout 与冻结 P2 懒惰掩码。

## 五项改动

1. **SSD 写盘修复**（`ml/train_ppo_macro.py`、`ml/render_dashboard.py`）。
   每轮由重写全量 `*_metrics.json`（2.35 MB/轮，442.80 MB/h）改为追加 1 行紧凑 `*_metrics.jsonl`（稳态 ~4–5.2 KiB/轮，0.75 MB/h，写入降 **99.83%**）。
   仅检查点、新 best 与退出时原子同步 `.json`，Dashboard 兼容并实时合并 `.json + .jsonl`。
2. **阶段 1 · 100% 可加和管线遥测**（`ml/pipeline_telemetry.py`、`ml/rl-env-worker-macro.mjs`、`ml/rl-env-worker-pool.mjs`、`ml/train_ppo_macro.py`、`ml/render_dashboard.py`）。
   Worker 拆分（`simStep / p1Mask / p1Nn / p2Mask / p2Nn / p2Other / obsReward / workerOther`）严格相加等于 `rolloutJsSimSec`，Python 拆分严格相加等于 `updateSec`（残差 `otherMs < 0.01% ~ 0.26%`）。
   新增步耗时 `p50 / p95 / p99 / max`、跨 Worker 木桶差 `stragglerMs`、Node V8 GC 次数/停顿、Node/Python RSS、系统可用 RAM、CUDA 显存与实写 `diskWrittenKb`。
   Dashboard 新增 4 张遥测图（共 18 图），受控对照自身开销 `< 1%`（`+0.27%`）。
3. **阶段 2 · 通用掩码零漂移提速**（`ml/policy-runtime.mjs`、`ml/generic-macros.mjs`、`ml/generic-macro-timeline.mjs`）。
   2a 跳过可提前判定的强制帧冗余掩码调用（9 场 BO3 / 54,932 帧 0 差异）。
   2b 复用跨配方/延迟的调度检查点与终态探测内存，新鲜对照下 V4_3 `p2Mask` 降 10%、Sakuya `p1Mask` 降 18%（V4_3 6×6 `15.67 s / 3,489 FPS`，Sakuya 6×6 `16.53 s / 2,678 FPS`）。
4. **阶段 3 · JS 本地 Rollout 与跨 Worker 负载均衡**（`--rollout-infer-device js`）。
   复用 `ml/policy-runtime.mjs` 在 Node Worker 内执行 P1 推理采样并解除同 Worker 6 局锁步；每轮结束 Python 将 ~2 MB 权重原地覆写到 `SharedArrayBuffer`（线程模式 `0.71–0.84 ms`）。
   在线小批 GPU 推理清零（原 `~6 s`），Python 端用 `torch.inference_mode()` 单次大 batch 重算精确 `old_log_prob / value / ref / GAE`（`~0.52 s`）。
   按对手算力分层分配各 Worker 初始与重置队列；9×4 下确认 `--node-v8-pool-size 0`（V8 auto）比 `pool 8` 快 `1.44 s` 且 GC 停顿减半。
5. **阶段 4 · 冻结 P2 精确 Gumbel-Max 懒惰掩码与 `linearFlat` 去优化修复**。
   冻结泛用 P2 先前向再按 Gumbel-Max 顺序逐个验证宏（平均 1.63 次命中首个合法宏），只补齐命中宏的延迟掩码；`lazyMask` 默认关闭以保留历史种子回放兼容，训练 Worker P2 自动开启。
   咲夜 P2 微剖析：`word()` 由 `4.567 → 1.644 ms`（**−64.0%**），规划由 `4.141 → 1.126 ms`（**−72.8%**）；`linearFlat` 的 V8 `wrong map` 去优化降至 **0 次**。

## 端到端结果

以下均为 36 envs × 256 macro steps（9,216 步/轮）；阶段 4 均用 `--worker-mode threads --node-v8-pool-size 0 --rollout-infer-device js`。

| 任务与阶段 | 布局 | 更新秒 | 游戏 FPS | Node / Py RSS MiB | 关键观察 |
| --- | --- | ---: | ---: | ---: | --- |
| V4_3 · Step 0 | 6×6 | 48.84 | 1,115 | — | 初始基线 |
| V4_3 · Step 5 | 6×6 | 20.80 | 2,491 | — | 09 阶段终点 |
| V4_3 · 阶段 2b | 6×6 | 15.67 | 3,489 | — | `p2Mask` −10% |
| V4_3 · 阶段 4 | 6×6 | **10.86** | **4,991** | 2,041 / 1,608 | `stragglerMs.gapMs` `5,690 → 713 ms` |
| V4_3 · 阶段 4（U361 / U362 稳态） | 9×4 | **10.83 / 9.84** | **5,066 / 4,913** | — | 较 Step 0 **4.96×**，中间轮写入 `5.245 KiB` |
| Sakuya V2 · Step 5 | 6×6 | 25.41 | 1,814 | — | 09 阶段最快 |
| Sakuya V2 · 阶段 2b | 6×6 | 16.53 | 2,678 | — | `p1Mask` −18% |
| Sakuya V2 · 阶段 4 | 9×4 | **11.78** | **3,774** | 2,329 / 1,609 | 较 Step 5 **2.16×** |

推荐启动均启用 `--worker-mode threads --node-v8-pool-size 0 --rollout-infer-device js`。
妖梦推荐 `6×6`（省 ~600 MiB RAM，木桶差 0.71 s），内存充裕可选 `9×4`；通用角色推荐 `9×4`。

## 校验

Node `202/202`、Python `51 项 + 32 子测试` 全通过（0 skip），Dashboard 18 图 0 报错。
贪心 3×2,100 帧 0 差异；随机 20,000 次采样最大概率误差 `0.00277`、TV `0.00527`、0 非法。
JS↔PyTorch logits 最大误差 `5.72×10⁻⁶`；`output/ml-models/` 456 个文件 SHA-256 零改动。
