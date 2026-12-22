# Idea 4：第二轮 Infra 压榨、CUDA Graph 达峰与架构取舍

## 核心 Idea

基于 R1 Profiler 暴露的瓶颈，在不改变严格 On-Policy PPO 语义下，通过 **R2（批处理剥离 + reset 切片 + A/B 同步乒乓）** 与 **R2.5（裸采样 + 锁页内存 + CUDA Graph）** 两阶段压榨本地 32 核 + RTX 4060 硬件上限，直至触达单机 Roofline。

## 为什么做

- R1 `ppo_gru_v3`（225 轮全量 `youmu_ppo_gru_v3_metrics.json`）均速 `1,920.1 FPS`，受限于三堵真墙：采样期冗余跑 `critic/bc_ref`、CPU/GPU 严格串行互等、`92.4%` 含 reset 轮 `ppoUpdateSec` 退化 ~5×（`5.57s` vs `1.14s`）。
- R2 落地 A/B 双缓冲后 `ppoUpdateSec` 压至 `< 1.0s`，但单轮 Python→CUDA 发射次数从 `512` 翻倍至 **`1,024` 次**，`inferSec` 反涨至 `5.28s` 成新第一瓶颈，由此引出 R2.5。

---

## 改了什么（R2 + R2.5 均已完成并验证）

1. **R2 批处理、reset 切片与 A/B 同步乒乓**
   - `train_ppo_gru.py` `rollout_value_and_bc`：采样期仅跑 `actor`，chunk 结束后整段大 Batch 算 `critic/bc_ref` 并在 PPO epoch 复用 `bc_logits`。
   - `train_bc_gru.py` `RecurrentEncoder.encode`：按稀疏 `reset_steps` 切连续子段走 cuDNN 融合内核，仅在 reset 帧清零隐状态。
   - `train_ppo_gru.py`（`--pipeline` / `--no-pipeline`）：worker 对称拆 A/B 两组，GPU 推理 A 时 B 后台推 JS `step()`，零滞后 On-Policy 重叠。
2. **R2.5 裸采样 + 锁页内存 + CUDA Graph（Infra 收官）**
   - `train_ppo_gru.py` 新增 `--cuda-graph` / `--no-cuda-graph`（默认开启）；（SingleFrameBatch） 启用锁页内存（`pin_memory=True`）支持非阻塞 H2D。
   - `sample_actions_raw` 替换逐帧 `Categorical`/`Bernoulli`；每组独立 （CudaGraphActorRunner） 捕获整步 actor 推理与采样。
   - **精度与正确性验证**：`log_prob` 误差 `9.54e-7`；连续 `2,047` 次 replay 随机数均独立推进；Adam 权重热更新与原地隐藏态清零后均与 eager 精确一致。

## 关键实证结果与 Roofline 收官结论

以下为正常模式 10 轮压测均值（均含真实 episode reset；R1 为 `v3` 225 轮全量基线，初版 JSONL 为 `883.5 FPS`）：

| 配置（并行度 / 方案） | 稳态均值 FPS（峰值） | `inferSec` | `envSec` (`jsSimSec`) | `ppoSecReset` | 结论定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| R1 `12×4` serial（基线） | `1,920.1` (`3,294.0`) | `3.30s` | `4.41s` (`3.46s`) | `5.57s` | 225 轮全量 `v3_metrics` |
| R2 `12×4` serial (`--no-pipeline`) | `2,511.3` (`2,754.5`) | `3.27s` | `5.25s` (`4.06s`) | `1.02s` | reset 更新提速 **5.5×** |
| R2 `16×3` 双缓冲（旧分布采样） | `2,865.0` (`3,349.6`) | `5.28s` | `1.97s` (`3.00s`) | `0.96s` | 1,024 次发射使推理成第一瓶颈 |
| R2.5 `16×3` eager 裸采样 (`--no-cuda-graph`) | `2,878.6` (`3,527.3`) | `4.03s` | `2.90s` (`3.45s`) | `1.12s` | 去包装降 `inferSec` 1.25s，仍受发射限速 |
| **R2.5 `16×3` CUDA Graph (`48 envs`, 最优)** | **`3,850.2` (`4,189.0`)** | **`1.49s`** | `3.58s` (`3.11s`) | `1.00s` | **较 JSONL 4.36× / 较 R1 2.0×，单机达峰** |
| R2.5 `12×4` CUDA Graph (`48 envs`) | `3,501.7` (`3,771.6`) | `1.59s` | `4.04s` | — | 单进程 4 env 推高串行仿真时间 |
| R2.5 `16×4` CUDA Graph (`64 envs`) | `3,686.5` (**`4,356.2`**) | `1.94s` | `5.07s` (`4.64s`) | — | 峰值最高，但 CPU 满载竞争拉低均值 |
| R2.5 `20×3` CUDA Graph (`60 envs`) | `3,578.9` (`4,063.3`) | `2.07s` | `4.39s` (`4.01s`) | — | 超核调度竞争，均值反降 |

- **Roofline 收官结论**：最优 `16×3 + CUDA Graph` 将 `inferSec` 从 `5.28s` 暴降至 **`1.49s`（-72%）**，整轮 `updateSec = 6.43s` 中 **`> 90%`** 为纯有效计算（CPU 物理+AI 模拟 `3.11s` + GPU 推理/更新 `2.49s` + `resetSec = 0.34s`），残留框架/IPC 开销 **`< 8%`**；继续增压（`16×4` / `20×3`）触发 CPU 满载竞争，证明已触达单机硬件天花板——**Infra 阶段圆满收官，下一阶段切入算法、特征与动作空间重构**。
- **为何不上 A/B/C 三缓冲**：双缓冲已将发射次数翻倍（此前未上 CUDA Graph 时反而拖慢 `inferSec`）；如今已明确撞上 CPU 模拟墙（`3.11s`），三缓冲无法降低 CPU 仿真总量还会放大调度与小批发射碎片，无必要。

---

## 架构 Trade-off 卡片

| 决策项 | 选定方案 vs 备选 | 一针见血取舍依据 |
| :--- | :--- | :--- |
| 算力环境 | **本地 32 核 + RTX 4060** vs Colab Pro | 小参数（256d GRU）微批推理耗时仅微秒级，瓶颈在 CPU 仿真吞吐与 IPC；Colab Pro 弱 vCPU 会让 Rollout FPS 远低于本地。 |
| 并行模型 | **多进程×K** vs `fork()` COW / `worker_threads` | Windows 无 `fork()`，Linux 下 V8 GC/JIT 写页头也会击穿 COW；`worker_threads` 仍各自独立 Isolate，除非全面重构为 `SharedArrayBuffer` 否则零拷贝无效。 |
| 仿真引擎 | **保留 V8 JIT JS** vs C++/Rust 重写 | 格斗引擎含大量未公开定点/截断细节，现 JS 已过 `100/100` 实机回放精确校验（`replay-verify-100-report.json`），重写数月极易引入帧分歧，优化训练调度 ROI 远更高。 |
| 宿主系统 | **原生 Windows** vs WSL2 Ubuntu | WSL2 跨 `/mnt/d/` 9P IO、`/dev/dxg` WDDM 转发与跨层管道会放大微批 RL 延迟；仅当引入 Linux Triton `torch.compile` 或阶段三 `vLLM`/`verl` 时再迁入 WSL2 ext4。 |
| 流水线语义 | **同步双缓冲 + CUDA Graph** vs 三缓冲 / 异步 V-trace | 异步会引入策略滞后与隐状态错位摧毁格斗 KL 稳定性；三缓冲徒增小批发射且破不了 CPU 模拟墙，双缓冲 + CUDA Graph 已在零滞后 On-Policy 下触顶 Roofline。 |
