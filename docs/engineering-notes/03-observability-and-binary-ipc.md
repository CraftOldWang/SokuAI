# Idea 3：可观测性驱动的二进制多环境 IPC 提速

## 核心 Idea

先用细粒度 Profiler 打开训练黑盒、精确拆解各环节毫秒耗时（同构于大模型 RLHF / GRPO 的 `Rollout / Reward / Sync / Update` 拆解），再以「多环境二进制流 IPC」切除序列化伪瓶颈，同时让真正的隐性瓶颈与算子退化暴露出来。

## 为什么做

- **吞吐黑盒落差**：
  - 纯 JS 特征导出（`export-dataset.mjs`）达 `6,697 FPS`，并发录像校验达 `3,685.1 FPS`；
  - 进入 `youmu_ppo_gru_v2`（`12×1` JSONL，`youmu_ppo_gru_v2_metrics.json`）后全局均值跌至 **`883.5 FPS`**（稳态 `~950 FPS`，峰值 `1,298.8 FPS`），RTX 4060 长期饥饿。
- **缺少观测抓手**：早期日志仅记单轮总 `fps` 与 `updateSec`，无法判断时间消耗在 JSON 序列化、IPC 管道、JS 仿真、Python 字典解包还是 GPU 计算。

## 改了什么

- **多环境进程聚合 + 环形缓冲 + 二进制流**（`rl-env-worker-batch.mjs`）
  - 单进程聚合 `K` 个独立对局，压低 OS 进程切换与 V8 实例内存开销；
  - 用定长 `delay+1` 环形缓冲（`envHist` / `oppActHist` + `writeIdx`）替代无限 `push` 数组，消除长局 GC 停顿；
  - 上行 `0x02 + 2K` 字节动作，下行 `12B` 头（`<dI`：8B `jsSimMs` + 4B `metadataLen`）+ 连续列式二进制载荷，**非终局步 `metadataLen = 0`（100% 零 JSON）**。
- **向量化装载与 7 项耗时拆解**（`train_ppo_gru.py`）
  - `BinaryWorkerGroup` 以结构化 `np.dtype` 零解析切片读入，向量化完成归一化与动作词表映射；
  - 将 `updateSec` 精确切分为 `rolloutInferSec`、`rolloutJsSimSec`、`rolloutIpcSec`、`rolloutResetSec`、`ppoUpdateSec`、`otherSec`（`rolloutEnvSec = jsSim + ipc`）。
- **实时看板与热读取**
  - `render_dashboard.py` 新增第 5 图 `Performance breakdown & FPS`；
  - `dashboard_server.py` 通过 `read_snapshot` 双次 `stat()` 校验安全热轮询运行中的训练指标。

## 关键实证结果与真瓶颈曝光

| 阶段 / 配置 | 吞吐 FPS | `rolloutInferSec` | `rolloutJsSimSec` | `rolloutIpcSec` | `ppoUpdateSec` | 说明与实证文件 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 旧版 JSONL `12×1` (`v2`) | 均值 `883.5` / 稳态 `~950` | 黑盒 | 黑盒 | 黑盒 | 黑盒 | `youmu_ppo_gru_v2_metrics.json` |
| Binary `8×4` (32 envs 基准) | 稳态 `2,028 ~ 2,074` | `~3.07 ~ 3.25s` | `~3.20 ~ 3.51s` | `~0.77 ~ 0.83s` | — | 第一轮 IPC 压测（~2.1×） |
| Binary `12×4` (48 envs 基准) | 压测 `2,665 ~ 2,788` | `~3.32 ~ 3.70s` | `~3.38 ~ 3.82s` | `~1.02 ~ 1.26s` | — | 第一轮 IPC 压测（~2.9×） |
| `v3` 全程 225 轮均值 (`12×4`) | **`1,920.1`**（峰值 **`3,294.0`**） | **`3.30s`** | **`3.46s`** | **`0.95s`** | **`5.23s`** | `youmu_ppo_gru_v3_metrics.json` |
| ↳ `v3` 无 reset 轮（17 轮） | **`2,634.1`**（最高 `2,845.5`） | `3.50s` | `3.64s` | `1.10s` | **`1.14s`** (`0.96~1.69`) | 走 cuDNN 融合整段内核 |
| ↳ `v3` 含 reset 轮（208 轮） | `1,861.8` | `3.28s` | `3.44s` | `0.94s` | **`5.57s`**（峰值 **`11.84s`**） | 退化为 128 步 Python 循环 |

- **Profiler 抓出的三堵真墙**：
  1. **IPC 已非瓶颈**：`rolloutIpcSec` 已被压至均值 `0.95s`；
  2. **Rollout 同步串行互等**：`rolloutInferSec (~3.30s)` 与 `rolloutJsSimSec (~3.46s)` 严格串行互等，平白浪费近半壁时间；
  3. **Update 期 GRU 算子退化**：定位 `train_ppo_gru.py` 与 `train_bc_gru.py` 的 `RecurrentEncoder.encode`：R1 原实现仅在 chunk 全无 reset 时走 cuDNN 融合内核（`1.14s`），只要 minibatch 含任意 1 个 `done_mask=True`，`actor / critic / bc_ref` 三网即退化为 `for t in range(128):` 逐帧调 GRU，把 `ppoUpdateSec` 拉高近 **5 倍**（`1.14s → 5.57s`，峰值 `11.84s`）。
  - 后续闭环：上述三堵墙已在 R2 全部落地并压测验证（`ppoUpdateSec` 压至 `< 1.0s`，`16×3` 流水线稳态达 `2,950.2 FPS`），详见 [04-infra-pipeline-roadmap.md](04-infra-pipeline-roadmap.md)。
