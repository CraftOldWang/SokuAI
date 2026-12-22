# TH123 Bot 工程复盘与 AI Infra 笔记

**[主路线图与长期 TODO](../ROADMAP.md)** · 历史 Rival 160 与二十角现代牌组评测采用各自的基线（模型总榜）。

项目基于 Node.js 构建了完全脱离游戏客户端的 60Hz 无渲染（Headless）格斗模拟器（`engine.mjs`、`environment.mjs`），已通过 `100/100` 场实机录像（18 名角色、累计 `1,207,629` 帧）逐帧一致性校验（`replay-verify-100-report.json`）。

## 三阶段演进路线

1. **阶段一（BC 离线冷启动）**：在 111 场 / `1,028,876` 帧人类妖梦镜像录像（`meta.json`）上学出基础移动与立回；
2. **阶段二（当前：60Hz PPO → 语义宏 Semi-MDP PPO）**
   - 逐帧基线 `youmu_ppo_gru_scheme1_final`（`--scheme1`）带 20 张卡组对四档 Lua 胜率 **`40%–60%`**。
   - `youmu_bc_macro_v2` 恢复示范中的进攻标签，对 `normal` 从 `0/20` 提至 **`3/20`**。
   - `youmu_ppo_macro_v1_final` 的四档 Lua 报告均记为 **`20/20`**，训练约 **`5,927` 游戏 FPS**，V3 随后扩至跨角色对手与专项 PPO。[专题与评测](05-semantic-macro-semi-mdp.md)
3. **阶段三（规划中）**：待对强基准稳定突破 `>95%` 胜率后，接入有界多通道注意力过滤与低频上层 LLM 战术教练。

---

## 核心 Idea 与优化总览表

| 专题 | 核心 Idea | 关键改动 | 一句话实证结论 | 状态 | 详情链接 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 01 因果泄露屏蔽 | 宁可牺牲离线单步精度，也屏蔽 `prevEgoWord` 打破自回归复读捷径 | `self[19:29]` 归零（`maskPrevInput`）、`delay=0`、动作转换/起手加权 | 离线 `dir9_acc` `94.26%→66.24%`，闭环场均伤害 `49→4,317`（**88×**）并首胜 Lua（`1/10`） | 已完成 | [01-causal-leakage-masking.md](01-causal-leakage-masking.md) |
| 02 时序 PPO 与奖励 | GRU 记忆 + 60Hz 消除 POMDP/确反延迟 + 血差/温度诊断 + PFSP 防过拟合 | `MLP→256d GRU`、`ar=1`、`winBonus=10`、`temp=0.4`、PFSP 双窗口 + 跨难度/回放体检 | 对 `normal` `30%→50%→85%`，未见 `human/hard/super` **`75%/70%/65%`**；回放暴露无卡组过拟合与打法短板 | **已完成（含体检）** | [02-recurrent-ppo-and-reward.md](02-recurrent-ppo-and-reward.md) |
| 03 可观测与二进制 IPC | 先打开训练黑盒拆解耗时，再用多环境二进制流精准提速 | `K` 环境进程聚合 + `delay+1` 环形缓冲 + 零非终局 JSON + 7 项 Profiler + 实时看板 | 吞吐从 `~950` 提至 `1,920.1 FPS`（峰值 `3,294`），并抓出 `ppoUpdateSec` 退化真因 | 已完成（R1） | [03-observability-and-binary-ipc.md](03-observability-and-binary-ipc.md) |
| 04 Infra 压榨与收官 | 批处理剥离 + reset 切片 + A/B 同步乒乓 + CUDA Graph 达峰 | `critic/bc_ref` 复用、稀疏切片、双缓冲、锁页内存、`sample_actions_raw`、`CudaGraphActorRunner` | `16×3` 均速 **`3,850.2 FPS`**（峰 **`4,189.0`**，较 JSONL **4.36×** / R1 **2.0×**），`inferSec` 降 **72%**（`5.28s→1.49s`），纯计算 `>90%` 触顶单机 Roofline | **已收官（R2.5）** | [04-infra-pipeline-roadmap.md](04-infra-pipeline-roadmap.md) |
| 05 语义宏与 Semi-MDP | 同时学习出招与取消时机 | 55 宏、6 延迟桶、可行动标签、按 `dt` 折扣 | 20 卡对四档 Lua 从 `40%–60%` 到 **`20/20`**，固定脚本下打法收缩 | 已完成（V1） | [05-semantic-macro-semi-mdp.md](05-semantic-macro-semi-mdp.md) |
| 07 V3 三项体检与专项 PPO | 固定留出衡量压制与连段，BO3 检查整场表现 | 半灵门控、低空 TK、主流 20 卡、BC 扩量与连段起手 | Allround1 final 出圈 `25.0%`，BO3 `73/100` | 已完成（Allround1） | [07-v3-benchmarks-and-combo-rl.md](07-v3-benchmarks-and-combo-rl.md) |
| 08 V4_3 共演与逐帧审计 | 同配置比较新版陪练与历史对手 | 五个 V2 陪练、Boss 衣玖和六项审计 | U360 赢 V2 Rival `32/60`，Boss 首胜 `1/10` | 已完成（U360） | [V4_3 工程复盘](08-v4-3-coevolution-and-forensics.md) |
| 09 宏 PPO 与双陪练并行 | 优化预测、步进和共享资源，实测双进程训练 | 原地步进、共享数据、推理设备对照 | V4_3 同布局更新提速 2.35× | 已完成 | [基础设施实测](09-infra-speedup-and-parallel-rivals.md) |
| 10 管线遥测与 JS Rollout | 先可加和拆解耗时与写盘，再推本地推理与懒惰掩码 | JSONL 追加、全链路遥测、掩码复用、SAB 本地推理、Gumbel-Max 懒惰掩码 | V4_3 提至 **`9.84 s`**（**`4,913–5,066 FPS`**，较 Step 0 **4.96×**），Sakuya `2.16×`，写盘降 **99.83%** | 已完成 | [管线遥测与 JS Rollout](10-pipeline-observability-and-js-rollout.md) |
| 11 V3 识牌陪练与 V4_4 | 以识牌陪练和分组采样强化专项行为 | 33 副主流卡组、五角 PPO、GRPO、空压遥测 | U480 赢 V2/V3 合计 67/110，首胜 V3 衣玖 2/10，Boss 衣玖 3/10 | 已完成（U480） | [V3 陪练与 V4_4](11-v3-card-rivals-grpo-and-v4-4.md) |
| 12 V3.1 真人型陪练与 V5.1 | 修正防守语义，用可复现示范保留专项训练，把 PPO 主课切回整场 | Cleista 放帧搜索、142／215 维观测、整场优先 PPO | U420 赢 Rival 132/160，首胜衣玖神 AI 2/10 | 已完成（U420） | [V3.1、Cleista 与 V5.1](12-v3-1-human-rivals-cleista-and-v5-1.md) |
| 13 Normal 陪练与妖梦共演 | 用同种子同时检查陪练强度和妖梦的专项退步 | 对称开局、可加和奖励、二十角现代牌组、冻结局面 | 五角对 U420 从 0/50 升至 8/50、20/50 | （三轮评测） | [共演工程笔记](13-normal-rivals-clean-rewards-and-coevolution.md) |

后续观察与探索路线见 [06 待办与观察](06-backlog-and-observations.md)。

## 本地硬件基线与核心入口

- **硬件与运行时**：`32` 逻辑核 CPU + `NVIDIA GeForce RTX 4060 Laptop GPU`（PyTorch CUDA）。
- **数据与校验**：`export-dataset.mjs`（`6,697 FPS` 特征导出）、`verify-replays.mjs`（`3,685.1 FPS` 录像校验）。
- **特征、评测与回放**：`features.mjs`、`policy-runtime.mjs`、`eval-bot.mjs`、`export-replay.mjs`。
- **训练与 Worker**：`train_bc.py`、`train_bc_gru.py`、`train_ppo_gru.py`、`rl-env-worker-batch.mjs`。
- **实时看板与产物**：`render_dashboard.py`、`dashboard_server.py`、（output/ml-models/）。

---

## 演进里程碑快照

| 模型版本 | 架构与核心配置 | 对手与胜率 | 均伤（打出 / 承伤） | 实证文件 |
| :--- | :--- | :--- | :--- | :--- |
| `youmu_bc_v0` | MLP BC（未屏蔽 `prevEgoWord`, `delay=20`） | `0 / 10` (0%) | `49 / 9,570` | `eval_vs_lua_v0.json` |
| `youmu_bc_v01` | MLP BC（屏蔽 `self[19:29]`, `delay=0`） | `1 / 10` (10%) | `4,317 / 9,393` | `eval_vs_lua_v01.json` |
| `youmu_ppo_v2` | MLP PPO（`ar=2`, 120 updates） | `3 / 10` (30%) | `6,487 / 8,601` | `eval_vs_lua_ppo_v2.json` |
| `youmu_ppo_gru_v1` | GRU(256) PPO（`ar=2`, `temp=0.8→0.4`） | `6/20 (30%) → 7/20 (35%)` | `6,512 / 8,033` | `eval_vs_lua_ppo_gru_v1_final_t04.json` |
| `youmu_ppo_gru_v2` | GRU PPO + `60Hz (ar=1)` + PFSP | `10 / 20` (50%) | `7,159 / 8,414` | `eval_vs_lua_ppo_gru_v2.json` |
| `youmu_ppo_gru_v3` | Binary `12×4` + `winBonus=10` + 强池 | **`17 / 20` (85%)** | **`8,666 / 6,144`** | `eval_vs_lua_ppo_gru_v3.json` |
| `youmu_ppo_gru_scheme1_final` | Plan 1，V2 观测、60Hz、20 卡 | `12/20` (60%) | `7,930 / 7,674` | （normal 评测） |
| `youmu_bc_macro_v2` | Macro GRU BC，恢复取消与进攻标签、20 卡 | `3/20` (15%) | `3,955 / 8,916` | （normal 评测） |
| `youmu_ppo_macro_v1_final` | Plan 2，Semi-MDP PPO、20 卡 | **`20/20` (100%)** | **`10,000 / 109`** | （normal 评测） |
| `youmu_ppo_macro_v3_combo1_final` | V3 连段 PPO，留出起手出圈 `23.3%` | BO3 对妖梦 normal `8/10`，八对手共 **`41/90`** | 对妖梦 normal `23,009 / 19,293` | （BO3 汇总） |
| `Allround1` | V3 专项 PPO，final 出圈 25.0%、破防 11.3% | final BO3 **73/100**；抓受身 best **19.2%**、final 17.5% | — | （分检查点总榜） |
| `youmu_ppo_macro_v5_1_final` | V5.1 整场优先 PPO，U420，留出连段出圈 13/60 | Rival **132/160**，衣玖神 AI **2/10**，Standard **65/100** | — | `V5.1 评测` |
| `youmu_ppo_macro_v5_3_final` | 共演，U420 晋级；冻结连段出圈 6/60 | V3.4 Normal 37/50、Legacy 118/160、现代二十角 Standard 45/100 | — | （三轮评测） |

> 注：所有专题文档均按「核心 Idea → 为什么做 → 改了什么 → 关键实证结果」精简组织，超参细节请直接查阅对应源码与 JSON 报告。
