# Idea 2：GRU 时序记忆、60Hz 控制、奖励诊断与防过拟合

## 核心 Idea

以 **256 维 GRU 时序记忆 + 60Hz (`actionRepeat=1`)** 解决格斗 POMDP 与确反延迟；以 **超时血差判负诊断 + 温度/退火校准 + PFSP 对手池双窗口选优** 破解“零被 KO 却低胜率”的苟活陷阱；并通过 **跨难度体检与实机回放** 检验泛化并定位无卡组过拟合短板。

## 为什么做

1. **MLP 短窗口与 30Hz 延迟瓶颈**
   - `youmu_ppo_v2`（MLP, `ar=2`）对 Lua 胜率仅 `20%–30%`（`eval_vs_lua_ppo_v2.json` `3/10`，`eval_vs_lua_ppo_v2_final.json` `2/10`）。
   - 稀疏栈无法追踪蓄力、取消窗口与长招式前后摇（POMDP），`ar=2` 引入 1 帧确反延迟；相比 KV Cache 代价高的 Transformer，单层 GRU 在 60Hz 逐帧推理与 JS 部署（`policy-runtime.mjs`）上保持 `O(1)` 隐状态更新。
2. **“零被 KO 却仅 30% 胜率”的奖励与判负陷阱**
   - `eval_vs_lua_ppo_gru_v1_final.json` 出现 **`0` 次被 KO 却仅 `6/20 (30%)` 胜率**（14 局超时判负）。
   - 核查 `rl-env-worker-batch.mjs` 与 `eval-bot.mjs` 确认：`maxFrames = 3600` 超时按 `p1Hp - p2Hp` 判负；`dmgTakenWeight = 1.2`（承伤惩罚高于输出 20%）与偏小 `winBonus = 5.0` 叠加 `temp = 0.8`，诱导 Critic 学出“苟活拖超时”（均伤 `6,512 / 8,033`）。
3. **单一脚本过拟合与选优指标失真**
   - 单刷 Lua 易针对固定脚本漏洞；混入自博弈快照时，全局 `rollingWinRate` 会随对手池变强而失真，热身期对弱快照的高分 `best_state` 会锁死后续选优。

## 改了什么

- **GRU 编码 + 60Hz 控制**：
  - `train_bc_gru.py` 构建 `YoumuGRUNet`（256d GRU）预训练 `youmu_bc_gru_v1`；
  - `train_ppo_gru.py` 实现 Chunked Recurrent PPO，并自 `v2` 起切为 `actionRepeat = 1`（60Hz）。
- **奖励校准与温度消融**：
  - 保留 `dmgTakenWeight = 1.2` 防无脑换血，在 `ppo_gru_v3` 将 `winBonus` 提至 `10.0` 并开启 `kl_coef` / `lr` 线性退火；
  - 经温度消融（`t=0.8` `6/20`、`t=0.4` `7/20`、（greedy t=0） `6/20`）确定评测甜点 **`temp = 0.4`**。
- **PFSP 对手池与双窗口选优**：
  - `train_ppo_gru.py` `OpponentPool` 按 $w = (1 - p + 0.15)^{1.5}$ 优先采样克星快照；
  - `train_ppo_gru.py` 隔离 `overall` 与 `mixed`（`0.5 * lua_reward + 0.5 * pool_reward`）两套 `best_scores`，防止热身期污染。

## 关键实证结果与跨难度体检

| 版本 / 对手 | 配置与评测温度 | 胜率 | 均血 (P1 vs P2) / 均伤 | 关键特征与出处 |
| :--- | :--- | :--- | :--- | :--- |
| `ppo_v2` vs Lua | MLP, `ar=2`, `t=0.8` | `30%` (`3/10`) | `1,399 vs 3,513` (`6,487 / 8,601`) | `eval_vs_lua_ppo_v2.json` |
| `ppo_gru_v1` vs Lua | GRU, `ar=2`, `t=0.8→0.4` | `30%→35%` (`7/20`) | `1,983 vs 3,400` (`6,600 / 8,017`) | `eval_vs_lua_ppo_gru_v1_final_t04.json` |
| `ppo_gru_v2` vs Lua | GRU, `60Hz`, `t=0.4` | `50%` (`10/20`) | `1,586 vs 2,841` (`7,159 / 8,414`) | `eval_vs_lua_ppo_gru_v2.json` |
| `ppo_gru_v2_final` vs `v1_final` | 跨代自博弈 (`t=0.4`) | `65%` (`13/20`) | `3,804 vs 2,084` (`7,917 / 6,196`) | `eval_vs_gru_v1_ppo_gru_v2_final.json` |
| **`ppo_gru_v3` (best u135)** vs Lua | `60Hz`, `winBonus=10`, `t=0.4` | **`85%` (`17/20`)** | **`3,856 vs 1,334`** (`8,666 / 6,144`) | **5 KO 胜**，`eval_vs_lua_ppo_gru_v3.json` |
| **`ppo_gru_v3_final`** vs Lua | 同上，第 225 轮终点 | **`75%` (`15/20`)** | **`4,448 vs 1,365`** (`8,635 / 5,552`) | **7 KO 胜**，`eval_vs_lua_ppo_gru_v3_final.json` |
| **`ppo_gru_v3_final`** vs `v2_final` | 跨代自博弈 (`t=0.4`) | **`85%` (`17/20`)** | **`6,345 vs 2,290`** (`7,710 / 3,655`) | 4 KO 胜 + **1 局满血零封**，`eval_vs_gru_v2_ppo_gru_v3_final.json` |

### 多难度防过拟合体检（`youmu_ppo_gru_v3`，20 局，`temp=0.4`）

核查 `sabot_wakeup.lua` 与 `graze_action_xrange.lua` 发现训练默认锁死 `normal`（`sabot_rank=7`，擦弹 30% 转防且带 1–12 帧延迟），故对未见档位补做盲测：

| Lua 难度档位 | 性质 | 胜率 | 均血 (P1 vs P2) | KO 胜 | 实证文件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `normal` | 训练档 | **`85%` (`17/20`)** | `3,856 vs 1,334` | 5 KO | `eval_vs_lua_ppo_gru_v3.json` |
| `human` | 未见拟人档 | **`75%` (`15/20`)** | `2,902 vs 1,266` | 8 KO | `eval_vs_lua_human_ppo_gru_v3.json` |
| `hard` | 未见困难档 | **`70%` (`14/20`)** | `3,185 vs 1,384` | 5 KO | `eval_vs_lua_hard_ppo_gru_v3.json` |
| `super` | 未见零放水神 AI | **`65%` (`13/20`)** | `3,419 vs 1,443` | 6 KO | `eval_vs_lua_super_ppo_gru_v3.json` |

- **实机回放观察与短板根因**：通过新增的 `export-replay.mjs` 导出 `.rep` 在 `th123.exe` 观看发现，`v3` 虽对零放水 `super` 仍有 `65%` 胜率，但打法怪异（无连段、压制与规范立回，偏向利用单一无卡组脚本盲区），且带 20 张卡组实测 `0:2` 暴露短板——根因在于 `kl_coef` 退火过低、缺取消/硬直/手牌特征、训练无卡组及纯血差超时奖励，待 `v4` 同步引入多难度、卡组与特征补全。
