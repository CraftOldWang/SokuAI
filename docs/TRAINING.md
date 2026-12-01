# 从真人录像到可播放的妖梦对局

以下命令在仓库根目录执行。开发环境为 Node.js 24、Python 3.12、NumPy 2.1.3、PyTorch 2.11.0。先用 CPU 验证流程，大规模训练可换用与显卡匹配的 PyTorch CUDA 构建及 --device cuda。

## 准备环境

```sh
python -m pip install -r requirements.txt
python ml/train_bc_macro.py --help
python ml/train_ppo_macro.py --help
```

从已有本地工程配齐以下依赖，并保留相对路径。单独克隆公开仓库可以阅读训练逻辑和检查 Python 命令行。游戏运行时的来源为 Cleista 2026-11-16 快照及对应的本地模块拆分。

| 本地路径 | 用途 |
| --- | --- |
| battle/{advance-frame,resolve-hits,game-rules,move-data,lua-runtime,lua-bundle}.mjs | 与适配器配套的逐帧模拟、命中判定、角色规则、数据读取和 Lua |
| battle/youmu/ | 自带 manifest 的妖梦 Lua 策略 |
| vendor/cleista-web/2026-11-16/archive/assets/game/ | 对应版本的角色、特效、天气和卡牌数据 |
| vendor/god-ai/th123ai/script/ | 神 AI 对手脚本 |
| output/external-replays/soku-top10-high/ | 本地 manifest.json 及对应的 replays/ 录像；示例路径可替换 |

```sh
node battle/run-mirror.mjs 1200
```

## 跑通一条小训练线

下面使用独立目录 output/tutorial。准备有多组妖梦对局的录像清单，以便按整组分配训练、验证和留出评测。第一次先限制录像数，检查导出的有效样本和分组数量。

```sh
node ml/export-macro-dataset.mjs --schema v4 --replays output/external-replays/soku-top10-high/manifest.json --limit 48 --out output/tutorial/data
python ml/train_bc_macro.py --data output/tutorial/data --out-dir output/tutorial/models --out-tag youmu_bc_demo --epochs 1 --device cpu
python ml/train_ppo_macro.py --bc-ckpt output/tutorial/models/youmu_bc_demo.pt --out-dir output/tutorial/models --out-tag youmu_ppo_demo --workers 1 --envs-per-worker 1 --rollout-steps 64 --chunk-len 32 --updates 1 --device cpu
node ml/export-replay.mjs --model output/tutorial/models/youmu_ppo_demo_final.json --opponent lua --seed 1 --mode full-match --max-frames 20000 --out output/tutorial/demo.rep --verify --no-copy-to-game
```

1. 导出器回放双方逐帧输入，在可决策时刻标注妖梦选择的宏动作与取消延迟。带 set 的清单可以按整组留出评测，避免同组录像跨集合。
2. BC 用真人标签训练 GRU。检查指标文件里的宏动作 F1 和取消延迟准确率。训练产生同名 .pt 和 .json，分别供 Python 和 JS 使用。
3. PPO 让策略实际对战并根据结果更新。一轮更新用于检查训练链路。评估水平时应比较多组种子和多个对手，并分别记录胜负与局面能力。
4. 导出的 .rep 可在游戏中回看。视频转换的浏览器、FFmpeg 和资源要求见[工具说明](../tools/replay-video/README.md)。

## 通用角色 Macro V3

```sh
node ml/export-macro-dataset.mjs --generic-macro-v3 --target-char 2 --min-elo 2300 --manifest output/external-replays/soku-top10-high/manifest.json
python ml/train_bc_macro.py --data output/ml-data/generic-macro-v3-2 --out-dir output/tutorial/models --epochs 1 --device cpu
python ml/train_ppo_macro.py --bc-ckpt output/tutorial/models/char2_bc_macro_v3.pt --out-dir output/tutorial/models --workers 1 --envs-per-worker 1 --rollout-steps 64 --chunk-len 32 --updates 1 --device cpu --rollout-infer-device js
```

V3 使用 `arch: "gru_macro"`、`macroMode: "generic"`、`macroSchema: "generic-macro-v3"`、`featureVersion: 3`。输入为 115 个自身特征、91 个环境特征、48 个动作嵌入值及 80 个卡牌嵌入值，共 334 列。两个 `uint16[N,5]` 手牌文件共用妖梦 V4 的编码规则：0 是填充，卡 ID 0–255 映射到 1–256；双方各用一张 `257×8` 嵌入表。V3 的 PPO 数据包使用 `MGV3`。可将 `--rollout-infer-device` 换成 `same`，或在多任务配置里给每个任务指定对应的 `.pt`。`--generic-macro` 仍导出 V2。V3 导出需要录像清单，读取录像前会应用固定评测集的排除规则，也适用于独立的角色清单。

运行 `node ml/audit-mainstream-decks.mjs` 可从本地五份清单重算主流牌组和衣玖对手分布。脚本在读取录像内容前排除 14 个评测组的 27 个录像 ID 和等大小候选，再按 SHA-256 去重。牌组按 Elo 达到 2300 的一侧计数；衣玖对局按录像计数，内战只计一场。

## GRPO 局面训练

妖梦使用 `--grpo-pool output/analysis/grpo-snapshots-v4-4.json`。对手 V3 使用 `--grpo-pool output/analysis/rival-counterplay-snapshots-v3.json`，训练器按学习角色筛选局面。`--grpo-ratio` 默认为 `0`。启用后，它按普通 PPO 的宏动作步数追加 GRPO 预算，并在每轮收齐完整组。`--grpo-group-size` 默认为 `6`，可设为 `4–8`，`--grpo-horizon` 默认 `180` 个游戏帧。组内共享初始局面，各轨迹分别采样。组内折扣回报只更新策略。

`--uncovered-charge-penalty`、`--gapless-236b-bonus` 和 `--gapped-236-penalty` 默认均为 `0`。局面池旁的 `-audit.json` 记录样本来源、排除结果及模拟验证。

## V4.2 的实际训练

V4.2 从 V4.1 的 PPO 恢复点接着训练，训练中混入 Lua 对手、冻结策略和真人录像局面。上面的从零示例用来建立基线。复跑历史实验另需 V4.1 恢复点及其继承配置引用的文件、对手模型、锚点模型、三份局面池和特征一致性验证数据。具体文件名和初始启动参数见[保留的训练脚本](recipes/launch_youmu_ppo_macro_v4_2.ps1)。它记录首次续训的配置，后续断点续跑的并发数可变。

整场对局评测入口为 analysis/run-v4-2-combat.mjs，局面评测为 analysis/run-v4-2-benchmarks.mjs，汇总为 analysis/report-v4-2.mjs。这些历史实验脚本读取 output/ 下指定的模型和留出集。对比新方法时固定起始模型、对手、种子和模拟帧数，同时看标准对手胜率、压制后的得失血、连段完成率。
