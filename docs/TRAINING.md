# 从真人录像到可播放的妖梦对局

以下命令在仓库根目录执行。开发环境为 Node.js 24、Python 3.12、NumPy 2.1.3、PyTorch 2.11.0。先用 CPU 验证流程。

## 准备环境

```sh
python -m pip install -r requirements.txt
npm ci
```

从已有本地工程配齐以下依赖，并保留相对路径。单独克隆公开仓库可以阅读训练逻辑和检查 Python 命令行。游戏运行时的来源为 Cleista 2026-11-16 快照及对应的本地模块拆分。

| 本地路径 | 用途 |
| --- | --- |
| battle/core/ 和 agents/lua/runtime/（lua-runtime.mjs 和 lua-bundle.mjs） | 与适配器配套的逐帧模拟、命中判定、角色规则、数据读取和 Lua |
| agents/lua/scripts/youmu/ | 自带 manifest 的妖梦 Lua 策略 |
| vendor/cleista-web/2026-11-16/archive/assets/game/ | 对应版本的角色、特效、天气和卡牌数据 |
| vendor/god-ai/th123ai/script/ | 神 AI 对手脚本 |
| data/web-collect-rep/soku-top10-high/ | 本地 manifest.json 及对应的 replays/ 录像；示例路径可替换 |

## 训练、评测和回放

以下示例使用独立目录保存输出。先将可用于训练的录像放到 `output/tutorial/replays/`。按清单划分数据时，独立排除清单位于 `data/partitions/`，也可用 `TH123_PARTITION_DIR` 指定。

```sh
node ml/datasets/export-macro-dataset.ts --feature-version 4 --workers 1 --replays output/tutorial/replays --out output/tutorial/data
```

默认观测块为 `self,environment,actions,cards,projectiles,myon,macro-context`。导出时可用 `--blocks` 选择子集，配方 `blockIds` 可按任意顺序选取已导出的块。BC 按录像组划分训练和验证样本，同一组的回合和视角始终在一起。仅一个组时全用于训练。用 `BCDataset.load(path, split="val", seed=7)` 读取验证组。

```sh
python -m ml.train.cli --recipe ml/train/recipes/youmu_bc_v1.json --out output/tutorial/bc --override datasetPath=output/tutorial/data --override device=cpu --override updates=100
python -m ml.train.cli --recipe ml/train/recipes/youmu_ppo_v1.json --out output/tutorial/ppo --init-weights output/tutorial/bc/checkpoint.pt --override klCoef=0.02 --override updates=100 --quiet
python -m ml.train.cli --recipe output/tutorial/ppo/recipe.snapshot.json --out output/tutorial/ppo --resume output/tutorial/ppo/checkpoint.pt --override updates=50 --quiet
python -m ml.train.cli --recipe ml/train/recipes/youmu_grpo_v1.json --out output/tutorial/grpo --init-weights output/tutorial/bc/checkpoint.pt --override updates=20 --override workers=2 --override envsPerWorker=2 --override groupSize=4
```

默认妖梦配方用 `mainstream`，训练与自动评估使用相同的 20 张牌。旧版 BC 数据缺少动作指纹时，请用新版导出器重新生成。原有模型继续使用原训练时的 `blockIds` 顺序和网络尺寸。

指定 `snapshotPoolPath` 后，`sourceType` 只抽取对应来源。含自对弈记录的池需提供独立审计的 `snapshotPoolSha256`。

每次调用新增 `updates` 次更新。BC 每次抽取一个最多 `batchSize` 条有效标签的窗口，在线算法每个环境采集 `stepsPerUpdate` 次决策。每批训练 `epochs` 轮。GRPO 的环境总数须为 `groupSize` 的整数倍。默认 `device=auto` 优先使用 CUDA，可指定 `cpu` 或 `cuda`。`--quiet` 降低进程优先级，最多使用 2 个计算线程、4 个工作进程和 65% 显存，每次更新后默认休息 150 毫秒，可用 `quietCooldownMs` 调整。

`--init-weights` 加载相同网络结构的权重，`klCoef` 大于零时在线训练以起始策略为冻结参考。每隔 `saveEvery` 次更新及结束时写入 `checkpoint.pt` 和 `actor.json`。`--resume` 恢复相同算法的权重、AdamW 或 SGD 状态、更新编号和冻结参考，重新开局。看板读取 `updates.jsonl` 和 `metrics.jsonl`。胜率按已决出胜负的比赛计算，尚无结果时显示 0，可同时查看 wins 和 losses。

```sh
python -m dashboard.render --metrics output/tutorial/bc/updates.jsonl --out output/tutorial/bc.html
python -m dashboard.server --models-dir output/tutorial
node ml/eval/benchmarks/eval-bot.ts --model output/tutorial/bc/actor.json --matches 1 --out output/tutorial/bc/eval.json
node tools/export-replay.ts --model output/tutorial/bc/actor.json --seed 1 --verify --no-copy-to-game --out output/tutorial/demo.rep
```

实时看板会持续运行，可单独在另一个终端打开。每个实验目录下的 `metrics.jsonl`、`eval.json`、`coach.json`（或 `coach-diagnosis.json`）和 `benchmarks.json` 会自动载入。离线导出时用 `--additional-metrics` 追加其他实验目录。视频转换的依赖见[工具说明](../tools/replay-video/README.md)。

## PPO 与 GRPO

在配方中用 `opponentMix` 设置 `lua`、`scripted` 或 `selfplay` 的权重。`selfplay` 默认加载起始或最近保存的策略，配置 `frozenOpponents` 后从指定的 actor JSON 路径列表中抽取。可用 `snapshotPoolPath` 指定通过来源检查的训练快照池，工作进程按种子抽取起点，显式 `EpisodeSpec.anchor` 使用池内行号。

`ml.train.ppo.train` 接收根据 `EpisodeSpec` 重置环境的函数。`ml.train.grpo.train` 接收按同一初始局面和分支编号创建独立环境的函数。组内折扣回报只更新策略。可运行 `python -m pytest -q tests/training/` 检查采样、截断和价值头隔离。

## V4.2 的实际训练

V4.2 从 V4.1 的 PPO 恢复点接着训练，训练中混入 Lua 对手、冻结策略和真人录像局面。上面的从零示例用来建立基线。复跑历史实验另需 V4.1 恢复点及其继承配置引用的文件、对手模型、锚点模型、三份局面池和特征一致性验证数据。具体文件名和初始启动参数见[保留的训练脚本](recipes/launch_youmu_ppo_macro_v4_2.ps1)。它记录首次续训的配置，后续断点续跑的并发数可变。

历史脚本保留原始启动参数供查阅。当前四项局面评测位于 `ml/eval/benchmarks/`，教练报告位于 `ml/eval/coach/`。对比模型时固定对手、种子和模拟帧数。
