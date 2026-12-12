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

在仓库根目录运行以下 Python 代码。BC 根据宏动作标签做监督学习。

```python
from pathlib import Path
from ml.datasets import BCDataset
from ml.networks import export_weights
from ml.train import bc
from ml.train.recipes import starter

root = Path("output/tutorial")
policy = bc.train(starter("bc"), root / "bc", BCDataset.load(root / "data"))
export_weights(policy, root / "bc/actor.json")
```

`ml/train/recipes/` 提供 BC、PPO 和 GRPO 的起始配方。`optimizer` 接受 `adamw`（默认）和 `sgd`。每次运行写入配方快照、更新日志、最新报告和模型检查点。检查点保存模型参数，重新启动训练会新建优化器。

```sh
python -m dashboard.render --metrics output/tutorial/bc/updates.jsonl --out output/tutorial/bc.html
python -m dashboard.server --models-dir output/tutorial
node ml/eval/benchmarks/eval-bot.ts --model output/tutorial/bc/actor.json --matches 1 --out output/tutorial/bc/eval.json
node tools/export-replay.ts --model output/tutorial/bc/actor.json --seed 1 --verify --no-copy-to-game --out output/tutorial/demo.rep
```

实时看板会持续运行，可单独在另一个终端打开。每个实验目录下的 `metrics.jsonl`、`eval.json`、`coach.json`（或 `coach-diagnosis.json`）和 `benchmarks.json` 会自动载入。离线导出时用 `--additional-metrics` 追加其他实验目录。视频转换的依赖见[工具说明](../tools/replay-video/README.md)。

## PPO 与 GRPO

`ml.train.ppo.train` 接收根据 `EpisodeSpec` 重置环境的函数。`ml.train.grpo.train` 接收按同一初始局面和分支编号创建独立环境的函数。组内折扣回报只更新策略。可运行 `python -m pytest -q tests/training/` 检查采样、截断和价值头隔离。

## V4.2 的实际训练

V4.2 从 V4.1 的 PPO 恢复点接着训练，训练中混入 Lua 对手、冻结策略和真人录像局面。上面的从零示例用来建立基线。复跑历史实验另需 V4.1 恢复点及其继承配置引用的文件、对手模型、锚点模型、三份局面池和特征一致性验证数据。具体文件名和初始启动参数见[保留的训练脚本](recipes/launch_youmu_ppo_macro_v4_2.ps1)。它记录首次续训的配置，后续断点续跑的并发数可变。

历史脚本保留原始启动参数供查阅。当前四项局面评测位于 `ml/eval/benchmarks/`，教练报告位于 `ml/eval/coach/`。对比模型时固定对手、种子和模拟帧数。
