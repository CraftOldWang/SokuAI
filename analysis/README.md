# 训练局面与评测

这里既有生成训练样本的代码，也有衡量模型表现的代码。两者共用同一种局面快照，能让不同模型从同一帧开始对战。结果通常写入 `output/analysis/`。

## 按问题找入口

| 想知道什么 | 从哪里看 |
| --- | --- |
| 训练时怎样选取局面、排除评测录像？ | [pressure/training-snapshot-pool.mjs](pressure/training-snapshot-pool.mjs)，数据导出和并行训练环境都调用它 |
| 打中对手后能否接上连段？ | [combo/](combo/eval-combo-benchmark.mjs)，包含起手局面、连段示范和评测 |
| 如何测试压制与起身攻防？ | [pressure/](pressure/eval-pressure-benchmark.mjs)，也负责生成专项训练局面 |
| 如何测试立回和抓受身？ | [neutral/](neutral/eval-neutral-benchmark.mjs)、[tech-catch/](tech-catch/eval-tech-benchmark.mjs) |
| 导出对战录像时统计了什么？ | [combat-audit.mjs](combat-audit.mjs)，由 [ml/export-replay.mjs](../ml/export-replay.mjs) 调用 |

## 版本实验与本地材料

- 根目录的 `run-v*`、`forensic-v*`、`report-v*` 分别用于运行特定版本的实验、追查对局细节和生成报告。复现某一版时再看对应文件。
- 本地的 `coach/` 对比模型与真人的对战行为。`build-master-*`、`train-round3b.py` 等是特定训练实验的入口。
- `cleista-readable/`、`wakaru-*/`、`.wakaru-tools/` 保存早期研究网页播放器的代码副本和工具。`headless/` 与 `rep-ml/` 是早期无画面运行和录像学习实验。当前对局入口在 [battle/environment.mjs](../battle/environment.mjs)。
- 本地文件比公开仓库多。例如 `benchmarks/held-out/held-out-replays.json` 是留作评测的录像清单，BC 训练会读取它。
