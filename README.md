# SokuAI · 非想天则妖梦 AI

从真人录像学习妖梦的打法，在无画面对局中通过强化学习继续训练。模型在能做决定时选择移动、招式和取消时机，控制器把决定翻译为逐帧按键。

![从真人录像到妖梦对局的训练流程](docs/soku-training.png)

**当前展示模型为 V4.2 U240。** 本地固定评测中的 190 场三局两胜赢了 130 场。其中标准对手组 61/100，对衣玖 PPO final 为 0/10。对手由脚本和冻结模型组成，这组数据衡量的是指定对手池里的表现。

| 从哪里看 | 负责什么 |
| --- | --- |
| [训练指南](docs/TRAINING.md) | 环境、外部依赖、录像导出、BC、PPO、回放和正式训练配方 |
| [训练模块分工](docs/TRAINING.md#modules) | 联盟、单项实验、训练器和模拟器各负责什么，协议升级时检查哪些地方 |
| [实验记录](docs/EXPERIMENTS.md) | 切卡、联盟、反击脚本、性能和掩码的做法、结果与重试条件 |
| [战斗接口](env/headless.ts) | 推进一帧、读取观察、保存和恢复局面 |
| [实机推理](docs/live-soku.md) | 连接 soku_bridge Wire v4，运行妖梦模型或本地 TCP 自检 |
| [宏动作](macro/index.ts) | 决策窗口、合法动作、延迟取消和输入执行 |
| [数据集](ml/datasets/) | 录像标注、局面快照和 Cleista 连段示范 |
| [训练器](ml/train/) | 按配方运行 BC、PPO 或 GRPO，默认使用 AdamW |
| [评测](ml/eval/) | 四项基准、真人分段、教练报告和战斗审计 |
| [看板](dashboard/) | 读取训练报告，生成 HTML 或提供本地实时页面 |
| [回放导出](tools/export-replay.ts) | 记录双方输入并逐帧验证 .rep |
| [回归测试](tests/README.md) | 依赖边界、训练、推理、对局和回放 |
| [回放转视频](tools/replay-video/README.md) | 把训练结果转成手机可看的 MP4 |

### 本地还有哪些目录

- `battle/` 除公开的战斗接口外，还需配套的运行时模块，位于 `battle/core/`。无画面对局在这里推进。
- `vendor/` 保存外部依赖和本地适配代码。`cleista-web/` 提供招式、卡牌数据和网页播放器，`god-ai/` 提供脚本对手。无画面训练也会读取其中的战斗数据。
- `data/` 保存原始录像，`benchmarks/` 保存冻结评测输入，`models/` 保存七个核心模型，`showcases/` 保存展示录像。
- `output/` 保存新生成的训练数据和报告。`ml/eval/` 里的脚本把结果写入 `output/analysis/`，其中的局面快照等文件还会被训练读取。

公开仓库只包含部分源码。运行时、资源和录像的准备步骤见[训练指南](docs/TRAINING.md)。

## 代码格式化

首次使用，在仓库根目录安装格式化工具。

```powershell
npm ci
uv run --cache-dir .format-cache/uv --no-project --with ruff==0.17.6 ruff --version
```

在 Codex 中打开本仓库，并在 Settings → Hooks 信任项目配置。每轮结束时，脚本自动格式化新增的源码文件和旧文件中本轮改动的语句。文件列表和轮前快照都在本地处理。

脚本跳过已暂存的文件。同一工作区有多个启用 hook 的 Codex 会话重叠时，跳过自动写回。手动编辑或其他工具在同一轮里留下的修改也可能被格式化。
