# 回归测试

在仓库根目录运行，Node 使用仓库所需的 Node 24，Python 使用已安装训练依赖和 pytest 的环境：

```sh
npx tsc --noEmit
python -m mypy --strict contracts metrics ml dashboard
node --test --test-concurrency=2 "tests/**/*.test.*"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 python -m pytest -q tests/
```

| 文件 | 验证的行为 |
| --- | --- |
| `architecture/` | 用 TypeScript 和 Python 语法树检查跨层依赖、战斗核心隔离和循环引用。 |
| `eval/pipeline.test.ts` | 合成策略对战、导出回放、校验帧指纹和评测汇总。 |
| `ml/test_phase4_training.py` | 训练器、跨语言 GRU 推理、二进制协议和检查点。 |
| `battle/engine.test.mjs` | 战斗引擎能逐帧推进，各角色的 AI、牌组和共享招式数据可用。 |
| `macro/actions.test.mjs` | 可选动作、取消时机和实际输入与独立的逐帧回放实现一致。 |
| `macro/features.test.mjs` | 双方视角中的手牌、弹幕和受身状态编码正确。 |
| `data/replay-labels.test.mjs` | 导出器筛选正确的录像与视角，并识别防御、切牌和动作标签。 |
| `data/snapshots.test.mjs` | 快照还原后能重现动作和连段，训练样本遵守来源限制。 |
| `env/sparring-reward.test.mjs` | 陪练按预期防守、追击和受身，双方奖励按实际命中结算。 |
| `env/workers.test.mjs` | 验证快照重置、连段奖励、二进制拆包和观测导出。 |
| `runtime/policy.test.mjs` | 模型能加载推理，采样遵守掩码，评测能选择牌组并记录结果。 |
| `eval/benchmarks.test.mjs` | 压制、连段、立回和受身评测正确隔离样本、计分并生成报表。 |
| `eval/coach.test.mjs` | 教练报告能从回放中识别出招、惩罚和逃脱，并按双方汇总。 |
| `eval/scorecard.test.ts` | v2 被动输入门槛按原始帧数判定，验证决策频率、混合旧数据和零分母。 |
| `eval/stratified-combo.test.ts` | 60 桶起手归因、受身机会、倒地与掉连、真人加权差值和覆盖率。 |
| `training/test_bc.py` | 行为克隆能筛选训练样本、训练模型并导出可用策略。 |
| `training/test_ppo.py` | 截断估值、分组回报、价值头隔离和奖励核算。 |
| `training/test_rollout_parity.py` | 权重同步保留进行中对局的隐藏状态，终局后只重置对应环境。 |
| `training/test_curriculum.py` | 对手与场景采样可复现，两种优化器均能完成训练并生成看板。 |
| `training/test_snapshot_bag.py`、`training/test_snapshot_sampling.py` | 验证 360 条无放回覆盖、配额和前瞻队列续训、真实工作进程的截断帧与指标。 |
| `reports/test_dashboard.py` | 看板能从训练记录生成模型、指标和运行状态视图。 |
| `reports/test_dashboard_live.py` | 看板兼容旧评分卡，正确显示逐帧门槛、连段差值和即时悬停提示。 |

`helpers/` 存放共用的测试数据生成器和独立对照实现；`conftest.py` 配置 Python 测试的导入路径。

完整 Node 回归需要本地引擎、Lua、Cleista、录像和既有模型。新训练与回放冒烟使用合成策略和临时输出目录。

## Generic 静态规划器实测

训练配方中设置 `"opponentPlannerMode": "static"` 可启用非妖梦 Generic v3 冻结对手的静态规划。默认值为 `"forecast"`。

以下 PowerShell 命令在新目录复现五名角色各 21,000 个真实决策的对照和另 21,000 次实战选择。已有输入录像时跳过 `collect`，可直接复测同一批决策。先完成验证，再单独计时，避免负载干扰。

```powershell
$dir = 'output/route2/bench/static_mask'
foreach ($id in 0,2,6,7,13) {
  foreach ($shard in 0,1,2) {
    $common = @('--character', $id, '--shard', $shard, '--count', 7000)
    node tools/route2-static-mask-validation.ts collect @common --directory "$dir/corpus" --seed 58100
    node tools/route2-static-mask-validation.ts score @common --directory "$dir/corpus"
    node tools/route2-static-mask-validation.ts live @common --directory "$dir/execution" --seed 118100
  }
}
node tools/route2-static-mask-results.ts
python -m tools.route2_static_rollout_benchmark
python -m tools.route2_static_rollout_benchmark --report-only
```

`score` 按输入录像重放，检查全量合法集合和延迟位。每个分片的 `*.score.json` 按宏和动作列出差异与样例。`live` 用另一组种子运行静态策略，按执行器实际回执统计成功、拒绝、中断和未结算次数。两者都在静态调用范围内监测仿真操作。汇总脚本校验源码指纹、采样量、分组覆盖和门槛，明细见 `summary.json`。

## 妖梦静态规划器实测

在项目根目录依次运行以下命令。验证脚本用单进程重放 240 份训练录像，并用 v5.3 镜像逐帧核对执行回执。也可分别指定 `--shards 2 --shard 0` 和 `--shards 2 --shard 1`，完成后用 `--shards 2 --merge` 汇总。

```powershell
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
node tools/route2-youmu-validation.ts
python -m tools.route2_youmu_rollout_benchmark
python -m tools.route2_youmu_report
```

报告与原始结果位于 `output/route2/bench/youmu_static_mask/`。三组 PPO 采样均为 4 个 worker，每个 8 个环境。每组按决策数固定妖梦、Generic 和 Lua 对手占比为 28%、42%、30%。
