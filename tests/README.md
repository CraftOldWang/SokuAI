# 回归测试

在仓库根目录运行，Node 使用仓库所需的 Node 24，Python 使用已安装训练依赖和 pytest 的环境：

```sh
node --test
python -m pytest -q tests/
```

| 文件 | 验证的行为 |
| --- | --- |
| `battle/engine.test.mjs` | 战斗引擎能逐帧推进，各角色的 AI、牌组和共享招式数据可用。 |
| `macro/actions.test.mjs` | 可选动作、取消时机和实际输入与独立的逐帧回放实现一致。 |
| `macro/features.test.mjs` | 双方视角中的手牌、弹幕和受身状态编码正确。 |
| `data/replay-labels.test.mjs` | 导出器筛选正确的录像与视角，并识别防御、切牌和动作标签。 |
| `data/snapshots.test.mjs` | 快照还原后能重现动作和连段，训练样本遵守来源限制。 |
| `env/sparring-reward.test.mjs` | 陪练按预期防守、追击和受身，双方奖励按实际命中结算。 |
| `env/workers.test.mjs` | 单进程和线程池能重置对局、传输观测与奖励，并运行不同对手。 |
| `runtime/policy.test.mjs` | 模型能加载推理，采样遵守掩码，评测能选择牌组并记录结果。 |
| `eval/benchmarks.test.mjs` | 压制、连段、立回和受身评测正确隔离样本、计分并生成报表。 |
| `eval/coach.test.mjs` | 教练报告能从回放中识别出招、惩罚和逃脱，并按双方汇总。 |
| `training/test_bc.py` | 行为克隆能筛选训练样本、训练模型并导出可用策略。 |
| `training/test_ppo.py` | PPO 和 GRPO 更新、并行采样与断点恢复保持一致。 |
| `training/test_rollout_parity.py` | 逐步比较 JS 与 PyTorch 的推理结果、隐藏状态和对局轨迹。 |
| `training/test_curriculum.py` | 课程训练正确抽取对手和场景，并检查示范数据。 |
| `reports/test_dashboard.py` | 看板能从训练记录生成模型、指标和运行状态视图。 |

`helpers/` 存放共用的测试数据生成器和独立对照实现；`conftest.py` 配置 Python 测试的导入路径。

## 七个核心模型的推理冒烟检查

从 `models/` 加载七个模型，各执行一次前向推理，检查 55 个动作分数、6 个延迟分数和 256 个隐藏状态值均为有限数。

```powershell
node --input-type=module -e "import assert from 'node:assert/strict';import{readdir}from'node:fs/promises';import{loadModel}from'./ml/policy-runtime.mjs';const files=(await readdir('models')).filter(f=>f.endsWith('.json'));assert.equal(files.length,7);for(const f of files){const p=await loadModel('models/'+f),c=Uint16Array.of(1,5,7,9,0),s=p.forward(Float32Array.from({length:p.selfDim},(_,i)=>Math.sin(i)),Float32Array.from({length:p.envDim},(_,i)=>Math.cos(i)),7,11,new Float32Array(p.hiddenDim),c,c),d=p.delayLogits(s.output,s.macroLogits.indexOf(Math.max(...s.macroLogits)));for(const [a,n]of[[s.macroLogits,55],[d,6],[s.hNext,256]])assert.ok(a.length===n&&a.every(Number.isFinite));console.log(f,'PASS')}"
```
