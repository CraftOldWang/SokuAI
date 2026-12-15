# 从真人录像到可播放的妖梦对局

以下命令在仓库根目录执行。开发环境为 Node.js 24、Python 3.12、NumPy 2.1.3、PyTorch 2.11.0。先用 CPU 验证流程。

选择试验方向前先看[实验记录](EXPERIMENTS.md)，其中列出了已跑的对照、失败原因和重试条件。

<a id="modules"></a>

## 训练模块怎么分工

启动一代联盟时，`ml.train.league` 决定训练谁、和谁打，`ml.train.stages` 负责启动、续跑和冻结，`ml.train.cli` 按配方调用训练器。单独做切卡、掩码或速度实验也可以直接使用同一个 `train_stage`。

| 要改的行为 | 从哪里开始 | 怎么验 |
| --- | --- | --- |
| 谁进入联盟、如何继承历史 | [联盟入口](../ml/train/league.py) | 核对每代 `pool.json` 的角色、权重和对手摘要 |
| 已有对手抽到多少次 | [对手采样](../ml/sampling/league.py) | 看 `league.json` 的实际胜负与下轮概率，超时另计 |
| 续训、计时、存档校验 | [共用训练流程](../ml/train/stages.py) | 对齐 `plan.json`、`updates.jsonl` 和 `frozen.json` |
| 主动作、延迟和切牌概率 | [Python 策略](../ml/networks/policy.py)与 [Node 推理](../agents/neural/neural-agent.ts) | [跨语言对照](../tests/training/test_cycle_head.py)覆盖 55 个主动作的切牌许可和 12 种延迟与切牌编码 |
| 能否出招、每帧按什么 | [宏动作](../macro/index.ts)和[控制器](../agents/neural/macro-controller.ts) | [模拟器测试](../tests/agents/cycle-head.test.ts)核对按键与实际出招 |
| 新的针对打法或评分 | [脚本规则](../tools/tactics/)和[固定对手评测](../tools/league-benchmark.ts) | 冻结模型，固定脚本版本和种子，交换席位 |

**兼容性**　[训练进程协议](../contracts/worker-protocol.json)从 v6 升到 v7，增加切卡标志和每场比赛的胜负回传。Python 采集端和 Node 工作端需要配套更新。两端从[动作定义](../contracts/actions.json)读取动作数和延迟档数。旧妖梦策略仍可使用独立切卡动作。换成条件切卡头时，使用与该头对应的数据和权重。

[架构测试](../tests/architecture/)检查跨层引用和战斗核心隔离。[回归指南](../tests/README.md)给出完整命令。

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

Track 2 的九块布局在默认顺序后追加 `combat-state,move-timing`，十块布局再追加 `projectile-threats`。三种布局依次有 211、353、453 个连续值，28、32、32 个离散编号，另有 16 个物件有效位。消融 `cards` 后，`combat-state` 仍保留双方手牌数量、己方牌库余量、对手卡槽费用和首牌支付条件。

招式时长使用对数缩放，缺失时写入 -1。剩余有效帧跳过多段攻击的间隔。判定框间距以攻击者前方和上方为正，横纵分别除以 1280 和 600。`edgeSource` 的 0、1、2、3 依次表示缺少判定框、当前攻击框、下一有效姿势的攻击框、当前受击框。最近四个敌方物件与敌方弹幕簇共用 V5 筛选条件。

```sh
python -m ml.train.cli --recipe ml/train/recipes/youmu_bc_v1.json --out output/tutorial/bc --override datasetPath=output/tutorial/data --override device=cpu --override updates=100
python -m ml.train.cli --recipe ml/train/recipes/youmu_ppo_v1.json --out output/tutorial/ppo --init-weights output/tutorial/bc/checkpoint.pt --override klCoef=0.02 --override updates=100 --quiet
python -m ml.train.cli --recipe output/tutorial/ppo/recipe.snapshot.json --out output/tutorial/ppo --resume output/tutorial/ppo/checkpoint.pt --override updates=50 --quiet
python -m ml.train.cli --recipe ml/train/recipes/youmu_grpo_v1.json --out output/tutorial/grpo --init-weights output/tutorial/bc/checkpoint.pt --override updates=20 --override workers=2 --override envsPerWorker=2 --override groupSize=4
```

默认妖梦配方用 `mainstream`，训练与自动评估使用相同的 20 张牌。动作、观测指纹变化后需重新导出数据。新版策略分开编码双方的动作和手牌，旧版共享嵌入表检查点需重新训练。

导出器写出 `health.json` 后执行健康检查。清洗前和写盘后的非有限值、越界编号均须为零，连续值绝对值须不超过 10，抽样攻击边界至少一次且错失率不超过 2%。报告列出每列的分布与所有常数列。豁免未出现角色的零独热位、半灵固定标记，以及从未出现的第三、第四敌簇和第二己簇的零值列。妖梦导出还允许己方防御点恒零，已知对手名单不含角色 13 时允许对手防御点恒零。仅对完整的 R4 高分 300 场清单，允许己方姿势护甲、第二和第三敌簇不可擦标志恒零，且对手护甲和第一敌簇不可擦标志须有变化。其他常数列均会使导出命令以非零状态退出。小样本也适用此检查，保留产物供排查。

基础保持和持续前冲每帧可重新决策。BC 只用训练分区估计均值和总体标准差，标准差下限为 0.001。两端标准化后限幅至 ±10，实体有效位保留原值。

BC 按监督行数均衡打乱的连续窗口，默认 `bcLanes=64`、`bcWindowSteps=64`，验证时跨窗口保持同一局的记忆。默认采用 AdamW（`weightDecay=0.0001`）和余弦学习率。宏损失和多选延迟损失分别求加权平均，后者乘 `delayLossWeight=0.5`。可用 `waitWeight` 调整等待样本，用 `classWeights` 按宏编号提供 55 个正权重。

有验证集时，BC 以宏准确率和攻击 F1 的均值选出 `best.pt` 和 `best_actor.json`。缺少攻击标签时按宏准确率选择。看板数据包含 `validation.json` 和 `bc_health.json`。就绪检查要求最佳模型的攻击 F1 和召回率均至少 0.35，非零延迟召回率至少 0.15，有敌方弹幕时与无敌方弹幕时的攻击率之比在 0.5 到 2 之间，最小批次至少有 64 条监督。缺少验证覆盖时相应检查失败。两项健康报告都保留失败结果供排查。

每次调用新增 `updates` 次更新。在线算法每个环境采集 `stepsPerUpdate` 次决策。每批训练 `epochs` 轮。GRPO 的环境总数须为 `groupSize` 的整数倍。默认 `device=auto` 优先使用 CUDA，可指定 `cpu` 或 `cuda`。`--quiet` 降低进程优先级，最多使用 2 个计算线程、4 个工作进程和 65% 显存，每次更新后默认休息 150 毫秒，可用 `quietCooldownMs` 调整。

`--init-weights` 加载相同网络结构的权重，`klCoef` 大于零时在线训练以起始策略为冻结参考。每隔 `saveEvery` 次更新及结束时写入 `checkpoint.pt` 和 `actor.json`。`--resume` 恢复相同算法的权重、AdamW 或 SGD 状态、更新编号和冻结参考，重新开局。看板读取 `updates.jsonl` 和 `metrics.jsonl`。胜率按已决出胜负的比赛计算，尚无结果时显示 0，可同时查看 wins 和 losses。

### 条件二元切卡头

使用妖梦 V5 导出器时加 `--cycle-head`，在 BC 和 PPO 配方中设置 `"cycleHead": true`。权重通过模型指纹区分。旧模型仍按原先的 55 个互斥动作选招。

启用后主头屏蔽 52。槽 52 保留为换牌可用位。主动作 m 选定后，从一个线性层的第 m 行取得换牌 logit。切卡只叠加在决策首帧，允许等待、方向移动、普通跳跃和必杀的方向前缀。即刻按下攻击键时，引擎会优先处理切卡并吞掉攻击。检测到能立即发动的必杀时，控制器也会关闭该步切卡。攻击期间持有两张以上手牌时，WAIT 最多保持两个有效帧，以便松键后再次切卡。

回放保留主动作，`flags.u8` 的位 4 记录同帧换牌回执。BC 只在执行器支持的组合上训练，`cyclePositiveWeight` 是正样本权重，`cycleLossWeight` 是这一项损失的系数。两项默认均为 1。验证报告给出可选行数、正样本数、预测次数、精确率和召回率。示范窗口继续监督主动作和延迟，须从相同切卡配置的数据重新提取。

在线采样把延迟和二元选择编码成 `delayBucket + 6 * cycle`，用于执行和重算动作概率。PPO 的熵与 KL 覆盖全部允许的组合。没有换牌机会时，切卡概率固定为 0。评测与实机比较时用同一模型、卡组、规划器和温度，实机默认温度为 0。

### 通用角色的蓄力与飞行

新导出的 Generic V3 采用 `holdCadence=1`，每帧都可松开蓄力键或改变飞行方向。`basicHoldCadence` 仍独立决定移动、防御和持续前冲的间隔。旧通用模型缺省 `holdCadence` 时沿用 4 帧。若要复现旧节奏，导出器接受 `--hold-cadence 4`。联盟命令按数据集、检查点和模型指纹核对两项设置。

### 滚动对手池

以下命令从本地 TR 和 Web 清单生成分角色训练集。每位陪练有自己的模型。默认仅使用 TR，有独立的三份分区文件后可通过 `--include-web` 同时选用 Web。缺少独立分区时会在读取回放载荷前排除 Web 清单中全部 ID 与文件大小。各 Web 清单按原始分组独立计算保留集后取并集。TR 使用目录和日期分组，按固定散列额外留出约一成组，同组只分给一个角色。清单保留双方牌组和校验摘要。`--paired-only` 复现首轮只选完整成对输入字的语料，省略后也接受有末帧号的回放。

```powershell
node tools/build-training-manifest.ts --out output/league/manifests --per-character 100 --paired-only
python -m ml.train.league export --characters 13,1 --quiet
python -m ml.train.league anchors --characters 13,1 --quiet
python -m ml.train.league evolve --characters 13,1 --counters 13 --main output/route3/runs/ppo_r3_p1 --quiet
python -m ml.train.league export --quiet
python -m ml.train.league anchors --quiet
python -m ml.train.league evolve --previous output/league/gen-01 --counter-count 2 --quiet
```

新一代的 `--main` 接收同时包含配方、检查点和 actor 的妖梦 PPO 目录。`--previous` 读取上一代的主策略、冻结历史和克星。指定 `--out` 可把各实验放进不同目录。复用已完成的阶段会核对训练计划与权重摘要。每轮最多自动挑选三个克星，先分别只练对当前妖梦，再冻结并加入对手池。可用 `--counters` 指定角色，或用 `--counters-only` 先检查克星。每名角色的训练特征顺序、身份与 `macroMode` 保存在对应配方中。同一编号的妖梦可以使用专用或通用执行器。

训练数据的健康报告在 `datasets/c编号/health.json`。BC 训练会在 `anchors/c编号/bc_health.json` 保留就绪门槛和验证指标。未通过 BC 就绪门槛的策略若仅用于探索性 PPO，需要显式给出 `--experimental-bc`。原有门槛和检查结果保留。

录像导出支持 `python -m ml.train.league export --characters 8 --workers 5`。每片固定十个视角，多个进程并行处理后按原顺序合并。续跑可以改变并发数，仍会核对已经完成的分片。静音模式每个角色只用一个导出进程。在同一个角色目录中，一次只启动一个导出任务。

自动挑选克星时，默认只从已通过 BC 就绪检查的角色启动 PPO。可用人数不足时按实际人数运行，其他冻结陪练仍然参与对局。`--counter-count 0` 可单独开展规则脚本或镜像训练轮次，`--counters` 显式指定的角色优先。

连续运行多代可加 `--generations 3`。这时 `--out` 是系列目录，里面按实际代号生成 `gen-XX` 子目录。上一代的冻结模型和脚本自动继承，自动选择的克星按每代新战绩重排。单代命令的 `--out` 仍直接指向该代目录。中途退出后用相同命令继续。例如全 20 名陪练就绪后，以下命令从第一代复训分支再训练三代。

```powershell
python -m ml.train.league evolve --previous output/league/ab-script --out output/league/series --generations 3 --both-sides --counter-count 1 --mirror-counter --tactic tools/tactics/block-first.tactic.json --quiet
```

联盟导出默认使用 `--compact --resume-shards`，只保存新训练器使用的列，每十个视角落盘一次。重启后重新运行相同命令会复核清单摘要、特征布局与分片列长度，从未完成的分片继续。PPO 最多每五次更新保存一次。训练中断时，重新运行相同阶段会将检查点后多写的日志备份在 `before-resume-*` 目录，再恢复已有的优化器、采样状态和更新编号。未完成的战局会重新开局。

每个 BO3 使用固定对手。每代先随机排序所有成员，各派发一次。之后按真人 BC 35%、历史妖梦 20%、克星 30%、变体 15% 分配基础权重，组内均分。变体复用对应 BC 权重，改变温度、延迟温度和训练组中有记录的牌组。PFSP 根据每个对手独立统计的胜率乘以 `0.1 + (1 - p)²` 后整体归一化。p 使用一胜一负先验，平局计半胜，超时只计次数。每次更新后仅改变随后新抽取的对局，已排队的对手保留。固定基础权重对照可加 `--uniform`。

在同一批对手上比较抽样方式时，用 `refit` 读取原来的起点、对手和预算。默认继承主策略种子和抽样方式。`--uniform` 固定各组比例，`--pfsp` 动态抽样，两项互斥。`refit --seed` 直接指定主策略种子，`evolve --seed` 指定生成本代各阶段种子的基数，默认 7。

```powershell
python -m ml.train.league refit --previous output/league/gen-05 --out output/league/check-fixed --uniform --seed 538
python -m ml.train.league refit --previous output/league/gen-05 --out output/league/check-pfsp --pfsp --seed 538
```

两组的 `pool.json` 应相同，`main/plan.json` 只有 `pfsp` 不同。若保持同一批克星只换训练种子，两次都从同一个 `--previous` 复训。见[第五代对照](EXPERIMENTS.md#gen5)。

每代的 `pool.json` 列出角色、载入路径、摘要和初始权重。`main/league.json` 持续记录各成员的胜负、平局、超时和下一批采样概率。主策略、克星的网络参数与联盟计分同时写进各自检查点。

新训练阶段的 `frozen.json` 还记录 `cost`。其中 `elapsedSeconds` 是本次训练子进程的实际用时，包含启动、验证、静音冷却和写盘。`updateSeconds` 累加在线采样与更新用时，BC 时只累计优化用时。比较等预算 PPO 优先看 `decisions / elapsedSeconds`，另看帧数和完整比赛数。断点续训时从 `fromStep` 后的更新开始统计，旧结果直接复用时保留原记录。

在 `evolve` 时加 `--both-sides`，新开的每场比赛会按种子抽取学习方席位，角色、卡组和奖惩随席位一起交换。旧配方默认学习方在 1P。用 `refit` 对比时沿用原设置，单独加该参数可研究换边的影响。

默认通用角色使用仿真规划。冻结模型只需依采样排名检查候选宏，选中后补齐该宏所有合法延迟。全量掩码仍用于训练学习方。静态版本可用 `--planner static` 对照。以下审计用随机合法动作覆盖少用招式，宜同时检查逐角色的拒绝与中断数。

```powershell
node tools/league-static-audit.ts --model output/route3/runs/ppo_r3_p1/actor.json --count 1000 --out output/league/static
node tools/league-benchmark.ts --model output/league/gen-01/main/actor.json --panel tools/league-panel.json --games 2 --temp 0 --save-replays 1 --out output/league/eval-01
```

每对比赛共用开局种子并交替席位。对比模型时沿用同一份对手清单、推理温度和种子。脚本错误写进 `invalid`，统计对照时仅使用双方都完成的配对。回放保存在指定目录并逐帧校验。切卡统计区分按键、真实换牌、623C 中换牌、623C 转 602/605 和换牌后转 602/605。

对条件头模型，`--disable-cycle` 关闭所有二元切牌，`--wait-cycle-only` 仅保留 WAIT 对应的切牌。两者都沿用原模型的主动作头和执行节拍。普通版的动作 52 可以单独切牌，需要使用它自己的训练权重。

用 `--mirror-counter` 可从当前主策略再初始化一名妖梦陪练，对战冻结的原策略。某个克星在训练里从未战胜目标时，保留这次试验记录，跳过该成员。没有合格克星时按比例分配其余组的权重。`pool.json` 的 `trials` 列出训练结果，强度比较仍使用独立的固定对手组。

### 用脚本寻找反复出现的弱点

先冻结目标模型。让 LLM 写几组短规则，读完 `feedback.json` 和失败回放再写下一版。模拟器只接受声明式 JSON，逐帧执行由本地控制器负责。每次修改另存一个候选文件，以 `parent` 指向旧版。无需接入在线模型服务。

1. 每个候选写 `name`、`charId`、`rules`。每条规则有名字、`when` 条件、按优先级排列的 `actions` 和可选 `delay` 帧数。宏名称和延迟取自动作契约。按顺序尝试匹配规则中的合法宏。显式写入 `WAIT` 可停止尝试低优先级规则。
2. 条件取自当前画面或已发生的事。常用字段有距离 `distance`、高度 `height` 和 `enemyHeight`、动作编号 `self` 和 `enemy`、动画帧 `elapsed` 和 `enemyElapsed`、对手动画分支 `enemySequence`、距上次防御或受伤的帧数 `recentBlock` 和 `recentLoss`、双方未造成伤害的帧数 `sinceDamage`。动画帧会随分支切换而重置。`enemyActionAge` 按对手保持同一动作编号的实际帧数计时。用数字判断相等、两元素数组判断闭区间、`{"oneOf":[200,305]}` 判断集合。完整字段见 `agents/scripted/rules.ts`。
3. `feedback.json` 汇总每个候选的胜负、超时、每千帧净伤害、常被打开防守的规则和受击片段。双方各自超过 50 帧没受伤后发生的首次失血记为一次开口。表中记录受击瞬间的动作和最近一次攻击，弹幕、取消和削血可能跨招。定位时看对应的 `.rep` 与 `results.json`。让 LLM 说明想破哪一种局面、上一次为何失手，再改规则。把进入测试前从未用过的种子留给复测。
4. `--base` 可指定一个旧版妖梦 GRU 模型。脚本只在规则命中时接管，其他决定由原模型以温度 0 作出。候选组须包含 `{"name":"control","charId":5,"rules":[]}` 作为无干预对照。`--only` 选一个候选时会自动带上对照。纯脚本支持 20 个角色。

```powershell
node tools/test-tactics.ts --model output/cycle/ppo/actor.json --scripts tools/tactics/round1.json --games 2 --seed 71231 --out output/tactics/first
node tools/test-tactics.ts --model output/cycle/ppo/actor.json --scripts tools/tactics/round2.json --games 2 --seed 71231 --out output/tactics/second
node tools/test-tactics.ts --model output/cycle/ppo/actor.json --scripts tools/tactics/round3.json --base output/route3/runs/ppo_r3_p1/actor.json --games 2 --seed 71231 --out output/tactics/hybrid
node tools/test-tactics.ts --model output/cycle/ppo/actor.json --scripts tools/tactics/charge.json --games 4 --seed 851327 --cap 32000 --out output/tactics/search
node tools/test-tactics.ts --model output/cycle/ppo/actor.json --scripts tools/tactics/charge.json --only safe-check --games 20 --seed 452031 --cap 32000 --out output/tactics/validation
node tools/audit-tactic.ts --folder output/tactics/validation --name safe-check --out output/tactics/audit.json
```

每个种子换边两场。以脚本视角记胜负。已验证的纯脚本 `tools/tactics/safe-check.tactic.json` 可直接作为 `--tactic` 的参数。它针对切卡版妖梦的中距离前冲及蓄力 6A，脚本开发组 3 胜 1 负，独立复测 12 胜 8 负，左右各赢 6 场。其他模型上的效果需重新实测。

新候选入池前，两次评测须使用同一份目标和候选、同一个基底模型、相同温度与帧上限、互不重叠的种子。开发组至少赢一次。复测组只测一个预选候选，至少四场，两侧都要赢过且总胜率至少一半。混合脚本的开发组成绩须不低于对照，复测组须胜过对照。候选或对照有截断时跳过晋级。该门槛用于筛选陪练，另用新打法检验主策略。

```powershell
node tools/freeze-tactic.ts --dev output/tactics/search/results.json --validation output/tactics/validation/results.json --name safe-check --out output/tactics/safe-check.tactic.json
python -m ml.train.league refit --previous output/league/gen-01 --out output/league/ab-script --tactic output/tactics/safe-check.tactic.json --quiet
```

`refit` 沿用同一代主策略的初始权重、预算和训练种子。新增脚本与已有克星平分该组基础权重。输出目录保留 `comparison.json` 和复训后的 `pool.json`，可直接用作 `evolve --previous` 的起点。`evolve --tactic 文件` 会把该成员加入下一代并由后代继承。两种命令均可多次指定 `--tactic`。保留另一个脚本变体只作测试，分别报告对已训练脚本的变化和对新打法的变化。

对手学会提前出 66A 后，旧脚本的 623C 会被打断。`block-first` 改为先防、抓收招，遇到 22B 或 22C 时尝试前冲或高跳。它和 `safe-check` 都可以独立运行。下面的命令在同一目标、种子与席位上直接比较两者。加入下一轮可指定 `--tactic tools/tactics/block-first.tactic.json`。某个脚本加入联盟后，单列它的成绩，另留未入池的打法检查迁移。

```powershell
node tools/test-tactics.ts --model output/league/ab-script/main/actor.json --scripts tools/tactics/response-pair.json --seed 5026309 --games 20 --cap 32000 --out output/tactics/pair-script
node tools/test-tactics.ts --model output/league/ab-script/main/actor.json --scripts tools/tactics/response-pair.json --seed 5026309 --games 20 --cap 32000 --temp 0.55 --out output/tactics/pair-script55
```

单个纯规则模板可以用 `--characters all` 在 20 名角色上试打，或指定逗号分隔的角色编号。每个实例使用单独的名称和指纹。例如 `guard-c1` 是魔理沙，`guard-c11` 是射命丸文。模板沿用对手动作编号，换的是脚本方角色。已复测的魔理沙对手可用 `--tactic tools/tactics/guard-c1.tactic.json` 加入，文的脚本可留作跨角色测试。

```powershell
node tools/test-tactics.ts --model output/league/ab-script/main/actor.json --scripts tools/tactics/guard.json --characters all --seed 1530021 --games 2 --cap 32000 --out output/tactics/character-screen
node tools/test-tactics.ts --model output/league/ab-script/main/actor.json --scripts tools/tactics/guard.json --characters 1,11 --only guard-c1 --seed 11429371 --games 20 --cap 32000 --out output/tactics/marisa-check
```

### 对齐不同模型的成绩

固定组使用 `tools/league-panel.json`。另有 `tools/league-transfer-panel.json`，使用前一组未纳入的 12 个角色脚本。每一组内对比时保持对手、开局、温度一致。以下命令只计入所有模型在相同种子下两边都打完的比赛，同时给出因错误、超时和配对不全而排除的数量。

```powershell
python -m tools.compare_league output/league/eval-01 output/league/eval-memory output/league/eval-clear --out output/league/round-comparison.json
```

### 补充稀有卡组

出现 `macro-context` 中改卡槽恒定时，可用 `node tools/league-supplement.ts --minimum 6` 从未使用的 TR 对局组挑选补充录像。输出的 `enriched/index.json` 按角色列出原始和补充后的覆盖场数。头四项对应各技能槽的改卡，后四项还计入同槽基础卡。抽到某张卡仍需要实际使用才能产生技能变化，补充后照常检查数据与动作可达性。

将失败的导出目录独立保留后，用 `python -m ml.train.league export --enriched --characters 10,11 --quiet` 重新导出。已有通过检查的角色可继续使用原始清单。选取风格卡组时会核对导出时的清单摘要。

### 专项切卡对照

**比较普通切卡和条件切卡。** 以下命令用现有条件版配方给两组安排相同的 BC 步数、PPO 采样总量和并发。普通数据取自未启用 `--cycle-head` 的导出。两组的录像 ID、侧别、回合顺序、分区和示范清单须匹配，决策行数随动作表示而变。输出路径以包含两套本机数据的目录为准。

```powershell
$route = "output/route3"  # 如果普通版数据在另一个工作区，改成该目录的绝对路径
$env:SOKU_WASM_SIMD = "1"
python -m tools.cycle_pair --bc output/cycle/bc.plan.json --ppo output/cycle/ppo.plan.json --ordinary-data "$route/bc_dataset" --ordinary-demo "$route/human_combo_demos" --out output/head-pair --workers 8 --seeds 301 302 --experimental-bc
```

运行时使用 PATH 上的 Node。本轮为 Node 26.15.0。工具用当前规则复查两套导出，报告另存于实验目录。PPO 统一从两组各自的 BC 最后一步 `last.pt` 开始。示例的 `--experimental-bc` 允许将未通过 BC 就绪检查的权重用于这次对照。两组的原始就绪报告均保留。每个 PPO 种子交替两组运行顺序，评测用 `ordinary/ppo-种子/actor.json` 与 `conditional/ppo-种子/actor.json`。

用以下命令验证“623C 过程中把后排分身牌换到牌顶再发动”。固定起手测试只指定 623C 和零延迟，后续由策略自行决定。只统计脚本按相同规则能实际完成取消的起始局面。完整对局另用 `league-benchmark.ts` 验证。

```powershell
node tools/collect-cycle-windows.ts --model output/cycle/ppo/actor.json --out output/cycle/lab
python -m tools.fit_cycle --source output/cycle/ppo --examples output/cycle/lab --dataset output/cycle/bc_data --out output/cycle/timing
node tools/league-card-audit.ts --model output/cycle/ppo/actor.json --model output/cycle/timing/actor.json --out output/league/card-timing.json
```

牌切到顶却没有接出分身时，用 `--compare-timing` 复跑同一批局面。每份条件头模型有三行。原策略为 `observed`。在 623C 动作期间，`stop` 让等待时的切牌在可支付的分身到顶后停止，`early` 还会在此前可切的等待帧尽早换牌。三组都让原策略决定是否发动，检查结果中的 `exposed` 和 `activated`。后两组仅用于找原因，训练和实机另行评测。

```powershell
node tools/league-card-audit.ts --compare-timing --model output/league/gen-04/main/actor.json --model output/league/ab-remilia/main/actor.json --out output/league/cards-timing-final.json
```

教学样本使用独立的角色与距离。模拟器会尝试提前切卡，只有原策略确实发动目标分身的样本才用于正例，同时加入无分身的局面。拟合只更新等待动作对应的一行切卡参数，使用 BC 训练组中的非 623C 局面约束普通场景下的切卡概率。数据目录要有与训练时一致的 `split.json` 和 `acts.i16`。

固定起手的局面缺少前面的交手过程。`cycle-duels.ts` 从双方满血的正常开局开始，由模型自己选择 623C。加 `--teach` 时，模拟器仅在起手后的前 26 帧、等待且可以换牌时示范把付得起的 202 或 205 移到牌顶。只有模型自己接出分身的窗口进入训练样本。去掉 `--teach` 后所有决策均由模型给出，输出对局与机会统计。两次运行使用不同的输出目录。

```powershell
node tools/cycle-duels.ts --model output/cycle/ppo/actor.json --rival tools/tactics/safe-check.tactic.json --rival output/league/ab-script/main/actor.json --rival output/cycle/ppo/mid/actor.json --rival output/route3/runs/ppo_r3_p1/actor.json --holdout output/league/gen-01/main/actor.json --games 16 --seed 640019 --teach --out output/cycle/duel-teach
python -m tools.fit_cycle --source output/cycle/ppo --examples output/cycle/lab --duels output/cycle/duel-teach --dataset output/cycle/bc_data --out output/cycle/duel-fit
```

每个对手各打 `--games` 场并换边。这里的 `--holdout` 是单独指定的验证对手。采集器会保存从每小局开头到最后一个监督点的全部决策观测，训练器按原顺序重建 GRU 状态并核对每个标注位置的原始切卡分数。训练时分别平均固定起手样本和自由开局样本的损失，验证对手不参与拟合。目录中的 `matches.jsonl` 分开记录起手时后排有可支付分身（`hidden`）、存在早期切牌机会（`canTry`）、到过牌顶（`exposed`）、早期已有合法发动动作（`usable`）和实际换牌后接出分身（`hiddenSuccess`）。

### 跨小局记忆

当 `recurrentSemantics.resetOnRound=false`，BC 会识别相邻的同录像、同视角、连续回合，按整场分配到连续窗口。窗口间带入上段末尾的 GRU 状态，梯度只在当前窗口传播。换比赛或视角时重置，断点记录窗口位置和隐藏状态。控制器会在每小局重建动作执行器和逐帧历史。评测可加 `--clear-memory` 在同一权重上强制清空跨回合记忆。对照时另训一份训练和推理都清空记忆的策略，分开统计首局与后续小局。

同一联盟复现实验时，以下三组分别为原主策略、保留记忆的训练和推理、同一保留权重在评测时清空记忆。每组使用独立输出目录。

```powershell
python -m ml.train.league refit --previous output/league/gen-01 --out output/league/ab-memory --retain-rounds --quiet
node tools/league-benchmark.ts --model output/league/gen-01/main/actor.json --panel tools/league-panel.json --games 2 --out output/league/eval-reset
node tools/league-benchmark.ts --model output/league/ab-memory/main/actor.json --panel tools/league-panel.json --games 2 --out output/league/eval-memory
node tools/league-benchmark.ts --model output/league/ab-memory/main/actor.json --panel tools/league-panel.json --games 2 --clear-memory --out output/league/eval-clear
```

### 静态规划器配置

在线训练配方设置 `"youmuPlannerMode": "static"`，同时启用学习方、妖梦冻结模型及自博弈对手的静态规划。五名 Generic v3.4 对手另设 `"opponentPlannerMode": "static"`。两项默认值均为 `"forecast"`。训练命令可追加 `--override youmuPlannerMode=static --override opponentPlannerMode=static`。评测入口 `ml/eval/benchmarks/eval-bot.ts` 使用 `--youmu-planner-mode static --opponent-planner-mode static`。

`planYoumuStatic(facts, data)` 读取值快照和 PAT 数据，返回每个宏与延迟桶的按键计划。直接调用执行器时，传入 `plannerMode: 'static'`，再调用 `startMacro(state, macroId, DELAY_BUCKETS[index], masks.plans)`。静态模式的半灵计时按当前物件和分身状态估计。后续碰撞、受击或时停可能改变归还时间。

### 采集性能

#### 模拟器与推理分开计时

`SOKU_WASM_SIMD=1` 让新配方和冻结的旧 JSON 模型用 WebAssembly SIMD 计算适用的矩阵层。默认使用原 JS 内核。旧版热更新或共享权重、双精度权重以及输出行数不适合分组的层沿用 JS。每个向量同时累加两行，每行按原始列顺序做双精度乘加，写回时转为 float32。字节码随源码提交，可用 WABT 1.0.37 的 `wat2wasm agents/neural/linear.wat -o agents/neural/linear.wasm` 重建。

```powershell
node tools/bench-simulation.ts --model output/cycle/ppo/actor.json --rival output/league/ab-script/main/actor.json --rival output/league/anchors/c0/actor.json --frames 3000 --rounds 4 --out output/league/bench-sim.json
```

该命令在同一进程交替运行 JS、SIMD 和固定输入重放，默认用静态规划。每轮核对完整双人输入与终态指纹。结果为含过场的模拟帧吞吐，完整训练另看 `updates.jsonl` 中的 `train.total_fps`。计时机上还运行其他任务时，宜交替复测。固定形状的神经矩阵适合这条加速路径。纯录像推进没有模型推理。

#### 是否需要过滤主动作

训练配方可选 `"unmaskPrimary": true`。这个对照只对带条件切卡头的妖梦开放，PPO 使用静态规划。BC 的交叉熵包含表外主动作，PPO 对同一动作集合采样和重算概率。学习方若选择表外招式，执行器发送标准按键序列，模拟器决定按键后果。PPO 按原选择记账。原决策时机、合法招式的延迟和切卡条件仍由规划器提供，表外招式从零延迟开始。表外尝试次数不等于游戏拒绝次数。

冻结陪练可以在出招前按得分顺序试查可行候选。学习方需要对当前动作分布计分。例如三个动作的原概率分别为 60%、30%、10%，屏蔽第一项后，后两项的采样和 PPO 重算概率都是 75%、25%。放开主动作时，第一次选中第一项就尝试该动作，保留原来的 60%。

在 BC 和 PPO 两步都使用 `--override unmaskPrimary=true`，实战评测加 `--unmask-primary`。评测省略该选项可测同一个模型加回主动作掩码后的表现。默认配置继续筛选主动作。为比较训练对掩码的依赖，先按相同录像组、种子和预算从头训练两组。

```powershell
python -m tools.mask_pair bc --recipe output/cycle/bc/recipe.snapshot.json --root output/perf/mask-pair --updates 450 --quiet
python -m tools.mask_pair ppo --recipe output/cycle/ppo/recipe.snapshot.json --root output/perf/mask-pair --workers 2 --envs 24 --updates 80 --seed 301 --quiet
python -m tools.action_mask_audit --dataset output/cycle/bc_data --out output/perf/audit-bc.json output/perf/mask-pair/open/bc/checkpoint.pt output/perf/mask-pair/legal/bc/checkpoint.pt
node tools/league-benchmark.ts --model output/perf/mask-pair/open/ppo-301/actor.json --unmask-primary --panel tools/league-panel.json --games 2 --temp 0.55 --out output/perf/open-test
node tools/league-benchmark.ts --model output/perf/mask-pair/legal/ppo-301/actor.json --panel tools/league-panel.json --games 2 --temp 0.55 --out output/perf/legal-test
```

配对命令会依次运行 `open` 和 `legal`，并确保各自使用对应的 BC 检查点。BC 未通过就绪检查时，探索性 PPO 实验可加 `--experimental-bc`。脚本对战命令同样接受 `--unmask-primary`。

要单独测 PPO 的影响，给 `ppo` 命令追加 `--bc-arm open` 或 `--bc-arm legal`。两组使用同一个冻结 BC，只有 PPO 的主动作筛选不同。比如 `--bc-arm open --seed 302` 会复用配置一致的 `open/ppo-302`，将另一组存到 `legal/ppo-302-from-open`。评测时可用同一套筛选，或分别用两种推理设置做交叉比较。

验证脚本按完整小局重建隐藏状态。报告同时给出未过滤首选落在表外的占比、两个采样温度下的表外概率质量、重新过滤前后的准确率。三项都以可监督的回放决策为样本。实战评测另报 `unplanned`，并保留超时计数。只要宏执行仍需规划器，这项实验就只回答筛选对训练的影响。

#### 受击硬直期间的按键

给 `league-benchmark.ts` 加 `--audit-inputs`，在每场的 `inputs` 中查看 `hitstun`、`guard`、`knockdown`、`other`。受击取动作编号 50 到 96，含其中的命中停顿。倒地和防御分开统计。`decisions` 表示本帧重新选招，`attemptedOutside` 是超出原始可选集合的次数，`attackChoicesOutside` 只计其中的攻击宏。实际按下 A/B/C 的帧数为 `abc`，其中受身、延续之前指令的帧可分别看 `abcFromTech`、`abcOnContinuation`，两项可能重叠。

```powershell
$model = "output/league/gen-04/main/actor.json"
node tools/league-benchmark.ts --model $model --panel tools/league-panel.json --games 2 --temp 0.55 --seed 306001 --audit-inputs --out output/check-static
node tools/league-benchmark.ts --model $model --panel tools/league-panel.json --games 2 --temp 0.55 --seed 306001 --audit-inputs --planner forecast --out output/check-forecast
node tools/league-benchmark.ts --model $model --panel tools/league-panel.json --games 2 --temp 0.55 --seed 306001 --audit-inputs --unmask-primary --out output/check-open
python -m tools.action_mask_audit --dataset output/cycle/bc_data --by-state --out output/check-intent.json output/perf/mask-pair/legal/ppo-301/checkpoint.pt output/perf/mask-pair/open/ppo-301/checkpoint.pt
```

`--planner forecast` 让本方妖梦改用仿真规划，保留筛选。`--unmask-primary` 保留静态规划的询问时机，只放开主动作。离线 `--by-state` 在同一批录像中对比网络未过滤首选。模型平时跳过的受击段只取导出的首帧做一次假设推理，结果位于 `hitstunSkipped`，不写回循环记忆。`hitstunDecision`、`guardDecision`、`neutralDecision` 分别统计可监督的受击、防御、站立和走动等决策。

#### 完整训练用时

选取已冻结的单工作进程联盟，保留该轮全部对手、牌组、起始策略与随机种子，交替运行 JS 与 SIMD、预测与静态规划。可通过 `--alternate-node` 另传一份可执行文件路径。运行时只为该子进程选择对应版本。

```powershell
python -m tools.bench_league --generation output/league/gen-02 --out output/perf/league-throughput --rounds 2 --warm 2 --steps 6 --quiet
python -m tools.bench_league --generation output/league/gen-02 --out output/perf/turbo-compare --rounds 2 --warm 2 --steps 6 --turbo --alternate-node output/perf/node26/node.exe
```

静音模式使用训练器的静音限制和冷却。Turbo 使用普通进程优先级并将训练冷却归零。两种模式用不同的结果目录。`msPerUpdate` 为预热后采样和训练的平均用时，计时在写日志、存档和冷却之前结束。`runSeconds` 另计整个子进程的启动、预热、冷却和存档。切换规划器会改变部分动作和战局长度，需同时看每秒决策数和实际执行率。

在线 PPO 会先推进已返回结果的进程。每个环境仍采满同样的决策步数，补局按原步号和环境编号抽样。首次分配和同一步有多个空位时，优先均分通用角色。GRPO 按存活分支压缩批次，逐步同步以保留原采样顺序。

看板按更新展示以下指标。比较两次运行时，固定配方、起始权重和种子，跳过预热更新，用总帧数除以对应的累计秒数。

- `rollout.fps` 统计采集阶段每秒推进的战斗帧数。`train.total_fps` 的分母为 `rollout_ms + train_ms`，不计启动、存档和冷却。
- `rollout.worker_imbalance_ratio` 是各进程本次更新步进耗时的最大值除以均值。超过 1.5 倍时看板标红。
- `worker.advance_ms`、`worker.p1_plan_ms`、`worker.opp_plan_ms` 和 `worker.opp_infer_ms` 分别汇总战斗推进、己方决策检查、对手规划和对手网络前向耗时。脚本对手的选招计入规划。各进程并行工作，毫秒数跨进程求和。
- `train.cuda_ms` 用 CUDA 事件记录优化耗时。CPU 训练时为零。

```sh
python -m dashboard.render --metrics output/tutorial/bc/updates.jsonl --out output/tutorial/bc.html
python -m dashboard.server --models-dir output/tutorial
node ml/eval/benchmarks/eval-bot.ts --model output/tutorial/bc/actor.json --matches 1 --out output/tutorial/bc/eval.json
node tools/export-replay.ts --model output/tutorial/bc/actor.json --seed 1 --verify --no-copy-to-game --out output/tutorial/demo.rep
```

实时看板会持续运行，可单独在另一个终端打开。每个实验目录下的 `metrics.jsonl`、`eval.json`、`coach.json`（或 `coach-diagnosis.json`）和 `benchmarks.json` 会自动载入。离线导出时用 `--additional-metrics` 追加其他实验目录。视频转换的依赖见[工具说明](../tools/replay-video/README.md)。

## PPO 与 GRPO

在配方中用 `opponentMix` 设置 `lua`、`scripted` 或 `selfplay` 的权重。`selfplay` 默认加载起始或最近保存的策略，配置 `frozenOpponents` 后从指定的 actor JSON 路径列表中抽取。可用 `snapshotPoolPath` 指定通过来源检查的训练快照池，工作进程按种子抽取起点，显式 `EpisodeSpec.anchor` 使用池内行号。

训练时神经对手默认使用 `opponentTemperature=0.55`。指定快照池时，课程按 `sourceType` 和可选的 `snapshotCategory` 筛选，先选对手角色再按双方角色抽取快照。含自对弈记录的池需提供独立审计的 `snapshotPoolSha256`。默认 `freshStartRatio=0.2`，主动新开局不计入 `snapshot_restore_rate` 分母。无匹配时另计 `snapshot_unmatched` 并从新局开始，`unique_snapshots_used` 记录累计使用的不同快照数。

### PPO 真人连段示范

用与 PPO 相同的 `blockIds` 导出妖梦 BC 数据。回放清单的 `replays` 需包含每份录像的 `id`、`set`、`file` 和 `sha256`。提取器读取 BC 的 `verification.json`、`split.json` 或 `meta.json` 中的分组，也可用 `--split FILE` 提供含 `trainSets` 和 `valSets` 的文件。所有分组记录必须一致。输出目录应为空。

```sh
node ml/datasets/combo/extract-human-demos.ts --dataset output/route2/bc_dataset --manifest output/route2/manifest.json --out output/route2/human_demos --warmup-decisions 10
```

只重演训练组。每个窗口保留同回合最多 10 个前置决策用于 GRU 预热。一个窗口可属于多个池，二进制数据只存一份。高伤害门槛为 2,000，跨身恢复要求在 45 帧内转向并命中。各池窗口数、监督行数及过滤计数见 `meta.json`。

启动 PPO 时加 `--override demoPath=output/route2/human_demos --override demoCoef=0.02`。默认 `demoCoef=0`，训练跳过示范数据。启用后每个 minibatch 有放回抽取 `demoBatchSize=32` 条序列，长度和步长均为 `stepsPerUpdate`。`demoSeed=221` 控制独立随机流，检查点保存其状态。`demoPoolWeights` 可设置 `limit100`、`forced_kd`、`high_damage`、`ch_conversion`、`crossup_recovery` 的相对权重。非空池默认权重为 1，设为 0 可停用。

宏动作和取消延迟分别在有多个合法选项的监督行上计算平均交叉熵，延迟项乘以 `demoDelayWeight=1.0`。独立 Critic 只接收 PPO 价值梯度。`updates.jsonl` 记录 `demo_loss`、`demo_macro_ce`、`demo_delay_ce`、`demo_macro_acc`、`demo_macro_rows` 和 `demo_delay_rows`。

### 快照配额

在已有快照池的配方中加上 `"snapshotSamplingMode": "quota_bag"`，或启动时追加 `--override snapshotSamplingMode=quota_bag`。省略时沿用有放回采样。

- 按来源、类别和对手角色分别洗牌。先取快照再匹配对手，新开局优先补足 `opponentMix` 中欠缺的对手。筛选后的全部 ID 派发完才开始下一轮。360 条池需要实际抽取 360 次快照才能覆盖一轮。
- `snapshotCategoryQuotas` 和 `snapshotCharacterQuotas` 使用正数权重。未指定的项取池中对应样本数。比如 `{"combo_confirm": 220}` 将该类的调度权重设为 220，`{"13": 80}` 将角色 13 的权重设为 80。配额影响抽取先后，每轮每个 ID 仍只用一次。
- `snapshotMaxFrames` 只限制快照开局的帧数，取它和 `horizonFrames` 的较小值。省略时两种开局都用 `horizonFrames`。
- `updates.jsonl` 记录累计覆盖率 `snapshot_coverage_rate` 和重复数 `snapshot_duplicates`，按类别和角色拆分的字段如 `snapshot_category_coverage_rate.combo_confirm`、`snapshot_character_duplicates.13`。续训会核对池摘要和调度配置，恢复洗牌顺序、待派发局和累计统计。

`ml.train.ppo.train` 接收根据 `EpisodeSpec` 重置环境的函数。`ml.train.grpo.train` 接收按同一初始局面和分支编号创建独立环境的函数。组内折扣回报只更新策略。可运行 `python -m pytest -q tests/training/` 检查采样、截断和价值头隔离。

### 教练评测

`contracts/scorecard.json` 定义七项门槛。教练报告中每个模型的 `scorecard` 和看板共用 v2 标准。被动输入占可自由输入帧的比例不超过 65% 即通过，分母为零时显示待定。`passiveShare` 保留被动决策占比，便于分析策略决策频率。缺少输入帧数据的旧评分卡按 v1 显示。

`comboBuckets` 按起手、首击前防守方位置、高度和是否康分为 60 桶。`n` 是已完成的连段数，截断数单列为 `censored`。连段内没有合法空中受身帧且进入 97 或 98 才计强制倒地。满 Limit、强制倒地或 KO 均免计掉连。桶内比率采用 0–1，看板显示百分比。

通过 `--baseline` 为 `ml/eval/coach/ai-coach-audit.ts` 指定含分桶数据的真人基线。新提取的基线与模型复用同一统计器。`comboComparison` 按双方都有样本的桶计算 AI 减真人的差值，双方综合值均按这些桶的真人样本量加权。`humanWeightCovered` 表示重合桶占全部真人样本的比例。旧基线缺少分桶数据时，看板只展示 AI 统计。

## V4.2 的实际训练

V4.2 从 V4.1 的 PPO 恢复点接着训练，训练中混入 Lua 对手、冻结策略和真人录像局面。上面的从零示例用来建立基线。复跑历史实验另需 V4.1 恢复点及其继承配置引用的文件、对手模型、锚点模型、三份局面池和特征一致性验证数据。具体文件名和初始启动参数见[保留的训练脚本](recipes/launch_youmu_ppo_macro_v4_2.ps1)。它记录首次续训的配置，后续断点续跑的并发数可变。

历史脚本保留原始启动参数供查阅。当前四项局面评测位于 `ml/eval/benchmarks/`，教练报告位于 `ml/eval/coach/`。对比模型时固定对手、种子和模拟帧数。
