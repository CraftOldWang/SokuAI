# 训练局面与对局评测

## 根目录共享

| 文件 | 用途 |
| --- | --- |
| [README.md](README.md) | 本目录的文件索引。 |
| [combat-audit.mjs](combat-audit.mjs) | 对比相邻两帧，统计普通技、蓄力、轮卡和符卡启动次数。 |
| [forensic-extension.mjs](forensic-extension.mjs) | 跟踪破防、反击和符卡后续，记录触发这些结果的对局事件。 |
| [forensics-core.mjs](forensics-core.mjs) | 从指定玩家视角回放对局，累计攻防事件。 |
| [master-replay-pool.mjs](master-replay-pool.mjs) | 汇集高手录像，核对训练快照对应的录像来源。 |
| [match-data.mjs](match-data.mjs) | 按参战角色组合加载并缓存对局数据。 |

## `coach/`

| 文件 | 用途 |
| --- | --- |
| [ai-coach-audit.mjs](coach/ai-coach-audit.mjs) | 将模型表现与高手基线及历史结果比较，生成带对局片段的诊断报告。 |
| [combat-metrics.mjs](coach/combat-metrics.mjs) | 逐帧回放录像或三局两胜对战输入，汇总双方指标和片段。 |
| [domain.mjs](coach/domain.mjs) | 查询妖梦符卡的名称、消耗和攻击属性。 |
| [extract-pro-baseline.mjs](coach/extract-pro-baseline.mjs) | 分角色汇总高手录像，生成基线、分位数和来源摘要。 |
| [normal-branches.mjs](coach/normal-branches.mjs) | 从同一局面试跑脱压和反击动作，判断是否存在机会。 |
| [normal-play.mjs](coach/normal-play.mjs) | 统计立回、脱压和 623C 被防后的处理。 |
| [replay-selection.mjs](coach/replay-selection.mjs) | 筛查录像来源、校验文件并分层抽样。 |
| [report-helpers.mjs](coach/report-helpers.mjs) | 分组汇总对局指标，按样本数和高手分布判定偏差。 |
| [statistics.mjs](coach/statistics.mjs) | 定义指标的分子、分母和适用角色，计算比率与分位数。 |
| [suite.mjs](coach/suite.mjs) | 为教练诊断收集评测批次、历史对照和回放核查数据。 |
| [worker-pool.mjs](coach/worker-pool.mjs) | 向工作线程分发录像和对局任务，接收统计结果。 |

## `combo/`

| 文件 | 用途 |
| --- | --- |
| [build-cleista-demos.mjs](combo/build-cleista-demos.mjs) | 从快照池搜索或重放连段，构建训练示范。 |
| [cleista-macro-mapper.mjs](combo/cleista-macro-mapper.mjs) | 把 Cleista 路线映射为可回放的宏动作，导出监督标签。 |
| [cleista-searcher.mjs](combo/cleista-searcher.mjs) | 从给定局面搜索连段，通过回放验证候选路线。 |
| [eval-combo-benchmark.mjs](combo/eval-combo-benchmark.mjs) | 从起手快照评测策略，统计 200 帧内的伤害、出圈和出招。 |
| [eval-human-combo-bands.mjs](combo/eval-human-combo-bands.mjs) | 按 Elo 分段统计真人妖梦的连段起手、伤害和出圈率。 |
| [extract-combo-snapshots.mjs](combo/extract-combo-snapshots.mjs) | 从命中确认帧提取快照，按对手和起手类别组池。 |
| [openings.mjs](combo/openings.mjs) | 从录像中的命中事件识别妖梦连段起手。 |
| [rival-replay-selection.mjs](combo/rival-replay-selection.mjs) | 按对手角色筛选高手录像，生成并校验来源清单。 |
| [split.mjs](combo/split.mjs) | 根据录像清单和压制基准划分连段训练集与评测集。 |

## `pressure/`

| 文件 | 用途 |
| --- | --- |
| [benchmark-snapshots.mjs](pressure/benchmark-snapshots.mjs) | 提取压制评测快照，或按已有基准定位并重建快照。 |
| [controlled-states.mjs](pressure/controlled-states.mjs) | 构造 623C 被防和连续压制的练习局面，用输入回放核对快照还原结果。 |
| [eval-human-elo-bands.mjs](pressure/eval-human-elo-bands.mjs) | 按 Elo 分段统计真人妖梦的压制窗口与 j.6A 起跳方式。 |
| [eval-pressure-benchmark.mjs](pressure/eval-pressure-benchmark.mjs) | 用不同防守脚本评测妖梦的压制表现，与真人指标对照。 |
| [extract-okizeme-snapshots.mjs](pressure/extract-okizeme-snapshots.mjs) | 定位妖梦的起身压制机会，打包快照和录像来源。 |
| [grpo-snapshot-pool.mjs](pressure/grpo-snapshot-pool.mjs) | 核对 GRPO 快照的录像来源、角色和类别。 |
| [pressure-branches.mjs](pressure/pressure-branches.mjs) | 重建压制局面，分别试跑防守、抢招和脱压动作。 |
| [pressure-engine.mjs](pressure/pressure-engine.mjs) | 为逐帧回放提供观测点，记录动作、防御接触和对象来源。 |
| [pressure-mining.mjs](pressure/pressure-mining.mjs) | 从逐帧轨迹识别压制段、招式衔接和脱压尝试。 |
| [tk-exam.mjs](pressure/tk-exam.mjs) | 试跑低空 j.6A，测量起跳帧、攻击高度和被防后的帧差。 |
| [training-snapshot-pool.mjs](pressure/training-snapshot-pool.mjs) | 打包、加载和还原训练快照，支持按对手采样及多线程共享。 |

## `tech-catch/`

| 文件 | 用途 |
| --- | --- |
| [drill-witness.mjs](tech-catch/drill-witness.mjs) | 试跑蕾米莉亚 22B 的防守和反击路线，返回成功路线的逐帧输入。 |
| [eval-human-tech-bands.mjs](tech-catch/eval-human-tech-bands.mjs) | 按 Elo 分段统计真人妖梦对受身的首个反应和后续结果。 |
| [eval-tech-benchmark.mjs](tech-catch/eval-tech-benchmark.mjs) | 从受身快照运行模型和脚本对手，统计反应和伤害。 |
| [extract-specialist-snapshots.mjs](tech-catch/extract-specialist-snapshots.mjs) | 提取受身和确反候选局面，向前模拟以筛选快照。 |
| [windows.mjs](tech-catch/windows.mjs) | 统计空中受身后 45 帧内的行为和结果。 |

## `neutral/`

| 文件 | 用途 |
| --- | --- |
| [eval-neutral-benchmark.mjs](neutral/eval-neutral-benchmark.mjs) | 按录像中的出招、接触和受击帧统计立回交锋，生成基准报告。 |
