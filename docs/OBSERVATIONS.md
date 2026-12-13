# Route 2 观测

`ml/train/recipes/youmu_bc_route2.json` 按 Track 2 的顺序追加 `hit-and-facing`，共 471 个连续值、32 个 token 和 16 个有效位。导出 BC 数据时使用配方里的块顺序。旧数据缺少新增的 18 列，需要从回放重新导出。

```powershell
$recipe = Get-Content -Raw ml/train/recipes/youmu_bc_route2.json | ConvertFrom-Json
$blocks = $recipe.blockIds -join ','
```

在原有导出命令中使用 `--blocks $blocks --out $recipe.datasetPath`。训练和推理按所选块校验布局指纹。旧 7 块和 10 块模型继续使用各自的布局。

## hit-and-facing

以下为块内从零开始的列号。除第 16 列外，所有值都是 0 或 1。

| 列 | 字段 | 含义 |
| --- | --- | --- |
| 0–1 | `self.lastHitWasCounter`、`self.comboStartedOnCounter` | 本方打出的最近一击、当前连段首击是否为康 |
| 2–3 | `opp.lastHitWasCounter`、`opp.comboStartedOnCounter` | 对手作为攻击方的同一组标志 |
| 4–5 | `opp.wallBouncePending`、`opp.wallBounceActive` | 对手动作 74/75、76/78 |
| 6–7 | `opp.groundBouncePending`、`opp.groundBounceActive` | 对手动作 88、89 |
| 8–9 | `opp.knockdownActive`、`opp.airTechAvailable` | 对手动作 97/98，当前能否通过输入空中受身 |
| 10–11 | `self.isOpponentBehind`、`self.crossedDuringAirMove` | 对手当前在背后，本次离地期间双方横向位置发生过交叉 |
| 12 | `self.airDashTurnPending` | 妖梦 202/203 尚未进入序列 2 |
| 13–14 | `self.flightTurnOnRelease`、`self.flightReleaseReady` | 妖梦 214 序列 1–4 中，对手在背后，计时器大于 10 或灵力耗尽。两项分别判断 |
| 15 | `self.airTurnAvailableNextTick` | 当前动作持续时，下一帧可通过松 D、灵力耗尽或空冲序列切换重新定向。实际翻转取决于双方位置 |
| 16 | `self.framesUntilTurnWindow` | 到最早转向窗口的帧数除以 24，最大为 1。无可计算窗口时为 −1 |
| 17 | `opp.reactionKnown` | 对手处于受击、倒地、空中受身或起身动作，且有对应的原始姿势数据 |

飞行计时器位于 `+0x7D6`。引擎先递增计时器并扣除灵力，再检查退出条件。因此计时为 10 时，第 14 列仍为 0，第 15 列可以为 1。

## 历史边界

双方共用一份按帧更新的 `hitHistory`。BC 的 `get` 只缓存真实输入产生的帧与事件，`consume` 逐帧提交已走过的区间。试探宏的分支独立运行。实战在 `step` 后更新历史，下一次决策或截断观测读取该帧快照。

每次命中按 `hit_landed.isCounter` 更新最近一击。首击标志持续到受击反应结束或连段重置。后续普通命中仍可能保留 `bonusProration`（`+0x4AD`）的 `0x20` 位。只从单帧快照启动时，未观察到的命中和跨身标志从 0 开始。跨身按世界坐标判断，转身后仍保留，落地清除。
