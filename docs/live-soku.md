# 妖梦实时推理 · soku_bridge Wire v4

在仓库根目录用 Node 24 运行。先做本地 TCP 自检，默认加载 Anchor v5.3。若本地模型使用旧版 6 档延迟，先用 `python tools/migrate-actor-delay16.py models/youmu_ppo_macro_v5_3_final.json --out output/youmu16.json` 在已有的 `output/` 目录生成新文件，再用 `--model output/youmu16.json` 指定模型。

```powershell
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '2'
node tools/play-live-soku.ts --dry-run
```

自检启动临时回环服务器，发送 300 帧固定观测，逐帧等待输入，最后模拟锁步终局。无需启动游戏。

## 连接游戏

先按[桥接 DLL 指南](../cpp/soku_bridge/README.md)编译并安装模块。仅限本地离线使用，保持 `allow_netplay=0`。在其 INI 的 `[bridge]` 节设置以下选项。对应的 `SOKU_BRIDGE_*` 环境变量优先。

```ini
[bridge]
enabled=1
ext2=1
mode=agent_control
side=0
port=17023
allow_netplay=0
```

选择妖梦作为受控角色，`side=0` 为 P1，`side=1` 为 P2。可在开战前启动客户端。

```powershell
node tools/play-live-soku.ts --port 17023 --model output/route2/runs/youmu_ppo_r2v2_p2/youmu_ppo_r2v2_u400.json
node tools/play-live-soku.ts --model models/youmu_ppo_macro_v5_3_final.json
node tools/play-live-soku.ts --model models/youmu_ppo_macro_v4_3_final.json
```

任选一条。支持带 16 档延迟的妖梦 GRU 配方模型（Route 2 / Track 2）和妖梦 v4、v5 JSON。U400 路径指向本地训练产物。客户端预加载 20 名角色的 PAT 和卡表，按桥接端帧率运行，使用静态规划。

- `--temp T` 设置宏动作和取消延迟的采样温度。默认 `0`，选择得分最高的合法项。传入有限正数（如 `0.7`）时按概率采样。
- `--delay-frames N` 将按键输出推迟 N 帧，取值为 0 到 30 的整数，默认 `0`。前 N 帧发送空输入。模型的观测延迟由 `obsDelayFrames` 单独设置。
- 默认连接 `127.0.0.1:17023`，断线每 500 ms 重试。用 `--once` 只连一次，Ctrl+C 退出。Hello 的模式和席位决定回包，只读模式仅推理。
- 专用子进程用 `--lockstep` 发送 `RL3!`，或用 `--replay` 发送 `REP2`。双人锁步要求双方都选妖梦，使用同一模型和独立记忆。子进程模式结束后退出。
- 每 300 帧及退出时输出 JSON。p50、p95、p99 单位为毫秒，计入分包解码、适配、推理、输入编码及提交到 socket 的时间，排除等待网络和游戏执行的时间。`overBudget` 统计达到 16.6 ms 的帧数。断线或序号不连续会重置历史、GRU 和宏执行器。同场换回合时，配方可设 `resetOnRound=false` 保留 GRU 记忆。

相关文档见[工程笔记](engineering-notes/README.md)和[路线图](ROADMAP.md)。

## 验证与限制

```powershell
node --test --test-concurrency=2 "tests/live/*.test.ts"
```

回放测试逐帧重放 `showcases` 的 59 和 54 各前 720 个战斗帧。模拟器只负责生成对照和桥接端采样。测试报告使用的模型、逐项一致帧数、最大误差和从解码到输入编码的延迟。缺少 U400 时使用覆盖全部 11 个特征块的测试模型。

- 连段次数和伤害来自 Frame，反击修正位来自 Ext，强制反击次数来自 Ext2。修正位会持续到连段结束。观察到的起手单独记录，后续无法区分的单击、同帧多击及中途接入的历史以 `lastHitCounter=null` 表示，对应模型布尔位写 0。
- v4 缺少完整牌库、部分无敌计时、倒地速度和精灵旋转参数。按 20 张起始牌库与可见抽牌记录估计剩余张数，结合动作、速度和连续帧估计部分计时及旋转。按平地、禁用同时按键组合、物件归属原列表处理。中途接入、反射弹和特殊旋转姿势可能产生偏差。
- 静态 PAT 提供局部判定框。桥接端每方最多发送 256 个物件，命令历史最多保留最近 90 项。实机仍需核对输入历史顺序、锁定字段及半灵参数等 Wire v4 标星项。
