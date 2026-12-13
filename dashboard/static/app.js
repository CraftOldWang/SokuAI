// 共用曲线配置和键盘可操作的 SVG 图表。

'use strict';
const charts = document.getElementById('charts');
const pipelineCharts = document.getElementById('pipeline-charts');
const behaviorCharts = document.getElementById('behavior-charts');
const palette = [
  '#64dcf4',
  '#fbb979',
  '#c5a7ff',
  '#8ae8a9',
  '#f47c9e',
  '#f5e38d',
  '#82a6fc',
  '#e0e5ed',
  '#ffa87e',
  '#83bd97',
];
const axes = { left: 98, right: 606, top: 38, bottom: 238 };

function series(key, label, color, side = 'left', percent = false) {
  return {
    key,
    label,
    color: palette[color] ?? `hsl(${(color * 137.5) % 360} 82% 70%)`,
    side,
    percent,
  };
}

function chartConfigs(updates, baseline, arch, algorithm) {
  const workerStages = {
    advance_ms: '战斗推进',
    p1_plan_ms: '己方规划',
    opp_plan_ms: '对手规划',
    opp_infer_ms: '对手推理',
  };
  const workerKeys = [...new Set([
    ...Object.keys(workerStages),
    ...updates.flatMap((row) => Object.keys(row).filter((key) => key.startsWith('worker.'))
      .map((key) => key.slice(7))),
  ])];
  const modernKeys = [
    'loss', 'value_loss', 'grad_norm_pre_clip', 'grad_norm_actor_pre_clip',
    'grad_norm_critic_pre_clip', 'actor_clip_fraction', 'critic_clip_fraction', 'clip_fraction',
    'actor_update_norm', 'critic_update_norm', 'damage_dealt_per_1k', 'damage_taken_per_1k',
    'win_rate', 'explained_variance', 'approx_kl', 'rollout.fps', 'train.total_fps',
    'rollout.worker_imbalance_ratio', 'train.cuda_ms', 'critic_rollout_ms', 'update_wall_ms',
    ...workerKeys.map((key) => `worker.${key}`),
  ];
  if (algorithm === 'ppo' || updates.some((row) => modernKeys.some((key) => Number.isFinite(row[key]))))
    return [
      {
        title: 'Training loss',
        section: 'comparison',
        left: 'Loss',
        xLabel: 'Update',
        series: [series('loss', 'Loss', 0)],
      },
      {
        title: '优化器累计步数',
        left: '步',
        series: [series('optimizer_steps', '实际更新', 0)],
      },
      {
        title: '裁剪前梯度范数 · Actor 与 Critic',
        left: 'L2',
        floor: 0,
        series: [
          series('grad_norm_pre_clip', '均值', 0),
          series('grad_norm_pre_clip_max', '最大值', 1),
          series('grad_norm_actor_pre_clip', 'Actor', 2),
          series('grad_norm_critic_pre_clip', 'Critic', 3),
        ],
      },
      {
        title: '分组梯度范数',
        left: 'L2 均值',
        floor: 0,
        series: [
          series('grad_norm_encoder', '编码器', 0),
          series('grad_norm_macro', '宏动作', 1),
          series('grad_norm_delay', '延迟', 2),
          series('grad_norm_value', '价值头', 3),
        ],
      },
      {
        title: '裁剪比例',
        left: '占比 (%)',
        leftRange: [0, 100],
        series: [
          series('grad_clip_fraction', '梯度超限的优化步', 0, 'left', true),
          series('clip_fraction', '更新后概率比超限的决策', 1, 'left', true),
          series('actor_clip_fraction', 'Actor 梯度超限的优化步', 2, 'left', true),
          series('critic_clip_fraction', 'Critic 梯度超限的优化步', 3, 'left', true),
        ],
      },
      {
        title: '实际参数更新范数',
        left: 'L2',
        floor: 0,
        series: [series('actor_update_norm', 'Actor', 0), series('critic_update_norm', 'Critic', 1)],
      },
      {
        title: '策略状态',
        left: 'KL',
        right: '策略熵',
        series: [
          series('approx_kl', 'PPO 近似 KL', 0),
          series('kl', '相对 BC 的 KL', 2),
          series('entropy', '策略熵', 1, 'right'),
        ],
      },
      {
        title: '价值预测',
        left: '解释方差',
        right: '损失',
        series: [series('explained_variance', '解释方差', 0), series('value_loss', '价值损失', 1, 'right')],
      },
      {
        title: '每千战斗帧伤害',
        left: 'HP',
        floor: 0,
        series: [
          series('damage_dealt_per_1k', '造成', 0),
          series('damage_taken_per_1k', '承受', 1),
        ],
      },
      {
        title: '胜率',
        section: 'comparison',
        left: '%',
        leftRange: [0, 100],
        series: [series('win_rate', '胜率', 0, 'left', true)],
      },
      {
        title: '采集与训练吞吐',
        section: 'pipeline',
        left: 'FPS',
        floor: 0,
        series: [series('rollout.fps', '采集', 0), series('train.total_fps', '含训练', 1)],
      },
      {
        title: '工作进程负载与训练耗时',
        section: 'pipeline',
        left: '最慢 / 平均',
        right: 'ms / 更新',
        baselines: [{ label: '失衡阈值 1.5×', value: 1.5, color: palette[4] }],
        series: [series('rollout.worker_imbalance_ratio', '耗时比', 0), series('train.cuda_ms', '训练 CUDA', 2, 'right')],
      },
      {
        title: '采集与更新耗时',
        section: 'pipeline',
        left: 'ms / 更新',
        floor: 0,
        series: [
          series('rollout_ms', '采集', 0),
          series('train_ms', '训练', 1),
          series('critic_rollout_ms', 'Critic 采集', 2),
          series('update_wall_ms', '总耗时', 3),
        ],
      },
      {
        title: '工作进程耗时合计',
        section: 'pipeline',
        left: 'ms / 更新',
        floor: 0,
        series: workerKeys.map((key, i) => series(`worker.${key}`, workerStages[key] ?? key, i)),
      },
    ]
      .map((config) => ({
        ...config,
        series: config.series.filter((line) => updates.some((row) => valueAt(row, line) !== null)),
      }))
      .map((config) => ({
        ...config,
        right: config.series.some((line) => line.side === 'right') ? config.right : undefined,
      }))
      .filter((config) => config.series.length);
  if (arch === 'bc_macro')
    return [
      {
        title: 'Validation accuracy',
        left: 'Top-1 (%)',
        leftRange: [0, 100],
        xLabel: 'Epoch',
        series: [
          series('macro_top1', 'Macro', 0, 'left', true),
          series('attack_macro_top1', 'Attack', 1, 'left', true),
          series('cancel_macro_top1', 'Cancel', 2, 'left', true),
          series('cancel_delay_top1', 'Cancel delay', 3, 'left', true),
        ],
      },
      {
        title: 'Behavior cloning loss',
        left: 'Loss',
        floor: 0,
        xLabel: 'Epoch',
        series: [series('train_loss', 'Train', 0), series('val_loss', 'Validation', 1)],
      },
    ];
  const macro = arch === 'gru_macro';
  const configs = [
    {
      title: 'Rolling win rate & episode reward',
      left: 'Win rate (%)',
      right: 'Episode reward',
      leftRange: [0, 100],
      series: [
        series('rollingWinRate', 'Win rate', 0, 'left', true),
        ...[
          series('rollingLuaWinRate', '对 Lua AI 胜率', 2, 'left', true),
          series('rollingPoolWinRate', '对对手池胜率', 3, 'left', true),
        ].filter((line) => updates.some((row) => Number.isFinite(row[line.key]))),
        series('rollingAvgReward', 'Avg episode reward', 1, 'right'),
      ],
    },
    {
      title: 'Rolling damage',
      left: 'Damage',
      floor: 0,
      series: [
        series('rollingAvgDmgDealt', 'Avg damage dealt', 0),
        series('rollingAvgDmgTaken', 'Avg damage taken', 1),
      ],
      baselines: [
        { value: baseline.avgDmgDealt, label: 'v01 dealt', color: palette[0] },
        { value: baseline.avgDmgTaken, label: 'v01 taken', color: palette[1] },
      ].filter((line) => Number.isFinite(line.value)),
    },
    {
      title: 'Policy health',
      left: 'KL vs BC',
      right: 'Entropy',
      series: [
        series('kl', 'KL(pi || pi_bc)', 0),
        ...(macro ? [series('bcForwardKl', 'KL(BC || policy)', 2)] : []),
        series('entropy', 'Entropy', 1, 'right'),
      ],
    },
    {
      title: 'Optimization health',
      left: 'Loss',
      right: 'Clip fraction (%)',
      rightRange: [0, 100],
      series: [
        series('policyLoss', 'Policy loss', 0),
        series('valueLoss', 'Value loss', 1),
        series('clipFrac', 'Clip fraction', 2, 'right', true),
      ],
    },
  ];
  const diagnostics = [
    {
      title: 'Approximate PPO KL',
      left: 'KL',
      floor: 0,
      series: [series('approxKl', 'Approximate KL', 0)],
    },
    {
      title: 'Explained variance',
      left: 'Explained variance',
      series: [series('explainedVariance', 'Explained variance', 2)],
    },
    {
      title: 'Gradient norm before clipping',
      left: 'L2 norm',
      floor: 0,
      series: [series('gradNorm', 'Mean norm', 0), series('maxGradNorm', 'Maximum norm', 1)],
    },
  ];
  for (const config of diagnostics) {
    config.series = config.series.filter((line) =>
      updates.some((row) => Number.isFinite(row[line.key])),
    );
    if (config.series.length) configs.push(config);
  }
  if (
    macro ||
    updates.some((row) => Number.isFinite(row.rolloutEnvSec) || Number.isFinite(row.ppoUpdateSec))
  ) {
    const envSeries = macro
      ? [
          series('rolloutJsSimSec', 'Mean worker simulation', 0),
          series('rolloutEnvSec', 'Parent send and receive', 1),
        ]
      : updates.some((row) => Number.isFinite(row.rolloutJsSimSec))
        ? [series('rolloutJsSimSec', 'JS 模拟耗时', 0), series('rolloutIpcSec', 'IPC 通信耗时', 1)]
        : [series('rolloutEnvSec', 'Env/IPC 耗时', 1)];
    configs.push({
      title: 'Performance breakdown & FPS',
      left: 'Time (s / update)',
      floor: 0,
      right: 'FPS (steps/s)',
      series: [
        ...envSeries,
        series('rolloutInferSec', '推理+GAE耗时', 2),
        series('ppoUpdateSec', 'PPO 更新耗时', 3),
        series('fps', macro ? 'Macro steps/s' : 'FPS', 4, 'right'),
        ...(macro ? [series('gameFps', 'Game frames/s', 5, 'right')] : []),
      ],
    });
  }
  if (updates.some((row) => row.rollingLuaDifficultyWinRate))
    configs.push({
      title: 'Rolling Lua results by difficulty',
      left: 'Win rate (%)',
      leftRange: [0, 100],
      series: [
        ...new Set(updates.flatMap((row) => Object.keys(row.rollingLuaDifficultyWinRate || {}))),
      ].map((name, i) => series(`rollingLuaDifficultyWinRate.${name}`, name, i, 'left', true)),
    });
  if (macro)
    configs.push({
      title: 'Seven phases of update wall time',
      left: 'Seconds per update',
      floor: 0,
      series: [
        ['pack', 'Pack'],
        ['inference', 'Inference and GAE'],
        ['send', 'IPC send'],
        ['receive', 'IPC wait'],
        ['reset', 'Reset dispatch'],
        ['ppo', 'Optimization'],
        ['other', 'Other'],
      ].map(([key, label], i) => series(`timingBreakdown.${key}`, label, i)),
    });
  if (macro)
    configs.push(
      {
        title: 'Combo conversion',
        left: 'Rolling Limit 100 (%)',
        leftRange: [0, 100],
        series: [series('rollingComboLimit100Rate', 'Limit 100', 0, 'left', true)],
      },
      {
        title: 'Pressure events',
        left: 'Events per update',
        right: 'Spirit damage',
        floor: 0,
        series: [
          series('pressureEvents.guardCrush', 'Guard crush', 0),
          series('pressureEvents.counterHit', 'Counter hit', 1),
          series('pressureEvents.escapeCatch', 'Escape catch', 2),
          series('pressureEvents.spiritDamage', 'Spirit damage', 3, 'right'),
        ],
      },
      {
        title: 'Specialist outcomes',
        left: 'Events per update',
        floor: 0,
        series: [
          series('techCatches', 'Tech catches', 0),
          series('cleanPunishes', 'Clean punishes', 1),
        ],
      },
      {
        title: 'Training episodes and warnings',
        left: 'Count per update',
        floor: 0,
        series: [
          series('snapshotEpisodes', 'Pressure snapshots', 0),
          series('comboEpisodes', 'Combo', 1),
          series('specialistEpisodes', 'Specialist', 2),
          series('luaWarnings', 'Lua warnings', 3),
        ],
      },
    );
  if (updates.some((row) => row.grpo))
    configs.push(
      {
        title: 'GRPO snapshot returns',
        left: 'Discounted return',
        series: [
          series('grpo.meanReturn', 'Mean', 0),
          series('grpo.bestReturn', 'Best', 1),
          ...[...new Set(updates.flatMap((row) => Object.keys(row.grpo?.perTag || {})))].map(
            (tag, i) => series(`grpo.perTag.${tag}.meanReturn`, tag, i + 2),
          ),
        ],
      },
      {
        title: 'GRPO group variance',
        left: 'Advantage standard deviation',
        right: 'Zero variance (%)',
        series: [
          series('grpo.advStd', 'Advantage standard deviation', 0),
          series('grpo.zeroVarFrac', 'Zero variance groups', 1, 'right', true),
        ],
      },
    );
  if (!updates.length) return configs;
  return configs
    .map((config) => ({
      ...config,
      series: config.series.filter((line) => updates.some((row) => valueAt(row, line) !== null)),
    }))
    .filter((config) => config.series.length);
}

function svgNode(parent, name, attributes, label) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (label !== undefined) node.textContent = label;
  parent.append(node);
  return node;
}

function element(parent, name, className, label) {
  const node = document.createElement(name);
  if (className) node.className = className;
  if (label !== undefined) node.textContent = label;
  parent.append(node);
  return node;
}

let tooltipOwner;
let tooltipLines;

function showLiveTooltip(node, lines, point) {
  const tooltip = document.getElementById('live-tooltip') ?? element(document.body, 'div', 'live-tooltip');
  if (!tooltip.id) {
    tooltip.id = 'live-tooltip';
    tooltip.setAttribute('role', 'tooltip');
  }
  if (tooltipOwner !== node) {
    tooltipOwner?.removeAttribute('aria-describedby');
    tooltipOwner = node;
    node.setAttribute('aria-describedby', tooltip.id);
  }
  if (tooltipLines !== lines) {
    tooltipLines = lines;
    tooltip.replaceChildren();
    lines.forEach((line, i) => element(tooltip, i === 0 ? 'strong' : 'div', '', line));
  }
  tooltip.hidden = false;
  const { width, height } = tooltip.getBoundingClientRect();
  const viewport = document.documentElement;
  const margin = 8;
  const offset = 14;
  const position = (coordinate, size, edge) => {
    const after = coordinate + offset;
    const preferred = after + size <= edge - margin ? after : coordinate - offset - size;
    return Math.max(margin, Math.min(preferred, edge - size - margin));
  };
  tooltip.style.left = position(point.clientX, width, viewport.clientWidth) + 'px';
  tooltip.style.top = position(point.clientY, height, viewport.clientHeight) + 'px';
}

function hideLiveTooltip(node) {
  if (tooltipOwner !== node) return;
  const tooltip = document.getElementById('live-tooltip');
  if (tooltip) tooltip.hidden = true;
  node?.removeAttribute('aria-describedby');
  tooltipOwner = undefined;
}

function attachTooltip(node, lines) {
  if (node.tabIndex < 0) node.tabIndex = 0;
  const show = (point) => showLiveTooltip(node, typeof lines === 'function' ? lines() : lines, point);
  const hide = () => hideLiveTooltip(node);
  node.addEventListener('pointerenter', (event) => {
    // 横向滚动到键盘焦点时，静止指针也会进入另一格。
    if (tooltipOwner !== document.activeElement) show(event);
  });
  node.addEventListener('pointermove', show);
  node.addEventListener('pointerleave', hide);
  node.addEventListener('focusin', () => {
    const { left, bottom } = node.getBoundingClientRect();
    show({ clientX: left, clientY: bottom });
  });
  node.addEventListener('focusout', (event) => {
    if (!node.contains(event.relatedTarget)) hide();
  });
  node.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') hide();
  });
}

function rawValueAt(row, line) {
  const value = row[line.key] ?? line.key.split('.').reduce((obj, key) => obj?.[key], row);
  return Number.isFinite(value) ? value : null;
}

function valueAt(row, line) {
  const value = rawValueAt(row, line);
  return value !== null && line.percent ? value * 100 : value;
}

function domain(values, floor) {
  if (!values.length) return [0, 1];
  let low = floor ?? values.reduce((a, b) => Math.min(a, b));
  let high = values.reduce((a, b) => Math.max(a, b));
  const padding = high === low ? Math.abs(high) * 0.08 || 0.01 : (high - low) * 0.08;
  if (floor === undefined) low -= padding;
  high += padding;
  return [low, high];
}

function axisLabel(value) {
  return String(Number(value.toPrecision(3)));
}

function pipelineConfigs(updates) {
  const lines = (path, fields, start = 0, side = 'left') =>
    fields.map(([key, label], i) => series('pipeline.' + path + '.' + key, label, i + start, side));
  const configs = [
    {
      title: '采集与训练吞吐',
      left: 'FPS',
      floor: 0,
      series: [series('pipeline.fps', '采集', 0), series('pipeline.totalFps', '含训练', 1)],
    },
    {
      title: '工作进程负载与训练耗时',
      left: '最慢 / 平均',
      right: 'ms / 更新',
      baselines: [{ label: '失衡阈值 1.5×', value: 1.5, color: palette[4] }],
      series: [series('pipeline.imbalance', '耗时比', 0), series('pipeline.cudaMs', '训练 CUDA', 2, 'right')],
    },
    {
      title: '工作进程耗时合计',
      left: 'ms / 更新',
      floor: 0,
      series: lines('worker', [
        ['advance_ms', '战斗推进'],
        ['p1_plan_ms', '己方规划'],
        ['opp_plan_ms', '对手规划'],
        ['opp_infer_ms', '对手推理'],
      ]),
    },
    {
      title: 'Python Update Phase Breakdown',
      left: 'ms per update',
      floor: 0,
      series: lines('pythonBreakdownMs', [
        ['ipcMs', 'IPC'],
        ['packMs', 'Pack observations'],
        ['onlineInferMs', 'Online inference'],
        ['postRolloutMs', 'Post rollout'],
        ['waitWorkerMs', 'Wait for workers'],
        ['resetMs', 'Reset'],
        ['ppoUpdateMs', 'PPO update'],
        ['otherMs', 'Other'],
        ['weightSyncMs', 'Weight sync'],
        ['rolloutSleepMs', 'Rollout sleep'],
      ]),
    },
    {
      title: 'Worker Internal Breakdown',
      left: 'ms per worker per update',
      floor: 0,
      series: lines('workerBreakdownMs', [
        ['simStepMs', 'Simulation'],
        ['p1MaskMs', 'P1 mask'],
        ['p2MaskMs', 'P2 mask'],
        ['p2NnMs', 'P2 neural forward'],
        ['p2OtherMs', 'P2 other'],
        ['obsRewardMs', 'Observation and reward'],
        ['workerOtherMs', 'Worker other'],
        ['p1NnMs', 'P1 neural inference and sampling'],
      ]),
    },
    {
      title: 'Worker Step Tail Latency',
      left: 'ms',
      right: 'Rows per inference call',
      floor: 0,
      series: [
        ...lines('workerStepTailMs', [
          ['p50', 'p50'],
          ['p95', 'p95'],
          ['p99', 'p99'],
          ['max', 'Max'],
        ]),
        ...lines('stragglerMs', [['gapMs', 'Straggler gap']], 4),
        ...lines('inferBatch', [['mean', 'Mean inference batch']], 5, 'right').filter((line) =>
          updates.some((row) => valueAt(row, line) > 0),
        ),
      ],
    },
    {
      title: 'System Resources',
      left: 'MiB',
      right: 'GC pause (ms) / write (KiB)',
      floor: 0,
      series: [
        ...lines('resources', [
          ['nodeRssMb', 'Node RSS'],
          ['pythonRssMb', 'Python RSS'],
          ['sysAvailRamMb', 'Available RAM'],
          ['cudaReservedMb', 'CUDA reserved'],
        ]),
        ...lines('nodeGc', [['pauseMs', 'Node GC pause']], 4, 'right'),
        ...lines('resources', [['diskWrittenKb', 'Metrics written']], 5, 'right'),
      ],
    },
  ];
  for (const config of configs) {
    config.series = config.series.filter((line) =>
      updates.some((row) => valueAt(row, line) !== null),
    );
    if (!config.series.some((line) => line.side === 'right')) delete config.right;
  }
  return configs.filter((config) => config.series.length);
}

function behaviorConfigs(updates) {
  const keys = (path) =>
    [...new Set(updates.flatMap((row) => Object.keys(row.behavior?.[path] ?? {})))].sort();
  const opponents = keys('byOpponent');
  const opponentsChart = (field, title) => ({
    title,
    left: '%',
    leftRange: [0, 100],
    series: opponents.map((key, i) => ({
      ...series(`behavior.byOpponent.${key}.${field}`, key, i, 'left', true),
      macroKey: field === 'top2ActionShare' ? key : undefined,
    })),
  });
  const habits = (key, label, i, side = 'left', percent = false) =>
    series(`behavior.badHabits.${key}`, label, i, side, percent);
  const configs = [
    opponentsChart('winRate', 'Per-Opponent Win Rate'),
    opponentsChart('maskedEntropyNorm', 'Per-Opponent Masked Entropy'),
    opponentsChart('top2ActionShare', 'Per-Opponent Top-2 Action Share'),
    {
      title: 'Live Bad-Habit Guardrails',
      left: 'Count per update',
      right: 'Ratio (%)',
      floor: 0,
      series: [
        habits('uncoveredCharged3A', 'Uncovered charged 3A', 0),
        habits('spell603_604ChipOnly', '603/604 chip only', 1),
        habits('airJ6cGapCount', 'j.6A → j.6C gaps', 2),
        habits('selfGuardCrushCount', 'Self guard crush', 3),
        habits('c236ToB236Ratio', '236C as % of 236B starts', 4, 'right', true),
        habits('lowSpiritFlightFrameFrac', 'Low-spirit flight frames', 5, 'right', true),
        habits('airJ6cContacts', 'j.6A → j.6C contacts', 6),
        habits('airJ6cGapRate', 'j.6A → j.6C gaps per contact', 7, 'right', true),
      ],
    },
    {
      title: 'Macro Execution Health',
      left: '%',
      leftRange: [0, 100],
      series: [
        ['completed', 'Completed'],
        ['interrupted', 'Interrupted'],
        ['invalidCancel', 'Invalid cancel'],
      ].map(([key, label], i) => series(`behavior.macroHealth.${key}Rate`, label, i, 'left', true)),
    },
    {
      title: 'PPO & BC KL',
      left: 'Approximate PPO KL',
      right: 'BC KL',
      floor: 0,
      series: [
        series('behavior.global.ppoApproxKl', 'PPO', 0),
        series('behavior.global.bcPriorKl', 'Policy → BC', 1, 'right'),
        series('behavior.global.bcForwardKl', 'BC → policy', 2, 'right'),
      ],
    },
    {
      title: 'Reward Component Absolute Shares',
      left: '%',
      leftRange: [0, 100],
      series: keys('rewardShares')
        .filter((key) =>
          updates.some((row) => row.behavior?.rewardShares?.[key]?.absoluteShare > 0),
        )
        .map((key, i) =>
          series(`behavior.rewardShares.${key}.absoluteShare`, key, i, 'left', true),
        ),
    },
  ];
  for (const config of configs) {
    config.series = config.series.filter((line) =>
      updates.some((row) => valueAt(row, line) !== null),
    );
    if (!config.series.some((line) => line.side === 'right')) delete config.right;
  }
  return configs.filter((config) => config.series.length);
}

const initial = document.getElementById('chart-data');
const byId = (id) => document.getElementById(id);
const offline = initial
  ? [JSON.parse(initial.textContent), ...Object.values(JSON.parse(byId('static-runs').textContent))]
  : null;
const compared = new Set();
let primary,
  pending,
  paused = false;
const format = (value) => (Number.isFinite(value) ? String(+value.toPrecision(6)) : (value ?? '—'));

function drawChart(config, updates, container = charts) {
  const panel = element(container, 'article', 'panel');
  element(panel, 'h2', '', config.title);
  const keys = element(panel, 'div', 'chart-keys');
  const baselines = config.baselines ?? [];
  for (const line of [...config.series, ...baselines]) {
    const key = element(keys, 'span', 'chart-key');
    const swatch = element(key, 'i', baselines.includes(line) ? 'swatch baseline' : 'swatch');
    swatch.style.color = line.color;
    key.append(line.label);
  }

  const plot = element(panel, 'div', 'plot');
  const svg = svgNode(plot, 'svg', {
    viewBox: '0 0 704 294',
    role: 'img',
    'aria-label': config.title + ' by ' + (config.xLabel || 'update').toLowerCase(),
  });
  const { left, right, top, bottom } = axes;
  const first = updates[0]?.update ?? 1;
  const last = updates.at(-1)?.update ?? first;
  const x = (update) =>
    first === last
      ? (left + right) / 2
      : left + ((update - first) / (last - first)) * (right - left);
  const valuesFor = (side) =>
    config.series
      .filter((line) => line.side === side)
      .flatMap((line) => updates.map((row) => valueAt(row, line)))
      .filter(Number.isFinite);
  const ranges = {
    left:
      config.leftRange ??
      domain([...valuesFor('left'), ...baselines.map((line) => line.value)], config.floor),
    right: config.rightRange ?? domain(valuesFor('right')),
  };
  const y = (value, side) => {
    const [low, high] = ranges[side];
    return bottom - ((value - low) / (high - low)) * (bottom - top);
  };

  svgNode(svg, 'text', { x: left, y: 22 }, config.left);
  if (config.right) svgNode(svg, 'text', { x: right, y: 22, 'text-anchor': 'end' }, config.right);
  for (let i = 0; i <= 4; i++) {
    const tickY = bottom - (i / 4) * (bottom - top);
    svgNode(svg, 'line', { x1: left, x2: right, y1: tickY, y2: tickY, class: 'grid-line' });
    for (const side of config.right ? ['left', 'right'] : ['left']) {
      const [low, high] = ranges[side];
      svgNode(
        svg,
        'text',
        {
          x: side === 'left' ? left - 9 : right + 9,
          y: tickY + 5,
          'text-anchor': side === 'left' ? 'end' : 'start',
        },
        axisLabel(low + (i / 4) * (high - low)),
      );
    }
  }

  const tickCount = Math.min(5, updates.length);
  for (let i = 0; i < tickCount; i++) {
    const index = tickCount === 1 ? 0 : Math.round((i * (updates.length - 1)) / (tickCount - 1));
    const update = updates[index].update;
    svgNode(svg, 'text', { x: x(update), y: bottom + 23, 'text-anchor': 'middle' }, update);
  }
  svgNode(
    svg,
    'text',
    { x: (left + right) / 2, y: 286, 'text-anchor': 'middle' },
    config.xLabel || 'Update',
  );

  for (const line of baselines) {
    const height = y(line.value, 'left');
    svgNode(svg, 'line', {
      x1: left,
      x2: right,
      y1: height,
      y2: height,
      stroke: line.color,
      'stroke-width': 2,
      'stroke-dasharray': '7 6',
    });
  }
  for (const line of config.series) {
    let path = '';
    let previous = false;
    const points = [];
    for (const row of updates) {
      const value = valueAt(row, line);
      if (value === null) {
        if (!config.connect) previous = false;
        continue;
      }
      const point = { cx: x(row.update), cy: y(value, line.side) };
      path += (previous ? 'L' : 'M') + point.cx + ' ' + point.cy + ' ';
      previous = true;
      points.push(point);
    }
    svgNode(svg, 'path', {
      'data-series': line.key,
      d: path,
      fill: 'none',
      stroke: line.color,
      'stroke-width': 2,
    });
    if (points.length < 200)
      for (const point of points) {
        svgNode(svg, 'circle', { ...point, fill: line.color, r: 3.5 });
      }
  }

  if (!config.series.some((line) => updates.some((row) => valueAt(row, line) !== null))) {
    svgNode(
      svg,
      'text',
      {
        x: (left + right) / 2,
        y: (top + bottom) / 2,
        'text-anchor': 'middle',
      },
      'No training values recorded for this chart',
    );
  }
  if (!updates.length) return;

  const cursor = svgNode(svg, 'line', {
    y1: top,
    y2: bottom,
    class: 'cursor-line',
    visibility: 'hidden',
    'pointer-events': 'none',
  });
  const highlights = svgNode(svg, 'g', { visibility: 'hidden', 'pointer-events': 'none' });
  const markers = config.series.map((line) => svgNode(highlights, 'circle', {
    r: 6, fill: line.color, class: 'cursor-point',
  }));
  svg.setAttribute('tabindex', '0');
  svg.setAttribute('aria-keyshortcuts', 'ArrowLeft ArrowRight Escape');
  let activeIndex = null;
  let lines;

  function show(index, pointer) {
    const row = updates[index];
    const position = x(row.update);
    if (activeIndex !== index) {
      activeIndex = index;
      svg.dataset.activeUpdate = row.update;
      cursor.setAttribute('x1', position);
      cursor.setAttribute('x2', position);
      cursor.setAttribute('visibility', 'visible');
      highlights.setAttribute('visibility', 'visible');
      lines = [(config.xLabel || 'Update') + ' ' + row.update];
      config.series.forEach((line, i) => {
        const raw = rawValueAt(row, line);
        const marker = markers[i];
        let label = '—';
        if (raw === null) {
          marker.setAttribute('visibility', 'hidden');
        } else {
          const value = valueAt(row, line);
          marker.removeAttribute('visibility');
          marker.setAttribute('cx', position);
          marker.setAttribute('cy', y(value, line.side));
          label = line.percent ? `${raw} (${value}%)` : String(raw);
          const macros = row.behavior?.byOpponent?.[line.macroKey]?.top2Macros;
          if (macros?.length) label += ' (macro IDs ' + macros.join(', ') + ')';
        }
        lines.push(line.label + ': ' + label);
      });
      for (const line of baselines) lines.push(line.label + ': ' + line.value);
    }
    if (pointer) {
      showLiveTooltip(svg, lines, pointer);
    } else {
      const matrix = svg.getScreenCTM();
      if (!matrix) return;
      const { x: clientX, y: clientY } = new DOMPoint(position, top).matrixTransform(matrix);
      showLiveTooltip(svg, lines, { clientX, clientY });
    }
  }

  function hide() {
    activeIndex = null;
    delete svg.dataset.activeUpdate;
    cursor.setAttribute('visibility', 'hidden');
    highlights.setAttribute('visibility', 'hidden');
    hideLiveTooltip(svg);
  }

  const followPointer = (event) => {
    const matrix = svg.getScreenCTM();
    if (!matrix) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    let start = 0;
    let end = updates.length - 1;
    while (start < end) {
      const middle = Math.floor((start + end) / 2);
      if (point.x > x(updates[middle].update)) start = middle + 1;
      else end = middle;
    }
    const previous = start > 0 && point.x - x(updates[start - 1].update) < x(updates[start].update) - point.x;
    show(previous ? start - 1 : start, event);
  };
  svg.addEventListener('pointerenter', followPointer);
  svg.addEventListener('pointermove', followPointer);
  svg.addEventListener('pointerleave', hide);
  svg.addEventListener('focusin', () => show(updates.length - 1));
  svg.addEventListener('focusout', hide);
  svg.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') hide();
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      const offset = event.key === 'ArrowLeft' ? -1 : 1;
      show(Math.max(0, Math.min(updates.length - 1, (activeIndex ?? updates.length - 1) + offset)));
    }
  });
  return { svg, show, hide };
}

function renderCharts(updates, baseline, arch, algorithm) {
  const containers = [charts, pipelineCharts, behaviorCharts];
  const previous = containers.flatMap((container) => [...container.querySelectorAll('svg')]);
  const focused = previous.indexOf(document.activeElement);
  const active = previous[focused]?.dataset.activeUpdate;
  for (const container of containers) container.replaceChildren();
  const configs = updates.length ? chartConfigs(updates, baseline, arch, algorithm) : [];
  // 总览已按实验叠加损失和胜率。
  const normal = configs.filter((config) => !config.section);
  const modernPipeline = configs.filter((config) => config.section === 'pipeline');
  const modernTitles = new Set(modernPipeline.map((config) => config.title));
  const pipeline = pipelineConfigs(updates).filter((config) => !modernTitles.has(config.title));
  const behaviorRows = updates.filter((row) => row.behavior);
  const behavior = behaviorConfigs(behaviorRows);
  document.getElementById('pipeline').hidden = !(pipeline.length || modernPipeline.length);
  document.getElementById('behavior').hidden = !behavior.length;
  const groups = [
    [normal, updates, charts],
    [[...modernPipeline, ...pipeline], updates, pipelineCharts],
    [behavior, behaviorRows, behaviorCharts],
  ];
  groups
    .flatMap(([configs, rows, container]) => configs.map((config) => ({ config, rows, container })))
    .forEach(({ config, rows, container }, index) => {
      const chart = drawChart(config, rows, container);
      if (!chart || index !== focused) return;
      chart.svg.focus({ preventScroll: true });
      const selected = rows.findIndex((row) => String(row.update) === active);
      if (selected >= 0) chart.show(selected);
    });
}

function panel(parent, title, headings) {
  const box = element(parent, 'article', 'panel');
  element(box, 'h2', '', title);
  const table = element(element(box, 'div', 'table-wrap'), 'table');
  const head = element(element(table, 'thead'), 'tr');
  headings.forEach((label) => element(head, 'th', '', label));
  return element(table, 'tbody');
}

function picker(runs) {
  const list = byId('runs');
  list.replaceChildren();
  for (const run of runs) {
    const row = element(list, 'tr');
    const label = element(element(row, 'th'), 'label');
    const radio = element(label, 'input');
    radio.type = 'radio';
    radio.name = 'primary';
    radio.checked = run.tag === primary;
    label.append(' ' + run.tag);
    radio.onchange = () => {
      primary = run.tag;
      compared.delete(primary);
      refresh();
    };
    const compare = element(element(row, 'td'), 'input');
    compare.type = 'checkbox';
    compare.setAttribute('aria-label', '对比 ' + run.tag);
    compare.disabled = radio.checked;
    compare.checked = compared.has(run.tag);
    compare.onchange = () => {
      if (compare.checked) compared.add(run.tag);
      else compared.delete(run.tag);
      refresh();
    };
    for (const value of [
      run.updatesCount ?? run.updates.length,
      run.elapsedTime,
      run.avgUpdateTime,
    ])
      element(row, 'td', '', format(value));
  }
}

// 用步号关联不同实验，保留各自的采样间隔。
function overview(runs) {
  const [run] = runs;
  const cards = byId('kpis'),
    recipes = byId('recipes'),
    plots = byId('comparison');
  cards.replaceChildren();
  recipes.replaceChildren();
  plots.replaceChildren();
  const last = run.updates.at(-1) ?? {};
  const stats = {
    实验: run.tag,
    算法: run.algorithm?.toUpperCase(),
    验证准确率: run.bestValMetrics?.macro_top1,
    更新步: last.update,
    优化器步数: last.optimizer_steps,
    损失: last.loss,
    奖励: last.reward ?? last.rollingAvgReward ?? (run.algorithm === 'bc' ? null : last.mean_reward),
    总耗时: run.elapsedTime,
    每轮耗时: run.avgUpdateTime,
    [last.pipeline?.totalFps != null ? '采集 FPS' : '吞吐']: last.pipeline?.fps ?? last.fps,
    '含训练 FPS': last.pipeline?.totalFps,
    '最慢 / 平均': Number.isFinite(last.pipeline?.imbalance)
      ? last.pipeline.imbalance.toFixed(2) + '×' + (last.pipeline.imbalanced ? ' · 负载失衡' : '')
      : null,
  };
  const rate = last.winRate ?? last.rollingWinRate ?? (run.algorithm === 'bc' ? null : last.win_rate);
  if (Number.isFinite(rate)) stats.胜率 = format(rate * 100) + '%';
  stats['解释方差'] = last.explainedVariance ?? last.explained_variance;
  const rawStats = {
    总耗时: Number.isFinite(run.elapsedSeconds) ? run.elapsedSeconds + ' s' : null,
    每轮耗时: Number.isFinite(run.avgUpdateSeconds) ? run.avgUpdateSeconds + ' s' : null,
    '最慢 / 平均': last.pipeline?.imbalance,
    胜率: Number.isFinite(rate) ? `${rate} (${rate * 100}%)` : null,
  };
  for (const [title, value] of Object.entries(stats)) {
    if (value == null || value === '—') continue;
    const card = element(cards, 'article', 'card');
    if (title === '最慢 / 平均' && last.pipeline.imbalanced) card.classList.add('alert');
    element(card, 'h2', '', title);
    element(card, 'strong', '', format(value));
    const details = [title, String(rawStats[title] ?? value)];
    if (title === '胜率' && rate === last.win_rate && Number.isFinite(last.wins) && Number.isFinite(last.losses)) {
      details.push(`${last.wins} / (${last.wins} + ${last.losses})`);
    }
    attachTooltip(card, details);
  }
  for (const item of runs) {
    if (!item.recipe || !Object.keys(item.recipe).length) continue;
    const details = element(recipes, 'details', 'panel');
    element(details, 'summary', '', item.tag + ' · 配方快照');
    element(details, 'pre', '', JSON.stringify(item.recipe, null, 2));
  }
  const metrics = [
    ['损失', (row) => row.loss ?? row.train_loss ?? row.policyLoss],
    ['奖励', (row) => row.reward ?? row.rollingAvgReward ?? row.avgReward ?? row.mean_reward],
    ['胜率 (%)', (row) => row.winRate ?? row.rollingWinRate ?? row.win_rate, true],
  ];
  for (const [title, read, percent] of metrics) {
    const steps = new Map(),
      lines = [];
    runs.forEach((item, i) => {
      const key = 'run' + i;
      for (const row of item.updates) {
        const value = read(row);
        if (!Number.isFinite(value)) continue;
        if (!steps.has(row.update)) steps.set(row.update, { update: row.update });
        steps.get(row.update)[key] = value;
      }
      if (item.updates.some((row) => Number.isFinite(read(row))))
        lines.push(series(key, item.tag, i, 'left', percent));
    });
    if (lines.length)
      drawChart(
        { title, left: title, series: lines, connect: true },
        [...steps.values()].sort((a, b) => a.update - b.update),
        plots,
      );
  }
  if (!run.updates.length) element(plots, 'p', 'muted', '暂无训练更新');
  renderCharts(run.updates, run.baseline ?? run.evaluations?.v01 ?? {}, run.arch, run.algorithm);
}

// GPU 计时可能延后返回，分位数按独立样本计算。
function systemMetrics(runs) {
  const root = byId('samples');
  root.replaceChildren();
  for (const run of runs) {
    const { samples = {}, counters = {} } = run.metrics ?? {};
    const body = panel(root, run.tag + ' · 吞吐与耗时', [
      '指标',
      '样本数',
      '最新',
      '均值',
      'P50',
      'P95',
      '最大',
    ]);
    for (const [name, values] of Object.entries(samples)) {
      const sorted = [...values].sort((a, b) => a - b);
      const quantile = (p) => sorted[Math.ceil(sorted.length * p) - 1];
      const row = element(body, 'tr');
      const mean = values.reduce((a, b) => a + b, 0) / values.length;
      for (const value of [
        name,
        values.length,
        values.at(-1),
        mean,
        quantile(0.5),
        quantile(0.95),
        sorted.at(-1),
      ])
        element(row, 'td', '', format(value));
    }
    if (!body.children.length) element(element(body, 'tr'), 'td', 'muted', '暂无采样');
    if (Object.keys(counters).length) {
      const table = panel(root, run.tag + ' · 累计计数', ['计数器', '累计值']);
      for (const [key, value] of Object.entries(counters)) {
        const row = element(table, 'tr');
        element(row, 'td', '', key);
        element(row, 'td', '', format(value));
      }
    }
  }
  element(root, 'p', 'hint', 'cuda_ms 为异步返回的 GPU 耗时，单位为毫秒。分位数按采样值排序计算。');
}

// 对齐教练发现和基准指标，沿用报告中的告警等级。
function findings(data) {
  const rows = new Map();
  function visit(value, key) {
    if (value == null) return;
    if (typeof value !== 'object') {
      rows.set(key, { value });
    } else if (Array.isArray(value)) {
      value.forEach((item, i) =>
        visit(item, [key, item?.key ?? item?.name ?? i].filter((x) => x !== '').join(' / ')),
      );
    } else if (value.findings) {
      visit(value.findings, key);
    } else if (
      'observation' in value ||
      'value' in value ||
      ('status' in value && !value.findings)
    ) {
      const observed = value.observation?.value ?? value.observation ?? value.value ?? value.score;
      rows.set(key, {
        value: typeof observed === 'object' ? JSON.stringify(observed) : observed,
        status: value.status,
        delta: value.deltaFromPrevious,
        note: value.prescription?.suggestedAction ?? value.why,
      });
    } else {
      for (const [name, child] of Object.entries(value))
        visit(child, [key, child?.key ?? name].filter(Boolean).join(' / '));
    }
  }
  visit(data?.profiles ?? data, '');
  return rows;
}

function diagnostics(runs) {
  const root = byId('reports');
  root.replaceChildren();
  for (const [title, key] of [
    ['AI 教练 · 行为体检', 'coach'],
    ['四项基准 · 连段 / 立回 / 压制 / 受身', 'benchmarks'],
    ['对战评测', 'eval'],
    ['Lua 历史评测', 'evaluations'],
  ]) {
    const columns = runs.map((run) => findings(run[key]));
    const names = new Set(columns.flatMap((column) => [...column.keys()]));
    if (!names.size) continue;
    const body = panel(root, title, ['指标', ...runs.map((run) => run.tag)]);
    for (const name of names) {
      const row = element(body, 'tr');
      element(row, 'th', '', name);
      for (const column of columns) {
        const { value, status, delta, note } = column.get(name) ?? {};
        const color = /red|fail|error|critical/i.test(status)
          ? 'alert'
          : /yellow|warn/i.test(status)
            ? 'warning'
            : '';
        const cell = element(
          row,
          'td',
          color,
          [status, format(value), Number.isFinite(delta) ? 'Δ ' + format(delta) : '']
            .filter((x) => x !== undefined && x !== '')
            .join('  '),
        );
        if (note) element(cell, 'small', '', ' · ' + note);
      }
    }
  }
  if (!root.children.length) element(root, 'p', 'muted', '暂无教练或基准报告');
}

async function getJSON(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw Error(response.status);
  return response.json();
}

async function refresh() {
  pending?.abort();
  const request = new AbortController();
  pending = request;
  try {
    const [runs] = await Promise.all([
      offline ?? getJSON('/api/runs', request.signal),
      window.refreshComparison?.(request.signal),
    ]);
    if (!runs.some((run) => run.tag === primary)) primary = runs[0]?.tag;
    picker(runs);
    if (!runs.length) {
      byId('status').textContent = '等待实验数据';
      return;
    }
    const selected = runs
      .filter((run) => run.tag === primary || compared.has(run.tag))
      .sort((a, b) => Number(b.tag === primary) - Number(a.tag === primary));
    const details = [];
    for (const run of selected)
      details.push(
        offline ? run : await getJSON('/api/runs/' + encodeURIComponent(run.tag), request.signal),
      );
    overview(details);
    systemMetrics(details);
    diagnostics(details);
    byId('status').textContent = offline ? '离线快照' : '更新于 ' + new Date().toLocaleTimeString();
  } catch (error) {
    if (!request.signal.aborted) byId('status').textContent = '读取失败 · ' + error.message;
  } finally {
    if (tooltipOwner && !tooltipOwner.isConnected) hideLiveTooltip(tooltipOwner);
    if (pending === request) pending = null;
  }
}

const buttons = document.querySelectorAll('[data-view]');
for (const button of buttons)
  button.onclick = () => {
    for (const item of buttons) {
      item.setAttribute('aria-pressed', String(item === button));
      byId(item.dataset.view).hidden = item !== button;
    }
  };
if (!offline) {
  const pause = byId('pause');
  pause.hidden = byId('refresh').hidden = false;
  pause.onclick = () => {
    paused = !paused;
    pause.textContent = paused ? '恢复刷新' : '暂停刷新';
    if (!paused) refresh();
  };
  byId('refresh').onclick = refresh;
  setInterval(() => {
    if (!paused && !pending && !document.hidden) refresh();
  }, 10000);
}
refresh();
