/**
 * 【ml/train/ 采样入口】把训练奖励、观察器和对手注入常驻决策环境。
 * 标准输入输出只传协议包，诊断信息统一写到标准错误。
 */
import { once } from 'node:events';
import { parseArgs } from 'node:util';
import { loadMatchData } from '../../battle/engine.ts';
import { createLayout } from '../../features/index.ts';
import { inputPath } from '../../scenarios/snapshots/provenance.ts';
import { loadTrainingPool } from '../../scenarios/snapshots/pool.ts';
import {
  MacroEnv,
  WorkerRuntime,
  buildOpponent,
  serveWorker,
  type EpisodeSpec,
  type ResetSpec,
} from '../../env/index.ts';
import { ObserverHub } from '../analyzers/observer.ts';
import { rewardFromRecipe } from './rewards/index.ts';

/** 从对局配置解析对手，神经对手使用独立的推理状态。 */
function opponentFor({ opponent, difficulty }: EpisodeSpec) {
  if (opponent === 'lua') {
    const level = difficulty ?? 'normal';
    if (
      level !== 'easy' &&
      level !== 'normal' &&
      level !== 'hard' &&
      level !== 'super' &&
      level !== 'human'
    )
      throw Error('Invalid Lua difficulty');
    return buildOpponent({ type: 'lua', difficulty: level });
  }
  if (opponent === 'scripted' || opponent === 'masher')
    return buildOpponent({ type: 'scripted', profile: 'masher' });
  if (opponent === 'always-tech' || opponent === 'patient_punisher' || opponent === 'iron_turtle')
    return buildOpponent({ type: 'scripted', profile: opponent });
  const path = opponent === 'neural' ? difficulty : opponent.replace(/^neural:/, '');
  if (!path?.endsWith('.json')) throw Error('Unknown opponent');
  return buildOpponent({ type: 'neural', modelPath: inputPath(path) });
}

/** 同一进程共享只读战斗数据和快照池，各环境独立持有计分和循环状态。 */
async function main() {
  const { values } = parseArgs({
    options: {
      'worker-id': { type: 'string' },
      blocks: { type: 'string' },
      rewards: { type: 'string' },
      gamma: { type: 'string' },
      horizon: { type: 'string' },
      'reset-on-round': { type: 'string' },
      'observe-forced': { type: 'string' },
      snapshots: { type: 'string' },
    },
  });
  function flag(value?: string) {
    if (value !== '0' && value !== '1') throw Error('Expected 0 or 1');
    return value === '1';
  }
  const id = Number(values['worker-id']),
    gamma = Number(values.gamma),
    horizon = Number(values.horizon);
  if (
    !Number.isInteger(id) ||
    id < 0 ||
    id > 0xffffffff ||
    !(gamma >= 0 && gamma <= 1) ||
    !Number.isSafeInteger(horizon) ||
    horizon < 1
  )
    throw Error('Invalid worker options');
  const layout = createLayout((values.blocks ?? '').split(','));
  const rewardTerms = (values.rewards ?? '').split(',').filter(Boolean);
  const semantics = {
    resetOnRound: flag(values['reset-on-round']),
    observeForcedSpan: flag(values['observe-forced']),
  };
  const data = await loadMatchData();
  const pool = values.snapshots ? await loadTrainingPool(values.snapshots) : undefined;
  const worker = new WorkerRuntime(id, new Map(), layout, semantics, undefined, async (spec) => {
    const { seed, anchor } = spec;
    if (anchor != null && !pool) throw Error('Snapshot anchor requires a pool');
    const reset: ResetSpec = pool
      ? {
          kind: 'snapshot',
          seed,
          pool,
          index: anchor == null ? seed % pool.rows.length : Number(anchor),
        }
      : { kind: 'match', seed };
    const side = reset.kind === 'snapshot' ? pool!.rows[reset.index]?.side : 0;
    if (side === undefined) throw Error('Invalid snapshot index');
    const reward = rewardFromRecipe({ rewardTerms }, side);
    const hub = new ObserverHub([reward]);
    let previous = 0;
    const env = new MacroEnv({
      data,
      layout,
      semantics,
      gamma,
      horizon,
      emitForced: true,
      opponent: await opponentFor(spec),
      observers: [hub],
      rewards: [
        {
          reset() {
            previous = 0;
          },
          reward() {
            const { total } = reward.summary();
            const delta = total - previous;
            previous = total;
            return delta;
          },
        },
      ],
    });
    return { env, initial: env.reset(reset) };
  });
  await serveWorker(worker, process.stdin, async (reply) => {
    if (!process.stdout.write(reply)) await once(process.stdout, 'drain');
  });
}

console.log = console.info = console.warn = console.error;
await main();
