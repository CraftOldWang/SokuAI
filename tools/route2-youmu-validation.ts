/** P5. Run once per shard, then --merge with the same options. */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import type { BattleState, Side } from '../battle/types.ts';
import type { MacroMasks } from '../contracts/index.ts';
import { installSimulatorSpy } from './static-mask-spy.ts';

const { values } = parseArgs({
  options: {
    directory: { type: 'string', default: 'output/route2/bench/youmu_static_mask' },
    replays: { type: 'string', default: '240' },
    'per-replay': { type: 'string', default: '450' },
    live: { type: 'string', default: '100100' },
    shards: { type: 'string', default: '1' },
    shard: { type: 'string', default: '0' },
    merge: { type: 'boolean' },
    'guard-samples': { type: 'string' },
  },
});
const shards = Number(values.shards),
  shard = Number(values.shard);
const replays = Number(values.replays),
  perReplay = Number(values['per-replay']),
  live = Number(values.live);
assert([shards, shard, replays, perReplay, live].every((x) => Number.isSafeInteger(x) && x >= 0));
assert(shard < shards && shards <= 4 && replays <= 240 && perReplay > 0);
const model = 'models/youmu_ppo_macro_v5_3_final.json';
const root = 'output/overnight-2026-12-13';
const dataset = resolve(root, 'bc_dataset_r4_clean');
const file = (path: string) => resolve(values.directory, path);
await mkdir(values.directory, { recursive: true });
const started = performance.now();
const spy = installSimulatorSpy();
const { loadMatchData, initializeReplay, replayStepper, copy, advance } =
  await import('../battle/engine.ts');
const { isOnGround, getTimeStopFrames } = await import('../battle/queries/index.ts');
const { MATCH_PHASE } = await import('../battle/constants/common.ts');
const {
  MACRO_NAMES,
  extractBattleFacts,
  DELAY_BUCKETS,
  extractYoumuMacroMasks,
  persistentMyon,
  myonBusyFrames,
  myonBusyFramesStatic,
} = await import('../macro/index.ts');
const { planYoumuStaticFromState } = await import('../macro/planner/static/youmu.ts');
const data = await loadMatchData(Array.from({ length: 20 }, (_, i) => i));
const options = { data, v5: true, v4: true, v3: true, actionable: true, myonDeliveryGate: true };
const sha = (b: Buffer) => createHash('sha256').update(b).digest('hex');
async function provenance() {
  const files = [
    model,
    root + '/r3-manifest.json',
    dataset + '/meta.json',
    'tools/route2-youmu-validation.ts',
    'tools/static-mask-spy.ts',
    'macro/planner/youmu.ts',
    'macro/planner/static/youmu.ts',
    'macro/planner/static/youmu-rules.ts',
    'macro/planner/static/youmu-guard.ts',
    'macro/planner/static/guard-pressure.ts',
    'macro/planner/static/spell-guard.ts',
    'macro/planner/static/facts.ts',
    'macro/planner/static/timeline.ts',
    'macro/mechanics/myon.ts',
    'macro/executor/youmu.ts',
    'features/blocks/myon.ts',
    'features/youmu.ts',
    'agents/neural/recipe-driver.ts',
    'agents/neural/policy.ts',
    'agents/neural/macro-controller.ts',
  ];
  return Object.fromEntries(await Promise.all(files.map(async (f) => [f, sha(await readFile(f))])));
}
const config = {
  shards,
  replays,
  perReplay,
  live,
  model,
  temperature: 0.55,
  sha256: await provenance(),
};
function checkSpy() {
  for (const [name, n] of Object.entries(spy.counts))
    assert.equal(n, 0, 'Static pipeline used ' + name);
}
function counters() {
  return {
    states: 0,
    tp: 0,
    tn: 0,
    fp: 0,
    fn: 0,
    exact: 0,
    sumJaccard: 0,
    cancelMismatch: 0,
    labels: 0,
    retained: 0,
    retainedMacro: 0,
    chosen: 0,
    accepted: 0,
    settled: 0,
    committed: 0,
  };
}
type Counts = ReturnType<typeof counters>;
function busyCounters() {
  return {
    active: 0,
    equal: 0,
    absoluteError: 0,
    oracle: 0,
    oracleEqual: 0,
    oracleAbsoluteError: 0,
    uninterrupted: 0,
    uninterruptedEqual: 0,
  };
}
type Busy = ReturnType<typeof busyCounters>;
type Errors = Record<string, { count: number; examples: unknown[] }>;
function empty() {
  return {
    groups: {} as Record<string, Counts>,
    byMacro: {} as Record<string, Counts>,
    myon: {} as Record<string, Busy>,
    calls: {} as Record<string, number>,
    disagreements: {} as Errors,
    lostLabels: {} as Errors,
    failures: {} as Errors,
    busyDrift: {} as Errors,
    driftCauses: {} as Record<string, number>,
    trainIds: [] as string[],
    seeds: [] as number[],
    frames: 0,
    crossChecks: 0,
  };
}
const result = empty();
function add<T extends Record<string, number>>(to: T, from: T) {
  for (const k of Object.keys(from)) (to as Record<string, number>)[k] = (to[k] ?? 0) + from[k];
}
function record(table: Errors, key: string, example: () => unknown) {
  const row = (table[key] ??= { count: 0, examples: [] });
  if (++row.count <= 3) row.examples.push(example());
}
function example(s: BattleState, side: Side, id: string | number) {
  const p = s.players[side],
    m = persistentMyon(s, side);
  return {
    id,
    side,
    round: s.currentRound,
    frame: s.frame,
    action: p.actionId,
    seq: p.sequenceId,
    pose: p.poseId,
    sub: p.poseFrame,
    age: p.currentFrame,
    collision: p.collisionType,
    hitstop: p.hitstop,
    freeze: getTimeStopFrames(p),
    oppFreeze: getTimeStopFrames(s.players[1 - side]),
    x: p.positionX,
    y: p.positionY,
    vy: p.speedY,
    prev: p.prevWord,
    top: p.hand.cards[0]?.id,
    myon: m && [
      m.sequenceId,
      m.currentFrame,
      m.hitstop,
      m.positionX,
      m.positionY,
      m.speedX,
      m.speedY,
    ],
  };
}
function compareBusy(s: BattleState, side: Side, id: string | number) {
  const m = persistentMyon(s, side);
  if (!m?.sequenceId) return false;
  const key = String(m.sequenceId);
  const stats = (result.myon[key] ??= busyCounters());
  const predicted = spy.watch(() => myonBusyFramesStatic(s, side, data, m));
  const reference = myonBusyFrames(s, side, data, m);
  stats.active++;
  stats.equal += Number(predicted === reference);
  stats.absoluteError += Math.abs(reference - predicted);
  if (reference !== predicted)
    record(result.busyDrift, 'forecast/' + key + '/' + s.players[side].actionId, () => ({
      ...example(s, side, id),
      predicted,
      reference,
    }));
  // Independently check the existing forecast shortcut against an actual neutral walk.
  if (stats.active <= 10 || stats.active % 31 === 0) {
    const branch = copy(s),
      tick = replayStepper(branch, data);
    let ticks = 0;
    let cause = '';
    const hp = branch.players[side].hp;
    const initialStop = getTimeStopFrames(branch.players[1 - side]);
    do {
      tick(0, 0);
      ticks++;
      if (!cause) {
        const obj = persistentMyon(branch, side);
        if (branch.players.some((p) => p.hp <= 0)) cause = 'KO';
        else if (branch.players[side].hp < hp) cause = 'owner damage';
        else if (getTimeStopFrames(branch.players[1 - side]) > initialStop)
          cause = 'new spell stop';
        else if (obj && (obj.hitstop > m.hitstop || obj.hp < m.hp)) cause = 'object collision';
      }
    } while (ticks < 600 && persistentMyon(branch, side)?.sequenceId);
    if (!cause) {
      stats.uninterrupted++;
      stats.uninterruptedEqual += Number(ticks === predicted);
    }
    stats.oracle++;
    stats.oracleEqual += Number(ticks === predicted);
    stats.oracleAbsoluteError += Math.abs(ticks - predicted);
    if (ticks !== predicted) {
      cause ||= 'other';
      result.driftCauses[cause] = (result.driftCauses[cause] ?? 0) + 1;
    }
    if (ticks !== predicted)
      record(result.busyDrift, 'oracle/' + key + '/' + s.players[side].actionId, () => ({
        ...example(s, side, id),
        predicted,
        reference,
        ticks,
        cause,
      }));
  }
  return true;
}
function score(
  s: BattleState,
  side: Side,
  id: string | number,
  reference: MacroMasks,
  actual: MacroMasks,
  macro: number,
  bucket: number,
) {
  const p = s.players[side],
    a = p.actionId,
    top = p.hand.cards[0]?.id;
  const human = typeof id === 'string';
  const groups = ['all', human ? 'human' : 'live'];
  const ground = isOnGround({ state: s, data }, p);
  if (!ground) groups.push('air');
  if (ground && (a <= 5 || a === 10 || (a >= 200 && a <= 204))) groups.push('groundNeutral');
  if (
    a >= 300 &&
    a < 700 &&
    p.collisionType !== 0 &&
    p.collisionType !== 3 &&
    reference.isCancelContext
  )
    groups.push('postContactCancel');
  if ((a >= 50 && a <= 166) || (a >= 220 && a <= 226) || (macro >= 21 && macro <= 27))
    groups.push('techBeGuard');
  if (a >= 150 && a <= 166) {
    groups.push('guard');
    if (values['guard-samples']) {
      const ref = [8, 9, 10, 21, 22, 23, 24].map((m) => reference.delayMask[m]);
      const f = extractBattleFacts(s, side, data);
      appendFileSync(
        values['guard-samples'],
        JSON.stringify({ id, s: s.frame, side, ref, f }) + '\n',
      );
    }
  }
  if (reference.macroMask.subarray(21, 25).some(Boolean)) groups.push('borderEscape');
  if (reference.macroMask.subarray(25, 28).some(Boolean)) groups.push('tech');
  if (p.hand.cards.length) groups.push('cards');
  if (top === 202 || top === 205) groups.push('top' + top);
  if (a === 602 || a === 605) groups.push('action' + a);
  if (reference.macroMask[51]) groups.push('cardLegal');
  if (compareBusy(s, side, id)) groups.push('myonBusy');
  const row = counters();
  row.states = 1;
  row.cancelMismatch = Number(reference.isCancelContext !== actual.isCancelContext);
  for (let i = 0; i < MACRO_NAMES.length; i++) {
    const f = reference.delayMask[i],
      v = actual.delayMask[i];
    assert.equal(Boolean(v), Boolean(actual.macroMask[i]));
    if (f && v) {
      row.tp++;
      if (f === v) row.exact++;
    } else if (f) row.fn++;
    else if (v) row.fp++;
    else row.tn++;
    if (f !== v)
      record(
        result.disagreements,
        [!f ? 'FP' : !v ? 'FN' : 'delay', MACRO_NAMES[i], a, ground ? 'ground' : 'air'].join('/'),
        () => ({ ...example(s, side, id), forecast: f, static: v }),
      );
  }
  row.sumJaccard = row.tp / (row.tp + row.fp + row.fn);
  const valid = Boolean(actual.delayMask[macro] & (1 << bucket));
  const accepted = Boolean(reference.delayMask[macro] & (1 << bucket));
  if (human) {
    assert(accepted, 'Supervised BC target missing from exported mask');
    row.labels = 1;
    row.retainedMacro = Number(Boolean(actual.macroMask[macro]));
    row.retained = Number(valid);
    if (!valid)
      record(result.lostLabels, MACRO_NAMES[macro] + '/' + a, () => ({
        ...example(s, side, id),
        bucket,
        static: actual.delayMask[macro],
      }));
  } else {
    assert(valid, 'Policy chose an illegal macro or delay');
    row.chosen = 1;
    row.accepted = Number(accepted);
  }
  const targets = groups.map((key) => (result.groups[key] ??= counters()));
  targets.push((result.byMacro[MACRO_NAMES[macro]] ??= counters()));
  for (const target of targets) add(target, row);
  return targets;
}

type Episode = {
  replayId: string;
  group: string;
  start: number;
  length: number;
  side: Side;
  round: number;
};
type Replay = { id: string; sha256: string; file: string; source: string };
const elapsed = () => ((performance.now() - started) / 1000).toFixed(1);
function progress() {
  checkSpy();
  const c = result.groups.all;
  console.error(
    shard,
    elapsed() + 's',
    result.trainIds.length + ' replays',
    JSON.stringify(c),
    'commit',
    c.committed / c.settled,
    'retention',
    c.retained / c.labels,
    'J',
    c.tp / (c.tp + c.fp + c.fn),
  );
}
async function humanValidation() {
  const { parseReplayBinary } = await import('../ml/datasets/replay-io.ts');
  const read = (name: string) => readFile(resolve(dataset, name));
  const meta = JSON.parse((await read('meta.json')).toString());
  assert.equal(meta.macroSchema, 'youmu-allchar-macro-v5');
  assert.equal(meta.myonDeliveryGate, true);
  assert.deepEqual(meta.macroNames, MACRO_NAMES);
  assert.deepEqual(meta.delayBuckets, DELAY_BUCKETS);
  const manifest = await readFile(resolve(root, 'r3-manifest.json'));
  assert.equal(sha(manifest), meta.selectionManifestSha256);
  const rows: Replay[] = JSON.parse(manifest.toString()).replays;
  // Use the training partition implementation, including its seeded Python RNG.
  const groups = JSON.parse(
    execFileSync(
      'python',
      [
        '-c',
        "import runpy,json,sys;print(json.dumps(runpy.run_path('ml/datasets/replay_split.py')['grouped_split'](json.load(sys.stdin))['trainSets']))",
      ],
      { encoding: 'utf8', input: JSON.stringify(meta.episodes.map((ep: Episode) => ep.group)) },
    ),
  );
  const train = Map.groupBy(
    (meta.episodes as Episode[]).filter((ep) => groups.includes(ep.group)),
    (ep) => ep.replayId,
  );
  assert.equal(train.size, 240);
  const [flags, targets, frames, rounds, acts, masks] = await Promise.all(
    [
      'flags.u8',
      'targets.u16',
      'frame_index.u32',
      'round_index.u32',
      'acts.i16',
      'delay_masks.u16',
    ].map(read),
  );
  const ids = [...train.keys()].slice(0, replays).filter((_, i) => i % shards === shard);
  for (const id of ids) {
    const row = rows.find((r) => r.id === id)!;
    assert.equal(row.source, 'soku-top10-high');
    assert.match(id, /^[\w-]+$/);
    const bytes = await readFile(
      resolve('data/web-collect-rep/soku-top10-high/replays', id + '.rep'),
    );
    assert.equal(sha(bytes), row.sha256);
    const replay = parseReplayBinary(bytes),
      s = initializeReplay(replay, data, {}),
      tick = replayStepper(s, data);
    const eligible: { i: number; side: Side; frame: number; round: number }[] = [];
    for (const ep of train.get(id)!) {
      for (let i = ep.start; i < ep.start + ep.length; i++) {
        if ((flags[i] & 9) !== 1) continue;
        eligible.push({ i, side: ep.side, frame: frames.readUInt32LE(4 * i), round: ep.round });
      }
    }
    // Evenly spaced within the replay, including both perspectives for mirror matches.
    const n = Math.min(eligible.length, perReplay);
    assert(n > 0);
    const selected = Array.from(
      { length: n },
      (_, j) => eligible[Math.floor(((j + 0.5) * eligible.length) / n)],
    );
    selected.sort((a, b) => a.frame - b.frame);
    for (const { i, frame, round, side } of selected) {
      while (s.frame < frame) {
        assert(s.inputIndex < replay.frameCount);
        tick(replay.player1.inputWords[s.inputIndex], replay.player2.inputWords[s.inputIndex]);
      }
      assert.equal(s.frame, frame);
      assert.equal(rounds.readUInt32LE(4 * i), round);
      assert.equal(s.currentRound, round);
      assert.equal(s.matchState, MATCH_PHASE.FIGHTING);
      assert.equal(s.players[side].characterId, 5);
      assert.equal(s.players[side].actionId, acts.readInt16LE(i * 4));
      assert.equal(s.players[1 - side].actionId, acts.readInt16LE(i * 4 + 2));
      const delayMask = new Uint16Array(
        masks.buffer,
        masks.byteOffset + i * MACRO_NAMES.length * 2,
        MACRO_NAMES.length,
      );
      const reference = {
        delayMask,
        macroMask: Uint8Array.from(delayMask, (v) => Number(v !== 0)),
        isCancelContext: Boolean(flags[i] & 2),
        legalMacroCount: delayMask.filter(Boolean).length,
      };
      if (frame === selected[0].frame || (result.groups.human?.states ?? 0) % 101 === 0) {
        const current = extractYoumuMacroMasks(s, side, options);
        assert.deepEqual(current.delayMask, delayMask, id + ' forecast replay drift at ' + frame);
        result.crossChecks++;
      }
      const actual = spy.watch(() => planYoumuStaticFromState(s, side, data, options));
      score(s, side, id, reference, actual, targets[2 * i], targets[2 * i + 1]);
    }
    result.trainIds.push(id);
    if (result.trainIds.length % 5 === 0) progress();
  }
  progress();
}

async function liveValidation() {
  const { createAgent, loadModel } = await import('../agents/neural/policy.ts');
  const { makeRng } = await import('../agents/random.ts');
  const { startYoumuDeckMatch, selectDecks } = await import('../scenarios/decks/index.ts');
  const policy = await loadModel(resolve(model));
  assert.equal(policy.charId, 5);
  assert.equal(policy.myonDeliveryGate, true);
  const characters = [5, 5] as const;
  const quota = Math.ceil((live - shard) / shards);
  for (let seed = 528001 + shard; (result.groups.live?.chosen ?? 0) < quota; seed += shards) {
    result.seeds.push(seed);
    const decks = selectDecks(
      data,
      { characters, deckPolicy: 'mainstream' },
      makeRng(seed ^ 0x4394),
    );
    const s = startYoumuDeckMatch(data, seed, { owned: true }, 5, decks, 5),
      tick = replayStepper(s, data);
    function player(side: Side) {
      type Choice = {
        macro: number;
        bucket: number;
        action: number;
        frame: number;
        targets: Counts[];
        masks: MacroMasks;
        immediate?: boolean;
      };
      let current: Choice | undefined;
      let selected: Choice | undefined;
      const agent = spy.watch(() =>
        createAgent(policy, {
          data,
          side,
          rng: makeRng(seed ^ (side ? 0x5432 : 0x8462)),
          temp: config.temperature,
          youmuPlannerMode: 'static',
          onMacro(_, state, macro, delay, masks) {
            assert(!current && masks, 'Overlapping macro or missing mask');
            current = selected = {
              macro,
              bucket: DELAY_BUCKETS.indexOf(delay),
              action: state.players[side].actionId,
              frame: state.frame,
              targets: [],
              masks,
            };
          },
          onMacroOutcome(_, state, outcome) {
            assert(current);
            assert.equal(current.macro, outcome.macroId);
            assert.equal(DELAY_BUCKETS[current.bucket], outcome.delayBucket);
            if (!current.targets.length) current.immediate = outcome.committed;
            for (const group of current.targets) {
              group.settled++;
              group.committed += Number(outcome.committed);
            }
            if (!outcome.committed) {
              const { macro, action, bucket, frame } = current;
              const key = [
                outcome.interruptReason ?? 'uncommitted',
                MACRO_NAMES[macro],
                action,
              ].join('/');
              record(result.failures, key, () => ({
                ...example(state, side, seed),
                startFrame: frame,
                bucket,
              }));
            }
            current = undefined;
          },
        }),
      );
      return (frame: number) => {
        const word = spy.watch(() => agent.word(s, frame));
        // The reference is outside the spy. Both planners see the same pre-input state.
        if (selected) {
          const { macro, bucket, masks } = selected;
          selected.targets = score(
            s,
            side,
            seed,
            extractYoumuMacroMasks(s, side, options),
            masks,
            macro,
            bucket,
          );
          if (selected.immediate !== undefined) {
            for (const group of selected.targets) {
              group.settled++;
              group.committed += Number(selected.immediate);
            }
          }
          selected = undefined;
        }
        return word;
      };
    }
    const p1 = player(0),
      p2 = player(1);
    let frame = 0;
    for (; frame < 8000 && s.matchState === MATCH_PHASE.FIGHTING; frame++) {
      tick(p1(frame), p2(frame));
      if (result.groups.live?.chosen >= quota) break;
    }
    if (s.matchState !== MATCH_PHASE.FIGHTING) {
      p1(frame);
      p2(frame);
    }
    result.frames += s.frame;
    progress();
  }
}

function metrics(c: Counts) {
  const union = c.tp + c.fp + c.fn;
  return {
    ...c,
    jaccard: c.tp / union,
    meanJaccard: c.sumJaccard / c.states,
    falsePositiveRate: c.fp / (c.tn + c.fp),
    falseNegativeRate: c.fn / (c.tp + c.fn),
    delayAgreement: c.exact / union,
    execution: c.committed / c.settled,
    pending: c.chosen - c.settled,
    forecastAcceptance: c.accepted / c.chosen,
    retention: c.retained / c.labels,
    macroRetention: c.retainedMacro / c.labels,
  };
}
async function merge() {
  for (let i = 0; i < shards; i++) {
    const part = JSON.parse(await readFile(file('validation-' + i + '.json'), 'utf8'));
    assert.deepEqual(part.config, config);
    assert.equal(part.shard, i);
    const src: ReturnType<typeof empty> = part.result;
    for (const name of ['groups', 'byMacro'] as const)
      for (const [key, value] of Object.entries(src[name]))
        add((result[name][key] ??= counters()), value);
    for (const [key, value] of Object.entries(src.myon))
      add((result.myon[key] ??= busyCounters()), value);
    for (const name of ['failures', 'lostLabels', 'disagreements', 'busyDrift'] as const) {
      for (const [key, value] of Object.entries(src[name])) {
        const row = (result[name][key] ??= { count: 0, examples: [] });
        row.count += value.count;
        row.examples.push(...value.examples.slice(0, 3 - row.examples.length));
      }
    }
    result.trainIds.push(...src.trainIds);
    result.seeds.push(...src.seeds);
    result.frames += src.frames;
    result.crossChecks += src.crossChecks;
    add(result.calls, src.calls);
    add(result.driftCauses, src.driftCauses);
  }
  assert.equal(new Set(result.trainIds).size, replays);
  assert.equal(new Set(result.seeds).size, result.seeds.length);
  assert((result.groups.live?.chosen ?? 0) >= live);
  const total = metrics(result.groups.all);
  const gates = {
    zeroSimulation: Object.values(result.calls).every((v) => v === 0),
    jaccard: total.jaccard >= 0.995,
    guard: !!result.groups.guard && metrics(result.groups.guard).jaccard >= 0.985,
    execution: total.execution >= 0.997,
    retention: total.retention >= 0.999,
    delayAgreement: total.delayAgreement >= 0.992,
  };
  const groups = Object.fromEntries(Object.entries(result.groups).map(([k, c]) => [k, metrics(c)]));
  const complete =
    replays === 240 &&
    total.labels >= 100000 &&
    total.settled >= 100000 &&
    [
      'top202',
      'top205',
      'myonBusy',
      'borderEscape',
      'tech',
      'postContactCancel',
      'air',
      'groundNeutral',
      'guard',
    ].every((k) => groups[k]?.states > 0);
  const summary = { config, ...result, groups, total, gates, complete };
  await writeFile(file('validation.json'), JSON.stringify(summary, null, 2) + '\n');
  console.log(JSON.stringify({ total, gates, complete, myon: result.myon }));
  if (!Object.values(gates).every(Boolean) || !complete) process.exitCode = 1;
}

try {
  if (!values.merge) {
    const { startMatch } = await import('../battle/engine.ts');
    const s = startMatch(data);
    spy.watch(() => copy(s));
    spy.watch(() => advance(s, 0, 0, data));
    assert.equal(spy.counts['engine.ts:copy'], 1);
    assert.equal(spy.counts['engine.ts:advance'], 1);
    for (const key in spy.counts) spy.counts[key] = 0;
    if (live) await liveValidation();
    if (live)
      console.error(
        'live failures',
        JSON.stringify(
          Object.fromEntries(Object.entries(result.failures).map(([k, v]) => [k, v.count])),
        ),
      );
    if (replays) await humanValidation();
    checkSpy();
    result.calls = spy.counts;
    assert.deepEqual(
      await provenance(),
      config.sha256,
      'Validation source changed during measurement',
    );
    await writeFile(
      file('validation-' + shard + '.json'),
      JSON.stringify({ config, shard, result }) + '\n',
    );
  }
  if (values.merge || shards === 1) {
    Object.assign(result, empty());
    await merge();
  }
} finally {
  spy.dispose();
}
