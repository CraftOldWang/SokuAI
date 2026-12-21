/** Export compact, stratified Youmu decision windows from a verified BC train split. */
import { closeSync, mkdirSync, openSync, readdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { FeatureWriter } from '../../../features/index.ts';
import { ObsDelayBuffer, obsDelayFrames } from '../../../features/obs-delay.ts';
import { createCancelClock } from '../../../macro/index.ts';
import { checkedPath, loadHumanBC } from './human-bc.ts';
import { DEMO_POOLS, simulateHumanReplay, type HumanWindow } from './human-opportunities.ts';

export interface HumanDemoOptions {
  dataset: string;
  manifest: string;
  split?: string;
  outDir: string;
  basicHoldCadence?: number;
  warmupDecisions?: number;
  obsDelayFrames?: number;
}

type WindowRecord = HumanWindow & {
  replayId: string;
  sha256: string;
  side: number;
  start: number;
  length: number;
  warmup: number;
  supervised: number;
  firstFrame: number;
};

export async function extractHumanDemos(
  {
    dataset,
    manifest,
    split,
    outDir,
    basicHoldCadence = 1,
    warmupDecisions = 10,
    obsDelayFrames: delay = 0,
  }: HumanDemoOptions,
  simulate = simulateHumanReplay,
) {
  if (!Number.isSafeInteger(warmupDecisions) || warmupDecisions < 0)
    throw Error('Invalid warmupDecisions');
  obsDelayFrames(delay);
  const bc = loadHumanBC(dataset, manifest, split);
  if (
    !Number.isSafeInteger(basicHoldCadence) ||
    basicHoldCadence < 1 ||
    bc.basicHoldCadence !== basicHoldCadence
  )
    throw Error('Incompatible BC basicHoldCadence');
  if (!delay && bc.obsDelayFrames) throw Error('Incompatible BC obsDelayFrames');
  const writer = delay ? new FeatureWriter(bc.layout) : undefined;
  const out = checkedPath(outDir);
  mkdirSync(out, { recursive: true });
  if (readdirSync(out).length) throw Error('Expected empty demo output directory');
  const files = new Map<string, number>();
  function append(name: string, bytes: Buffer) {
    if (!files.has(name)) files.set(name, openSync(resolve(out, name), 'wx'));
    writeFileSync(files.get(name)!, bytes);
  }

  const windows: WindowRecord[] = [];
  const pools = Object.fromEntries(
    DEMO_POOLS.map((name) => [name, { windows: 0, rows: 0, supervised: 0 }]),
  );
  const filtered = { illegalTargets: 0, unverifiedTargets: 0, emptyWindows: 0 };
  let rows = 0,
    supervisedRows = 0;
  try {
    for (const [replayId, episodes] of bc.episodes) {
      const { bytes, digest } = bc.readReplay(replayId);
      const sides = [...new Set(episodes.map((ep) => ep.side))];
      // BC rows can span many ticks. Rebuild only the observation columns at decision frames.
      const delayed = new Map<string, { 'dense.f32': Buffer; 'tokens.i32': Buffer }>();
      const key = (side: number, round: number, frame: number) => [side, round, frame].join('/');
      const loaded = new Map<(typeof episodes)[number], ReturnType<typeof bc.readEpisode>>();
      let onFrame: Parameters<typeof simulateHumanReplay>[2];
      if (writer) {
        const wanted = new Set<string>();
        for (const ep of episodes) {
          const episode = bc.readEpisode(ep);
          loaded.set(ep, episode);
          for (const row of episode.decisions) wanted.add(key(ep.side, ep.round, row.frame));
        }
        const tracks = sides.map((side) => ({
          side,
          clock: createCancelClock(),
          history: new ObsDelayBuffer(delay),
        }));
        onFrame = (state, data, hits) => {
          for (const { side, clock, history } of tracks) {
            history.push(state, hits, clock(state, side));
            const id = key(side, state.currentRound, state.frame);
            if (!wanted.has(id)) continue;
            const obs = writer.write({
              ...history.view(),
              side,
              data,
              macroMode: 'youmu',
              youmuPlannerMode: bc.planner,
            });
            const dense = new Float32Array(obs.dense.length + obs.validityMask.length);
            dense.set(obs.dense);
            dense.set(obs.validityMask, obs.dense.length);
            delayed.set(id, {
              'dense.f32': Buffer.from(dense.buffer),
              'tokens.i32': Buffer.from(obs.tokens.slice().buffer),
            });
          }
        };
      }
      const bySide = await simulate(bytes, sides, onFrame);
      for (const ep of episodes) {
        const matches = bySide.get(ep.side)!.filter((w) => w.roundIndex === ep.round);
        if (!matches.length) continue;
        const { decisions, observations, endFrame } = loaded.get(ep) ?? bc.readEpisode(ep);
        for (const window of matches) {
          if (window.startFrame > endFrame) {
            filtered.emptyWindows++;
            continue;
          }
          // A move can start inside a multi-frame decision. Include the input that owns it.
          const start = decisions.findLastIndex((row) => row.frame <= window.startFrame);
          const end = decisions.findLastIndex((row) => row.frame <= window.endFrame);
          const first = Math.max(start, 0);
          const target = decisions.slice(first, end + 1).filter((row) => {
            if (!row.legal) filtered.illegalTargets++;
            else if (!row.verified) filtered.unverifiedTargets++;
            return row.legal && row.verified;
          });
          if (!target.length) {
            filtered.emptyWindows++;
            continue;
          }
          const context = decisions
            .slice(Math.max(0, first - warmupDecisions), first)
            .filter((row) => row.legal);
          const selected = [...context, ...target];
          const length = selected.length;
          const obs = selected.map((row) => {
            const original = observations(row.i);
            if (!writer) return original;
            const sample = delayed.get(key(ep.side, ep.round, row.frame));
            if (!sample) throw Error('Missing delayed demo observation at frame ' + row.frame);
            return { ...original, ...sample };
          });
          for (const name of Object.keys(obs[0]) as (keyof (typeof obs)[number])[])
            append(name, Buffer.concat(obs.map((row) => row[name])));
          append('macro.u8', Buffer.from(selected.map((row) => row.macro)));
          append('delay.u8', Buffer.from(selected.map((row) => row.delay)));
          append('is_cancel.u8', Buffer.from(selected.map((row) => row.isCancel)));
          append('supervise_mask.u8', Buffer.alloc(length).fill(1, context.length));
          windows.push({
            ...window,
            replayId,
            sha256: digest,
            side: ep.side,
            start: rows,
            length,
            firstFrame: selected[0].frame,
            warmup: context.length,
            supervised: target.length,
          });
          rows += length;
          supervisedRows += target.length;
          for (const pool of window.pools) {
            pools[pool].windows++;
            pools[pool].rows += length;
            pools[pool].supervised += target.length;
          }
        }
      }
    }
  } finally {
    for (const fd of files.values()) closeSync(fd);
  }
  if (!rows) throw Error('No supervised human demo windows: ' + JSON.stringify(filtered));
  const meta = {
    format: 'human-combo-v1',
    macroMode: 'youmu',
    ...bc.contract,
    obsDelayFrames: delay,
    basicHoldCadence,
    manifestSha256: bc.manifestSha256,
    trainReplays: bc.episodes.size,
    validationReplaysExcluded: bc.validationReplays,
    warmupDecisions,
    windows: windows.length,
    rows,
    supervisedRows,
    filtered,
    pools,
  };
  writeFileSync(resolve(out, 'windows.json'), JSON.stringify(windows), { flag: 'wx' });
  writeFileSync(resolve(out, 'meta.json'), JSON.stringify(meta, null, 2) + '\n', { flag: 'wx' });
  return meta;
}

if (import.meta.main) {
  const { values } = parseArgs({
    options: {
      dataset: { type: 'string' },
      manifest: { type: 'string' },
      split: { type: 'string' },
      out: { type: 'string' },
      'basic-hold-cadence': { type: 'string' },
      'obs-delay-frames': { type: 'string' },
      'warmup-decisions': { type: 'string' },
    },
  });
  if (!values.dataset || !values.manifest || !values.out)
    throw Error(
      'Expected --dataset DIR --manifest FILE --out DIR [--split FILE] [--warmup-decisions 10] [--obs-delay-frames 0]',
    );
  const result = await extractHumanDemos({
    dataset: values.dataset,
    manifest: values.manifest,
    split: values.split,
    outDir: values.out,
    basicHoldCadence: Number(values['basic-hold-cadence'] ?? 1),
    obsDelayFrames: Number(values['obs-delay-frames'] ?? 0),
    warmupDecisions: Number(values['warmup-decisions'] ?? 10),
  });
  console.log(JSON.stringify(result, null, 2));
}
