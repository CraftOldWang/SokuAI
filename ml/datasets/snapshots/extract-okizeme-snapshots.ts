// 链路六 · 在通过来源核验的录像中定位妖梦起身压制机会，打包局面并附上来源摘要。
import assert from 'node:assert/strict';
import { readFile, rename, stat, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { replayStepper } from '../../../battle/engine.ts';
import { loadMatchData } from '../../../battle/engine.ts';
import { fighting, initialize } from '../../../battle/queries/replay.ts';
import { parseReplayBinary } from '../replay-io.ts';
import {
  grpoFormat,
  protectedReplayIndex,
  sha256,
} from '../../../scenarios/snapshots/provenance.ts';
import { pack } from './training-snapshot-pool.ts';

// Only open eligible payloads through the shared pinned set/ID/hash/size guard.
export async function extractOkizeme({
  index,
  limit = 100,
}: {
  index?:
    | Awaited<ReturnType<typeof auditedReplayIndex>>
    | Awaited<ReturnType<typeof protectedReplayIndex>>;
  limit?: number;
} = {}) {
  if (!Number.isSafeInteger(limit) || limit < 1) throw Error('Expected a positive snapshot limit');
  index ??= await protectedReplayIndex();
  const snapshots = [],
    seen = new Set();
  const eligible = [...index.rows.values()].filter(
    (row) =>
      index.eligible(row) &&
      row.characters.includes(5) &&
      row.ratings?.length === 2 &&
      row.ratings.every((rating: number) => Number.isFinite(rating) && rating >= 2300),
  );
  if (!eligible.length) throw Error('No eligible okizeme replays');
  const groups = [...Map.groupBy(eligible, (row) => row.oppId).values()];
  const ordered = Array.from({ length: Math.max(...groups.map((group) => group.length)) }, (_, i) =>
    groups.flatMap((group) => group[i] ?? []),
  ).flat();
  const data = await loadMatchData([...new Set(eligible.flatMap((row) => row.characters))]);
  for (const row of ordered) {
    const { payload, digest } = await index.read(row.id);
    // 按实际内容摘要去重，重复录像不会增加起身样本。
    if (seen.has(digest)) continue;
    seen.add(digest);
    const replay = parseReplayBinary(payload);
    assert.deepEqual(
      [replay.frameCount, replay.player1.character.id, replay.player2.character.id],
      [row.verified?.frameCount, ...row.characters],
      row.id,
    );
    const state = initialize(replay, data, {});
    const knocked = [false, false];
    const step = replayStepper(state, data, {
      event(e) {
        if (e.kind === 'comboHit' && e.amount > 0) knocked[e.side] = true;
      },
    });
    // Take one independent knockdown per replay. Action 98 precedes the
    // defender's choice of directional roll (197/198) or neutral rise (199).
    const start = snapshots.length;
    while (
      state.inputIndex < replay.frameCount &&
      state.matchState !== 5 &&
      snapshots.length === start
    ) {
      if (state.frame > replay.frameCount + 10000) throw Error('Replay stalled: ' + row.id);
      step(
        replay.player1.inputWords[state.inputIndex],
        replay.player2.inputWords[state.inputIndex],
      );
      for (const side of [0, 1] as const) {
        const p = state.players[side],
          q = state.players[1 - side];
        if (state.matchState !== fighting || q.actionId < 50 || q.actionId > 99)
          knocked[side] = false;
        if (
          !knocked[side] ||
          p.characterId !== 5 ||
          q.actionId !== 98 ||
          q.currentFrame > 1 ||
          p.hp <= 0 ||
          q.hp <= 0 ||
          Math.hypot(p.positionX - q.positionX, p.positionY - q.positionY) > 350
        )
          continue;
        // combo_confirm is the existing replay-provenance category accepted by
        // verifyGrpoRows. The drill, opponent and metrics dispatch on the tag.
        snapshots.push(
          pack(
            {
              category: 'combo_confirm',
              tag: 'okizeme',
              targetChar: 5,
              opponent: q.characterId,
              set: row.set,
              replay: row.id,
              sha256: digest,
              side,
              round: state.currentRound,
              frame: state.frame,
            },
            state,
          ),
        );
        break;
      }
    }
    if (snapshots.length === limit) break;
  }
  if (!snapshots.length) throw Error('No eligible okizeme anchors');
  const byOpponent = Object.fromEntries(
    [...Map.groupBy(snapshots, (row) => row.opponent)].map(([opponent, rows]) => [
      opponent,
      rows.length,
    ]),
  );
  return {
    format: grpoFormat,
    snapshots,
    audit: {
      ...index.verify(snapshots),
      heldOutOverlap: 0,
      eligibleReplays: eligible.length,
      openedReplays: seen.size,
      byOpponent,
    },
  };
}

async function auditedReplayIndex(path: string) {
  const manifest = JSON.parse(await readFile(path, 'utf8'));
  const rows = new Map<string, import('../../../scenarios/snapshots/types.ts').Replay>(
    manifest.replays.map((row: Record<string, any>) => [row.id, row]),
  );
  assert.equal(manifest.heldOutOverlap, 0);
  assert.equal(rows.size, manifest.replays.length);
  return {
    rows,
    eligible: (row: Record<string, any>) => row.verified?.ok && /^[a-f0-9]{64}$/.test(row.sha256),
    async read(id: string) {
      const row = rows.get(id)!,
        file = resolve(dirname(path), row.file);
      assert.equal((await stat(file)).size, row.bytes, id);
      const payload = await readFile(file);
      const digest = sha256(payload);
      assert.equal(digest, row.sha256, id);
      return { payload, digest };
    },
    verify(snapshots: any) {
      for (const row of snapshots) {
        const source = rows.get(row.replay)!;
        assert.deepEqual(
          [row.set, row.sha256, row.targetChar, row.opponent],
          [source.set, source.sha256, source.characters[row.side], source.characters[1 - row.side]],
        );
      }
      return { verifiedManifestSha256: sha256(Buffer.from(JSON.stringify(manifest))) };
    },
  };
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  const { values } = parseArgs({
    options: {
      out: { type: 'string', default: 'output/analysis/okizeme-snapshots.json' },
      limit: { type: 'string', default: '100' },
      'verified-manifest': { type: 'string' },
    },
  });
  const index =
    values['verified-manifest'] && (await auditedReplayIndex(resolve(values['verified-manifest'])));
  const pool = await extractOkizeme({ limit: Number(values.limit), index: index || undefined });
  await writeFile(values.out + '.partial', JSON.stringify(pool));
  await rename(values.out + '.partial', values.out);
  console.log(JSON.stringify({ snapshots: pool.snapshots.length, ...pool.audit }));
}
