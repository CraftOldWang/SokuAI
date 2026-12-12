// 链路 2｜masterSources 汇集经典清单与符合评分要求的现代录像。verifyMasterPoolRows 将训练快照追溯到原录像。
import { resolveReplayPath } from '../replay-io.ts';
import assert from 'node:assert/strict';
import { mkdir, rename, unlink, writeFile } from 'node:fs/promises';
import { randomUUID } from 'node:crypto';
import { dirname, join, relative } from 'node:path';
import { root, out, names, json, loadFence, safeRead, excluded } from './replay-filter.ts';

export async function saveMasterJson(path: string, value: unknown, indent?: number) {
  const temporary = path + '.' + randomUUID() + '.tmp';
  await mkdir(dirname(path), { recursive: true });
  try {
    await writeFile(temporary, JSON.stringify(value, null, indent) + (indent ? '\n' : ''), {
      flag: 'wx',
    });
    await rename(temporary, path);
  } finally {
    await unlink(temporary).catch((e) => {
      if (e.code !== 'ENOENT') throw e;
    });
  }
}

export async function masterSources(
  char: number,
  fence: import('./replay-filter.ts').Fence,
  includeReserve = false,
) {
  const dir = join(out, '../../benchmarks/manifests/v5-2-master-manifests');
  const { replays } = await json(join(dir, names[char].toLowerCase() + '.json'));
  if (includeReserve && char === 5) {
    const reserve = await json(join(dir, 'youmu-remilia-reserve.json')).catch((e) => {
      if (e.code !== 'ENOENT') throw e;
    });
    if (reserve) replays.push(...reserve.replays);
  }
  const modern = fence.modern.filter(
    (r) =>
      r.verified?.ok &&
      !excluded(r, fence) &&
      r.characters.some((id: number, i: number) => id === char && (r.ratings?.[i] ?? 0) >= 2300),
  );
  const classic = replays.map((r: Record<string, any>) => ({
    ...r,
    source: 'classic',
    file: relative(root, resolveReplayPath(dir, r.file)),
  }));
  return { classic, modern };
}
export async function verifyMasterPoolRows(
  rows: import('../../../scenarios/snapshots/types.ts').LegacyRow[],
  exclusionPath: typeof import('../../../scenarios/snapshots/provenance.ts').exclusionPath,
) {
  const { restoreSnapshot } = await import('../../../scenarios/snapshots/codec.ts');
  const { weatherOffset } = await import('../../../battle/queries/replay.ts');
  const fence = await loadFence(exclusionPath),
    maps = new Map(),
    hashes = new Map(),
    seen = new Set();
  for (const row of rows) {
    assert.ok(row.targetChar !== undefined);
    if (!maps.has(row.targetChar)) {
      const { classic, modern } = await masterSources(row.targetChar, fence, true);
      maps.set(row.targetChar, new Map([...classic, ...modern].map((r) => [r.id, r])));
    }
    const source = maps.get(row.targetChar).get(row.replay);
    assert.ok(source && !excluded(source, fence) && !fence.hashes.has(row.sha256 ?? ''));
    const { side, frame, round } = row;
    assert.ok(
      (side === 0 || side === 1) &&
        Number.isSafeInteger(frame) &&
        frame > 0 &&
        Number.isSafeInteger(round) &&
        round >= 0,
    );
    assert.ok(
      source.characters[side] === row.targetChar &&
        source.characters[1 - side] === row.opponent &&
        String(source.set) === String(row.set) &&
        (source.source === 'classic' || source.ratings[side] >= 2300),
    );
    const { packed, ...key } = row;
    const { state } = restoreSnapshot(Buffer.from(packed, 'base64'), key, row.targetChar);
    const p = state.players[side],
      q = state.players[1 - side];
    const stunned = q.actionId >= 50 && q.actionId <= 99;
    assert.ok(p.hp > 0 && q.hp > 0);
    switch (row.tag) {
      case '22b_crush':
        assert.ok(
          row.targetChar === 5 && row.category === '22b_crush' && [143, 145].includes(q.actionId),
        );
        break;
      case 'remilia_22b':
        assert.ok(
          row.targetChar === 5 &&
            row.category === 'remilia_22b' &&
            q.characterId === 6 &&
            (q.actionId === 564 || (q.actionId === 560 && q.sequenceId === 5)),
        );
        break;
      case 'spell_confirm': {
        assert.ok(row.spellConfirmSlot !== undefined);
        const card = p.hand.cards[row.spellConfirmSlot],
          weather = new DataView(p.mem.buffer, p.mem.byteOffset, p.mem.byteLength).getInt16(
            weatherOffset,
            true,
          );
        assert.ok(
          row.category === 'combo_confirm' &&
            row.targetChar === 5 &&
            stunned &&
            card?.id === row.spellConfirmCardId &&
            [203, 204].includes(card.id) &&
            (weather === 11 ||
              p.hand.cards.length >= Math.max(1, card.cost - (weather === 2 ? 1 : 0))),
        );
        break;
      }
      case 'okizeme':
        assert.ok(row.category === 'combo_confirm' && row.targetChar === 5 && q.actionId === 98);
        break;
      case 'combo_confirm':
        assert.ok(
          row.category === 'combo_confirm' &&
            stunned &&
            p.comboCount === 1 &&
            row.starter !== undefined &&
            [300, 301, 303, 305, 308, 311].includes(row.starter),
        );
        break;
      default:
        throw Error('Unknown master replay tag ' + row.tag);
    }
    if (!hashes.has(source.id)) hashes.set(source.id, (await safeRead(source, fence))!.digest);
    assert.equal(hashes.get(source.id), row.sha256);
    // 同一录像可提供多个快照，以内容摘要、阵营、回合和帧共同判重。
    const identity = [row.sha256, side, round, frame].join('/');
    assert.ok(!seen.has(identity));
    seen.add(identity);
  }
  return { heldOutOverlap: 0, replays: hashes.size, anchors: rows.length };
}
