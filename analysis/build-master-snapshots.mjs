// 链路六 · 扫描高手录像，按角色和局面配额选出锚点，写入妖梦 GRPO 池或对手锚点清单。
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { constants, setPriority } from 'node:os';
import { Worker, isMainThread, parentPort } from 'node:worker_threads';
import { observer, walk, loadMatchData, crush, fighting } from './pressure/pressure-engine.mjs';
import { pack, restoreSnapshot } from './pressure/training-snapshot-pool.mjs';
import { masterSources, verifyMasterPoolRows, saveMasterJson } from './master-replay-pool.mjs';
import { out, names, loadFence, safeRead, json } from './coach/replay-selection.mjs';
const { parseReplayBinary } = await import('../ml/export-dataset.mjs');
const { eligibleSpells } = await import('./combo/extract-combo-snapshots.mjs');
const limits = {
  '22b_crush': 55,
  remilia_22b: 55,
  spell_confirm: 55,
  combo_confirm: 80,
  okizeme: 80,
};
const interleave = (groups) =>
  Array.from({ length: Math.max(0, ...groups.map((g) => g.length)) }, (_, i) =>
    groups.flatMap((g) => (g[i] ? [g[i]] : [])),
  ).flat();
function ordered(rows, char) {
  const unique = new Map(rows.map((r) => [r.id, r]));
  return interleave([
    ...Map.groupBy(
      [...unique.values()],
      (r) => r.characters[1 - r.characters.indexOf(char)],
    ).values(),
  ]);
}
async function scan({ row, char, tags, reserve }, data, fence) {
  const { digest, bytes } = await safeRead(row, fence),
    rep = parseReplayBinary(bytes);
  assert.deepEqual(
    [rep.frameCount, rep.player1.character.id, rep.player2.character.id],
    [row.verified.frameCount, ...row.characters],
  );
  const obs = observer(data),
    result = [],
    knocked = [false, false],
    recovery = [false, false],
    counts = {};
  walk(rep, data, obs, (state) => {
    if (state.matchState !== fighting) {
      knocked.fill(false);
      recovery.fill(false);
      return;
    }
    for (const side of [0, 1]) {
      const [p, q] = [state.players[side], state.players[1 - side]];
      if (
        p.characterId !== char ||
        p.hp <= 0 ||
        q.hp <= 0 ||
        (row.source !== 'classic' && !(row.ratings[side] >= 2300))
      )
        continue;
      const events = obs.sides[side],
        lastHit = events.events.findLast((e) => e.f === state.frame && e.kind === 'comboHit');
      const contact = events.contacts.at(-1);
      const hitstun = q.actionId >= 50 && q.actionId <= 99;
      const hit = hitstun && lastHit?.amount > 0;
      const close = Math.hypot(p.positionX - q.positionX, p.positionY - q.positionY) < 350;
      const starter = lastHit?.a ?? lastHit?.id;
      const spell =
        hit && char === 5 && eligibleSpells(state, side).find((c) => c.id === 203 || c.id === 204);
      const remilia =
        q.characterId === 6 && (q.actionId === 564 || (q.actionId === 560 && q.sequenceId === 5));
      knocked[side] = hitstun && (knocked[side] || hit);
      const conditions = [
        ['22b_crush', crush(q.actionId) && contact?.f === state.frame && contact.a === 560],
        [
          'remilia_22b',
          remilia &&
            !recovery[side] &&
            (reserve
              ? !(p.actionId >= 50 && p.actionId < 150)
              : close &&
                (p.actionId < 50 ||
                  (p.actionId >= 150 && p.actionId <= 166) ||
                  (p.actionId >= 200 && p.actionId < 300))),
        ],
        ['spell_confirm', spell && q.realLimit < 100],
        [
          'combo_confirm',
          hit &&
            close &&
            p.comboCount === 1 &&
            [300, 301, 303, 305, 308, 311].includes(starter) &&
            q.realLimit < 100,
        ],
        ['okizeme', knocked[side] && close && q.actionId === 98 && q.currentFrame <= 1],
      ];
      if (!reserve || !remilia) recovery[side] = remilia;
      for (const [tag, ok] of conditions) {
        if (
          !ok ||
          !tags.includes(tag) ||
          (counts[tag] ?? 0) >= (tag === '22b_crush' || tag === 'remilia_22b' ? 4 : 1)
        )
          continue;
        const category = ['22b_crush', 'remilia_22b'].includes(tag) ? tag : 'combo_confirm';
        const key = {
          tag,
          category,
          targetChar: char,
          opponent: q.characterId,
          side,
          round: state.currentRound,
          frame: state.frame,
          set: row.set,
          replay: row.id,
          sha256: digest,
        };
        if (tag === 'spell_confirm')
          Object.assign(key, { spellConfirmSlot: spell.slot, spellConfirmCardId: spell.id });
        if (tag === 'combo_confirm') key.starter = starter;
        if (tag === 'remilia_22b') recovery[side] = true;
        result.push(pack(key, state));
        counts[tag] = (counts[tag] ?? 0) + 1;
        break;
      }
    }
    if (
      tags.every((t) => counts[t] >= 1) &&
      !tags.some((t) => ['22b_crush', 'remilia_22b'].includes(t))
    )
      return false;
  });
  return result;
}
async function build(char, workers, fence, reserve = false) {
  const { classic, modern } = await masterSources(char, fence, reserve);
  const rows = reserve
    ? ordered(
        classic.filter((r) => r.characters.includes(6)),
        char,
      )
    : interleave([ordered(classic, char), ordered(modern, char)]);
  const quotas = char === 5 ? limits : { combo_confirm: 80 },
    selected = [],
    ids = new Set();
  const counts = Object.fromEntries(Object.keys(quotas).map((t) => [t, 0]));
  if (reserve) {
    const previous = await json(join(out, 'grpo-snapshots-v5-2.json'));
    await verifyMasterPoolRows(previous.snapshots);
    for (const row of previous.snapshots) {
      selected.push(row);
      counts[row.tag]++;
      ids.add([row.sha256, row.side, row.round, row.frame].join('/'));
    }
  }
  for (let i = 0; i < rows.length; i += workers.length) {
    const tags = Object.keys(quotas).filter((tag) => counts[tag] < quotas[tag]);
    if (!tags.length) break;
    const batch = await Promise.all(
      rows.slice(i, i + workers.length).map((row, j) => {
        if (tags.length === 1 && tags[0] === 'remilia_22b' && !row.characters.includes(6))
          return [];
        return new Promise((ok, fail) => {
          const w = workers[j],
            handle = (r) => {
              w.off('error', fail);
              r.error ? fail(Error(r.error)) : ok(r);
            };
          w.once('message', handle);
          w.once('error', fail);
          w.postMessage({ char, row, tags, reserve });
        });
      }),
    );
    for (const row of batch.flat()) {
      const key = [row.sha256, row.side, row.round, row.frame].join('/');
      // 同一锚点只收一次，已满配额的标签跳过。
      if (ids.has(key) || counts[row.tag] >= quotas[row.tag]) continue;
      ids.add(key);
      counts[row.tag]++;
      selected.push(row);
    }
  }
  const audit = await verifyMasterPoolRows(selected);
  for (const { packed, ...key } of selected)
    restoreSnapshot(Buffer.from(packed, 'base64'), key, char);
  const path =
    char === 5
      ? join(out, 'grpo-snapshots-v5-2.json')
      : join(out, 'v5-2-master-manifests', names[char].toLowerCase() + '-anchors.json');
  await saveMasterJson(path, {
    format: 'grpo-snapshots/v1',
    source: 'classic-modern-master-v5.2',
    snapshots: selected,
    audit: { ...audit, counts, opponents: new Set(selected.map((r) => r.opponent)).size },
  });
  console.log(names[char], counts);
}
if (isMainThread) {
  setPriority(0, constants.priority.PRIORITY_BELOW_NORMAL);
  const workers = Array.from({ length: 8 }, () => new Worker(new URL(import.meta.url)));
  try {
    const fence = await loadFence();
    if (process.argv.includes('--remilia-reserve')) await build(5, workers, fence, true);
    else
      for (const char of process.argv.slice(2).length
        ? process.argv.slice(2).map(Number)
        : [5, 0, 2, 6, 7, 13])
        await build(char, workers, fence);
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
} else {
  const data = await loadMatchData(Array.from({ length: 20 }, (_, i) => i)),
    fence = await loadFence();
  parentPort.on('message', async (task) => {
    try {
      parentPort.postMessage(await scan(task, data, fence));
    } catch (e) {
      parentPort.postMessage({ error: e.stack });
    }
  });
}
