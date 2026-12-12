// 链路 4 · 通用宏覆盖率审计。按目标方评分为四个角色各挑五场不同 set 的已验证回放，重放并统计可复现的宏决策与失败原因。
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { loadMatchData, copy, startMatch } from '../../../battle/engine.ts';
import { replayStepper } from '../../../battle/engine.ts';
import {
  fighting,
  initialize,
  context,
  setAction,
  drawCard,
} from '../../../battle/queries/replay.ts';
import { parseReplayBinary } from '../../datasets/replay-io.ts';
import {
  labelGenericDecision,
  genericMoveTable,
  extractMacroMasks,
  resolveGenericTopCard,
  MACRO_NAMES,
} from '../../../features/generic.ts';

export async function audit() {
  const corpus = resolve('data/web-collect-rep/soku-top10-high');
  const manifest = JSON.parse(await readFile(resolve(corpus, 'manifest.json'), 'utf8'));
  const groups = [];
  for (const charId of [0, 2, 6, 7]) {
    const sets = new Set(),
      rows: Record<string, any>[] = [];
    const candidates = manifest.replays
      .filter((r: Record<string, any>) => r.verified.ok && r.characters.includes(charId))
      .map((r: Record<string, any>) => ({ ...r, side: r.characters.indexOf(charId) }))
      .sort(
        (a: Record<string, any>, b: Record<string, any>) =>
          b.ratings[b.side] - a.ratings[a.side] || a.id.localeCompare(b.id),
      );
    let moves;
    for (const r of candidates) {
      if (sets.has(r.set)) continue;
      sets.add(r.set);
      const replay = parseReplayBinary(await readFile(resolve(corpus, r.file)));
      assert.deepEqual([replay.player1.character.id, replay.player2.character.id], r.characters);
      assert.equal(replay.frameCount, r.verified.frameCount);
      const data = await loadMatchData(r.characters);
      moves ??= genericMoveTable(startMatch(data, charId, 7, 14, charId), 0, { data, charId });
      const state = initialize(replay, data, {}),
        tick = replayStepper(state, data);
      const row = {
        file: r.file,
        side: r.side,
        elo: r.ratings[r.side],
        decisions: 0,
        valid: 0,
        commands: 0,
        failures: {} as Record<string, number>,
      };
      // Eight nonoverlapping windows across input time. Walk consecutive macro
      // decisions in each window, respecting the exact exporter's elapsed time.
      let next = 0,
        window = -1,
        sampled = 0;
      while (state.inputIndex < replay.frameCount && state.matchState !== 5) {
        const index = state.inputIndex;
        const w = Math.floor((index * 8) / replay.frameCount);
        if (w !== window) {
          window = w;
          sampled = 0;
        }
        // 每场按输入进度分八段，每段最多取六次决策；下一次从当前宏的 dt 之后开始，避免重复采同一段输入。
        if (state.matchState === fighting && sampled < 6 && state.frame >= next) {
          const result = labelGenericDecision(copy(state), replay, r.side, data);
          if (result) {
            row.decisions++;
            sampled++;
            next = state.frame + result.dt;
            if (result.reason === null) {
              row.valid++;
              row.commands += Number(result.command);
            } else row.failures[result.reason] = (row.failures[result.reason] ?? 0) + 1;
          }
        }
        tick(replay.player1.inputWords[index], replay.player2.inputWords[index]);
      }
      rows.push(row);
      if (rows.length === 5) break;
    }
    assert.equal(rows.length, 5);
    const sum = (k: any) => rows.reduce((n, r) => n + r[k], 0);
    groups.push({
      charId,
      moves,
      rows,
      decisions: sum('decisions'),
      valid: sum('valid'),
      commands: sum('commands'),
      percent: (100 * sum('valid')) / sum('decisions'),
    });
    console.log('Character', charId, sum('valid'), '/', sum('decisions'));
  }
  return {
    schema: 'generic-macro-coverage-v1',
    protocol:
      'Five highest-rated target perspectives from distinct sets per character in soku-top10-high. First six actionable decisions per eighth of each replay, sampled serially. Commands must reproduce the recorded entry and holds must reproduce both fighters. Forced spans excluded.',
    groups,
  };
}
function markdown({ protocol, groups }: Record<string, any>) {
  const names = ['Reimu (0)', 'Sakuya (2)', 'Remilia (6)', 'Yuyuko (7)'];
  const lines = [
    '# Generic macro coverage',
    '',
    protocol,
    '',
    '| Character | Replays | Verified / sampled | Verified commands | Coverage |',
    '|---|---:|---:|---:|---:|',
  ];
  groups.forEach((g: Record<string, any>, i: number) =>
    lines.push(
      '| ' +
        [
          names[i],
          g.rows.length,
          g.valid + ' / ' + g.decisions,
          g.commands,
          g.percent.toFixed(2) + '%',
        ].join(' | ') +
        ' |',
    ),
  );
  for (const stance of ['ground', 'air']) {
    lines.push(
      '',
      '## ' + (stance === 'ground' ? 'Ground' : 'Air') + ' actions',
      '',
      'Default skills, full spirit, clean inputs. Cells give engine action IDs. A dash marks an unavailable or duplicate input. A includes close and far receipts.',
      '',
      '| Macro | ' + names.join(' | ') + ' |',
      '|---|---:|---:|---:|---:|',
    );
    for (const name of MACRO_NAMES.slice(28, 51)) {
      lines.push(
        '| ' +
          [
            name,
            ...groups.map((g: Record<string, any>) => g.moves[stance][name]?.join(', ') ?? '—'),
          ].join(' | ') +
          ' |',
      );
    }
  }
  lines.push(
    '',
    '## Movement, defense and cards',
    '',
    'Cells list fixtures where the legal mask offered the macro. G = standing, J = airborne, F = active flight, B = standing blockstun, AB = air blockstun, T = techable air hitstun, W = grounded wake-up, H = hand with skill card 100, C = held B during shot startup.',
    '',
    '| Macro | ' + names.join(' | ') + ' |',
    '|---|---|---|---|---|',
  );
  for (const [m, name] of MACRO_NAMES.entries()) {
    if (m >= 28 && m <= 50) continue;
    const cells = groups.map(
      (g: Record<string, any>) =>
        Object.keys(g.fixtures)
          .filter((k) => g.fixtures[k].includes(name))
          .join(', ') || '—',
    );
    lines.push('| ' + [name, ...cells].join(' | ') + ' |');
  }
  lines.push(
    '',
    '## Skill card receipts',
    '',
    'Default grounded fighter with a full hand. Each cell gives the action dispatched by activating the card. The JSON also records the slot, variant, directional upgrade and cost.',
    '',
    '| Card | ' + names.join(' | ') + ' |',
    '|---|---:|---:|---:|---:|',
  );
  for (let id = 100; id <= 111; id++)
    lines.push(
      '| ' +
        [id, ...groups.map((g: Record<string, any>) => g.cards[id]?.activate ?? '—')].join(' | ') +
        ' |',
    );
  lines.push('');
  return lines.join('\n');
}
export async function writeAudit(report: Record<string, any>) {
  for (const g of report.groups) {
    const charId = g.charId,
      data = await loadMatchData(charId, charId),
      options = { data, charId };
    const base = startMatch(data, charId, 7, 14, charId);
    const cardState = (id: number) => {
      const state = copy(base),
        p = state.players[0],
        ctx = context(state, data, {});
      p.deck = [id, 0, 0, 0, 0];
      for (let i = 0; i < 5; i++) assert.ok(drawCard(ctx, p));
      return state;
    };
    g.cards = {};
    g.fixtures = {};
    for (const id of data.cardTable(charId)!.keys())
      if (id >= 100 && id < 300) {
        g.cards[id] = resolveGenericTopCard(cardState(id), 0, options);
      }
    for (const [key, id, air] of [
      ['G', 0, false],
      ['J', 9, true],
      ['F', 214, true],
      ['B', 151, false],
      ['AB', 158, true],
      ['T', 71, true],
      ['W', 98, false],
      ['H', 0, false],
      ['C', 400, false],
    ] as const) {
      const state = key === 'H' ? cardState(100) : copy(base),
        p = state.players[0];
      if (air) p.positionY = 190;
      setAction(context(state, data, {}), p, id);
      if (key === 'T') p.untech = 0;
      if (key === 'C') p.prevWord = 32;
      const { macroMask } = extractMacroMasks(state, 0, options);
      g.fixtures[key] = MACRO_NAMES.filter((_, i) => macroMask[i]);
    }
  }
  await writeFile(
    resolve('output/analysis/generic-macro-coverage.json'),
    JSON.stringify(report, null, 2) + '\n',
  );
  await writeFile(resolve('output/analysis/generic-macro-coverage.md'), markdown(report));
}
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url)
  await writeAudit(await audit());
