/** 重新读取脚本测试写出的双人输入，不运行策略，核对每场战斗帧、双方失血与比分。 */
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { parseReplayBinary } from '../ml/datasets/replay-io.ts';
import { initializeReplay, loadMatchData, replayStepper } from '../battle/engine.ts';
import { MATCH_PHASE } from '../battle/constants/common.ts';
import { inputPath, sha256 } from '../scenarios/snapshots/provenance.ts';

type Game = {
  side: 0 | 1;
  seed: number;
  frames: number;
  dealt: number;
  lost: number;
  score: number[];
};
type Series = {
  cfg: { hash: string; games: number };
  name: string;
  hash: string;
  charId: number;
  rows: Game[];
};

export async function audit(folder: string, name: string) {
  if (!/^[\w-]{1,64}$/.test(name)) throw Error('Invalid tactic name');
  const series: Series = JSON.parse(readFileSync(inputPath(join(folder, name + '.json')), 'utf8'));
  const { charId, cfg } = series;
  assert.ok(Number.isInteger(charId) && charId >= 0 && charId < 20);
  assert.equal(series.name, name);
  assert.equal(series.rows.length, cfg.games);
  const data = await loadMatchData([5, charId]);
  const pairs = new Map<string, number>();
  const rows: (Game & { file: string; sha256: string; nDP: number; numCaught: number })[] = [];
  for (const [i, r] of series.rows.entries()) {
    const file = join(folder, name + '-' + i + '.rep'),
      bytes = readFileSync(inputPath(file));
    const rep = parseReplayBinary(bytes);
    assert.equal(rep.randomSeed, r.seed);
    assert.equal(r.side, i % 2 === 0 ? 1 : 0);
    assert.equal(rep.player1.character.id, r.side === 0 ? charId : 5);
    assert.equal(rep.player2.character.id, r.side === 1 ? charId : 5);
    const state = initializeReplay(rep, data, {}),
      step = replayStepper(state, data);
    // 输入末字仅存帧号低 16 位。整圈展开到不小于输入帧数。
    let tag = bytes.readUInt16LE(bytes.length - 2);
    while (tag < rep.frameCount) tag += 65536;
    let frames = 0,
      dealt = 0,
      lost = 0,
      nDP = 0,
      numCaught = 0,
      lastHit = -99;
    for (let k = 0; k < tag; k++) {
      const idx = state.inputIndex,
        self = state.players[r.side],
        other = state.players[1 - r.side];
      const a = self.hp,
        b = other.hp,
        ownAction = self.actionId,
        opponentAction = other.actionId;
      const fighting = state.matchState === MATCH_PHASE.FIGHTING;
      if (!fighting) lastHit = -99;
      step(rep.player1.inputWords[idx] ?? 0, rep.player2.inputWords[idx] ?? 0);
      if (!fighting) continue;
      frames++;
      dealt += Math.max(0, b - other.hp);
      lost += Math.max(0, a - self.hp);
      if (other.hp < b) {
        if (k - lastHit > 50) {
          const pair = ownAction + ' vs ' + opponentAction;
          pairs.set(pair, (pairs.get(pair) ?? 0) + 1);
        }
        if (k - lastHit > 50 && charId === 5 && ownAction === 521) {
          nDP++;
          if ([200, 204, 305, 302].includes(opponentAction)) numCaught++;
        }
        lastHit = k;
      }
    }
    const score = [state.players[r.side].score, state.players[1 - r.side].score];
    assert.equal(state.inputIndex, rep.frameCount);
    assert.equal(state.frame, tag);
    assert.deepEqual(
      { frames, dealt, lost, score },
      { frames: r.frames, dealt: r.dealt, lost: r.lost, score: r.score },
      file,
    );
    rows.push({
      file,
      sha256: sha256(bytes),
      side: r.side,
      seed: r.seed,
      frames,
      dealt,
      lost,
      score,
      nDP,
      numCaught,
    });
  }
  const total = (key: 'frames' | 'dealt' | 'lost' | 'nDP' | 'numCaught') =>
    rows.reduce((s, r) => s + r[key], 0);
  return {
    name,
    model: cfg.hash,
    rules: series.hash,
    matches: rows.length,
    frames: total('frames'),
    dealt: total('dealt'),
    lost: total('lost'),
    dpOpenings: total('nDP'),
    dashOr6A: total('numCaught'),
    actionsAtOpening: Object.fromEntries([...pairs].sort((a, b) => b[1] - a[1])),
    rows,
  };
}

if (import.meta.main) {
  const { values: v } = parseArgs({
    options: { folder: { type: 'string' }, name: { type: 'string' }, out: { type: 'string' } },
  });
  if (!v.folder || !v.name) throw Error('Expected --folder test-output-directory --name candidate');
  const report = await audit(v.folder, v.name);
  if (v.out) writeFileSync(v.out, JSON.stringify(report, null, 2) + '\n', { flag: 'wx' });
  const { rows: _, ...summary } = report;
  console.log(summary);
}
