// 链路五 · 采集实战局面并冻结样本清单，再从同一批局面给各检查点评分，生成专项报告。
import { inferenceModelPath } from '../ml/model-paths.mjs';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, writeFile, mkdir, rename } from 'node:fs/promises';
import { constants, getPriority, setPriority } from 'node:os';
import { join } from 'node:path';
import { serialize, deserialize } from 'node:v8';
import { ids, fighting, guard, zone, loadMatchData } from './pressure/pressure-engine.mjs';

// Pressure hooks must install before importing any other engine consumer.
const { playerMetadata, simulate } = await import('../ml/export-replay.mjs');
const { loadModel } = await import('../ml/policy-runtime.mjs');
const { getModernOpponentDeck } = await import('../ml/opponent-decks.mjs');
const { opponents } = await import('../battle/god-ai.mjs');
const { persistentMyon, coverShots } = await import('../ml/myon.mjs');
const { scanReplay, validStart } = await import('./combo/openings.mjs');
const { forkObserver, chooseJab } = await import('./pressure/pressure-branches.mjs');
const { pack } = await import('./pressure/training-snapshot-pool.mjs');
const { unpack } = await import('./combo/extract-combo-snapshots.mjs');
const { techCandidate, responses } = await import('../ml/specialist-drill.mjs');
const { reachesTech } = await import('./tech-catch/extract-specialist-snapshots.mjs');
const pressure = await import('./pressure/eval-pressure-benchmark.mjs');
const { summary } = await import('./pressure/eval-human-elo-bands.mjs');
const combo = await import('./combo/eval-combo-benchmark.mjs');
const tech = await import('./tech-catch/eval-tech-benchmark.mjs');
const windows = await import('./tech-catch/windows.mjs');

const root = 'output/analysis/v5-2-youmu',
  frozenDir = 'benchmarks/live-states',
  generatedDir = join(root, 'live-states');
const source = inferenceModelPath('youmu_ppo_macro_v4_3_final');
const target = { v44: 'v4_4', v51: 'v5_1', v52: 'v5_2', v53: 'v5_3' };
const [command, ...args] = process.argv.slice(2);
const round3 = ['score-round3', 'report-round3'].includes(command);
const resultRoot = round3 ? 'output/analysis/v5-3-youmu' : root;
const resultDir = join(resultRoot, 'live-states');
const fixedRuntime = 'c4fb1539b9da15b58d8cb63f2431130670df0ccc12b25da6ad2abca4967d3ba4';
const quotas = { mid: 2, corner: 2, wrong: 2, busy: 2, combo_mid: 3, combo_corner: 3, tech: 4 };
const scripts = ['guard', 'mash', 'HJ', 'BE'];
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
async function write(path, content) {
  await writeFile(path + '.partial', JSON.stringify(content) + '\n');
  await rename(path + '.partial', path);
}
async function optional(path) {
  try {
    return JSON.parse(await readFile(path, 'utf8'));
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    return null;
  }
}
function count(rows, kind) {
  return rows.filter((r) => r.key.kind === kind).length;
}
function complete(rows) {
  return Object.entries(quotas).every(([k, n]) => count(rows, k) === n);
}
// A short scripted opening supplies genuine wrong-block contacts when the
// canonical driver always chooses the correct guard. Normal controllers resume
// within the same match. Engine predicates below still gate every snapshot.
function wrongBlockOpening(driver, side) {
  let ticks = 0;
  return {
    word(state, frame) {
      if (ticks++ >= 600) return driver.word(state, frame);
      const [p, q] = state.players,
        dist = Math.abs(p.positionX - q.positionX);
      const forward =
        p.positionX === q.positionX
          ? p.direction === 1
            ? 8
            : 4
          : p.positionX < q.positionX
            ? 8
            : 4;
      const low = Math.floor(ticks / 90) % 2 === 0;
      if (side === 0)
        return dist > 80 ? forward : forward | (low ? 2 : 0) | (ticks % 4 < 2 ? 16 : 0);
      if (dist > 130) return forward ^ 12;
      return forward | (p.actionId === 304 ? 0 : p.actionId === 302 ? 2 : low ? 0 : 2);
    },
  };
}

async function collect(char, maxGames) {
  assert.ok(ids.includes(char));
  const data = await loadMatchData(5, char);
  const model = await loadModel(source);
  const cards = [getModernOpponentDeck(5, 0), getModernOpponentDeck(char, 0)];
  assert.equal(cards[0].length, 20);
  assert.equal(cards[1].length, 20);
  const script = opponents.find((o) => o.charId === char && /^\d\d_[a-z]+_main$/.test(o.id)).id;
  const config = {
    version: 1,
    modelSha256: sha(await readFile(source)),
    source,
    script,
    cards,
    char,
    quotas,
  };
  const path = join(generatedDir, 'char-' + char + '.json');
  const result = (await optional(path)) ?? { config, games: [], rows: [] };
  assert.deepEqual(result.config, config);
  const { games, rows } = result;
  for (let game = games.length; game < maxGames && !complete(rows); game++) {
    const seed = 520200000 + char * 1000 + game;
    const replay = {
      player1: playerMetadata(cards[0], 0, 5),
      player2: playerMetadata(cards[1], 1, char),
      stageId: 14,
      musicId: 43,
      postPlayer: 1,
      randomSeed: seed,
    };
    const setup = game >= 3 && count(rows, 'wrong') < quotas.wrong;
    const sim = await simulate(
      {
        mode: 'full-match',
        ownedPlayback: true,
        temp: 0.65,
        btnTemp: 0.65,
        seed,
        ...(setup
          ? {
              decoratePlayer: (d) => wrongBlockOpening(d, 0),
              decorateOpponent: (d) => wrongBlockOpening(d, 1),
            }
          : {}),
        scriptId: script,
        maxFrames: 20000,
        matchFrameLimit: 25000,
      },
      replay,
      data,
      model,
      null,
    );
    const receipt = {
      seed,
      setup: setup ? 'wrong-block-600' : 'canonical',
      score: sim.rounds.at(-1).score,
      stop: sim.stop,
      frame: sim.finalFrame,
      anchors: 0,
    };
    games.push(receipt);
    const pairs = sim.inputPairs;
    for (const side of [0, 1]) replay['player' + (side + 1)].inputWords = pairs.map((p) => p[side]);
    replay.frameCount = pairs.length;
    const last = new Map(),
      used = new Set();
    function wanted(kind, state, spacing) {
      return (
        count(rows, kind) < quotas[kind] &&
        !used.has(state.frame) &&
        state.frame - (last.get(kind) ?? -Infinity) >= spacing
      );
    }
    function capture(kind, state, obs, meta = {}) {
      const q = state.players[1];
      const key = {
        kind,
        opponent: char,
        side: 0,
        round: state.currentRound,
        frame: state.frame,
        replay: 'sim-' + seed,
        zone: zone(q.positionX),
        guard: q.actionId,
      };
      const row = { key, meta, record: pack(key, state) };
      if (kind !== 'tech') {
        const hist = forkObserver(obs, data, state);
        row.history = serialize(hist.sides).toString('base64');
        if (kind === 'mid' || kind === 'corner')
          row.jab = chooseJab(state, data, hist, key, ['5A', '4A', '2A', '6A', '3A']);
      }
      globalThis.pressureTap = obs.tap;
      rows.push(row);
      last.set(kind, state.frame);
      used.add(state.frame);
      receipt.anchors++;
    }
    scanReplay(replay, [0], data, {
      onOpening(c, state, obs) {
        const kind = 'combo_' + c.zone;
        if (wanted(kind, state, 90) && validStart(c, state))
          capture(kind, state, obs, {
            starter: c.starter,
            finisher: c.finisher,
            damage: c.damage,
            hits: c.hits,
            limit: c.limit,
            zone: c.zone,
          });
      },
      onFrame(state, obs) {
        if (complete(rows)) return false;
        if (state.matchState !== fighting || state.players.some((p) => p.hp <= 0)) return;
        const q = state.players[1],
          contact = obs.sides[0].contacts.at(-1);
        const blocked = contact?.f === state.frame && guard(q.actionId);
        const cell = zone(q.positionX);
        if (
          blocked &&
          q.actionId >= 159 &&
          [302, 304].includes(contact.source) &&
          wanted('wrong', state, 180)
        ) {
          capture('wrong', state, obs, { source: contact.source });
        } else if (blocked && wanted(cell, state, 180)) {
          capture(cell, state, obs, { source: contact.source });
        } else if (
          wanted('busy', state, 180) &&
          persistentMyon(state, 0)?.sequenceId === 5 &&
          coverShots(state, 0).length > 0 &&
          obs.sides[0].command?.id === 412
        ) {
          capture('busy', state, obs, { source: 412 });
        } else if (wanted('tech', state, 90) && techCandidate(q)) {
          globalThis.pressureTap = null;
          try {
            if (reachesTech(state, 0, data)) capture('tech', state, obs, { untech: q.untech });
          } finally {
            globalThis.pressureTap = obs.tap;
          }
        }
      },
    });
    await write(path, result);
    console.log(
      'live anchors',
      char,
      seed,
      sim.stop,
      rows.length + '/18',
      Object.keys(quotas)
        .map((k) => count(rows, k))
        .join('/'),
    );
  }
  return complete(rows);
}

async function score(id) {
  assert.ok(Object.hasOwn(target, id));
  assert.ok(id !== 'v53' || round3, 'Use score-round3 for V5.3');
  const blocks = await Promise.all(ids.map((c) => readFile(join(frozenDir, 'char-' + c + '.json'))));
  // 将各角色文件按固定顺序合算摘要，评分时可据此识别整批样本是否变化。
  const fingerprint = sha(Buffer.concat(blocks));
  const manifest = await optional(join(frozenDir, 'manifest.json'));
  assert.equal(manifest?.fixtureSha256, fingerprint, 'Freeze complete fixtures before scoring');
  if (round3) {
    assert.equal(fingerprint, '405cbe26289d4462e35af4a3a7e79910238a0ef094e493cb90688f9642c85b80');
    const { modernDecks } = await optional('benchmarks/manifests/deck-audit.json');
    for (const bytes of blocks) {
      const { config } = JSON.parse(bytes);
      for (const [seat, char] of [5, config.char].entries()) {
        const cards = config.cards[seat];
        assert.equal(cards.length, 20);
        assert.deepEqual(cards, getModernOpponentDeck(char, 0));
        assert.ok(
          modernDecks[char].some(
            (d) => d.witnessedInSelection > 0 && JSON.stringify(cards) === JSON.stringify(d.cards),
          ),
          'Missing modern deck witness',
        );
      }
    }
  }
  const runtimeSha256 = sha(await readFile('ml/macros.mjs'));
  assert.equal(runtimeSha256, fixedRuntime, 'Unexpected deployed Youmu runtime');
  const policyPath = inferenceModelPath('youmu_ppo_macro_' + target[id] + '_final');
  const modelHash = sha(await readFile(policyPath)),
    policy = await loadModel(policyPath);
  const result = {
    id,
    modelHash,
    runtimeSha256,
    startedAt: new Date().toISOString(),
    fixtureSha256: fingerprint,
    pressure: [],
    combo: [],
    tech: [],
  };
  let idx = 0;
  for (const bytes of blocks) {
    const cell = JSON.parse(bytes);
    assert.ok(complete(cell.rows), 'Missing fixtures for ' + cell.config.char);
    const data = await loadMatchData(5, cell.config.char);
    let techIndex = 0;
    for (const r of cell.rows) {
      const { key, record } = r;
      if (key.kind === 'tech') {
        const forward = techIndex++ % 2 === 0;
        for (const response of responses)
          result.tech.push(tech.trial(record, policy, data, response, forward));
      } else {
        const history = { sides: deserialize(Buffer.from(r.history, 'base64')) };
        if (key.kind.startsWith('combo_')) {
          result.combo.push({
            key,
            ...combo.trial({ ...r, history }, policy, data, { audit: true }),
          });
        } else {
          const { state: snapshot } = unpack(record);
          const trials = (['mid', 'corner'].includes(key.kind) ? scripts : ['guard']).map((s) =>
            pressure.trial({ ...r, snapshot, history }, s, policy, data, idx),
          );
          result.pressure.push({ key, trials });
          idx++;
        }
      }
    }
    console.log('scored live anchors', id, cell.config.char);
  }
  assert.deepEqual(
    [result.pressure.length, result.combo.length, result.tech.length],
    [80, 60, 120],
  );
  const exam = (...kinds) =>
    result.pressure.filter((s) => kinds.includes(s.key.kind)).flatMap((s) => s.trials);
  result.metrics = {
    pressure: summary(exam('mid', 'corner')),
    wrong: summary(exam('wrong')),
    busy: summary(exam('busy')),
    combo: combo.summarize(result.combo),
    tech: {
      ...windows.summarize(result.tech),
      observed: result.tech.filter((r) => r.observedTech).length,
      hits: result.tech.filter((r) => r.hit).length,
      clean: result.tech.filter((r) => r.hit && !r.gotHit).length,
    },
  };
  assert.equal(
    sha(await readFile('ml/macros.mjs')),
    runtimeSha256,
    'Runtime changed during scoring',
  );
  result.finishedAt = new Date().toISOString();
  await write(join(resultDir, 'score-' + id + '.json'), result);
}
async function freeze() {
  const blocks = await Promise.all(ids.map((c) => readFile(join(generatedDir, 'char-' + c + '.json'))));
  const chars = blocks.map((bytes, i) => {
    const cell = JSON.parse(bytes);
    assert.equal(cell.config.char, ids[i]);
    assert.ok(complete(cell.rows), 'Incomplete char ' + ids[i]);
    const seeds = new Set(cell.games.map((g) => g.seed));
    assert.equal(seeds.size, cell.games.length);
    const positions = new Set();
    for (const { key, record, meta, jab, history } of cell.rows) {
      const u = unpack(record),
        s = u.state,
        q = s.players[1],
        pair = [key.replay, key.frame].join('/');
      assert.deepEqual(u.key, key);
      assert.equal(s.players[0].characterId, 5);
      assert.equal(q.characterId, ids[i]);
      assert.equal(s.frame, key.frame);
      assert.ok(seeds.has(Number(key.replay.slice(4))));
      assert.ok(!positions.has(pair));
      positions.add(pair);
      if (key.kind.startsWith('combo_')) {
        assert.ok(validStart({ ...meta, frame: key.frame, round: key.round, side: 0 }, s));
        assert.equal(key.kind, 'combo_' + meta.zone);
      } else if (key.kind === 'tech') assert.ok(techCandidate(q));
      else if (key.kind === 'busy')
        assert.ok(
          persistentMyon(s, 0)?.sequenceId === 5 &&
            coverShots(s, 0).length > 0 &&
            deserialize(Buffer.from(history, 'base64'))[0].command?.id === 412,
        );
      else {
        assert.ok(guard(q.actionId));
        if (key.kind === 'wrong') assert.ok(q.actionId >= 159 && [302, 304].includes(meta.source));
        else {
          assert.equal(key.kind, zone(q.positionX));
          assert.ok(jab?.input);
        }
      }
    }
    return {
      char: ids[i],
      source: cell.config.source,
      modelSha256: cell.config.modelSha256,
      script: cell.config.script,
      cards: cell.config.cards,
      sha256: sha(bytes),
      games: cell.games,
      keys: cell.rows.map((r) => r.key),
    };
  });
  const m = { version: 1, fixtureSha256: sha(Buffer.concat(blocks)), quotas, chars };
  const path = join(generatedDir, 'manifest.json'),
    existing = await optional(path);
  if (existing) assert.deepEqual(m, existing, 'Frozen fixtures changed');
  else await write(path, m);
  console.log('Frozen 180 anchors', m.fixtureSha256);
}
async function report() {
  const m = await optional(join(frozenDir, 'manifest.json'));
  assert.ok(m);
  const labels = round3 ? Object.keys(target) : ['v44', 'v51', 'v52'];
  const results = await Promise.all(
    labels.map((id) => optional(join(resultDir, 'score-' + id + '.json'))),
  );
  for (const r of results.filter(Boolean)) {
    assert.equal(r.fixtureSha256, m.fixtureSha256);
    assert.equal(r.runtimeSha256, fixedRuntime);
    if (round3 && r.id !== 'v53') {
      const reference = await optional(join(root, 'live-states', 'score-' + r.id + '.json'));
      for (const field of ['modelHash', 'pressure', 'combo', 'tech', 'metrics']) {
        assert.deepEqual(r[field], reference[field], r.id + ' differs from Round 2 in ' + field);
      }
    }
  }
  const games = m.chars.flatMap((c) => c.games),
    capped = games.filter((g) => g.stop !== 'match-complete').length;
  const percent = (x) => (100 * x).toFixed(2) + '%';
  function row(label, fn) {
    return (
      '| ' + [label, ...results.map((r) => (r ? fn(r.metrics) : 'Pending'))].join(' | ') + ' |'
    );
  }
  const lines = [
    '## Matched synthetic live-state benchmarks',
    '',
    'The comparison uses one frozen fixture pack generated from ' +
      games.length +
      ' independently seeded full matches (' +
      capped +
      ' reached the frame cap). The games used frozen V4.3 U360 Youmu and the canonical Lua opponents for character IDs ' +
      ids.join(', ') +
      ', with verified ≥2300 twenty-card decks in both seats. Seeds start at 520200000 + 1000 × character ID.',
    '',
    games.filter((g) => g.setup === 'wrong-block-600').length +
      ' source matches used a scripted 600-frame opening each round to elicit actual wrong blocks, then resumed their normal controllers. The collector accepted only observed guard contacts, live Myon 2C cover, confirmable first hits or verified tech opportunities. Each position is unique within its source match. Every policy starts cold and greedy at the exact same frame with the same source history. Scoring reuses the historical per-trial code.',
    '',
    '| Metric | V4.4 U480 | V5.1 U420 | V5.2 U200 |' + (round3 ? ' V5.3 final |' : ''),
    '|---|' + labels.map(() => '---:|').join(''),
    row('Pressure · mean spirit damage', (r) => r.pressure.spiritDamage.toFixed(2)),
    row('Pressure · guard crush', (r) => percent(r.pressure.crush)),
    row('Pressure · hit', (r) => percent(r.pressure.hit)),
    row(
      'Pressure · catches / escapes activated',
      (r) => r.pressure.catches + '/' + r.pressure.activated,
    ),
    row('Wrong-block follow-up hit or block', (r) => percent(r.wrong.confirm)),
    row('Busy Myon · commands dropped / issued', (r) => r.busy.drops + '/' + r.busy.writes),
    row('Combo · Limit 100', (r) => Math.round(r.combo.limitRate * 60) + '/60'),
    row(
      'Combo · midscreen / corner Limit 100',
      (r) =>
        Math.round(r.combo.mid.limitRate * 30) +
        '/30 · ' +
        Math.round(r.combo.corner.limitRate * 30) +
        '/30',
    ),
    row('Combo · mean damage', (r) => r.combo.damage.toFixed(2)),
    row('Combo · timeouts / round ends', (r) => r.combo.timeouts + ' / ' + r.combo.roundEnds),
    row('Tech Catch · observed recoveries', (r) => r.tech.observed + '/120'),
    row(
      'Tech Catch · hits / clean punishes',
      (r) => r.tech.hits + '/120 · ' + r.tech.clean + '/120',
    ),
    '',
    'Pressure uses 80 positions. The scorer tests four responses at each of 40 newly guarded mid/corner contacts (160 headline trials), then tests hold guard at 20 wrong blocks and 20 positions with active Myon cover. Combo uses 30 mid and 30 corner confirmations. Tech Catch uses four verified air-tech opportunities per opponent × three responses. Counts include every scored trial. Pressure runs up to 90 frames, Combo up to 200, and Tech Catch up to 90 with a 45-frame post-tech window. Historical replay scores use a different source distribution.',
    '',
    'All scored policies use the corrected Youmu macro runtime SHA-256 `' +
      fixedRuntime +
      '`. Fixture SHA-256 `' +
      m.fixtureSha256 +
      '`. [Frozen seeds, decks and frame keys](' +
      '../../../benchmarks/live-states/manifest.json).',
    '',
    ...results
      .filter(Boolean)
      .map(
        (r) =>
          '- ' +
          r.id +
          ' model SHA-256 `' +
          r.modelHash +
          '`. [Per-trial scores](live-states/score-' +
          r.id +
          '.json).',
      ),
  ];
  if (round3) {
    const controls = results.filter((r) => r && r.id !== 'v53');
    lines.push(
      '',
      controls.length +
        ' / 3 control reruns reproduced every Round 2 per-trial score. ' +
        'Both seats in every fixture used a 20-card deck witnessed in the ≥2300 deck audit.',
    );
  }
  await writeFile(join(resultRoot, 'live-state-results.md'), lines.join('\n') + '\n');
}
setPriority(0, constants.priority.PRIORITY_NORMAL);
assert.equal(getPriority(), 0);
await mkdir(resultDir, { recursive: true });
if (command === 'collect') {
  for (const char of args[0] === 'all' ? ids : args[0].split(',').map(Number))
    await collect(char, Number(args[1] ?? 20));
} else if (command === 'score' || command === 'score-round3') {
  for (const id of args) await score(id);
  await report();
} else if (command === 'freeze') await freeze();
else if (command === 'report' || command === 'report-round3') await report();
else
  throw Error(
    'Expected collect, freeze, score, report, score-round3 <v44|v51|v52|v53>..., or report-round3',
  );
