import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { extractSelfFeaturesV2, HAND_SLOTS, MACRO_V4_ENV_DIM, MACRO_V4_SELF_DIM } from './features.mjs';
import { defaultPool, loadTrainingPool, pack, poolFormat, top10 } from '../analysis/pressure/training-snapshot-pool.mjs';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Eb as context, sa as setAction } from '../battle/game-rules.mjs';
import { alwaysTechWord } from './combo-drill.mjs';
import { MAINSTREAM_YOUMU_DECKS } from './youmu-decks.mjs';
import { replaySpecialistProfiles, specialistProfiles } from './specialist-drill.mjs';
import { getMainstreamOpponentDeck } from './opponent-decks.mjs';
import { spiritPenalty } from './spirit-economy.mjs';
import { pressureReward } from './pressure-reward.mjs';
import { episodeRng } from './pressure-episodes.mjs';
import { trainingDecks } from './youmu-decks.mjs';

test('generic rival samples each mainstream deck for both seats', () => {
  for (const char of [0, 2, 6, 7, 13]) for (const i of [0, 1, 2]) {
    const decks = trainingDecks(null, 91, {char:5}, {}, () => (i + .5) / 3, char);
    assert.deepEqual(decks, [getMainstreamOpponentDeck(char, i), MAINSTREAM_YOUMU_DECKS[i]]);
    assert.ok(decks.every(deck => deck.length === 20));
  }
});

test('guard and counter-taken rewards use the correct side and saturate per episode', () => {
  for (const side of [0, 1]) {
    const shaping = pressureReward(side, {block:.25, counterTaken:.5});
    for (let i = 0; i < 31; i++) {
      shaping.event({kind:'blockedContact', side:1-side});
      shaping.event({kind:'counterHit', side});
      assert.equal(shaping.take(), 0);
      shaping.event({kind:'blockedContact', side});
      assert.equal(shaping.take(), i < 30 ? .25 : 0);
      shaping.event({kind:'counterHit', side:1-side});
      assert.equal(shaping.take(), i < 5 ? -.5 : 0);
    }
    assert.equal(shaping.totals.block, 31);
    assert.equal(shaping.totals.counterTaken, 31);
  }
});

const worker = fileURLToPath(new URL('./rl-env-worker-macro.mjs',import.meta.url));
function resetPacket(config) {
  const msg = Buffer.from(JSON.stringify({envIndices:[0],configs:[config]}));
  const header = Buffer.alloc(5);
  header[0] = 1;
  header.writeUInt32LE(msg.length,1);
  return Buffer.concat([header,msg]);
}

for (const [width,tag,char] of [[71,''],[91,'MCV2'],[91,'MCV2',13]]) test(
  `macro IPC round trip at env width ${width}${char === undefined ? '' : ` for character ${char}`}`, () => {
  const packet = resetPacket({seed:7, gamma:.997, maxFrames:1, opponent:{type:'lua',difficulty:'normal'}});
  const flags = char === undefined ? [] : ['--p1-char',String(char)];
  const run = spawnSync(process.execPath,[worker,'1',String(width),...flags],{input:Buffer.concat([packet,Buffer.from([2,0,0,3])])});
  assert.equal(run.status,0,run.stderr.toString());
  // Both legacy schemas have 77 self features; V2 adds four magic bytes.
  const payloadBytes = 12 + (77+width+3)*4 + 114;
  const second = tag.length + payloadBytes;
  assert.equal(run.stdout.subarray(0,tag.length).toString(),tag);
  assert.equal(run.stdout.subarray(second,second+tag.length).toString(),tag);
  const [episode] = JSON.parse(run.stdout.subarray(second*2));
  assert.equal(episode.frames,1);
  assert.equal(episode.pool,'lua');
  assert.equal(episode.p1Char,char);
  assert.equal(episode.snapshot,undefined);
});

function openWorker(t, flags = [], width = 102) {
  const child = spawn(process.execPath,[worker,'1',String(width),'true',...flags],{stdio:['pipe','pipe','inherit']});
  const v4=width===MACRO_V4_ENV_DIM;
  const maskOffset=((v4?MACRO_V4_SELF_DIM:100)+width+3)*4+4;
  const exit = once(child,'exit');
  const chunks = child.stdout[Symbol.asyncIterator]();
  let buffer = Buffer.alloc(0);
  async function read(n) {
    while (buffer.length < n) {
      const chunk = await chunks.next();
      if (chunk.done) throw Error('Truncated worker response');
      buffer = Buffer.concat([buffer,chunk.value]);
    }
    const result = buffer.subarray(0,n);
    buffer = buffer.subarray(n);
    return result;
  }
  async function response() {
    assert.equal((await read(4)).toString(),v4?'MCV4':'MCV3');
    const metaLen = (await read(12)).readUInt32LE(8);
    const body = await read(maskOffset+110+(v4?HAND_SLOTS*4:0));
    return {body, episodes:metaLen ? JSON.parse(await read(metaLen)) : []};
  }
  t.after(async () => {
    if (child.exitCode === null) child.stdin.end(Buffer.from([3]));
    assert.equal((await exit)[0],0);
  });
  return {child, response, maskOffset};
}

test('human BC worker selects the model character and equips its observed deck', async t => {
  const dir = await mkdtemp(join(tmpdir(),'human-worker-'));
  t.after(() => rm(dir,{recursive:true,force:true}));
  const model = JSON.parse(await readFile(new URL('../output/ml-models/youmu_bc_gru_v2.json',import.meta.url),'utf8'));
  const path = join(dir,'sakuya.json');
  await writeFile(path, JSON.stringify({...model, charId:2, delay:0}));
  const {child,response} = openWorker(t,['--human-opp-models',path,'--human-opp-prob','1']);
  child.stdin.write(resetPacket({seed:3, gamma:1, maxFrames:1, oppChars:[2]}));
  await response();
  child.stdin.write(Buffer.from([2,0,0]));
  const {episodes:[episode]} = await response();
  assert.equal(episode.pool,'human-bc');
  assert.equal(episode.oppCharId,2);
  assert.deepEqual(episode.decks[1],getMainstreamOpponentDeck(2));
});

test('spirit shaping charges the correct side and caps charges within each episode', () => {
  for (const side of [0,1]) {
    const cost = spiritPenalty(side,1,.005);
    cost.event({side:1-side,kind:'guardCrush'});
    assert.equal(cost.take({actionId:214, spirit:201},{actionId:0}),0);
    for (let i=0;i<6;i++) cost.event({side,kind:'guardCrush'});
    assert.equal(cost.take({actionId:213, spirit:200},{actionId:0}),3);
    for (let i=0;i<110;i++) assert.equal(cost.take({actionId:214,spirit:200},{actionId:0}),i<100?.005:0);
    assert.equal(spiritPenalty(side,0,0).take({actionId:214,spirit:1},{actionId:0}),0);
  }
});

test('low-spirit flight is free throughout opponent hitstun and still charges queued crushes', () => {
  const cost = spiritPenalty(0, 1, .005);
  const flight = {actionId:214, spirit:200};
  cost.event({side:0, kind:'guardCrush'});
  assert.equal(cost.take(flight, {actionId:50}), 1);
  assert.equal(cost.take(flight, {actionId:149}), 0);
  for (const actionId of [49, 150]) assert.equal(cost.take(flight, {actionId}), .005);
});

test('specialist resets use the matching defender and their own frame horizon', async t => {
  const {child,response}=openWorker(t);
  const profiles=new Set();
  const path=fileURLToPath(new URL('../output/analysis/specialist-train-snapshots-top10.json',import.meta.url));
  for (let seed=1;seed<=32 && profiles.size<3;seed++) {
    child.stdin.write(resetPacket({seed,gamma:1,maxFrames:99,oppChars:[2],specialistPool:path,
      specialistHorizon:1,techCatchBonus:2,punishBonus:3}));
    const {body}=await response();
    const macro=body.subarray(824,879).findIndex(Boolean), mask=body[879+macro];
    child.stdin.write(Buffer.from([2,macro,Math.log2(mask & -mask)]));
    const {episodes:[episode]}=await response();
    assert.equal(episode.frames,1);
    assert.equal(episode.specialistEpisode,true);
    assert.equal(episode.specialistCategory,episode.snapshot.category);
    assert.equal(episode.opponentType,specialistProfiles[episode.specialistCategory]);
    assert.equal(episode.oppCharId,2);
    profiles.add(episode.opponentType);
  }
  assert.deepEqual(profiles,new Set(Object.values(replaySpecialistProfiles)));
});

test('V4.3 worker starts Iku sparring and restores all three new drill categories', async t => {
  const {child,response,maskOffset}=openWorker(t,[],MACRO_V4_ENV_DIM);
  async function play(config) {
    child.stdin.write(resetPacket({gamma:1,maxFrames:1,...config}));
    const {body}=await response();
    const macro=body.subarray(maskOffset,maskOffset+55).findIndex(Boolean), mask=body[maskOffset+55+macro];
    child.stdin.write(Buffer.from([2,macro,Math.log2(mask & -mask)]));
    const {episodes:[episode]}=await response();
    return episode;
  }
  const iku=await play({seed:31,oppChars:[13],opponent:{type:'defense-sparring',oppCharId:13}});
  assert.equal(iku.oppCharId,13);
  assert.equal(iku.opponentType,'defense-sparring');
  for (const [kind,file,categories] of [
    ['combo','combo-train-snapshots-v4-3-top10.json',['guard_crush_followup']],
    ['specialist','specialist-train-snapshots-v4-3-top10.json',['remilia_22b_defense','remilia_564_punish']]
  ]) {
    const path=fileURLToPath(new URL('../output/analysis/'+file,import.meta.url));
    const pool=await loadTrainingPool(path,{[kind]:true});
    for (const category of categories) {
      const rows=pool.groups.get(6);
      const seed=Array.from({length:1000},(_,i)=>i+1).find(n=>
        rows[Math.floor(episodeRng(n,'snapshot')()*rows.length)].category===category);
      assert.ok(seed);
      const episode=await play({seed,oppChars:[6],opponent:{oppCharId:6},[kind+'Pool']:path,[kind+'Horizon']:1});
      assert.equal(episode.snapshot.category,category);
      assert.equal(episode.opponentType,kind==='combo'?'always-tech':'remilia_22b');
      assert.equal(episode[`${kind}Episode`],true);
      if (kind==='combo') assert.equal(episode.comboDropped,false);
    }
  }
});

test('binary V3 worker restores both perspectives, enforces the horizon and reports relative damage', async t => {
  const pool = await loadTrainingPool();
  const start = performance.now();
  const {child, response} = openWorker(t);
  const sides = new Set();
  for (const char of top10) {
    const config = {maxFrames:3600, gamma:.997, seed:char+123, oppChars:[char],
      opponent:{type:'defense-sparring'}, snapshotPool:fileURLToPath(defaultPool), snapshotHorizon:1};
    child.stdin.write(resetPacket(config));
    const {body} = await response();
    if (char === top10[0]) t.diagnostic('cold worker to first snapshot response: ' + (performance.now()-start).toFixed(2) + ' ms');
    const macro = body.subarray(824,879).findIndex(Boolean);
    const delays = body[879+macro];
    child.stdin.write(Buffer.from([2,macro,Math.log2(delays & -delays)]));
    const result = await response();
    const [episode] = result.episodes;
    assert.equal(episode.oppCharId,char);
    assert.equal(episode.frames,1);
    assert.equal(episode.opponentType,'defense-sparring');
    assert.equal(result.body.readUInt16LE(820),1);
    const {side,replay,frame} = episode.snapshot;
    sides.add(side);
    const row = pool.groups.get(char).find(r => r.replay === replay && r.frame === frame);
    const {state} = pool.restore(row);
    const features = extractSelfFeaturesV2(state,side);
    features.forEach((value,i) => assert.equal(body.readFloatLE(i*4),value));
    assert.equal(episode.dmgDealt,state.players[1-side].hp-episode.p2Hp);
    assert.equal(episode.dmgTaken,state.players[side].hp-episode.p1Hp);
    assert.ok(Math.abs(episode.reward-(episode.dmgDealt-1.2*episode.dmgTaken)/1000) < 1e-6);
  }
  assert.equal(sides.size,2);
});

test('V3 worker samples all three audited decks across fresh resets', async t => {
  const {child, response} = openWorker(t);
  const sampled = new Set();
  for (let seed = 1; seed <= 32 && sampled.size < 3; seed++) {
    child.stdin.write(resetPacket({seed, gamma:1, maxFrames:1, opponent:{type:'lua', oppCharId:0}}));
    await response();
    child.stdin.write(Buffer.from([2,0,0]));
    const {episodes:[episode]} = await response();
    const deck = episode.decks[0];
    assert.ok([203,108,101,204,202,205].every(card => deck.includes(card)));
    assert.ok(!deck.includes(102) && !deck.includes(103));
    sampled.add(JSON.stringify(deck));
  }
  assert.deepEqual(sampled, new Set(MAINSTREAM_YOUMU_DECKS.map(deck => JSON.stringify(deck))));
});

test('combo resets pay on the limit hit once, finish its reaction, and drop on the first air or ground tech', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'youmu-combo-'));
  t.after(() => rm(dir, {recursive:true, force:true}));
  const {child, response} = openWorker(t);
  const data = await loadMatchData(5,0);
  const pool = await loadTrainingPool();
  for (const id of [53,71,98,0]) {
    const side = id === 71 ? 1 : 0;
    let state = startMatch(data,side ? 0 : 5,7,14,side ? 5 : 0);
    const p = state.players[side], q = state.players[1-side];
    p.positionX = side ? 560 : 500;
    q.positionX = side ? 500 : 560;
    if (id === 53) setAction(context(state,data,{}), p, 302);
    if (id === 71) q.positionY = 120;
    setAction(context(state,data,{}), q, id);
    q.realLimit = id === 53 ? 99 : 0;
    // Keep the wire descriptor and split from a valid replay of this matchup.
    const source = pool.groups.get(0).find(row => row.side === side);
    const {key} = pool.restore(source);
    state.frame = key.frame;
    state.currentRound = key.round;
    const path = join(dir, id + '.json');
    await writeFile(path, JSON.stringify({format:poolFormat, counts:{0:{[key.category]:1}}, snapshots:[pack(key,state)]}));
    const horizon = id ? 200 : 3;
    child.stdin.write(resetPacket({seed:9, gamma:1, maxFrames:3600, comboPool:path, comboHorizon:horizon,
      limit100Bonus:7, comboDropPenalty:2, opponent:{type:'lua'}}));
    await response();
    let frames = 0, sum = 0, firstLimit = 0, episode;
    while (!episode && frames < horizon) {
      child.stdin.write(Buffer.from([2,0,0]));
      const result = await response();
      const reward = result.body.readFloatLE(816);
      sum += reward;
      const startingFrame = frames, startingHp = state.players[1-side].hp;
      const dt = result.body.readUInt16LE(820);
      for (let i=0; i<dt; i++) {
        state = advance(state,side ? alwaysTechWord(state,0) : 0,side ? 0 : alwaysTechWord(state,1),data,{});
        frames++;
        if (!firstLimit && state.players[1-side].realLimit >= 100) firstLimit = frames;
      }
      [episode] = result.episodes;
      const damage = startingHp - state.players[1-side].hp;
      const bonus = firstLimit > startingFrame ? 7 : 0;
      assert.ok(Math.abs(reward - (damage/1000 + bonus - (episode?.comboDropped ? 2 : 0))) < 1e-5);
    }
    assert.equal(episode.opponentType,'always-tech');
    assert.equal(episode.comboEpisode,true);
    assert.equal(episode.comboLimit100,id === 53);
    assert.equal(episode.comboDropped,id === 71 || id === 98);
    assert.equal(episode.frames,frames);
    assert.equal(episode.comboDamage,episode.dmgDealt);
    assert.equal(episode.comboMaxHits,Number(id === 53));
    assert.ok(Math.abs(sum - episode.reward) < 1e-5);
    assert.equal(episode.reward,episode.dmgDealt/1000 + (id === 53 ? 7 : id ? -2 : 0));
    if (id === 53) assert.ok(firstLimit > 0 && frames > firstLimit && frames < horizon);
    if (id === 71) assert.equal(frames,1);
    if (id === 98) assert.ok(frames < horizon);
    if (id === 0) assert.equal(frames,horizon);
    if (id) assert.ok([180,181,197,198,199].includes(state.players[1-side].actionId));
  }
});
