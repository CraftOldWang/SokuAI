import assert from 'node:assert/strict';
import test from 'node:test';
import { advance, loadMatchData, startMatch } from '../battle/engine.mjs';
import { Eb as context, Ha as fighting, sa as setAction, ua as drawCard } from '../battle/game-rules.mjs';
import { pressureReward } from '../ml/pressure-reward.mjs';
import { startYoumuDeckMatch } from '../ml/youmu-decks.mjs';

const data = await loadMatchData(5,5);
const base = startMatch(data);

function trial(distance, side, coefficients, initial = structuredClone(base)) {
  let state = initial;
  state.players[0].positionX = 140;
  state.players[1].positionX = 140 + distance;
  const shaping = pressureReward(side,coefficients,data), events = [];
  let reward = 0;
  return { shaping, events, get reward() { return reward; }, get state() { return state; }, step(p1,p2) {
    const next = advance(state,p1,p2,data,{stats:{event(e) {
      events.push(e);
      shaping.event(e);
    }}});
    shaping.frame(state,next,next.matchState!==fighting);
    reward += shaping.take();
    state = next;
  }};
}

test('melee blocking earns credit while repeatedly blocking projectiles earns zero', () => {
  const melee = trial(55,1,{block:.25});
  const bullets = trial(200,1,{block:.25});
  for (let i=0; i<100; i++) {
    melee.step(i===0 ? 18 : 0,10);
    bullets.step(i%2 ? 0 : 32,8);
  }
  assert.equal(melee.shaping.totals.block,1);
  assert.equal(melee.reward,.25);
  assert.ok(bullets.events.filter(e=>e.kind==='projectileBlocked').length > 1);
  assert.equal(bullets.shaping.totals.block,0);
  assert.equal(bullets.reward,0);
});

test('a real projectile graze earns credit and an empty forward dash earns zero', () => {
  for (const shoot of [false,true]) {
    const run = trial(230,1,{graze:.125});
    for (let i=0; i<55; i++) run.step(shoot && i===0 ? 40 : 0,i>=12 ? 132 : 0);
    assert.equal(run.events.some(e=>e.kind==='projectileGrazed' && e.side===1),shoot);
    const handles = new Set(run.events.filter(e=>e.kind==='projectileGrazed' && e.side===1)
      .map(e=>e.object.handle));
    assert.equal(run.shaping.totals.graze,handles.size);
    assert.equal(run.reward,handles.size * .125);
  }
});

for (const spell of [202,203,204,205]) for (const result of ['whiff','hit','guard']) {
  if (spell===205 && result!=='whiff') continue;
  test(`real ${spell+400} cast finishing with ${result}`, () => {
    const match = startYoumuDeckMatch(data,7);
    const run = trial(result==='whiff' ? 1000 : 43,0,{wastedSpell:5},match);
    const guard = result==='guard' ? 8 : 0;
    const cost = data.cardTable(5).get(spell).cost;
    const player = run.state.players[0];
    const inDeck=player.deck.indexOf(spell);
    if (inDeck>=0) player.deck.splice(inDeck,1);
    player.deck.unshift(spell);
    for (let slot=0; slot<cost; slot++) assert.ok(drawCard(context(match,data,{}),player));
    if (spell===202 && result!=='whiff') {
      // 602 is a setup spell. Leave the remaining 6B knives live for its cast.
      match.players[0].positionX = 400;
      match.players[1].positionX = 443;
      for (let frame=0; frame<22; frame++) run.step(frame===0 ? 40 : 0,guard);
      const caster = run.state.players[0];
      if (caster.actionId===401 && !caster.hitstop && !caster.collisionType) {
        setAction(context(run.state,data,{}),caster,0);
      }
    }
    for (let frame=0; frame<12 && run.state.players[0].actionId!==spell+400; frame++) {
      run.step(frame%2 ? 0 : 512,guard);
    }
    assert.equal(run.state.players[0].actionId,spell+400);
    const hp = run.state.players[1].hp;
    const castStart = run.events.length;
    let frames=0;
    const casting = () => run.state.players[0].actionId===spell+400 && run.state.matchState===fighting;
    while (casting() && frames++<600) run.step(0,guard);
    assert.ok(!casting());
    if (result==='hit') assert.ok(run.state.players[1].hp < hp);
    if (result==='guard') assert.ok(run.events.slice(castStart).some(e=>e.kind==='blockedContact' && e.side===1));
    if (result==='whiff') {
      assert.equal(run.state.players[1].hp,10000);
      assert.ok(!run.events.some(e=>e.kind==='blockedContact' && e.side===1));
    }
    const crushed = run.events.slice(castStart).some(e=>e.kind==='guardCrush' && e.side===1);
    const scale = [202,205].includes(spell) || result==='hit' || crushed ? 0 : result==='guard' ? .65 : 1;
    assert.equal(run.shaping.totals.wastedSpell,Number(scale>0));
    assert.equal(run.reward,scale ? -cost*scale : 0);
  });
}

test('pressure shaping caps distinct grazes and cost-scaled whiffs across rounds', () => {
  const shaping = pressureReward(0,{graze:1,wastedSpell:1});
  for (let handle=0; handle<26; handle++) {
    const graze = {side:0,kind:'projectileGrazed',object:{manager:1,handle}};
    shaping.event(graze);
    shaping.event(graze);
  }
  shaping.event({side:0,kind:'projectileGrazed',object:{manager:0,handle:100}});
  assert.equal(shaping.totals.graze,26);
  assert.equal(shaping.take(),25);
  const state = (actionId,cards=[]) => ({players:[{characterId:5,actionId,hand:{cards}}, {hp:10000}]});
  for (let i=0; i<7; i++) shaping.frame(state(0,[{id:203,cost:2}]),state(603),true);
  shaping.frame(state(0),state(690),true); // System action outside the spell range.
  assert.equal(shaping.totals.wastedSpell,7);
  assert.ok(Math.abs(shaping.take()+2.4)<1e-12);
});

test('offensive spells distinguish whiff, blocked chip, crush and real hitstun', () => {
  for (const actionId of [603,604,620]) for (const knockdown of [89,95,96,97,98]) {
    const state = (move, hp=10000, defender=0) => ({players:[{characterId:5,actionId:move,
      hand:{cards:[{id:actionId-400,cost:4}]}},{actionId:defender,hp}]});
    for (const [events, hp, defender, scale] of [[[],10000,0,1], [['blockedContact'],10000,150,.65],
      [['blockedContact','guardCrush'],10000,145,0], [['blockedContact','chip'],9999,150,.65],
      [['comboHit'],9999,knockdown,0]]) {
      const shaping = pressureReward(0,{wastedSpell:5});
      shaping.frame(state(304),state(actionId),false);
      for (const kind of events) shaping.event({kind,actionId,amount:1,side:['comboHit','chip'].includes(kind)?0:1});
      shaping.frame(state(actionId),state(0,hp,defender),false);
      assert.equal(shaping.take(),scale ? -4*scale : 0);
    }
  }
});
