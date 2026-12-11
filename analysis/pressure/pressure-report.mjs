// 链路六 · 读取逐录像缓存，合并压制指标、分支试跑和半灵审计，输出结构化明细和阅读报告。
import { readFile, writeFile, mkdir, rename } from 'node:fs/promises';
import { join } from 'node:path';
import { loadMatchData, ids } from './pressure-engine.mjs';
import { minePerspective, inc, gapBin, quantile, buckets } from './pressure-mining.mjs';
import { verify } from './pressure-branches.mjs';
import { auditLock } from './myon-audit.mjs';
function compactGroup(map, key, init) {
  return (map[key] ??= init());
}
export function aggregate(perspectives) {
  const zones = {},
    pairs = {},
    joint = {},
    matchups = {},
    confirms = {},
    post = [],
    escapes = {},
    coverGaps = { covered: [], uncovered: [], post22Covered: [], post22Uncovered: [] };
  for (const p of perspectives) {
    const matchup = compactGroup(matchups, p.opponent, () => ({
      perspectives: 0,
      episodes: 0,
      byZone: {},
      pairs: {},
    }));
    matchup.perspectives++;
    matchup.episodes += p.episodes.length;
    for (const ep of p.episodes) {
      const z = compactGroup(zones, ep.zone, () => ({
        episodes: 0,
        contacts: 0,
        ends: {},
        caughtAfterResponse: 0,
      }));
      if (ep.response?.result === 'caught') z.caughtAfterResponse++;
      z.episodes++;
      z.contacts += ep.contacts.length;
      inc(z.ends, ep.outcome);
      inc(matchup.byZone, ep.zone);
    }
    for (const t of p.transitions) {
      if (!t.onBlock) continue;
      const k = t.a + '>' + t.b;
      inc(matchup.pairs, k);
      const v = compactGroup(pairs, k, () => ({
        n: 0,
        gap: {},
        gapBins: {},
        delay: {},
        nearestBucket: {},
        exactBucket: 0,
        delaysMeasured: 0,
        gapsMeasured: 0,
      }));
      v.n++;
      inc(v.gapBins, gapBin(t.gap));
      if (t.gap !== null) {
        inc(v.gap, t.gap);
        v.gapsMeasured++;
        if (t.intervalCover !== null) {
          coverGaps[t.intervalCover ? 'covered' : 'uncovered'].push(t.gap);
          if (p.post22.some((x) => t.frame >= x.f && t.contact <= x.until))
            coverGaps[t.intervalCover ? 'post22Covered' : 'post22Uncovered'].push(t.gap);
        }
      }
      if (t.delay !== null) {
        inc(v.delay, t.delay);
        v.delaysMeasured++;
        const nearest = buckets.reduce(
          (best, x) => (Math.abs(x - t.delay) < Math.abs(best - t.delay) ? x : best),
          0,
        );
        inc(v.nearestBucket, nearest);
        if (t.delay === nearest) v.exactBucket++;
      }
      const ctx = [p.opponent, t.zone, t.stance, t.myon, t.cover ? 'cover' : 'bare', t.a].join('/');
      inc((joint[ctx] ??= {}), t.b);
      const confirm = compactGroup(confirms, t.a, () => ({}));
      inc((confirm[t.stance] ??= {}), t.b);
    }
    post.push(...p.post22);
    for (const e of p.escapes) {
      const route = [e.kind, e.a, e.b ?? 'STOP/RESET'].join('/');
      inc((escapes[route] ??= {}), e.result);
    }
  }
  for (const z of Object.values(zones)) {
    z.meanContacts = z.contacts / z.episodes;
    z.crushRate = (z.ends.crush ?? 0) / z.episodes;
    z.hitRate = (z.ends.hit ?? 0) / z.episodes;
  }
  function distances(key) {
    const values = post.map((p) => p[key]).filter((x) => x !== null);
    return {
      n: values.length,
      near: values.filter((x) => x <= 180).length,
      p25: quantile(values, 0.25),
      median: quantile(values, 0.5),
      p75: quantile(values, 0.75),
    };
  }
  const post22 = {
    n: post.length,
    onset: distances('distance'),
    receipt: distances('receiptDistance'),
    end: distances('returnDistance'),
    next2C: [1, 2, 3, 4].map((i) => post.filter((x) => x.first2C === i).length),
    has2C: post.filter((x) => x.first2C !== null).length,
    sameEpisode: post.filter((x) => x.sameEpisode).length,
    received: post.filter((x) => x.received2C).length,
    emitted: post.filter((x) => x.emitted2C).length,
    completeFour: post.filter((x) => x.eligible === 4).length,
  };
  const cover = {};
  for (const [k, g] of Object.entries(coverGaps))
    cover[k] = {
      n: g.length,
      median: quantile(g, 0.5),
      p75: quantile(g, 0.75),
      wide: g.filter((n) => n >= 9).length,
    };
  return { zones, pairs, joint, matchups, confirms, post22, escapes, cover };
}
export async function report({ manifest, root, cache, out }) {
  const perspectives = [],
    replays = [];
  for (const item of manifest.replays) {
    const raw = JSON.parse(await readFile(join(cache, item.id + '.json')));
    // 旧轨迹缺少当前统计所依赖的格式，必须重新挖掘。
    if (raw.version !== 3) throw Error('Rerun mining: stale trace ' + item.id);
    replays.push({
      id: item.id,
      set: item.set,
      tier: item.tier,
      characters: item.characters,
      ratings: item.ratings,
      frames: raw.frames,
      inputs: raw.inputs,
      expectedInputs: item.verified.frameCount,
      score: raw.score,
    });
    item.characters.forEach((id, side) => {
      if (id === 5)
        perspectives.push({
          replay: item.id,
          side,
          opponent: item.oppId,
          ...minePerspective(raw, side, item),
        });
    });
  }
  const data = await loadMatchData(ids);
  const aggregates = aggregate(perspectives),
    lockAudit = await auditLock(data);
  console.log('Verifying sampled replay snapshots');
  const branches = await verify(perspectives, manifest, root, data);
  const result = {
    schema: 1,
    manifest: 'output/external-replays/soku-top10-high/manifest.json',
    characters: manifest.top10,
    contextKey: 'opponent/zone/guardStance/myonDistance/2Ccover/A -> B counts',
    frameConvention:
      'post-step engine frames; delay = active dispatch ticks since first contact-enabled normal cancel; gap = B contact minus last guard recovery; null = unmeasurable',
    replays,
    perspectives,
    aggregates,
    lockAudit,
    branches,
  };
  await mkdir(out, { recursive: true });
  const json = join(out, 'youmu-top10-pressure-data.json');
  await writeFile(json + '.tmp', JSON.stringify(result) + '\n');
  await rename(json + '.tmp', json);
  const { markdown } = await import('./pressure-markdown.mjs');
  const md = join(out, 'youmu-top10-pressure-report.md');
  await writeFile(md + '.tmp', markdown(result));
  await rename(md + '.tmp', md);
  console.log(
    replays.length +
      ' replays, ' +
      perspectives.length +
      ' perspectives, ' +
      branches.results.length +
      ' snapshots',
  );
}
