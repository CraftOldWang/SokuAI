// 链路六 · 将压制统计、分支试跑和半灵审计结果排成 Markdown 报告。
import { name, byCount, inc, buckets, quantile } from './pressure-mining.mjs';
const nval = (x) => (x === null || x === undefined ? '—' : x);
const pct = (a, b) => (b ? ((100 * a) / b).toFixed(1) + '%' : '—');
const frac = (a, b) => a + '/' + b + '（' + pct(a, b) + '）';
const total = (o) => Object.values(o ?? {}).reduce((a, b) => a + b, 0);
const route = (k) => k.split('>').map(name).join(' → ');
const counts = (list) => {
  const o = {};
  for (const k of list) inc(o, k);
  return o;
};
const tally = (obj, n = 3) =>
  byCount(obj)
    .slice(0, n)
    .map(([k, v]) => name(k) + ' ×' + v)
    .join('、') || '—';
const zname = { mid: '版中', corner: '版边' };
const stname = { stand: '站正防', crouch: '蹲正防', wrong: '错防', air: '空防' };
const rname = {
  guard: '持续防御',
  mash: '抢最快 A',
  HJ: '28 高跳',
  BE2: '2DD 结界',
  BE4: '4DD 结界',
};
const oname = {
  block: '被防',
  hit: '命中',
  crush: '破防',
  stuffed: '妖梦被抢',
  punished: '挥空后被打',
  whiff: '挥空',
  noAction: '目标动作未出',
  commandLost: '半灵未接单',
};
const table = (heads, rows) =>
  [
    '| ' + heads.join(' | ') + ' |',
    '| ' + heads.map(() => '---').join(' | ') + ' |',
    ...rows.map((row) => '| ' + row.map(nval).join(' | ') + ' |'),
  ].join('\n');
function examples(results) {
  const all = results.flatMap((s) =>
    s.trials.filter((t) => t.start && t.actualDelay === t.delay).map((t) => ({ s, t })),
  );
  const best = [];
  for (const response of ['guard', 'mash', 'HJ']) {
    const good = all.filter(
      ({ t }) =>
        t.response === response &&
        (response === 'guard' ? t.outcome === 'block' : t.outcome === 'hit'),
    );
    const bad = all.filter(
      ({ t }) =>
        t.response === response &&
        (response === 'mash' ? t.outcome === 'stuffed' : t.outcome === 'whiff'),
    );
    const pairs = [];
    for (const x of good)
      for (const y of bad)
        if (
          x.s.a === y.s.a &&
          x.s.b === y.s.b &&
          x.t.delay === y.t.delay &&
          x.s.opponent !== y.s.opponent &&
          x.s.zone === y.s.zone &&
          x.s.stance === y.s.stance &&
          x.s.cover === y.s.cover
        ) {
          pairs.push([Math.abs(x.s.distance - y.s.distance), x, y]);
        }
    pairs.sort((a, b) => a[0] - b[0]);
    if (pairs.length) best.push(pairs[0]);
  }
  return best;
}
export function markdown(d) {
  const { aggregates: g, branches, lockAudit: l } = d,
    results = branches.results,
    ps = d.perspectives,
    ts = ps.flatMap((p) => p.transitions.filter((t) => t.onBlock)),
    trials = results.flatMap((s) => s.trials),
    chars = Object.fromEntries(d.characters.map((c) => [c.id, c.name])),
    ep = ps.flatMap((p) => p.episodes),
    delays = ts.map((t) => t.delay).filter((t) => t !== null),
    p22 = g.post22;
  const text = [],
    h = (s) => text.push(s);
  h('# 妖梦高分段压制与放帧');
  h(
    '250 场，每个对局角色 25 场。镜像计双方，共 275 个妖梦视角。逐帧识别到 ' +
      ep.length +
      ' 段压制、' +
      ep.reduce((a, e) => a + e.contacts.length, 0) +
      ' 次防御或破防接触。以下比例均按出现次数计算，镜像的两个视角来自同一场。',
  );
  const repeat = g.pairs['303>303'],
    high = g.pairs['303>302'];
  h(
    '实战里，2A 续 2A 的可测接触有 ' +
      frac(repeat.gapBins['<=0'], repeat.gapsMeasured) +
      ' 落在 Gap ≤0。2A 改接 6A 时，' +
      frac(high.gapBins['4..8'], high.gapsMeasured) +
      ' 留出 4–8 帧。练习时可用前者维持压制，用后者测试对手是否抢按。',
  );
  h('## 版中与版边');
  h(
    table(
      ['位置', '压制段', '平均接触', '破防', '直接转命中', '退避或抢招后 30 帧内又被妖梦打中'],
      Object.entries(g.zones).map(([k, z]) => [
        zname[k],
        z.episodes,
        z.meanContacts.toFixed(2),
        frac(z.ends.crush ?? 0, z.episodes),
        frac(z.ends.hit ?? 0, z.episodes),
        z.caughtAfterResponse,
      ]),
    ),
  );
  h(
    table(
      [
        '位置',
        'HJ',
        '普通跳',
        '结界',
        '后撤',
        '近战抢招',
        '射击抢招',
        '技能／卡',
        '妖梦被打',
        '自然重置',
      ],
      Object.entries(g.zones).map(([k, z]) => [
        zname[k],
        ...[
          'HJ',
          'jump',
          'BE',
          'backdash',
          'jab/melee',
          'shot',
          'skill/card',
          'stuffed',
          'reset',
        ].map((v) => z.ends[v] ?? 0),
      ]),
    ),
  );
  h(
    '首个被防的本体攻击、常驻半灵或 800/801 弹建立压制段。防守方进入防御时延续，离开防御后超过 45 帧、命中、破防或防守方启动退避／抢招时结束。表中退避按启动动作计，随后被抓单列。版边取防守方距可站立边界 40 或 1240 不超过 160 px，压制段用首防位置，转移用 A 的首防位置。',
  );
  h('## 2C 后多久能再指挥半灵');
  h(
    '**能起手与半灵能接单是两个判定。** 在普通指令路径，本体检查取消、接触、招式等级、输入及灵力。地空 C 要求至少 200 灵力，22 还要通过技能槽／指令门槛。默认 C 系和 22B/C 到释放姿势才写邮箱。常驻 899 在自己的对象更新中以进入该次更新时的序列决定是否读取邮箱。跟随序列 0 可接普通新命令。序列 2、3、5、8 的执行路径会清邮箱。',
  );
  h(
    table(
      ['首招', '本体起手', '首次接单', '回到 899/0', '可再接的首个对象更新', '接单至返回'],
      Object.entries(l.baselines).map(([k, b]) => [
        k,
        b.actionFrame,
        b.receiptFrame,
        b.returnFrame,
        b.returnFrame + 1,
        b.returnFrame - b.receiptFrame,
      ]),
    ),
  );
  h(
    '从第一条手柄输入算第 1 帧。种子 7、P1 妖梦对灵梦、默认技能、无打断。2C 于第 11 帧进入 899/5，当帧结束 busy=0，第 12 帧为 1。对象更新看到 currentFrame ≥ 90 或主人动作 50–149 时归队。第 102 帧清邮箱后归队，第 103 帧才重新读取。5C 的 899/2 同样按 90 对象帧退出。6C 的 899/3 最长冲刺至计数 14，横坐标越出 [−100, 1380]、半灵 HP < 0 或主人受击可提前终止。22B/C 的 899/8 过冲刺条件后每次将速度参数减 4，降到 0 归队。6C 与默认 22 的执行序列可能全程 busy=0。特殊符卡 602/605 还可把常驻体切到 899/6。冻结、受击和中断会改变实战墙钟帧数。',
  );
  const edgeRows = [];
  for (const k of ['22B', '6C', '2C', '5C', '22C']) {
    const c = l.cases.filter((x) => x.source === '2C' && x.next === k);
    const prev = c.find((x) => x.at + x.releaseFrame === 102),
      next = c.find((x) => x.at + x.releaseFrame === 103);
    edgeRows.push([
      k,
      prev?.at + 1,
      prev?.at + prev?.actionFrame,
      prev?.at + prev?.releaseFrame,
      prev?.receiptFrame === null ? '丢单' : '接单',
      next?.at + 1,
      next?.at + next?.receiptFrame,
    ]);
  }
  h(
    table(
      ['第二招', '失败输入起点', '本体起手', '写邮箱', '结果', '成功输入起点', '接单'],
      edgeRows,
    ),
  );
  h(
    '第 43 帧本体已回到待机。此时分支输入 22B，第 46 帧起手、第 61 帧支付 200 灵力并写邮箱，半灵仍在 899/5。默认与 actionable 两种宏掩码均给出 delayMask=1，允许第 0 档。若从第 86 帧开始输入，按键时半灵仍忙，第 103 帧写入则成功。掩码对应本体能否出招。训练若把该位解释为“能获得半灵攻击”，会混入空指令。',
  );
  h(
    '引擎定位见 `battle/game-rules.mjs` 第 234826、234936、235239、236469、237797、239808、240039、240229、240285 行。宏定位见 `ml/macros.mjs` 的 normalTarget、specialTarget、targetAt、compileForecast、extractMacroMasks。JSON 的 lockAudit.cases 保存五种首招对五种后续的分支、动作回执、掩码、邮箱及对象序列。',
  );
  h('## 被防后接什么');
  h(
    '每个被防的出招实例在每段内记一次。B 是下一次有效攻击、跳、冲刺或飞翔动作。STOP/RESET 表示截至段末没有下一动作。弹幕到达前已经起手的 B 另存为 onBlock=false。下表只统计首防之后的选择。',
  );
  const order = [
    330, 300, 301, 303, 302, 304, 305, 400, 402, 401, 412, 410, 411, 560, 306, 308, 307, 309, 404,
    414,
  ];
  h(
    table(
      ['A', '次数', '前三个后续', 'STOP/RESET'],
      order.map((id) => {
        const bs = counts(ts.filter((t) => t.a === id).map((t) => t.b));
        return [name(id), total(bs), tally(bs), bs['STOP/RESET'] ?? 0];
      }),
    ),
  );
  h('### 同一招在不同情境');
  const ctx = [];
  for (const [label, pred] of [
    ['版中', (t) => t.zone === 'mid'],
    ['版边', (t) => t.zone === 'corner'],
    ['站正防', (t) => t.stance === 'stand'],
    ['蹲正防', (t) => t.stance === 'crouch'],
    ['错防', (t) => t.stance === 'wrong'],
    ['空防', (t) => t.stance === 'air'],
    ['半灵近', (t) => t.myon === 'near'],
    ['半灵远', (t) => t.myon === 'far'],
    ['2C 弹存活', (t) => t.cover],
    ['无 2C 弹', (t) => !t.cover],
  ]) {
    ctx.push([
      label,
      ...[303, 304, 306].map((id) => {
        const v = counts(ts.filter((t) => t.a === id && pred(t)).map((t) => t.b));
        return total(v) ? tally(v, 2) + '（n=' + total(v) + '）' : '—';
      }),
    ]);
  }
  h(table(['A 首防时情境', '2A 后续', '3A 后续', 'jA 后续'], ctx));
  h(
    '半灵近指半灵与防守角色原点的二维距离 ≤180 px。2C 掩护要求己方地面 2C 实际接单且派生的 801/0 仍可碰撞。按完整对象句柄追溯派生，区分 5C、j2C、特效与其他 899。全部组合可查 aggregates.joint，键依次为对手、版中／边、防御姿势、半灵近远、2C 掩护、A。',
  );
  h(
    table(
      [
        '对手',
        '视角',
        '版中／版边段数',
        '2A → 2A / 全部 2A',
        '3A → 22B / 全部 3A',
        '反事实快照 中／边',
      ],
      d.characters.map((c) => {
        const m = g.matchups[c.id],
          r = tsFor(c.id),
          s = results.filter((s) => s.opponent === c.id);
        return [
          c.name,
          m.perspectives,
          [m.byZone.mid ?? 0, m.byZone.corner ?? 0].join(' / '),
          frac(
            r.filter((t) => t.a === 303 && t.b === 303).length,
            r.filter((t) => t.a === 303).length,
          ),
          frac(
            r.filter((t) => t.a === 304 && t.b === 560).length,
            r.filter((t) => t.a === 304).length,
          ),
          [
            s.filter((x) => x.zone === 'mid').length,
            s.filter((x) => x.zone === 'corner').length,
          ].join(' / '),
        ];
      }),
    ),
  );
  function tsFor(id) {
    return ps
      .filter((p) => p.opponent === id)
      .flatMap((p) => p.transitions.filter((t) => t.onBlock));
  }
  h('## 放帧与取消延迟');
  h(
    '取消延迟以 A 的输入分派首次同时满足可取消、已有接触、攻击未锁为零点，只数后续活动分派帧。落地、回中立后再起手、无法直接观测的取消留空。Gap 取 B 首次命中或被防帧，减去此前最近一次防御硬直的恢复帧，夹在中间的弹幕会刷新硬直。恢复帧优先用实际自然退出，否则按剩余姿势时长加 hitstop。Gap=0 表示同帧到达，分组按约定计入 ≤0。防守输入与碰撞在该帧的先后仍须看分支。',
  );
  const top = Object.entries(g.pairs)
    .filter(([k, v]) => v.gapsMeasured > 0)
    .sort((a, b) => b[1].n - a[1].n)
    .slice(0, 10);
  h(
    table(
      ['路线', '有接触 Gap / 选择', '≤0', '+1~3', '+4~8', '+9~20', '>20', '取消 P50 / P75'],
      top.map(([k, v]) => {
        const vs = ts.filter((t) => t.a + '>' + t.b === k && t.delay !== null).map((t) => t.delay);
        return [
          route(k),
          v.gapsMeasured + '/' + v.n,
          ...['<=0', '1..3', '4..8', '9..20', '>20'].map((b) => v.gapBins[b] ?? 0),
          [quantile(vs, 0.5), quantile(vs, 0.75)].map(nval).join(' / '),
        ];
      }),
    ),
  );
  // 把实测延迟映射到最近的宏延迟档，用于估计量化损失。
  const nearest = delays.map((v) =>
    buckets.reduce((best, b) => (Math.abs(v - b) < Math.abs(v - best) ? b : best), 0),
  );
  h(
    table(
      ['取消延迟档', ...buckets, '其他精确延迟'],
      [
        [
          '实战恰好落档',
          ...buckets.map((b) => delays.filter((x) => x === b).length),
          delays.filter((x) => !buckets.includes(x)).length,
        ],
        [
          '映射最近档（平局取小）',
          ...buckets.map((b) => nearest.filter((x) => x === b).length),
          '—',
        ],
      ],
    ),
  );
  h(
    '可测直接取消 ' +
      delays.length +
      ' 次，六档精确覆盖 ' +
      pct(delays.filter((x) => buckets.includes(x)).length, delays.length) +
      '。未接触、未出招和 STOP 不进入 Gap 分母。各路线的逐帧直方图见 aggregates.pairs。',
  );
  h(
    '宏的 compileForecast 从具体 B 首次可执行时给延迟编号。这里统计 A 的通用取消起点。当 B 还受动作等级或指令输入限制时，两者的零点可能不同。逃脱启动后若在 30 帧内被同一个 B 抓到，也计入可测 Gap，明细标记 afterEscape。',
  );
  h('## 错防确认与 22B 后的半灵');
  function confirms(id, pred) {
    return counts(ts.filter((t) => t.a === id && pred(t)).map((t) => t.b));
  }
  const audits = [
    304,
    ...order
      .filter((id) => id !== 304)
      .sort((a, b) => total(g.confirms[b]?.wrong) - total(g.confirms[a]?.wrong))
      .slice(0, 3),
  ];
  h(
    table(
      ['A', '防御', '样本', '接 22B', '前三个选择'],
      audits.flatMap((id) =>
        [
          ['错防', (t) => t.stance === 'wrong'],
          ['地面正防', (t) => t.stance === 'stand' || t.stance === 'crouch'],
        ].map(([label, pred]) => {
          const v = confirms(id, pred);
          return [name(id), label, total(v), frac(v[560] ?? 0, total(v)), tally(v)];
        }),
      ),
    ),
  );
  h('在压制段内起手或接触的默认 22B 共 ' + p22.n + ' 次。');
  h(
    table(
      ['时点', '半灵距离 P25 / P50 / P75（px）', '≤180 px'],
      [
        ['22B 起手', p22.onset],
        ['899/8 接单', p22.receipt],
        ['冲刺结束归队', p22.end],
      ].map(([lbl, x]) => [lbl, [x.p25, x.median, x.p75].join(' / '), frac(x.near, x.n)]),
    ),
  );
  h(
    '随后同回合前四个攻击动作中有 ' +
      frac(p22.has2C, p22.n) +
      ' 起手 2C，首次出现在第 1 至 4 招的次数分别为 ' +
      p22.next2C.join('、') +
      '。其中 ' +
      p22.sameEpisode +
      ' 次首个 2C 仍在原压制段。' +
      p22.received +
      ' 例至少一次接单，' +
      p22.emitted +
      ' 例实际派生 801/0。' +
      p22.completeFour +
      ' 例有完整四招可观察，其余观察至回合末。',
  );
  h(
    table(
      ['上次被防至 B 接触期间', '可测 Gap', 'P50', 'P75', '≥+9'],
      [
        ['有地面 2C 掩护', g.cover.covered],
        ['无地面 2C 掩护', g.cover.uncovered],
        ['22B 后四招窗口，有掩护', g.cover.post22Covered],
        ['22B 后四招窗口，无掩护', g.cover.post22Uncovered],
      ].map(([label, c]) => [label, c.n, c.median, c.p75, frac(c.wide, c.n)]),
    ),
  );
  h('### 28 与结界从哪一招脱出');
  const erows = [];
  for (const k of ['HJ', 'BE']) {
    const entries = Object.entries(g.escapes)
      .filter(([key]) => key.startsWith(k + '/'))
      .sort((a, b) => total(b[1]) - total(a[1]))
      .slice(0, 5);
    for (const [key, v] of entries) {
      const [, a, ...bs] = key.split('/');
      erows.push([
        k === 'BE' ? '结界' : k,
        name(a) + ' → ' + name(bs.join('/')),
        total(v),
        v.clear30 ?? 0,
        v.caught ?? 0,
        v.punishedYoumu ?? 0,
        v.reblocked ?? 0,
      ]);
    }
  }
  h(
    table(
      [
        '实际动作',
        '上次被防 A → 已启动 B',
        '次数',
        '30 帧无接触',
        '被妖梦抓',
        '反打妖梦',
        '重新防住',
      ],
      erows,
    ),
  );
  for (const kind of ['HJ', 'BE']) {
    const pairs = Object.entries(g.escapes)
      .filter(([k]) => k.startsWith(kind + '/'))
      .sort((a, b) => (b[1].caught ?? 0) - (a[1].caught ?? 0))
      .slice(0, 3);
    h(
      (kind === 'HJ' ? '高跳' : '结界') +
        '被抓次数最多的情境为 ' +
        pairs
          .map(([k, v]) => {
            const [, a, ...b] = k.split('/');
            return name(a) + ' → ' + name(b.join('/')) + ' ' + frac(v.caught, total(v));
          })
          .join('、') +
        '。',
    );
  }
  const beIds = counts(
    ps.flatMap((p) => p.escapes.filter((e) => e.kind === 'BE').map((e) => e.id)),
  );
  h(
    '结界各动作的发动次数为 ' +
      [220, 222, 223, 224, 225, 226].map((i) => i + ' ×' + (beIds[i] ?? 0)).join('、') +
      '。逃脱表中 STOP/RESET 表示防守方启动时妖梦尚无后续。该表的“抓”统计 30 帧内首个结果，可在 escapes.caughtBy 查实际抓到的招。',
  );
  h('## 离线引擎分支');
  h(
    '取可复现输入的前五条直接取消路线，加测 3A → 22B。对每个有候选的路线、对手和位置组合，按回放 ID、边和帧的哈希确定一例。从 A 首防后的完整状态分叉，保留双方输入历史、朝向、距离、灵力、天气和场上物体。共 ' +
      results.length +
      ' 个快照、' +
      trials.length +
      ' 条分支，每个快照测六档延迟与四类防守，其中结界分别跑 2DD、4DD。',
  );
  h(
    table(
      [
        '防守脚本',
        '分支',
        'B 被防',
        'B 命中（其中 CH）',
        'B 破防',
        '挥空',
        '妖梦被抢',
        '挥空后被打',
        '未出预期 B／丢单',
      ],
      Object.entries(rname).map(([r, label]) => {
        const list = trials.filter((t) => t.response === r),
          v = counts(list.map((t) => t.outcome));
        return [
          label,
          list.length,
          v.block ?? 0,
          (v.hit ?? 0) + '（' + list.filter((t) => t.counterHit).length + '）',
          v.crush ?? 0,
          v.whiff ?? 0,
          v.stuffed ?? 0,
          v.punished ?? 0,
          (v.noAction ?? 0) + (v.commandLost ?? 0),
        ];
      }),
    ),
  );
  h(
    table(
      [
        '延迟',
        '持续防御下 B 接触',
        '≤0 / +1~3 / +4~8 / +9~20 / >20',
        '抢 A 被反击 CH',
        '抢 A 打到妖梦',
      ],
      buckets.map((b) => {
        const q = trials.filter((t) => t.delay === b),
          gs = q.filter((t) => t.response === 'guard' && t.gap !== null).map((t) => t.gap);
        return [
          b,
          gs.length,
          [
            gs.filter((x) => x <= 0),
            gs.filter((x) => x > 0 && x <= 3),
            gs.filter((x) => x >= 4 && x <= 8),
            gs.filter((x) => x >= 9 && x <= 20),
            gs.filter((x) => x > 20),
          ]
            .map((a) => a.length)
            .join(' / '),
          q.filter((t) => t.response === 'mash' && t.counterHit).length,
          q.filter((t) => t.response === 'mash' && t.outcome === 'stuffed').length,
        ];
      }),
    ),
  );
  h(
    table(
      [
        '脱出脚本',
        '首次 B 接触前未发动或未见发动',
        '发动后被 B 抓',
        '被其他招抓',
        '重新防住',
        '观察窗内脱出',
        '防守方受挡灵伤总量／最大灵力净变化',
      ],
      ['HJ', 'BE2', 'BE4'].map((r) => {
        const q = trials.filter((t) => t.response === r),
          v = counts(q.map((t) => t.escapeResult));
        return [
          rname[r],
          v.notActivatedBeforeContact ?? 0,
          v.caughtByB ?? 0,
          v.caughtByOther ?? 0,
          v.reblocked ?? 0,
          v.escaped ?? 0,
          q.reduce((a, t) => a + t.spiritBlocked, 0) +
            ' / ' +
            q.reduce((a, t) => a + t.maxSpiritDelta, 0),
        ];
      }),
    ),
  );
  h(
    '持续防御沿用快照防守高低并随站位换边。抢 A 先在同一快照分别试 4A、5A，用实际最先出现攻击框的一路。HJ 输入下后上加 D，按 208–212 确认。结界按实际 220–226 确认。预定帧上检查 B 的本体动作，派生接触按来源句柄回溯。B 未接触时再区分 B 启动前／攻击中被抢与挥空后被打。双方伤害、打断时点、灵力及是否另有弹幕接触均保存在 trials。观察至目标帧后至少 75 帧或战斗阶段结束。',
  );
  const ex = examples(results);
  h('### 同招、同延迟的对局差异');
  const mark = (s, t) =>
    chars[s.opponent] +
    ' ' +
    s.distance +
    ' px，' +
    oname[t.outcome] +
    (t.gap === null ? '' : '，Gap ' + t.gap) +
    '（' +
    s.replay +
    '，P' +
    (s.side + 1) +
    '，F' +
    s.frame +
    '）';
  h(
    table(
      ['路线／延迟', '防守', '位置／姿势', '接触例', '另一对局'],
      ex.map(([, x, y]) => [
        name(x.s.a) + ' → ' + name(x.s.b) + ' / ' + x.t.delay,
        rname[x.t.response],
        zname[x.s.zone] + '／' + stname[x.s.stance],
        mark(x.s, x.t),
        mark(y.s, y.t),
      ]),
    ),
  );
  h(
    '上表配对固定路线、实测取消延迟、防守脚本、位置类别、姿势及掩护状态，优先选横距最接近的两例。每行是两局实战状态的差异，天气、角色推箱、输入历史等仍随快照变化。',
  );
  h('## Step 3 建议');
  h(
    '现有 ml/features.mjs 的 V2 已提供双方 hitstop、受击／防御标志、动画进度及玩家碰撞类型，环境的四个最近物体来自对手管理器。ml/macros.mjs 提供取消姿势持续时间。己方常驻半灵、地面 2C 派生归属、接触后的实际可取消时钟以及对手精确剩余防御硬直仍需建模。',
  );
  h(
    '1. **先修半灵观测与决策。** 按所属方、常驻体完整句柄提取相对防守方的 dx/dy、真实序列、对象帧、方向、碰撞次数、2257 位与 2258 邮箱。额外标记地面 2C 的可碰撞 801/0 数量、最近弹相对位移和速度。分开记录本体起手、付费、接单及首次有效弹。',
  );
  h(
    '2. **给每个延迟档单独预测接单。** 保留本体合法性，给需要半灵产出的宏增加执行有效位。在预计释放帧、对象更新入口检查常驻 899 能否走序列 0 的接单分支，结合冻结、主人受击、符卡切换及 899/8 的速度衰减。先覆盖 2C 后 22B/6C/2C/5C 的第 102／103 帧边界及 6C、22B 忙位为零的反例。',
  );
  h(
    '3. **把放帧作为条件决策训练。** 复用 hitstop、位置和动作 ID，派生防守姿势、距最近墙的距离、剩余硬直与当前结界资格。补上一次接触来源和首次可取消以来的活动帧。按对手、版中／边、错防和掩护分层，联合预测 B、STOP 和延迟。用实战直方图评估六档量化误差，单列未接触、回中立后再出招与半灵丢单。',
  );
  h(
    '4. **按对战组留出基准。** 同一 set 和镜像双视角进入同一数据划分。用留出快照复跑持续防御、最快 A、28、2DD/4DD。分别报告本体成功、接单率、真连防、CH、挥空、被抢、抓逃、破防和双方灵力变化。先回归本报告的配对案例，再用更多同距离、姿势、天气的快照验证角色差异。',
  );
  h(
    '复跑命令为 `node analysis/pressure/extract-youmu-pressure.mjs --workers 4`。结构化明细见同目录 `youmu-top10-pressure-data.json` 的 perspectives、aggregates、branches.results 与 lockAudit。',
  );
  return text.join('\n\n') + '\n';
}
