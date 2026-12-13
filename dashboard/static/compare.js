'use strict';

(() => {
  const groups = [
    [
      'BO3',
      [
        ['bo3', '总计', 'match'],
        ['normal', 'Normal', 'match'],
        ['hard', 'Hard', 'match'],
        ['neural', 'Neural', 'match'],
        ['round_win_pct', '回合胜率', 'percent'],
      ],
    ],
    [
      '战斗 · 每千帧',
      [
        ['damage_per_1k', '造成伤害'],
        ['taken_per_1k', '承受伤害'],
        ['hits_taken_per_1k', '受击次数'],
      ],
    ],
    [
      '教练',
      [
        ['multi_hit_pct', '多段命中', 'percent'],
        ['guard_pct', 'Guard', 'percent'],
        ['escape_2dd', '2DD'],
        ['border_escapes', 'BE'],
        ['unsafe_623c', '危险 623C'],
        ['mid_whiff_pct', '中距离挥空', 'percent'],
        ['passive_input_pct', '被动输入', 'percent'],
        ['passive_pct', '被动决策', 'percent'],
      ],
    ],
  ];
  const status = document.getElementById('compare-status');
  const tableWrap = document.getElementById('compare-table-wrap');
  const head = document.getElementById('compare-columns');
  const body = document.getElementById('compare-rows');
  const embedded = document.getElementById('compare-data');
  const comboPanel = document.getElementById('compare-combos');
  const comboRun = document.getElementById('compare-combo-run');
  const comboSampled = document.getElementById('compare-combo-sampled');
  const comboCoverage = document.getElementById('compare-combo-coverage');
  const comboHead = document.getElementById('compare-combo-columns');
  const comboBody = document.getElementById('compare-combo-rows');
  const deltaNumber = new Intl.NumberFormat('en-US', {
    signDisplay: 'exceptZero',
    maximumFractionDigits: 2,
  });
  const counts = new Intl.NumberFormat('en-US');
  const comboNumber = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 });
  const compareLabels = new Intl.Collator(undefined, { numeric: true });
  const comboMetrics = [
    ['limit100Rate', '满 Limit', true],
    ['forcedKnockdownRate', '强制倒地', true],
    ['observedKnockdownRate', '实际倒地', true],
    ['oneHitRate', '单击', true],
    ['dropRate', '掉连', true],
    ['meanDamage', '平均伤害'],
    ['meanHits', '平均命中数'],
  ];
  const bucketLabels = {
    light: '轻攻击', air: '空中', dash: '冲刺', dp623c: '623C', projectile_other: '弹幕 / 其他',
    corner: '版边', near_corner: '近版边', midscreen: '版中',
    ground: '地面', normal: '普通', ch: '康',
  };
  let comboRows = new Map();
  let comboSnapshot;

  function add(parent, name, label, className) {
    const node = document.createElement(name);
    if (label !== undefined) node.textContent = label;
    if (className) node.className = className;
    parent.append(node);
    return node;
  }

  function buildHead() {
    const bands = add(head, 'tr');
    const labels = add(head, 'tr');
    const experiment = add(bands, 'th', '实验 / 检查点', 'compare-label');
    experiment.scope = 'col';
    experiment.rowSpan = 2;
    const gates = add(bands, 'th', '七项门槛');
    gates.scope = 'col';
    gates.rowSpan = 2;
    for (const [group, columns] of groups) {
      const band = add(bands, 'th', group);
      band.scope = 'colgroup';
      band.colSpan = columns.length;
      columns.forEach(([key, label], index) => {
        const heading = add(labels, 'th', label, index === 0 ? 'compare-group-start' : '');
        heading.scope = 'col';
        if (key === 'bo3') heading.setAttribute('aria-sort', 'descending');
      });
    }
  }

  function matchRate(metric) {
    const wins = metric?.numerator ?? metric?.value;
    const matches = metric?.denominator;
    return Number.isFinite(wins) && Number.isFinite(matches) && matches > 0
      ? (100 * wins) / matches
      : null;
  }

  function compareValue(metric, kind) {
    return kind === 'match' ? matchRate(metric) : (metric?.value ?? null);
  }

  function tooltipFor(node, row, key, lines) {
    node.dataset.compareFocus = JSON.stringify([row.label, key]);
    attachTooltip(node, lines);
  }

  function addMetric(tr, row, anchor, key, label, kind, first) {
    const metric = row.metrics?.[key];
    const display =
      key === 'escape_2dd' && Number.isFinite(metric?.value)
        ? counts.format(metric.value)
        : (metric?.display ?? '—');
    const cell = add(tr, 'td', display, first ? 'compare-group-start' : '');
    const lines = [row.label + ' · ' + label];
    if (metric?.tooltip) lines.push(metric.tooltip);
    else if (Number.isFinite(metric?.value)) lines.push('原始值 ' + String(metric.value));
    else lines.push('暂无评测数据');
    const value = compareValue(metric, kind);
    const reference = compareValue(anchor?.metrics?.[key], kind);
    if (kind === 'match' && value !== null) lines.push('胜率 ' + String(value) + '%');
    if (key === 'passive_input_pct' && row.passive_input_gate) {
      const gate = row.passive_input_gate;
      lines.push('v' + gate.version + ' · ' + gate.operator + ' ' + gate.threshold + '% · ' + gate.status);
      if (gate.exact) lines.push('准确百分比 ' + gate.exact + '%');
    }
    if (row !== anchor && Number.isFinite(value) && Number.isFinite(reference)) {
      const delta = value - reference;
      const unit = kind === 'match' || kind === 'percent' ? ' pp' : '';
      add(cell, 'span', 'Δ ' + deltaNumber.format(delta) + unit, 'compare-delta');
      lines.push('Anchor v5.3 · ' + String(reference) + (unit ? '%' : ''));
      lines.push('Δ ' + (delta > 0 ? '+' : '') + String(delta) + unit);
    }
    tooltipFor(cell, row, key, lines);
  }

  function addGates(tr, row) {
    const cell = add(tr, 'td');
    const gateStatus = row.gate_status ?? 'PENDING';
    const version = row.gate_version ? ' · v' + row.gate_version : '';
    const badge = add(cell, 'span', gateStatus + version, 'compare-badge');
    badge.dataset.status = gateStatus;
    if (row.gates_required) {
      badge.append(' · ' + row.gates_met + '/' + row.gates_required);
    }
    const lines = [row.label + ' · 七项门槛', badge.textContent];
    for (const gate of row.gates ?? []) {
      const unit = gate.unit ?? (gate.label.endsWith('%') ? '%' : '');
      const actual = Number.isFinite(gate.actual) ? String(gate.actual) + unit : '暂无数据';
      const ratio =
        Number.isFinite(gate.numerator) && Number.isFinite(gate.denominator)
          ? ' (' + counts.format(gate.numerator) + '/' + counts.format(gate.denominator) + ')'
          : '';
      const threshold = gate.operator + ' ' + String(gate.threshold) + unit;
      lines.push(gate.label + ' ' + actual + ratio + ' · ' + threshold + ' · ' + gate.status);
    }
    const recorded = row.recorded_gate_summary;
    if (recorded?.status && recorded.version !== row.gate_version) {
      const result = recorded.required ? ' · ' + recorded.met + '/' + recorded.required : '';
      lines.push('历史 v' + recorded.version + ' · ' + recorded.status + result);
    }
    tooltipFor(cell, row, 'gates', lines);
  }

  function buildComboHead() {
    const tr = add(comboHead, 'tr');
    const headings = ['起手 · 位置 · 高度 · 康', '样本数', '截断数', ...comboMetrics.map(([, label]) => label)];
    headings.forEach((label, index) => {
      const th = add(tr, 'th', label, index === 0 ? 'compare-label' : '');
      th.scope = 'col';
      if (index) add(th, 'span', index < 3 ? 'AI / 真人' : 'AI / 真人 / Δ', 'compare-delta');
    });
  }

  function comboValue(value, rate, delta = false) {
    if (!Number.isFinite(value)) return '—';
    const formatter = delta ? deltaNumber : comboNumber;
    return formatter.format(rate ? value * 100 : value) + (rate ? (delta ? ' pp' : '%') : '');
  }

  function addComboRow(parent, row, key, label, values, composite = false) {
    const tr = add(parent, 'tr', undefined, composite ? 'compare-composite' : '');
    add(tr, 'th', label, 'compare-label').scope = 'row';
    for (const count of ['n', 'censored']) {
      add(tr, 'td', [values?.ai?.[count], values?.human?.[count]].map((v) => comboValue(v, false)).join(' / '));
    }
    for (const [metric, heading, rate] of comboMetrics) {
      const ai = comboValue(values?.ai?.[metric], rate);
      const human = comboValue(values?.human?.[metric], rate);
      const delta = comboValue(values?.delta?.[metric], rate, true);
      const cell = add(tr, 'td', [ai, human, delta].join(' / '));
      if (ai === '—' && human === '—') continue;
      const lines = [label + ' · ' + heading, 'AI ' + ai, '真人 ' + human, 'Δ ' + delta];
      for (const [name, stats] of [['AI', values?.ai], ['真人', values?.human]]) {
        const interval = stats?.rateIntervals95?.[metric];
        if (Array.isArray(interval) && interval.length === 2) {
          lines.push(name + ' 95% CI ' + interval.map((v) => comboValue(v, true)).join(' – '));
        }
      }
      tooltipFor(cell, row, 'combo-' + key + '-' + metric, lines);
    }
  }

  function renderCombo() {
    const row = comboRows.get(comboRun.value);
    const comparison = row?.combo_comparison;
    const snapshot = JSON.stringify([row?.label, comparison, comboSampled.checked]);
    if (snapshot === comboSnapshot) return;
    comboSnapshot = snapshot;
    const hovered = comboBody.querySelector('[aria-describedby="live-tooltip"]');
    if (hovered) hideLiveTooltip(hovered);
    const focused = comboBody.contains(document.activeElement) ? document.activeElement.dataset.compareFocus : null;
    comboBody.replaceChildren();
    comboCoverage.textContent = '';
    if (!comparison) return;

    const buckets = Object.entries(comparison.buckets ?? {});
    const coverage = comparison.coverage;
    const aiBuckets = coverage?.aiBuckets ?? buckets.filter(([, b]) => (b?.ai?.n ?? 0) > 0).length;
    const total = coverage?.totalBuckets ?? buckets.length;
    const coverageParts = ['AI 覆盖 ' + aiBuckets + '/' + total];
    if (coverage?.humanBuckets > 0) {
      coverageParts.push('真人覆盖 ' + coverage.humanBuckets + '/' + total);
      coverageParts.push('重合 ' + coverage.sharedBuckets + '/' + total);
      coverageParts.push('真人权重覆盖 ' + comboValue(coverage.humanWeightCovered, true));
    } else coverageParts.push('暂无真人基线');
    comboCoverage.textContent = coverageParts.join(' · ');

    const fragment = document.createDocumentFragment();
    if (comparison.composite && coverage?.sharedBuckets > 0) {
      addComboRow(fragment, row, 'composite', '按真人分布加权', comparison.composite, true);
    }
    for (const [key, values] of buckets) {
      if (!values && comboSampled.checked) continue;
      const label = key.split('|').map((dimension) => bucketLabels[dimension] ?? dimension).join(' · ');
      addComboRow(fragment, row, key, label, values);
    }
    if (!fragment.childElementCount) {
      add(add(fragment, 'tr'), 'td', '暂无分桶样本').colSpan = 3 + comboMetrics.length;
    }
    comboBody.append(fragment);
    if (focused) {
      [...comboBody.querySelectorAll('[data-compare-focus]')]
        .find((node) => node.dataset.compareFocus === focused)?.focus({ preventScroll: true });
    }
  }

  function refreshCombos(rows) {
    const selected = comboRun.value;
    const nextRows = rows.filter((row) => row.combo_comparison);
    comboRows = new Map(nextRows.map((row) => [row.label, row]));
    comboRun.replaceChildren();
    nextRows.forEach((row) => { add(comboRun, 'option', row.label).value = row.label; });
    if (comboRows.has(selected)) comboRun.value = selected;
    comboPanel.hidden = !nextRows.length;
    renderCombo();
  }

  function render(rows) {
    const hovered = body.querySelector('[aria-describedby="live-tooltip"]');
    if (hovered) hideLiveTooltip(hovered);
    if (!rows.length) {
      body.replaceChildren();
      tableWrap.hidden = true;
      status.textContent = '暂无已生成的 BO3 或教练评测';
      refreshCombos([]);
      return;
    }
    const ranked = [...rows].sort(
      (a, b) =>
        (matchRate(b.metrics?.bo3) ?? -1) - (matchRate(a.metrics?.bo3) ?? -1) ||
        compareLabels.compare(a.label, b.label),
    );
    const anchor =
      ranked.find((row) => row.is_anchor && row.checkpoint == null) ??
      ranked.find((row) => row.is_anchor);
    const focused = body.contains(document.activeElement)
      ? document.activeElement.dataset.compareFocus
      : null;
    const fragment = document.createDocumentFragment();
    for (const row of ranked) {
      const tr = add(fragment, 'tr', undefined, row === anchor ? 'compare-anchor' : '');
      const label = add(tr, 'th', row.run ?? row.label, 'compare-label');
      label.scope = 'row';
      if (row.checkpoint) add(label, 'span', row.checkpoint, 'compare-checkpoint');
      if (row === anchor) add(label, 'span', 'Anchor v5.3', 'compare-baseline');
      tooltipFor(label, row, 'label', [
        row.label,
        row === anchor ? 'Anchor v5.3 基线' : '实验评测',
      ]);
      addGates(tr, row);
      for (const [, columns] of groups)
        columns.forEach(([key, label, kind], index) =>
          addMetric(tr, row, anchor, key, label, kind, index === 0),
        );
    }
    body.replaceChildren(fragment);
    tableWrap.hidden = false;
    status.textContent =
      ranked.length +
      ' 条评测 · 按 BO3 总胜率降序' +
      (anchor ? ' · Δ 对比 ' + anchor.label : '') +
      ' · 悬停或聚焦查看原始值';
    if (focused) {
      const replacement = [...body.querySelectorAll('[data-compare-focus]')].find(
        (node) => node.dataset.compareFocus === focused,
      );
      replacement?.focus({ preventScroll: true });
    }
    refreshCombos(ranked);
  }

  buildHead();
  buildComboHead();
  comboRun.addEventListener('change', renderCombo);
  comboSampled.addEventListener('change', renderCombo);
  let previous;
  window.refreshComparison = async (signal) => {
    try {
      let payload;
      if (embedded) payload = JSON.parse(embedded.textContent);
      else {
        const response = await fetch('/api/compare', { signal, cache: 'no-store' });
        if (!response.ok) throw new Error(String(response.status));
        payload = await response.json();
      }
      if (signal.aborted) return;
      const snapshot = JSON.stringify(payload.rows);
      if (snapshot === previous) return;
      render(payload.rows);
      previous = snapshot;
    } catch (error) {
      if (!signal.aborted) {
        status.textContent = '读取对比失败 · ' + error.message;
        previous = undefined;
      }
    }
  };
})();
