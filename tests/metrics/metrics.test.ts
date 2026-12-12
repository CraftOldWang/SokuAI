import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { BufferedMetrics, JsonlMetricSink, NoopMetricSink } from '../../metrics/index.ts';

test('batch snapshots preserve counters and scalar summaries across resets', () => {
  const metrics = new BufferedMetrics(new NoopMetricSink());
  metrics.increment('frames');
  metrics.increment('frames', 3);
  for (const value of [0, -2, 8, 2]) metrics.observe('reward', value);
  const batch = metrics.flush();
  assert.deepEqual(metrics.flush(), { counters: {}, summaries: {} });
  metrics.observe('reward', 9);
  assert.deepEqual(batch, {
    counters: { frames: 4 },
    summaries: { reward: { min: -2, max: 8, sum: 8, count: 4 } },
  });
});

test('JSONL appends full batches and partial summary batches exactly once', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'metric-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, 'metrics.jsonl');
  assert.throws(() => new JsonlMetricSink(path, 0), RangeError);
  const sink = new JsonlMetricSink(path, 2);
  const rows = () =>
    readFileSync(path, 'utf8')
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line));
  sink.increment('batches');
  assert.equal(existsSync(path), false);
  sink.observe('loss', 2);
  assert.deepEqual(rows(), [
    { kind: 'increment', name: 'batches', value: 1 },
    { kind: 'observe', name: 'loss', value: 2 },
  ]);
  const metrics = new BufferedMetrics(sink);
  metrics.increment('frames', 10);
  metrics.observe('ms', 3);
  metrics.observe('ms', 5);
  metrics.flush();
  sink.flush();
  assert.deepEqual(rows().slice(2), [
    { kind: 'increment', name: 'frames', value: 10 },
    { kind: 'observe', name: 'ms.min', value: 3 },
    { kind: 'observe', name: 'ms.max', value: 5 },
    { kind: 'observe', name: 'ms.sum', value: 8 },
    { kind: 'observe', name: 'ms.count', value: 2 },
  ]);
});
