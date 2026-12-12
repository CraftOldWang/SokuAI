import { appendFileSync } from 'node:fs';

export interface MetricSink {
  increment(name: string, amount?: number): void;
  observe(name: string, value: number): void;
  flush?(): void;
}

export class NoopMetricSink implements MetricSink {
  increment(_name: string, _amount?: number): void {}
  observe(_name: string, _value: number): void {}
  flush(): void {}
}

export interface Summary {
  min: number;
  max: number;
  sum: number;
  count: number;
}

export interface MetricBatch {
  counters: Record<string, number>;
  summaries: Record<string, Summary>;
}

// Only the first sample per series allocates storage. Batch snapshots own their values.
export class BufferedMetrics implements MetricSink {
  private readonly counters = new Map<string, number>();
  private readonly summaries = new Map<string, Summary>();
  private readonly sink?: MetricSink;

  constructor(sink?: MetricSink) {
    this.sink = sink;
  }

  increment(name: string, amount = 1): void {
    this.counters.set(name, (this.counters.get(name) ?? 0) + amount);
  }

  observe(name: string, value: number): void {
    const summary = this.summaries.get(name);
    if (!summary) {
      this.summaries.set(name, { min: value, max: value, sum: value, count: 1 });
      return;
    }
    summary.min = Math.min(summary.min, value);
    summary.max = Math.max(summary.max, value);
    summary.sum += value;
    summary.count++;
  }

  flush(): MetricBatch {
    const batch = {
      counters: Object.fromEntries(this.counters),
      summaries: Object.fromEntries(this.summaries),
    };
    if (this.sink) {
      for (const [name, amount] of this.counters) this.sink.increment(name, amount);
      for (const [name, summary] of this.summaries) {
        for (const [stat, value] of Object.entries(summary)) {
          this.sink.observe(`${name}.${stat}`, value);
        }
      }
      this.sink.flush?.();
    }
    this.counters.clear();
    this.summaries.clear();
    return batch;
  }
}

export class JsonlMetricSink implements MetricSink {
  private readonly path: string;
  private readonly batchSize: number;
  private readonly lines: string[] = [];

  constructor(path: string, batchSize = 256) {
    if (!Number.isSafeInteger(batchSize) || batchSize < 1)
      throw new RangeError('Invalid batchSize');
    this.path = path;
    this.batchSize = batchSize;
  }

  increment(name: string, amount = 1): void {
    this.enqueue('increment', name, amount);
  }

  observe(name: string, value: number): void {
    this.enqueue('observe', name, value);
  }

  private enqueue(kind: 'increment' | 'observe', name: string, value: number): void {
    this.lines.push(JSON.stringify({ kind, name, value }));
    if (this.lines.length >= this.batchSize) this.flush();
  }

  flush(): void {
    if (!this.lines.length) return;
    appendFileSync(this.path, this.lines.join('\n') + '\n');
    this.lines.length = 0;
  }
}
