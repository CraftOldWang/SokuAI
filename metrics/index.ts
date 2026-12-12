/**
 * 【metrics/ 指标层】为逐帧计数、数值汇总和分批落盘提供统一接口。
 * 仿真和环境只提交指标，接收器决定如何聚合或追加到 JSONL。
 */

import { appendFileSync } from 'node:fs';

/** 区分可相加的计数与需要保留分布摘要的观测值。 */
export interface MetricSink {
  /** 将增量累加到同名计数器，省略时通常加一。 */
  increment(name: string, amount?: number): void;
  /** 提交一个数值样本，例如一次推进的耗时。 */
  observe(name: string, value: number): void;
  /** 在批次边界交付当前积累的指标。 */
  flush?(): void;
}

/** 关闭统计时可直接传入此实现，调用方无需逐处判断。 */
export class NoopMetricSink implements MetricSink {
  /** 忽略计数增量，不保存序列。 */
  increment(_name: string, _amount?: number): void {}
  /** 丢弃样本，避免建立摘要。 */
  observe(_name: string, _value: number): void {}
  /** 没有待写数据，可随其他接收器一起调用。 */
  flush(): void {}
}

/** 保存极值、总和与样本数，可按总和除以样本数计算均值。 */
export interface Summary {
  min: number;
  max: number;
  sum: number;
  count: number;
}

/** 一次清空前的计数和摘要快照，按指标名索引。 */
export interface MetricBatch {
  counters: Record<string, number>;
  summaries: Record<string, Summary>;
}

// Only the first sample per series allocates storage. Batch snapshots own their values.
/** 每条序列只在首次采样时建立记录，后续直接更新摘要。 */
export class BufferedMetrics implements MetricSink {
  private readonly counters = new Map<string, number>();
  private readonly summaries = new Map<string, Summary>();
  private readonly sink?: MetricSink;

  /** 可接入下游接收器，在清空本批时转发汇总值。 */
  constructor(sink?: MetricSink) {
    this.sink = sink;
  }

  /** 对本批同名计数累加，默认每次加一。 */
  increment(name: string, amount = 1): void {
    this.counters.set(name, (this.counters.get(name) ?? 0) + amount);
  }

  /** 更新极值、和及计数，避免保存逐帧样本。 */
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

  /** 返回本批独立快照并清空内部记录，配置下游时按统计项转发。 */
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

/** 将每次指标调用编码为一行 JSON，攒够一批再追加到文件。 */
export class JsonlMetricSink implements MetricSink {
  private readonly path: string;
  private readonly batchSize: number;
  private readonly lines: string[] = [];

  /** 指定输出路径和每批行数，默认积累 256 行。 */
  constructor(path: string, batchSize = 256) {
    if (!Number.isSafeInteger(batchSize) || batchSize < 1)
      throw new RangeError('Invalid batchSize');
    this.path = path;
    this.batchSize = batchSize;
  }

  /** 将计数增量按原名排入写入队列。 */
  increment(name: string, amount = 1): void {
    this.enqueue('increment', name, amount);
  }

  /** 保留单次观测值并排队，达到批量大小时触发写入。 */
  observe(name: string, value: number): void {
    this.enqueue('observe', name, value);
  }

  private enqueue(kind: 'increment' | 'observe', name: string, value: number): void {
    this.lines.push(JSON.stringify({ kind, name, value }));
    if (this.lines.length >= this.batchSize) this.flush();
  }

  /** 同步追加剩余行并清空队列，结束采样时可主动调用。 */
  flush(): void {
    if (!this.lines.length) return;
    appendFileSync(this.path, this.lines.join('\n') + '\n');
    this.lines.length = 0;
  }
}
