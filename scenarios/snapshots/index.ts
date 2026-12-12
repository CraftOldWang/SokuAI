/**
 * 【scenarios/ 场景层】汇集快照格式、来源核验、编解码和采样接口。
 * 开局采样器通过此入口使用内存池、文件池或跨线程共享池。
 */

export * from './types.ts';
export * from './validation.ts';
export * from './provenance.ts';
export * from './codec.ts';
export * from './pool.ts';
export * from './shared.ts';
