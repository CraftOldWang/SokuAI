// 链路五 · 等待 U60 检查点就绪，核对模型后依次运行整场评测、录像分析和教练报告。
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { output } from './v52-tapes.mjs';

const root = resolve(output, '../../..'),
  signal = join(output, 'u60-ready.json');
let receipt;
while (!receipt) {
  try {
    receipt = JSON.parse(await readFile(signal));
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    await delay(5000);
  }
}
// 就绪信号须对应第 60 次更新、预期模型路径和磁盘文件摘要。
assert.equal(receipt.update, 60);
const stem = 'output/ml-models/youmu_ppo_macro_v5_2_u60.json';
assert.equal(resolve(receipt.model), resolve(root, stem));
assert.equal(
  createHash('sha256')
    .update(await readFile(receipt.model))
    .digest('hex'),
  receipt.sha256,
);
const guard = join(output, 'io-guard.cjs');
async function run(file, ...args) {
  const proc = spawn(process.execPath, ['--require', guard, file, ...args], {
    cwd: root,
    stdio: 'inherit',
    windowsHide: true,
  });
  await new Promise((ok, fail) => {
    proc.once('error', fail);
    proc.once('exit', (code, sig) => (code === 0 ? ok() : fail(Error(file + ' ' + (sig ?? code)))));
  });
}
const flags = ['--candidate', 'u60', '--seeds', '1,2', '--suites', 'normal,style'];
await run('analysis/run-v5-2-matches.mjs', ...flags, '--workers', '8', '--model', stem);
await run('analysis/coach/v52-tapes.mjs', ...flags, '--workers', '4');
await run('analysis/coach/v52-report.mjs', ...flags, '--last-update', '60');
