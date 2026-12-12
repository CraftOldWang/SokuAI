import fs from 'node:fs/promises';
import { syncBuiltinESMExports } from 'node:module';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

// 子进程仍执行真实的分区校验，只把固定清单的读取转向本次测试的临时目录。
const fixtures = process.env.TH123_TEST_PARTITION;
if (!fixtures) throw Error('Missing worker test partition');
const held = resolve(import.meta.dirname, '../../benchmarks/held-out');
const manifest = resolve(
  import.meta.dirname,
  '../../data/web-collect-rep/soku-top10-high/manifest.json',
);
const readFile = fs.readFile.bind(fs);
fs.readFile = (path, ...args) => {
  const filename = path instanceof URL ? fileURLToPath(path) : resolve(path);
  if (filename === manifest || dirname(filename) === held)
    return readFile(join(fixtures, basename(filename)), ...args);
  return readFile(path, ...args);
};
syncBuiltinESMExports();
