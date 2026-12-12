export * from './datasets/export-macro-dataset.ts';
import { main } from './datasets/export-macro-dataset.ts';
import { pathToFileURL } from 'node:url';
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await main(process.argv.slice(2));
