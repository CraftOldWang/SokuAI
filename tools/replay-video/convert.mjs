// 链路 3｜将 .rep 转为 MP4：浏览器播放器负责回放和编码，ffmpeg 再转为 H.264、yuv420p 并复制音轨。
import { spawn } from 'node:child_process';
import { constants } from 'node:fs';
import { copyFile, mkdir, mkdtemp, readFile, readdir, rm, stat } from 'node:fs/promises';
import { basename, extname, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';

const project = fileURLToPath(new URL('../../', import.meta.url));
const usage =
  'Usage: node tools/replay-video/convert.mjs <file.rep|directory> [--out <dir>] [--seconds <n>] [--browser chrome|msedge]';

async function getReplays(path) {
  const info = await stat(path);
  if (!info.isDirectory()) {
    if (!info.isFile() || extname(path).toLowerCase() !== '.rep')
      throw new Error('Expected a .rep file or directory');
    return [path];
  }
  const entries = await readdir(path, { withFileTypes: true });
  return entries
    .filter((e) => e.isFile() && extname(e.name).toLowerCase() === '.rep')
    .map((e) => resolve(path, e.name))
    .sort();
}

function getAssetOrigin(server) {
  return new Promise((resolveOrigin, reject) => {
    const lines = createInterface({ input: server.stdout });
    const timeout = setTimeout(() => finish(new Error('Local asset server did not start')), 10000);
    function finish(error, origin) {
      clearTimeout(timeout);
      lines.close();
      if (error) reject(error);
      else resolveOrigin(origin);
    }
    server.once('error', (error) => finish(error));
    server.once('exit', (code) => finish(new Error('Local asset server exited with code ' + code)));
    lines.on('line', (line) => {
      const match = line.match(/^http:\/\/127\.0\.0\.1:\d+/);
      if (match) finish(null, match[0]);
    });
  });
}

async function renderReplay(browser, origin, source, raw, seconds) {
  const bytes = await readFile(source);
  const page = await browser.newPage({ viewport: { width: 900, height: 700 } });
  try {
    await page.route('**/*', (route) => {
      const url = route.request().url();
      if (url === origin + '/video-export') {
        return route.fulfill({
          contentType: 'text/html',
          body: '<!doctype html><meta charset="utf-8"><main style="width:800px"></main>',
        });
      }
      if (url === origin + '/video-export.rep') return route.fulfill({ body: bytes });
      // 播放器仍会导入旧桥接模块，回放导出只需保留入口以避开已移除的依赖。
      if (url === origin + '/local-ai/bridge.mjs') {
        return route.fulfill({
          contentType: 'text/javascript',
          body: 'export function createNeuralDriver() { throw new Error("Neural AI disabled during replay video export"); }\n',
        });
      }
      return url.startsWith(origin + '/') ? route.continue() : route.abort();
    });
    page.on('console', (message) => {
      if (message.text().startsWith('Encoding ')) console.log('  ' + message.text());
    });
    await page.goto(origin + '/video-export');
    const [download, info] = await Promise.all([
      page.waitForEvent('download', { timeout: 20 * 60 * 1000 }),
      page.evaluate(async (secondsLimit) => {
        const { mountViewer } = await import('/player/bundle.js');
        const viewer = await mountViewer(document.querySelector('main'), {
          mode: 'replay',
          replay: '/video-export.rep',
          autoplay: false,
          assetReport: false,
          rememberSettings: false,
          keyboard: 'off',
        });
        try {
          if (!viewer.canEncodeClipMp4())
            throw new Error('This browser does not support MP4 encoding');
          const frames = viewer.player?.transport?.frameCount;
          if (!(frames > 0)) throw new Error('Replay contains no playable frames');
          // 片段从第 0 帧开始；指定秒数时按每秒 60 帧换算，并限制在录像可播放范围内。
          const endFrame = secondsLimit ? Math.min(frames, secondsLimit * 60) : frames;
          let last = -1;
          const encoded = await viewer.encodeClipMp4(
            { startFrame: 0, endFrame },
            {
              onProgress(progress) {
                const percent = Math.floor(progress * 5) * 20;
                if (percent > last) {
                  console.log('Encoding ' + percent + '%');
                  last = percent;
                }
              },
            },
          );
          if (!encoded) throw new Error('Player did not return an MP4');
          const link = document.createElement('a');
          link.href = URL.createObjectURL(encoded.blob);
          link.download = 'replay.mp4';
          link.click();
          return {
            frames: encoded.frames,
            audio: encoded.audioCodec,
            audioNote: encoded.audioNote,
          };
        } finally {
          viewer.destroy();
        }
      }, seconds),
    ]);
    await download.saveAs(raw);
    if (!info.audio) console.warn('  Audio unavailable: ' + info.audioNote);
    return info.frames;
  } finally {
    await page.close();
  }
}

function transcode(raw, result) {
  return new Promise((done, fail) => {
    const ffmpeg = spawn(
      'ffmpeg',
      [
        '-hide_banner',
        '-v',
        'error',
        '-nostdin',
        '-i',
        raw,
        '-c:v',
        'libx264',
        '-preset',
        'fast',
        '-crf',
        '26',
        '-maxrate',
        '1500k',
        '-bufsize',
        '2500k',
        '-pix_fmt',
        'yuv420p',
        '-c:a',
        'copy',
        '-movflags',
        '+faststart',
        result,
      ],
      { windowsHide: true, stdio: 'inherit' },
    );
    ffmpeg.once('error', fail);
    ffmpeg.once('close', (code) =>
      code === 0 ? done() : fail(new Error('FFmpeg failed (exit ' + code + ')')),
    );
  });
}

async function main() {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      help: { type: 'boolean', short: 'h' },
      out: { type: 'string' },
      seconds: { type: 'string' },
      browser: { type: 'string', default: 'chrome' },
    },
  });
  if (values.help) {
    console.log(usage);
    return;
  }
  if (positionals.length !== 1) throw new Error(usage);
  const seconds = values.seconds === undefined ? null : Number(values.seconds);
  if (seconds !== null && (!Number.isSafeInteger(seconds) || seconds < 1)) {
    throw new Error('--seconds must be a positive integer');
  }
  if (!['chrome', 'msedge'].includes(values.browser))
    throw new Error('--browser must be chrome or msedge');
  const output = values.out ? resolve(values.out) : resolve(project, 'output/videos');
  const replays = await getReplays(resolve(positionals[0]));
  if (!replays.length) throw new Error('No .rep files found');
  const pending = [];
  for (const source of replays) {
    const suffix = seconds === null ? '' : '-' + seconds + 's';
    const target = resolve(output, basename(source, extname(source)) + suffix + '.mp4');
    if (await stat(target, { throwIfNoEntry: false })) console.log('Skip existing: ' + target);
    else pending.push({ source, target });
  }
  if (!pending.length) return;
  await mkdir(output, { recursive: true });

  const server = spawn('python', ['vendor/cleista-web/serve_local.py', '--port', '0'], {
    cwd: project,
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'ignore'],
  });
  let browser;
  try {
    const origin = await getAssetOrigin(server);
    browser = await chromium.launch({
      channel: values.browser,
      headless: true,
      args: ['--enable-unsafe-swiftshader', '--autoplay-policy=no-user-gesture-required'],
    });
    for (const { source, target } of pending) {
      const temp = await mkdtemp(resolve(output, '.replay-video-'));
      try {
        console.log('Converting ' + source);
        const raw = resolve(temp, 'browser.mp4');
        const result = resolve(temp, 'mobile.mp4');
        const frames = await renderReplay(browser, origin, source, raw, seconds);
        await transcode(raw, result);
        await copyFile(result, target, constants.COPYFILE_EXCL);
        console.log('Saved ' + target + ' (' + frames + ' frames)');
      } catch (error) {
        console.error('Failed ' + source + ': ' + error.message);
        process.exitCode = 1;
      } finally {
        await rm(temp, { recursive: true, force: true });
      }
    }
  } finally {
    await browser?.close();
    server.kill();
  }
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
