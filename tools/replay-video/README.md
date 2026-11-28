# 把非想天则回放转成 MP4

从 `th123_bot` 根目录运行。需要 Node.js 20+、Python、Chrome（或 Edge），以及带有 `libx264` 的 FFmpeg。确保 `python` 和 `ffmpeg` 可从终端运行。

首次安装浏览器控制依赖：

```powershell
npm ci --prefix tools/replay-video
```

转单个回放：

```powershell
node tools/replay-video/convert.mjs "output/replays/36_ppo_macro_v4_2_vs_remilia_macro_v1_final_bo3_deck20.rep"
```

批量转目录里直接包含的所有 `.rep`：

```powershell
node tools/replay-video/convert.mjs "output/replays"
```

视频默认输出到项目的 `output/videos`，保留回放的文件名。再次运行时跳过已有的同名 MP4。单份回放失败时，目录模式会继续处理其他文件，并在最后返回非零退出码。

`--out "目录"` 指定输出位置，`--browser msedge` 改用已安装的 Edge，`--seconds 10` 只导出开头 10 秒并给文件名加上 `-10s`。用 `--help` 查看参数。

脚本调用项目已有的本地网页播放器，生成适合手机播放的 H.264 MP4。运行时使用本地资源；视频画面和声音由网页播放器重放产生。
