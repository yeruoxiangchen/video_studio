# VideoStudio 旁白成片

首页点「旁白成片」，上传一段旁白、1 至 32 份图片或视频、可选的背景音乐和最多 16 个音效。写下创作要求，把必须保留的品牌拼写和金额放在引号里。需固定片尾时，在要求里单独写一句「结尾显示“春山”。」可附上核对过的旁白全文，减少同音字误识别。可选竖屏或横屏，默认跟随录音时长。在同一标签页刷新后重新打开窗口，可以看到进度、播放成片、下载 MP4 和工程 ZIP。

这条路径适合已有素材的解说片、产品片和图文短片。沿用[编程剪辑的环境和 Compose 启动方法](code-agent.md)，需要文本模型、视频理解、带时间戳的 ASR、FFmpeg 和 Remotion。只有本地素材时可关闭素材库检索。原有 Shotcut MCP 编程剪辑入口继续可用。

## 命令行

存为 `reel.json`，素材路径相对于 `--media-root`。输出目录需为新路径。

```json
{
  "brief": "中文产品介绍。先看全景，讲到材质时切特写，结尾保留“春山”。",
  "voice": "read.wav",
  "pictures": ["wide.mp4", "detail.jpg", "package.png"],
  "music": "bed.wav",
  "sounds": ["click.wav"],
  "width": 1080,
  "height": 1920,
  "fps": 30
}
```

```bash
videostudio narrate --reel reel.json --media-root ./inputs --output-dir ./film
videostudio compose --timeline ./film/project/timeline.json --media-root ./inputs --output-dir ./recut
```

旁白最长 180 秒。`duration` 可指定 1 到 180 秒的目标时长，限录音时长的 0.5 到 2 倍。剪辑时按比例调整旁白速度。短配乐只播到结尾，超长配乐会截断。CLI 可指定 `font` 的相对路径。已有 3D 预渲染画面可在 `pictures` 中提供，另加 `"graphics": {"slide.mp4": ["models/phone.glb"]}` 记录来源。模型文件和预渲染画面都需要放在素材目录中。

## 看懂工程

- `reel.json` 记录要求与输入文件名。网页上传会给文件增加顺序编号。复剪时按此清单准备本机素材，ZIP 中只有工程文件和 EDL。
- `evidence.json` 记录旁白时间戳、每份画面的描述和嵌入文字。长视频只观察开头最多 5 秒，重要事件在后半段时，先提供对应片段。
- `draft.json` 是分段规划结果。中文优先沿完整句末分段。`initial.json` 是全片校对和停留时间调整后的初剪。`story.json` 是审片后的分镜。镜头、素材及词序从 1 开始，素材 0 代表纯文字卡。重复使用一个视频时，优先从已观察范围里续接未用片段，素材不够时允许重叠。非零入点保存在 `source_frames` 中。标题停留不足 0.8 秒时，优先向前寻找可用的旁白词边界。
- `review.json` 记录切点、问题、候选镜头和两次比较。每镜抽取中间一帧，每四镜挑一个明显问题，另查中英标题明确提及的黑白背景。最多试剪两处，把原版与候选颠倒顺序各看一次。两次都选候选才允许修改。明确指定背景时还要检查照片边缘像素。只允许换现有素材或调整构图，保留切点、文案和音轨。
- `timeline.json` 记录所有图层、文字和混音参数，可交给 Code Agent 继续修改。`titles.srt` 导出屏幕主标题，旁白识别结果在证据文件中。`edl.json` 在工程文件夹上一级，时间单位为秒。

## 服务和测试

`POST /api/v1/narrated-reels` 接收 multipart 表单。必填项为 `brief`、`voice` 和可重复的 `pictures`，选填项为 `music`、可重复的 `sounds`、`duration`、`vertical` 和 `fps`。返回 HTTP 202 和任务 ID。通过 `GET /api/v1/jobs/{id}` 读取进度。完成后，`result` 提供 `output_url`、`download_url` 和 `project_url`。签名链接最长一小时，任务四小时内可刷新链接。输入和成片使用临时存储，沿用渲染队列和现有清理流程。

外部集成测试通过 `VIDEOSTUDIO_REEL_TEST_MEDIA` 指向含 `voice.wav` 和 `product.jpg` 的目录。浏览器测试 `e2e/narrated.spec.ts` 从 `VIDEOSTUDIO_REEL_E2E` 读取旁白、音乐、音效和四份画面。使用一段 8.6 秒的英语旁白及 `voice.wav`、`music.wav`、`click.wav`、`phone_slide.mp4`、`bills.png`、`calendar_2026.jpg`、`photo_wall_scroll.jpg` 这七个文件名。测试环境的对象存储地址需要符合网页的媒体加载策略。

## 比较画面编排

固定分镜、标题、切点和声音，让两个渲染器分别出片。使用同一份时间线检查各镜头中点能否读到目标标题。需要安装 Tesseract 和相应语言包。

```bash
python scripts/score_reel.py film/project/timeline.json film/final.mp4 --lang eng
python scripts/score_reel.py film/project/timeline.json other/final.mp4 --lang eng
```

`raw_matches` 为原帧命中数。`matched` 还包含在两种统一亮度阈值下读出的标题。每条记录包含帧号、预期文字、识别文字和命中方式。对两版使用同一标准，保留金额符号与词序。只反映这个时间点的机器识别情况。镜头连贯、产品遮挡、创意和表达效果需要另行看片。
