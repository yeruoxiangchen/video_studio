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
  "fps": 30,
  "versions": 3
}
```

```bash
videostudio narrate --reel reel.json --media-root ./inputs --output-dir ./film
videostudio compose --timeline ./film/project/timeline.json --media-root ./inputs --output-dir ./recut
```

旁白最长 180 秒。`duration` 可指定 1 到 180 秒的目标时长，限录音时长的 0.5 到 2 倍。剪辑时按比例调整旁白速度。短配乐只播到结尾，超长配乐会截断。CLI 可指定 `font` 的相对路径。已有 3D 预渲染画面可在 `pictures` 中提供，另加 `"graphics": {"slide.mp4": ["models/phone.glb"]}` 记录来源。模型文件和预渲染画面都需要放在素材目录中。

## 看片和选片

默认最多剪三版。网页可选方案数量，命令行在 `reel.json` 指定 `versions`。填 1 直接合成并审片，填 2 或 3 时还会渲染不同方案的预览。相同时间线自动去重，素材限制下可能只有一版。

| 剪法 | 画面决策 |
| --- | --- |
| 原始分镜 `original` | 按旁白词序和创作要求选镜头、安排标题和音效。 |
| 连贯剪辑 `flow` | 对比前后动作、主体位置、亮度及叙事关系，保留多条候选路径。画幅不合时优先完整展示主体。横片转竖屏时可用同帧的暗色模糊背景保留画面两侧。 |
| 重音剪辑 `accent` | 从实际混音的频谱变化找起音，在较长的段落内插入相关角度，尽量保留后面会用到的素材。起音也可能来自说话或环境声。 |

同一组方案共享整条混音、标题文案和旁白时长。系统逐帧扫描短边随比例缩放的 10 fps 预览，计算黑帧、长时间静止、切换次数和源时间重复占比。重复占比用重复剪入的源时间除以所有取用的源时间。每对方案取开头、差别集中的中段和结尾，合计最多 15 秒。时长在 15 秒以内的片子全看。模型同时收到叙事顺序、相应的旁白及起音时间。两版交换位置再看一次，只有在节奏、构图或叙事上两次偏向同一版的维度才计票。先排除明显增加黑帧、静止或重复的方案。用户要求按时间顺序时，优先保留入点倒退次数最少的方案。最后看有效净票。并列时可针对漏剪的动作再看一次，仍然持平才看技术风险。风险分用于同一批次内部比较。

单条原片按发生顺序拍摄时，可以写「按时间顺序演示操作步骤」。系统按完整句子安排较长的讲解，对素材入点倒退的剪法降低优先级。多个已选片段与旁白的时间差接近时，系统还会估计两条时间轴的偏移，从已经看过的邻近镜头里补找遗漏步骤。至少要有四个不同的片段支持这个估计，且支持数不低于已选片段数的一半。已剪过的源片可能本身有倒叙。

### 检查跨镜头的叙事

多版剪辑中，目标时长至少 24 秒、有至少四段带画面的台词和两个候选素材时，模型会通读旁白，标出最多 12 个引入、行动和结果节点。每个节点都要引用对应原话，画面池里没有合适素材时允许留空。准备剪辑时会尽量为后面的结果保留镜头。插镜也检查这一条件。已在前面出现过的主体可以再次出场。

如果要求按单条原片的发生顺序剪辑，系统会对比分镜和备选方案的首选素材。只考虑只用了一次且两次意见一致的素材，按入点计算最长递增子序列。当所有最长序列共有至少三个位置时，才用这些位置限制邻近动作的候选区间。区间内仍有模型直接识别出的动作时，保留这些候选。只有全部落在区间外时，才用该位置上两次意见一致的画面补位。明确要求倒叙时跳过这个限制。

`comparison.json` 里的 `arc` 记录节点，`story_seconds` 记录对应台词期间预计出现这些画面的秒数，包含段内插镜。它们用于安排复看。平票时每对入围方案最多挑一处可能漏掉的动作，优先看原先没看全的段落。系统按同一时间范围截取真实预览，交换位置看两遍。只有两次都看到一边直接展示动作、另一边缺失时才形成局部意见。局部和全局叙事意见相反时抵消，相同时仍只算一票。`matches[].rewatch` 记录时间、两次意见与理由。网页结果会显示节点数和复看组数。

如果视频识别出了文字，系统还会检查连续采样帧里稳定出现的亮色笔画。原片下方有字时，普通下标题会移到上方，反之亦然。主画面和插镜共用一个标题位置。上下都有字或检测不清时保留原布局，深色字幕和短暂闪过的字仍可能被遮挡。最终位置见 `timeline.json`。

## 看懂工程

- `reel.json` 记录要求与输入文件名。网页上传会给文件增加顺序编号。复剪时按此清单准备本机素材。工程 ZIP 不含原素材。
- `evidence.json` 记录词时间、画面描述、运动和焦点估计。对 12 秒及以上的普通视频做低分辨率全片切分。使用 FFmpeg 场景变化分数和 OpenCV 颜色直方图复核低对比度切点，候选跨镜头时取最长连续段。按时间段、清晰度和可用时长筛选。重复机位占初选结果四分之一以上时，比较各段多帧缩略图，把部分重复机位换成差异较大的镜头。每个项目最多观察 40 个候选，每个长视频最多 36 个。短视频主要观察开头 5 秒。素材编号对应候选，多个编号可以指向同一路径的不同入点。
- `draft.json` 是首次规划结果。遇到连续碎切或长段无旁白时会按完整语义和停顿重新分段。`bridges` 标记无旁白过场的帧位置，期间不显示上一句标题。若过场反复使用有旁白的镜头，系统会结合前后台词从同一原片另选没用过的相关画面。`inserts` 记录段内插镜。`source_frames` 记录相对候选入点的偏移。
- `comparison.json` 和 `variants/` 在请求多版时生成，含双向评审原始意见、取样窗口、选择理由、候选视频、分镜、时间线和起音位置。去重后只剩一版时仍保留预览和叙事记录，不进行成对投票。预览长边最多 576 像素，每秒 10 帧。用 `videostudio compose` 指定任意一版的 `*-timeline.json` 可重渲染。
- `initial.json` 是选中的分镜，`story.json` 是经审片后的最终分镜。审片按四段一组连续播放整部成片，每组最多取 15 秒，超长组等比例快放。每组可报告一个明显错配、遮挡或裁切问题。另查中英标题明确提及的黑白背景。
- `review.json` 记录局部试剪和采纳情况。当原始分镜和备选素材评估都选中同一主体，成片却替换了它，系统会用实际旁白复核，优先试剪最可能丢失主体的一处。检查旁白与画面是否匹配时，模型先分别描述两边的画面。只有一边直接展示所说的主体或动作，另一边只与主题相关或无关时才计票。通常最多试改两处。两次换位对比均选新版才允许修改。明确指定背景时还检查照片边缘像素。保留旁白切点、文案和音轨。
- 换镜后如果相邻两段用到同一个视频片段，尝试接着原动作往下播。无法连到相差一帧以内时跳过这次换镜。若下一镜的入点要变，会一起渲染，另取变化的部分双向检查。两次都显示下一镜偏离原意时撤销这次改动。试剪记录中的 `continuation` 和 `neighbour_votes` 分别对应跟着移动的镜头编号和复看意见。
- 单条长视频多版审片时，如果审片意见点出一个明确的标题，目录里又缺少对应主体，系统会回查首轮漏看的片段。最多快看 36 个一秒片段，在原片上独立复看其中最多 3 段。详细观察仍受每条原片 36 段的上限约束。找到合适画面后可额外试改一处，记录在 `review.json` 的 `source_recall` 中。模型可能认错相近物种或漏掉很小的主体。
- `timeline.json` 记录所有图层、文字和混音参数，可交给 Code Agent 继续修改。`titles.srt` 导出屏幕主标题，旁白识别结果在证据文件中。`edl.json` 在工程文件夹上一级，时间单位为秒。

## 服务和测试

`POST /api/v1/narrated-reels` 接收 multipart 表单。必填项为 `brief`、`voice` 和可重复的 `pictures`，选填项为 `music`、可重复的 `sounds`、`duration`、`vertical`、`fps` 和 `versions`。返回 HTTP 202 和任务 ID。通过 `GET /api/v1/jobs/{id}` 读取进度。完成后，`result` 提供 `output_url`、`download_url` 和 `project_url`。`requested_versions` 表示请求的方案数，`edit_count` 表示实际方案数，`selected_edit` 表示选中的剪法。签名链接最长一小时，任务四小时内可刷新链接。输入和成片使用临时存储，沿用渲染队列和现有清理流程。

外部集成测试通过 `VIDEOSTUDIO_REEL_TEST_MEDIA` 指向含 `voice.wav` 和 `product.jpg` 的目录。浏览器测试 `e2e/narrated.spec.ts` 从 `VIDEOSTUDIO_REEL_E2E` 读取旁白、音乐、音效和四份画面。使用一段 8.6 秒的英语旁白及 `voice.wav`、`music.wav`、`click.wav`、`phone_slide.mp4`、`bills.png`、`calendar_2026.jpg`、`photo_wall_scroll.jpg` 这七个文件名。测试环境的对象存储地址需要符合网页的媒体加载策略。

## 比较画面编排

固定分镜、标题、切点和声音，让两个渲染器分别出片。使用同一份时间线检查各镜头中点能否读到目标标题。需要安装 Tesseract 和相应语言包。

```bash
python scripts/score_reel.py film/project/timeline.json film/final.mp4 --lang eng
python scripts/score_reel.py film/project/timeline.json other/final.mp4 --lang eng
```

`raw_matches` 为原帧命中数。`matched` 还包含在两种统一亮度阈值下读出的标题。每条记录包含帧号、预期文字、识别文字和命中方式。对两版使用同一标准，保留金额符号与词序。只反映这个时间点的机器识别情况。镜头连贯、产品遮挡、创意和表达效果需要另行看片。

## 真实长片回放

将 NPS 的[水系](https://www.nps.gov/media/video/view.htm?id=D516D722-2D52-463D-AEBF-2E325F86ACBA)、[野牛](https://www.nps.gov/media/video/view.htm?id=7F12BC3D-6C5F-4E09-978D-8AFFDE32B382)、[间歇泉](https://www.nps.gov/media/video/view.htm?id=B97155C8-7827-4F11-BD39-64C673D63C16)和[北部生态](https://www.nps.gov/media/video/view.htm?id=17806168-1DD8-B71B-0BE946127DB84B95)四部原片分别存为 `water.mp4`、`bison.mp4`、`geysers.mp4`、`range.mp4`。这四部素材署名 NPS / Steven M. Bumgardner。另将 [NPS / LIHO 的烹饪实拍](https://www.nps.gov/media/video/view.htm?id=0f31ebf0-5fc7-4f7e-a8d1-302244fbd7dc)存为 `cooking.mp4`。各页要求向对应公园或项目核对权属。请只使用已获许可的素材。

`scripts/documentary_reels.json` 固定创作要求、画幅、原声截取区间。画面从完整原片选取，原声包含现场声和音乐。该组任务考查剪辑、配画与审片。可进入盲选模式，隐藏方案名称和机器结论，随机排列三条等规格预览。观众选完再揭晓结果，可在关页前导出本地记录。

```bash
python scripts/benchmark_reel_sequences.py "$RUN" --sources "$MEDIA" --render --report
python scripts/benchmark_reel_sequences.py "$RUN" --report
```

首次运行使用新的输出目录。第二条命令只从已经完成的任务重建报告。打开 `index.html`，用键盘 1 至 4 同步切换交付版与备选版。采纳局部修改后可点「修改前」「修改后」回看同一时刻。`results.json` 提供每版最长镜头、短于一秒的镜头数、源时间重复、投票和返修记录。保留各影片的同名子目录和其中的 `delivery` 即可离线回放。

可加 `--case cooking` 单独回放烹饪教程，或重复该选项指定多部片子。十个步骤来自原片画面和字幕的时间标注。标注只用于成片评分，模型输入不含答案。按变速与剪入点计算每个动作在画面轨的使用时长和对应台词期间出现的时长，分别存入 `step_coverage` 的 `shown` 和 `aligned`。重合满 0.5 秒计为对齐。回放页点击步骤即可跳到对应旁白。这个指标会漏掉其他角度拍到的相同动作。

### 另配旁白的独立评测

`scripts/revoiced_reels.json` 给出了四条完整原片的链接、署名、逐句解说和 35 个标注区间。三段 DVIDS 影片为[折旗演示](https://www.dvidshub.net/video/755390/properly-fold-us-flag)、[风筝课堂](https://www.dvidshub.net/video/837813/camp-zama-community-members-make-kites-with-sagamihara-giant-kite-preservation-association)和[从旧食谱到餐盘](https://www.dvidshub.net/video/779466/history-galley-roast-chicken)，来源页标注 Public Domain。[手工意面](https://commons.wikimedia.org/wiki/File:Cooking_with_Laura_Homemade_Pasta.webm)由 Northampton Community Television 制作，按 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 使用。保留完整时间轴，将原片存为 `$MEDIA/{flag,kite,pasta,chicken}.mp4`。WebM 可用 FFmpeg 转成 H.264 和 AAC。每个案例单独准备同采样格式的 PCM WAV，每句一个文件，如 `$MEDIA/flag/1.wav` 到 `$MEDIA/flag/7.wav`。本次采用 Piper 的 `en_US-lessac-medium`，合成时长系数 1.07，脚本按采样数还原语音时间，句间插入半秒停顿。可用下列代码在装有 Piper 的环境生成语音，`PIPER_MODEL` 指向本地 ONNX 文件。

```bash
python - <<'PY'
import json, os, wave
from pathlib import Path
from piper import PiperVoice, SynthesisConfig
voice = PiperVoice.load(os.environ["PIPER_MODEL"])
for film in json.loads(Path("scripts/revoiced_reels.json").read_text()):
    directory = Path(os.environ["MEDIA"]) / film["id"]
    directory.mkdir(parents=True)
    for n, step in enumerate(film["steps"], 1):
        with wave.open(str(directory / f"{n}.wav"), "wb") as out:
            out.setparams((1, 2, voice.config.sample_rate, 0, "NONE", "NONE"))
            for chunk in voice.synthesize(step["line"], SynthesisConfig(length_scale=1.07)):
                out.writeframes(chunk.audio_int16_bytes)
PY
python scripts/benchmark_reel_sequences.py "$RUN" --suite revoiced --sources "$MEDIA" --render --report
```

折旗、风筝和意面三个案例用于迭代。第四个案例 `chicken` 在剪辑逻辑确定后首次执行，尝试从大量同机位讲述中找出旧照片、纸质食谱和操作步骤。首次计分时发现后四段参考时码换算错误，已回看原片并订正。清单保留了原区间 `source_before_review`，默认按 `source` 计分。该片的 4/8 是原始错误标注下的分数，6/8 是同一条成片事后复核的结果。比较时应单列该片，不能把标注修正记作剪辑提升。

叙事规划只读画面、声音和创作要求。人工区间和逐句时间只在回放报告里使用。`alignment` 把最终结果分为四类。素材观察窗口没覆盖、覆盖后没选、选了但与解说重合不足半秒，以及对齐成功。`best` 指整条备选时间线中对齐最多的一版，`selected` 指入选版，`final` 计入返修。这个指标会漏掉未列出的同类镜头，也不衡量画面美感。

运行网页端到端测试时，将 `VIDEOSTUDIO_REVOICED_E2E` 设为准备好的 `$RUN/flag/inputs` 绝对路径。`apps/web/e2e/narrated.spec.ts` 中的长旁白用例会上传源片和新旁白，刷新后核对成片、网页中的叙事节点数和下载的工程记录。

### 收集盲选

点击「进入盲选」，顺序随机，投票后才显示机器结果、步骤得分和复看点。每人保留一份导出的 JSON 文件。候选内容有变化时，旧票会被拒绝。将回放目录中的 `results.json` 和观众导出的文件传给统计脚本。

```bash
python scripts/benchmark_reel_votes.py "$RUN/results.json" votes/*.json
```

`decisions` 是明确偏好的次数，`agreements` 是其中与机器选择相同的次数，`ties` 单列。每人可以只评部分影片。记录不含个人身份，统计前需自行排除同一人重复导出的文件。
