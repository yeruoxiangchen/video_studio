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

旁白最长 3600 秒。`duration` 可指定 1 到 3600 秒的目标时长，限录音时长的 0.5 到 2 倍。剪辑时按比例调整旁白速度。短配乐只播到结尾，超长配乐会截断。CLI 可指定 `font` 的相对路径。已有 3D 预渲染画面可在 `pictures` 中提供，另加 `"graphics": {"slide.mp4": ["models/phone.glb"]}` 记录来源。模型文件和预渲染画面都需要放在素材目录中。

## 超过 3 分钟的创作

录音或目标时长超过 180 秒时，网页和命令行自动使用长片流程。录音和目标时长上限都是 60 分钟。网页默认一次上传的所有文件合计最多 250 MiB，原素材较大时可用本地命令。网页项目保留 4 小时，处理时间随分辨率、镜头数和模型速度变化。

1. 在停顿附近切分转写用的副本，每次识别最多 95 秒的音频。把词时间映射回原录音，按停顿和句尾切出约 8 秒的镜头。静音过场占用时间，整片使用连续混音。
2. 按 30 秒窗口扫描视频，按约 10 秒的小段提取画面证据。每轮规划最多 5 段旁白并带上前后文。语义匹配、连贯性、备选角度最多形成三套分镜。按素材匹配、顺序、重复和画质打分，去重后只渲染选中的初剪。选择记录见 `project/long-plan.json`。
3. 分层审片器检查实际初剪，再逐镜核对画面与台词。切换来源时结合前后旁白核实主角和动作。出现错配就补看未采用的原片片段。首尾还会检查片头、片尾附近的有效画面。对要求顺序播放的单条视频，若旁白与原声连续匹配，则核实六个子段的音频相关性，按检测到的原声起点成组校准入点。
4. 局部换镜时遮住新增标题，交换新旧画面的位置各看一次。两次都选新版才直接通过。如果一次平票、另一次选新版，只有旧画面被判无关且新版独立复核直接匹配时才接受。标题另按旁白核对。只重渲染受影响镜头，沿用原混音，合成后复看改动并更新整片审片记录。复审新增确认问题或无关画面的有声段数增加时，回退至初剪。
5. `review.json` 记录初剪和复审的逐镜判断、修改尝试、投票、回退与采纳情况。`changed_shots` 按镜头去重，`unmatched_speech` 列出仍判无关的有声段编号。一个镜头可以同时换画面和改标题。静音段继续检查画面质量和连续性。

长片的 `timeline.json` 标记 `renderer` 为 `shots`。`videostudio compose` 可按原帧率复剪，使用 FFmpeg 渲染全画幅镜头，每镜支持一个从首帧开始的静态标题。工程还包含 `edl.json`、`titles.srt`、`critic-before.json` 和 `critic.json`。多版预览、动画图层和 `comparison.json` 适用于下节的短片流程。

## 3 分钟以内的看片和选片

默认最多剪三版。网页可选方案数量，命令行在 `reel.json` 指定 `versions`。填 1 直接合成并审片，填 2 或 3 时还会渲染不同方案的预览。相同时间线自动去重，素材限制下可能只有一版。

| 剪法 | 画面决策 |
| --- | --- |
| 原始分镜 `original` | 按旁白词序和创作要求选镜头、安排标题和音效。 |
| 连贯剪辑 `flow` | 对比前后动作、主体位置、亮度及叙事关系，保留多条候选路径。画幅不合时优先完整展示主体。横片转竖屏时可用同帧的暗色模糊背景保留画面两侧。 |
| 重音剪辑 `accent` | 从实际混音的频谱变化找起音，在较长的段落内插入相关角度，尽量保留后面会用到的素材。起音也可能来自说话或环境声。 |

同一组方案共享整条混音、标题文案和旁白时长。系统逐帧扫描短边随比例缩放的 10 fps 预览，计算黑帧、长时间静止、切换次数和源时间重复占比。重复占比用重复剪入的源时间除以所有取用的源时间。每对方案取开头、差别集中的中段和结尾，合计最多 15 秒。时长在 15 秒以内的片子全看。模型同时收到叙事顺序、相应的旁白及起音时间。两版交换位置再看一次，只有在节奏、构图或叙事上两次偏向同一版的维度才计票。先排除明显增加黑帧、静止或重复的方案。用户要求按时间顺序时，优先保留入点倒退次数最少的方案。最后看有效净票。并列时可针对漏剪的动作再看一次，仍然持平才看技术风险。风险分用于同一批次内部比较。

单条原片按发生顺序拍摄时，可以写「按时间顺序演示操作步骤」。系统按完整句子安排较长的讲解，对素材入点倒退的剪法降低优先级。多个已选片段与旁白的时间差接近时，系统还会估计两条时间轴的偏移，从已经看过的邻近镜头里补找遗漏步骤。至少要有四个不同的片段支持这个估计，且支持数不低于已选片段数的一半。已剪过的源片可能本身有倒叙。

### 检查跨镜头的叙事

多版项目在调整节奏后会核对短标题。片长至少 24 秒、有至少四段画面和台词时，检查标题里的词是否仅出现在相隔较远的解说中。模型可以从当前台词原文摘出一个短语。系统再核对出处、用户指定的文案和中英文。过场、纯标题卡和明确的背景要求受保护。所有候选使用同一套标题。修改前后的文字保存在 `variants/headlines.json` 中。中英文以外的分词、转写错误、创意比喻和同音词可能影响判断。

多版剪辑中，目标时长至少 24 秒、有至少四段带画面的台词和两个候选素材时，模型会通读旁白，标出最多 12 个引入、行动和结果节点。每个节点都要引用对应原话，画面池里没有合适素材时允许留空。准备剪辑时会尽量为后面的结果保留镜头。插镜也检查这一条件。已在前面出现过的主体可以再次出场。

如果要求按单条原片的发生顺序剪辑，系统会对比分镜和备选方案的首选素材。只考虑只用了一次且两次意见一致的素材，按入点计算最长递增子序列。当所有最长序列共有至少三个位置时，才用这些位置限制邻近动作的候选区间。区间内仍有模型直接识别出的动作时，保留这些候选。只有全部落在区间外时，才用该位置上两次意见一致的画面补位。明确要求倒叙时跳过这个限制。

`comparison.json` 的 `arc` 和 `story_seconds` 用来定位值得复看的时间段。平票时优先复看可能遗漏的动作。插镜可能提前切走主体时，只看两个方案分歧的那几秒。系统交换画面位置复看两次，记录于 `matches[].rewatch`。全片意见和局部意见相反时抵消，相同也只计一票。

如果切点不同且两轮评审对节奏有一致偏好，系统会再取一段至多 5.6 秒的连续画面，优先选第一次没看全的切点。复核只给创作要求、该段台词和声音起点。两个摆放顺序都支持同一剪法，才保留这张节奏票。`cut_check` 保存两次意见，`prior_selection` 保存复核前的选择。

如果视频识别出了文字，系统还会检查连续采样帧里稳定出现的亮色笔画。原片下方有字时，普通下标题会移到上方，反之亦然。主画面和插镜共用一个标题位置。上下都有字或检测不清时保留原布局，深色字幕和短暂闪过的字仍可能被遮挡。最终位置见 `timeline.json`。

## 长片分层审片

对已剪好的本地视频，运行 `review`。沿用旁白成片的视觉模型配置，依赖 FFmpeg 和可访问的 `/v1/analyze`。SRT 可省略。先将 `WORK` 指向本地工作目录。每个项目使用独立的记忆目录，返修时沿用同一目录和创作要求。

```bash
MEMORY="$WORK/review-demo"
GOAL='按时间顺序展示制作过程，避免重复使用同一段画面'
videostudio review --video cut.mp4 --memory "$MEMORY" --brief "$GOAL" --srt cut.srt
videostudio review --video revision.mp4 --memory "$MEMORY" --brief "$GOAL" --srt cut.srt
videostudio review-serve --video revision.mp4 --memory "$MEMORY"
```

| 层级 | 每次送给视觉模型的内容 |
| --- | --- |
| 镜头与片段 | 每 30 秒一段。按每秒 2 帧分析切点和运动，优先保留首尾、明显切点和采样空白较大的位置。最多取 12 帧，带上本段字幕、切点和音量统计。 |
| 章节 | 每 10 段合为约 5 分钟。每段带一张代表帧和简短记录。 |
| 全片 | 继续每 10 个子节点合成一次，直到只剩一个总结。 |
| 定点回看 | 比较跨段的重复动作，检查片中黑屏，或按模型提出的时间和关键词找回原画面。每轮最多 4 处，额外线索保留在 `pending`。 |

分层审片对每次请求限制为 12 张画面和 6,000 个提示词字符。两段对照时每张画面上下排列。字符数不含模型模板和 JSON Schema。目标文本只取前 1,100 个字符，单段字幕最多取 900 个字符。总调用次数仍随片长增长。片中人物说了什么依赖输入字幕或旁白转录。采样可能遗漏很短的错误。黑屏和重复区间按半秒网格估计，正式改剪前可回到原片核对。

命令行输出概要和统计。`memory.json` 保存当前时间轴，`nodes/` 按内容保存已完成的模型结果。替换文件后重新扫描媒体包、抽样画面和声音，结合本段字幕、创作目标和模型标识复用节点。局部改动通常只重看本段、受影响的上层总结和相关回看。全片重新编码或插入一段导致后续时间移动，可能触发更多重算。原文件、要求和字幕都没变时可直接读取上次记录。目录包含字幕和审片文字，按项目管理或删除。

- `scenes` 和 `parents` 是初看记录，保留各级可能需要核对的疑点。
- `findings` 保存原画面复核结果。`windows` 是回看范围，`observed` 是检测到的原片区间，均为全片绝对秒数。以复核结果为准。模型给出确认、刻意安排、待确认或排除四种判断。
- `stats` 记录本次模型调用、复用节点数、单次画面和提示字符峰值。缓存复用的节点不计入新请求。
- `review-serve` 通过 stdio 提供只读 MCP，绑定指定视频。文件改变后需要更新记忆并重启服务。工具参数只接受查询词、时间和分页信息。

| MCP 工具 | 用法 |
| --- | --- |
| `get_review_timeline` | `level=0` 看分段，`level=1` 看章节。使用 `offset` 翻页，单页最多 8 条。 |
| `search_memory` | 在片段摘要和字幕中按关键词查找，最多 5 个结果。 |
| `get_video_clip` | 传 `center` 和 `seconds`。返回按时间排列的 12 格采样图，最长回看 12 秒。 |
| `compare_clips` | 传两个中心时刻 `first`、`second` 和 `seconds`。每格上方是第一处，下方是第二处。 |

Code Agent 预览超过 30 秒时使用分层审片，已确认的缺陷会带着时间段进入原有的改稿循环。旁白成片会把全片线索交给逐组审片，再按现有试剪和对照规则决定是否采纳。返修后重新检查入选成片。两条流程在进程内复用同一套回看函数，网页项目的记忆随临时工作目录清理。

## 看懂短片工程

- `critic.json` 记录交付版分段审片结果。若实际重新渲染了返修版，`critic-before.json` 保留初版结果。任务响应中的 `review_scenes`、`review_replays` 和 `review_flags` 分别统计分段、回看和仍需处理的线索。
- `reel.json` 记录要求与输入文件名。网页上传会给文件增加顺序编号。复剪时按此清单准备本机素材。工程 ZIP 不含原素材。
- `evidence.json` 记录词时间、画面描述、运动和焦点估计。对 12 秒及以上的普通视频做低分辨率全片切分。使用 FFmpeg 场景变化分数和 OpenCV 颜色直方图复核低对比度切点，候选跨镜头时取最长连续段。按时间段、清晰度和可用时长筛选。重复机位占初选结果四分之一以上时，比较各段多帧缩略图，把部分重复机位换成差异较大的镜头。每个项目最多保留 40 个候选，多版任务的首轮最多用 36 个，其余位置留给补搜。短视频主要观察开头 5 秒。素材编号对应候选，多个编号可以指向同一路径的不同入点。
- `draft.json` 是首次规划结果。遇到连续碎切或长段无旁白时会按完整语义和停顿重新分段。`bridges` 标记无旁白过场的帧位置，期间不显示上一句标题。若过场反复使用有旁白的镜头，系统会结合前后台词从同一原片另选没用过的相关画面。`inserts` 记录段内插镜。`source_frames` 记录相对候选入点的偏移。
- `comparison.json` 和 `variants/` 在请求多版时生成，含双向评审原始意见、取样窗口、选择理由、候选视频、分镜、时间线和起音位置。去重后只剩一版时仍保留预览和叙事记录，不进行成对投票。预览长边最多 576 像素，每秒 10 帧。用 `videostudio compose` 指定任意一版的 `*-timeline.json` 可重渲染。
- `initial.json` 是选中的分镜，`story.json` 是经审片后的最终分镜。审片按四段一组连续播放整部成片，每组最多取 15 秒，超长组等比例快放。每组可报告一个明显错配、遮挡或裁切问题。另查中英标题明确提及的黑白背景。
- `review.json` 同时记录试剪、否决和采纳。单镜头用 `trials`，连续两到三镜用 `passages`。裁切、遮挡和背景要求沿用单镜头复核。
- 换镜后如果相邻两段用到同一个视频片段，尝试接着原动作往下播。无法连到相差一帧以内时跳过这次换镜。若下一镜的入点要变，会一起渲染，另取变化的部分双向检查。两次都显示下一镜偏离原意时撤销这次改动。试剪记录中的 `continuation` 和 `neighbour_votes` 分别对应跟着移动的镜头编号和复看意见。
- 多版任务先逐句核对实际主画面和插镜，再从已有候选中找替代。缺少的动作会回查本次任务的原片。按顺序剪辑时先看相邻可靠入点之间的未观察区间，再缩短搜索词并扩大时间范围。每轮最多扫 12 个片段，每个任务最多 8 轮。命中后重新读取源文件，独立描述画面并核对主体。每次查询和核实结果在 `recovery.searches` 中，`confirmed` 是候选编号，采纳状态见试剪记录。
- 连续错配和明确要求顺序时的局部倒序会触发整段试剪，每次任务最多两组。回查到更早或更晚的有效镜头时，系统也可以同时重选相邻画面。整段试剪保持标题、台词边界和混音，避免新增素材重叠和违反顺序要求。模型按两个摆放顺序看片，如果位置影响判断，改为逐镜独立描述，再用台词对照。两次都看见同一镜退步，整组撤回。已经评过的组不会被拆成单镜重试。
- `timeline.json` 记录所有图层、文字和混音参数，可交给 Code Agent 继续修改。`titles.srt` 导出屏幕主标题，旁白识别结果在证据文件中。`edl.json` 在工程文件夹上一级，时间单位为秒。

## 服务和测试

`POST /api/v1/narrated-reels` 接收 multipart 表单。必填项为 `brief`、`voice` 和可重复的 `pictures`，选填项为 `music`、可重复的 `sounds`、`duration`、`vertical`、`fps` 和 `versions`。返回 HTTP 202 和任务 ID。通过 `GET /api/v1/jobs/{id}` 读取进度。完成后，`result` 提供 `output_url`、`download_url` 和 `project_url`。`requested_versions` 表示请求的方案数，`edit_count` 表示实际方案数，`selected_edit` 表示选中的剪法。签名链接最长一小时，任务四小时内可刷新链接。输入和成片使用临时存储，沿用渲染队列和现有清理流程。

外部集成测试通过 `VIDEOSTUDIO_REEL_TEST_MEDIA` 指向含 `voice.wav` 和 `product.jpg` 的目录。浏览器测试 `e2e/narrated.spec.ts` 从 `VIDEOSTUDIO_REEL_E2E` 读取旁白、音乐、音效和四份画面。使用一段 8.6 秒的英语旁白及 `voice.wav`、`music.wav`、`click.wav`、`phone_slide.mp4`、`bills.png`、`calendar_2026.jpg`、`photo_wall_scroll.jpg` 这七个文件名。测试环境的对象存储地址需要符合网页的媒体加载策略。

### 复现跨段复用测试

`tests/integration/test_film_review.py` 使用真实视觉服务和 FFmpeg，并通过 stdio 调用四个审片工具。`VIDEOSTUDIO_REVIEW_PAIR` 指向内含 `mixed.mp4` 和 `fixed.mp4` 的文件夹。前者在后一个 30 秒窗口内插入一段来自前面的重复画面，后者恢复原片。测试还会改成要求有意重播的创作目标，检查编辑意图是否改变判断。

可以用 `scripts/revoiced_reels.json` 中的 `pasta` 原片复现。将 `PASTA` 指向该原片，`WORK` 指向新的测试目录。

```bash
mkdir -p "$WORK"
ffmpeg -v error -ss 168 -i "$PASTA" -t 90 -vf 'fps=12,scale=480:270' \
  -c:v libx264 -preset veryfast -g 12 -bf 0 -sc_threshold 0 -an "$WORK/video.mp4"
ffmpeg -v error -ss 168 -i "$PASTA" -t 90 -ac 1 -ar 16000 -c:a aac -vn "$WORK/audio.m4a"
printf 'file video.mp4\noutpoint 63\nfile video.mp4\ninpoint 14\noutpoint 26\nfile video.mp4\ninpoint 75\n' > "$WORK/cuts.txt"
ffmpeg -v error -f concat -auto_convert 0 -i "$WORK/cuts.txt" -i "$WORK/audio.m4a" -c copy "$WORK/mixed.mp4"
ffmpeg -v error -i "$WORK/video.mp4" -i "$WORK/audio.m4a" -c copy "$WORK/fixed.mp4"
VIDEOSTUDIO_REVIEW_PAIR="$WORK" python -m pytest -q tests/integration/test_film_review.py
```

### 一小时压力测试

2026-12-24 使用本地 Qwen3.5-9B 和单张 RTX 3090 审片。把已有测试集中的 10 段实拍素材拼成 60 分钟视频，统一为 480×270、12 fps。将 03:02–03:14 的画面复制到 45:02–45:14，两版音轨保持一致。修复版只还原这一处，保留其他位置的编码数据。这个对照测量已知重复的定位、请求规模和缓存失效范围。

| 版本 | 片段调用 | 上层调用 | 回看调用 | 复用节点 | 审片耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首次 | 120 | 15 | 4 | 0 | 478.28 秒 |
| 还原 12 秒画面 | 1 | 3 | 0 | 134 | 42.59 秒 |
| 原样再次提交 | 0 | 0 | 0 | 138 | 小于 0.01 秒 |

首次定位到两段完整的 12 秒画面，修复后该组命中消失。两版间仅第 91 段的内容指纹变化。上层依次有 12、2、1 个节点，返修后每层更新 1 个。服务端记录的 143 次模型调用中，单次输入峰值为 2,368 个 token，单次最多 12 张画面。测试耗时包含本地扫描，不含模型启动、素材准备和剪辑渲染时间。

另用 90 秒食谱片和 103 秒跨段黑屏样片切换创作目标。重复片段在明确禁止重复时判为问题，在要求回顾时保留。28.5 秒开始的黑场在要求连续教学时判为问题，在要求黑场转场时保留。样本数量有限，尚未测量跨片种的误报率和整体审美偏好。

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

### 评审配置

启用 `CAMCAT_VIDEOSTUDIO_REEL_RERANK=true` 后，复用现有 `CAMCAT_RERANKER_BASE_URL` 和鉴权配置。执行端需要可用的 Qwen3-VL-Reranker-8B 接口。每个候选从同一小段顺序抽取三帧，合成一张图，按旁白评估相关性。提交给重排模型前按时间线遮住新增标题所在区域，避免把标题当成主体证据。原片自带的文字不在这层遮罩内。只传内联图像，补搜与复核均无需入库。默认关闭时仍可运行双向审片、补搜和连续返修。

- 对已核实且长度至少 2.5 秒的补搜结果，另取 10 个时点评估主体可见性。只有开头或结尾连续低分才尝试缩短取材区间，保留动作中段。调整后重新观察并交给正常试剪。可从 `recovery.searches[].visibility` 和 `trimmed` 查阅采样分数与实际区间。
- 按时间顺序剪辑时，最后一镜可能只拍到动作准备。系统会检查同一连续镜头紧接着的未观察区间。如果两段被真实切点隔开、间距超过 0.55 秒或者后段太短，就保留原提议。后段按台词评分提升至少 0.2，且重新观察能证明动作已经完成，才交给后续试剪。记录在 `recovery.searches[].follow_up`。如果试剪的两种摆放顺序没分出胜负，系统还会遮住标题，分别看两段成片的开头和结尾。原版只拍到准备、试剪版能看清动作结果，且相关性没有降低时，才用这一判断打破平局。双向都支持旧版时维持原判。见 `trials[].stages`。
- 最高分达到 0.5 且分差达到 0.2 才形成明确偏好。分数用于同一台词的相对比较，不表示正确率。
- 叙事复核仍只贡献一票。单镜头只对补搜结果追加评分。连续返修中，任何一镜明显支持旧版会否决整组。两次换位后仍有位置偏差且没有一致反对时，只有一镜明确胜出或两镜各提升至少 0.2，且每镜降幅不超过 0.1，才允许评分解开分歧。连续返修涉及原有插镜时，还要求该镜明确胜出。
- 自由顺序的任务也能尝试换位。先在至多 12 个可交换镜头中，比较每句台词与前后两镜内的画面。连续两镜互换或三镜轮换时，每句都须提升至少 0.1，其中至少一句提升 0.2。优先试剪总提升大的组合，避免重叠。记录见 `review.json` 的 `neighbour_scores` 和 `passages`。
- 有真实观众盲选时，可执行下方命令拟合三项权重。仅统计可区分的有效候选，按影片归一化，对节奏、构图和叙事做带正则项的 Bradley–Terry 拟合。输入不含方案名特征。平票、被淘汰方案和无特征差异的选择不参与拟合。黑屏、重复和倒序等限制仍优先执行。

```bash
python scripts/benchmark_reel_votes.py "$RUN/results.json" votes/*.json --fit "$RUN/preferences.json"
export CAMCAT_VIDEOSTUDIO_REEL_PREFERENCES="$RUN/preferences.json"
```

服务端读取执行进程可见的文件路径。使用 Compose 时需要把文件挂载到执行容器，配置容器内路径。保留一批未参与拟合的影片和观众另做评估。没有配置文件时三项等权。

### 实拍长片和连续返修基准

[查看八条实拍片的对比结果和六组错序复测](reel-field-report.md)。

`scripts/field_reels.json` 收录公路比赛、海龟放归、现场乐队、跳伞四条 DVIDS 原片，附原页面、署名、授权说明、旁白和参考区间。沿用上文独立旁白的准备方法，把输入清单换成这个文件，每条视频仍保存为 `$MEDIA/<id>.mp4`。参考区间仅用于成片计分，同一动作可能在其他时间出现。用 `--suite long` 同时汇总原有四条独立旁白测试和这四条新片。乐队及跳伞仅在首次运行时留出。查看结果后进行的复测使用了相同案例。

```bash
python scripts/benchmark_reel_sequences.py "$RUN" --suite field --sources "$MEDIA" --render --report
python scripts/benchmark_reel_repairs.py "$RUN/turtle" "$CHECK/turtle-5-6" --rotate 5 --size 2
python scripts/benchmark_reel_repairs.py "$PREVIOUS/pasta" "$CHECK/pasta"
```

第二条命令在选版后把指定的连续镜头轮换一位。审片时只提供错序版本、原始观测和原片。命令保留 `corrupt.mp4` 和实拍返修成片。`repair.json` 中的 `restored` 统计恢复到注入前状态的镜头，`outside` 列出其他镜头变化。原始剪法是故障注入的参照，未必是唯一合理的表达。

第三条命令接受旧版未校准的多方案基准目录。它核对候选时间线，固定原预览与原始选票，复跑切点和叙事评审、补搜与试剪。输出目录需要是新路径。回放目录中的输入软链接依赖原基准数据。


### 盲选两次完整交付

以下命令从仓库根目录执行。两个输入目录都按影片编号组织。它们需共享候选视频、参考标注与台词时段。工具会核对候选摘要、画幅、帧率、总帧数和工程混音，输出到一个新目录。

```bash
python -m scripts.benchmark_reel_pairs "$PREVIOUS" "$RUN" "$PAIRS" --suite long
python scripts/benchmark_reel_votes.py "$PAIRS/results.json" delivery-votes/*.json
```

- `changes.json` 保留所有案例，逐片列出新对齐、丢失的动作和重叠秒数变化。即使总数持平，也能看出两个不同步骤是否一增一减。
- 时间线有改动的成片进入 `index.html?blind=1`。可用数字键同步切换两条完整导出的视频，投票后再看两个版本的区别。所有时间线都相同时仅生成变更记录。
- 完整成片投票按两条成片文件绑定，`agreements` 在这里表示偏好复剪版的次数。该投票不用于拟合选版权重。预览候选的投票与本组投票分别存放。
- 用 `VIDEOSTUDIO_PAIRS_E2E` 指向生成的绝对目录，可以在 `apps/web` 中运行 `npm run e2e -- e2e/narrated.spec.ts -g "blind delivery"` 验证播放、盲选和导出。这些自动化选票只用于检查页面。

## 实测长旁白成片

2026-12-24 在 Linux 上使用本地 Qwen3.5-9B、faster-whisper-large-v3-turbo 和 FFmpeg。素材来自本地测试库。纪录片保留原声，另外两条使用另写的英文解说和 Piper 配音。每个任务最多三套分镜，按实际录音时长输出 960×540、25 fps。调试期间保留真实转写、看图结果和初剪，修改返修策略后从相应步骤重跑。下表统计每组最后一次完整审片结果。

| 内容 | 原视频时长 | 成片时长 | 镜头数 | 模型判为直接匹配的有声段，初剪 → 复审 |
| --- | ---: | ---: | ---: | ---: |
| 野牛纪录片 | 6 分 55 秒 | 220.40 秒 | 29 | 16/27 → 22/27 |
| 手工意面 | 11 分 10 秒 | 199.24 秒 | 26 | 24/26 → 26/26 |
| 骑行与跳伞 | 4 分 01 秒 + 10 分 08 秒 | 197.32 秒 | 26 | 23/26 → 24/26 |

同一模型自评，排除了两段静音。三个例子都参与过调试，结果反映这几条片子的表现。另用原片时间、成片入点和实际画面核对具体动作。

- [黄石野牛](https://www.nps.gov/media/video/view.htm?id=7F12BC3D-6C5F-4E09-978D-8AFFDE32B382) 的旁白从原片 12.35 秒开始。29 个镜头入点相对原声的中位偏差从 13.21 秒降至 0.03 秒。讲温泉附近觅食时，初剪中的纪念币被换回雪地和野牛。这个例子测量原声同步能力。素材再发布权待核实，仅在本地使用。
- [手工意面](https://commons.wikimedia.org/wiki/File:Cooking_with_Laura_Homemade_Pasta.webm) 由 Northampton Community Television 制作，按 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 署名。第 20 镜和第 26 镜改为挤柠檬与试吃。对应镜头与原片 458–468 秒、652–657 秒两个动作区间的重叠分别由 0 增至 6.2 秒、5 秒。
- [公路骑行](https://www.dvidshub.net/video/593323/b-roll-ironman-703-triathlon) 与 [跳伞](https://www.dvidshub.net/video/940239/golden-knights-b-roll-2024) 分别由 Andre Heath 和 Megan Hackett 提供，本地 DVIDS 素材清单标注为公有领域。首次切入跳伞素材由 75.84 秒调整至旁白转场的 83.84 秒。末镜覆盖了原片 601–605 秒的落地段。

三条成片共 15,424 帧。比较修改前后的编码包，音轨和未改镜头均保持一致。按野牛片的最终时间线再次渲染，解码后 5,510 帧像素全部一致。短句拆分和标题措辞仍需人工检查。60 分钟覆盖了时间规划与帧数边界测试，以上三组未跑满 60 分钟的旁白创作。

另做了两次浏览器全流程验证。先上传无声的压缩画面和独立音轨，再上传保留原声的完整野牛素材。两次都经历提交、刷新页面、播放到片尾、下载工程和成片。第二次将 220.4 秒原声压到 201 秒，交付 1920×1080、30 fps、6030 帧的成片。工程记录了原声校准，26 个入点相对变速后的原声位置最大偏差为 32.02 毫秒，小于一帧。

从项目根目录检查真实交付包，设置 `VIDEOSTUDIO_LONG_DELIVERY` 指向包含 `final.mp4` 和 `project/` 的目录。若保留了初剪，可把 `initial.mp4` 放在该目录的上级。测试会比较音轨、未改画面和审片缓存对应的区间。

```bash
VIDEOSTUDIO_LONG_DELIVERY=/path/to/delivery pytest -q tests/integration/test_long_reel.py
```

网页复现时，`VIDEOSTUDIO_LONG_E2E` 指向含 `read.wav` 和 `source.mp4` 的素材目录，示例请求目标时长 201 秒。对原声摘录另设 `VIDEOSTUDIO_LONG_EXPECT_SYNC=1`，要求工程里的试剪记录含已采纳的原声校准。

```bash
cd apps/web
VIDEOSTUDIO_LONG_E2E=/path/to/inputs npx playwright test e2e/narrated.spec.ts -g 'long-form narration'
```
