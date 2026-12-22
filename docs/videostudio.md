# VideoStudio MCP

要让 Agent 看素材、写 Python、审片并导出可编辑工程，参见[编程剪辑](code-agent.md)。

## 直接处理视频

[逐帧处理与成片验收](video-processing.md)给出了单帧、移动区域、调色、画中画、绿幕、人像背景和局部变速的用法及评测入口。

上传原片并进入编辑计划，或打开 Agent 已生成的视频。点击剪辑助手里的「Shotcut 直接处理」，选择操作，填参数，点「添加操作」。可以按顺序添加多项，点击列表中的一项就能修改。点「按参数导出」直接执行，不经过模型重新解释。留空时可导出当前工程。

也可以在剪辑需求中输入「用 Shotcut 只保留第一个镜头的 0.5 秒到 3.5 秒，提亮 10%」。自然语言模式由 Agent 规划操作。明确给出的保留区间和删除区间由程序校验。

| 操作 | 时间或单位 |
| --- | --- |
| 保留一段、分割、移动、删除镜头 | 镜头从 1 开始，时间相对镜头开头。执行每一步后重新编号 |
| 删除时间线区间 | 从全片开头计时，删后自动接上 |
| 亮度、画面裁边、原声音量 | 亮度用倍数，四边用像素，音量用 dB |
| 画面或声音淡入淡出、相邻镜头叠化 | 时长用秒。叠化和下一段重叠，成片会相应缩短 |
| 标题 | 按剪完并加入转场后的全片时间计时 |

导出后可切换成片和网页草稿。再次打开面板可「载入上次操作」修改参数。每次都从网页草稿执行整组操作。空时间线会先按上传顺序放入原片。效果保存在独立工程中，网页草稿保留原剪辑。

输出卡提供 MP4 和工程 ZIP。解压整个目录后用 Shotcut 打开 `edit.mlt`，保留旁边的 `media/` 和 `edit.state.json`。简单时间线引用所用的完整源视频，分享 ZIP 时也会分享剪掉的内容。已有配音、字幕、速度或叠加效果时，先把原草稿合成为底片，再做新编辑，原有图层已合并。涉及临时上传的工程按原片的四小时有效期清理。

### 外部编辑器

工作台使用社区项目 [NoBanks/shotcut-mcp](https://github.com/NoBanks/shotcut-mcp) 0.2.1。渲染进程通过标准输入输出启动独立服务，创建工程、加入素材、操作时间线并请求 MLT 的 `melt` 输出。无需开启桌面软件。后端只接受有界参数，输入文件由当前会话和版本决定。外部服务失败会返回作业错误。

Compose 的 API 镜像会安装服务和 `melt`。手工运行时在渲染环境安装 `pip install -e '.[videostudio]'`、FFmpeg、MLT 的 `melt` 和中文字体。可用 `VIDEOSTUDIO_MELT_BIN` 指定 Shotcut 发行包中的 `melt` 启动脚本。API 和渲染进程都需要更新，工作台使用 `CAMCAT_VIDEOSTUDIO_MCP_ENABLED=true`。临时关闭素材检索时使用 `CAMCAT_LIBRARY_RETRIEVAL_ENABLED=false`。

在 `GET /api/v1/jobs/{job_id}` 的 `result` 中查看 `shotcut_plan`、`shotcut_tools`、`shotcut_mixdown` 和 `shotcut_download_url`。前者是计划，工具列表是外部服务成功执行的实际调用。视频生成仍由配置的生成模型完成。

外部联调用例在 `tests/integration/test_shotcut_external.py`，使用 `VIDEOSTUDIO_MELT_BIN` 和包含 `mdn-cc0-flower.mp4` 的 `CAMCAT_RESOLVE_TEST_MEDIA` 目录。浏览器用例另设 `VIDEOSTUDIO_SHOTCUT_TEST=1`，将 `VIDEOSTUDIO_E2E_MEDIA` 指向同一个约 5.055 秒的样本。

### 在本地直接剪文件

已安装上述依赖时，命令行可以单独运行。输入是素材目录下的相对路径，可以多次使用 `--video` 指定顺序。把操作清单保存为 `plan.json`，例如给两段视频加叠化和标题。

```json
{
  "actions": [
    {"tool": "fadeInBrightness", "shot": 1, "duration_s": 0.35},
    {"tool": "brightness", "shot": 2, "level": 1.05},
    {"tool": "fadeOutBrightness", "shot": 2, "duration_s": 0.45},
    {"tool": "set_transition", "shot": 1, "duration_s": 0.5},
    {"tool": "title", "text": "清晨两景", "start_s": 0.45, "end_s": 2.2}
  ]
}
```

```bash
videostudio shotcut --media-root ./media \
  --video cup.mp4 --video koi.mp4 --plan plan.json \
  --output-dir /data/zjr/videostudio/exports/morning
```

输出分辨率沿用首段视频。输出目录必须是新目录，内含 `output.mp4` 与 `shotcut.zip`。省略 `--plan` 时按输入顺序拼接。这个命令只需要本地文件和剪辑工具，可在关闭数据库、检索和生成服务后使用。

## 从一句需求到成片

在新项目的「剪辑需求」里输入「自动创作一条 4 秒横屏短片，两个镜头各 2 秒，先是红色花苞，再是盛开的白花，配上两句短字幕和轻柔音乐」。可以指定从素材库找第一个镜头、生成第二个镜头。只用上传素材时可以加「只用我上传的视频」。想先看草稿就加「只要预览，暂不导出」。

| 操作 | 工作台行为 |
| --- | --- |
| 自动创作 | 规划分镜、时长和字幕。根据可用原片、授权库与生成服务选取画面，在时间线上组装视频、字幕和配乐。 |
| 自动优化成片 | 在现有时间线上逐个镜头核对画面和叙事，保留当前镜头数量。可以明确提出「第二个镜头改成一朵黄色向日葵」。 |
| 把第一条字幕改为「花语」，保留其他镜头和配乐 | 在单条字幕轨道上按时间顺序修改指定字幕。加「然后导出视频」即可导出新版。 |

Agent 看的是经过裁切、叠字和混音的预览。多模态模型按时间段核对主体、顺序、字幕语义和节奏。程序检查重复画面、字幕遮挡、静音和削波。工具能交换画面、换素材、重生成、移动剪辑点、修改字幕和调整配乐。每次试改都要重渲染并复检，只有目标问题消失且没有新问题时才采用。最多试改三次，仍有疑点就保留草稿，暂停自动导出。展开「查看分镜和修改记录」可对照预期画面、观察结果和修改原因。

单条短片支持 1 到 12 个镜头，总长 0.5 到 90 秒，单次生成最多 7.5 秒。上传原片默认保留至少一半时长，授权库默认最多占四分之一。自动配乐使用本地合成的乐器声，可指定「不要配乐」。全片审看需要规划模型、视觉模型、对象存储、FFmpeg 和渲染服务。素材库需要启用检索和建立索引，生成画面需要视频生成服务。

测试入口见 `tests/integration/test_direction_film.py` 和 `apps/web/e2e/videostudio.spec.ts`。前者设置 `VIDEOSTUDIO_DIRECTOR_TEST=1`、`CAMCAT_RESOLVE_TEST_MEDIA` 和 `VIDEOSTUDIO_ALTERNATE`，使用真实红花和白花片段做倒序纠正。后者设置 `VIDEOSTUDIO_DIRECTOR_BRIEF` 为上面的两镜头需求，`VIDEOSTUDIO_REQUIRE_LIBRARY=1` 要求首镜来自授权库，`VIDEOSTUDIO_REGENERATE=1` 继续验证单镜头重生成。

## 在原工作台里使用

Compose 默认设置 `CAMCAT_VIDEOSTUDIO_MCP_ENABLED=true`。更新 API 镜像和网页后，在原来的「剪辑需求」输入框发指令。直接运行 Python 服务时安装 `pip install '.[videostudio]'` 并显式开启同名环境变量。设为 `false` 可切回原有的直接调用路径。

1. 上传至少四秒的素材，等分析完成后进入编辑计划。可以输入「把第1个镜头裁剪到0.4秒至3.4秒，再在0.4秒到2.6秒添加字幕『风吹花开』」。空时间线会按上传顺序把每条原片作为一个镜头。裁剪时间相对当前镜头，字幕时间相对剪完后的时间线。
2. 在同一项目继续输入「在第0秒到0.3秒添加字幕『春天』，然后导出视频」。每轮成功编辑只新增一个版本。时间范围、字幕重叠或版本冲突会阻止整轮写入。导出任务通过原渲染队列回到网页。
3. 在空项目输入「生成一段2秒横屏视频，固定机位，一朵白色小花在微风里轻轻摇动。不要字幕，导出视频」。生成需要工作台的规划、视频生成和视觉质检服务。已有的生成策略、质检和重试仍由 LangGraph 控制。

普通草稿编辑使用自研 VideoStudio MCP 和 SDK 的进程内传输。每次请求只绑定当前会话，模型可从实际工具列表选择裁剪、替换画面、叠化和添加字幕。最多执行八步。模型只接收镜头编号、素材 ID 和时间等摘要。生成与导出由图中相应节点授权。工具记录出现在网页执行记录和 `GET /api/v1/graph-runs/{id}` 的 `node_trace[].mcp_calls`。指定 Shotcut 时，由渲染作业调用上述外部服务。

浏览器用例在 `apps/web/e2e/videostudio.spec.ts`。用 `VIDEOSTUDIO_E2E_MEDIA` 指向授权视频。要运行实际生成用例，另设 `VIDEOSTUDIO_E2E_GENERATE=1`。在 `apps/web` 下运行 `npm run e2e -- videostudio.spec.ts`。测试连接的网页和 API 地址分别由 `CAMCAT_E2E_BASE_URL` 和 `CAMCAT_E2E_API_BASE` 指定。

## 在工作台复检成片

先在项目里完成一次剪辑或生成。直接在「剪辑需求」中输入下面任意一句。

| 输入 | 结果 |
| --- | --- |
| 只检查成片，不要自动修复 | 列出问题所在的镜头、时间区间和依据，保留当前版本 |
| 检查成片并自动修复 | 从当前项目试选备用画面、移动字幕，合并保存通过复检的改动 |
| 检查成片并自动修复，第二个镜头必须出现一朵白色的花，然后导出视频。 | 由视觉模型核对第二个镜头，复检后导出保留下来的版本 |

开启 videostudio 后，Agent 在自动交付前也会复检一次。普通导出只报告问题。要求修复时最多尝试三次，每次只改一个目标。未通过的方案直接丢弃。三次都没有改善或没有备用素材时，时间线不变。若同时要求导出，输出采用最后保留的版本，未解决的问题仍列在工作台里。项目历史可以回退到修复前的版本。

1. `review_cut` 节点调用 `render_preview`，沿用交付时的 FFmpeg 渲染器，预览长边最多 768 像素。临时文件随本轮请求结束清理。
2. `inspect_video` 检查主轨素材区间和每个镜头的前、中、后段画面。字幕检查覆盖预计越界、两轨重叠和正脸遮挡。有字幕时额外渲染相同构图的无字幕画面，对比相同帧的人脸区域，至少两帧受到影响才报告遮挡。抽帧可能漏掉短暂事件或侧脸。
3. 明确提出单个镜头的视觉要求时，配置的视觉服务会读取带字幕的合成片段。判断不确定时保留提示。画面不符或重复时，`search_clips` 从当前项目已分析的未用区间或备用视频里选取足够长的候选，`replace_clip` 保留原声和切点。变速镜头及参与转场的镜头只报告。此步骤不会触发新的付费生成。
4. `update_subtitle` 尝试移动字幕。每次修改都重新渲染，`compare_versions` 要求目标问题消失、问题总数下降且没有新问题。所有通过的命令由原有版本检查一次写入。版本冲突返回 HTTP 409。

通过 `GET /api/v1/graph-runs/{id}` 找到 `node_name=review_cut` 的节点，`cut_review` 包含初始问题、试改结果、剩余问题和抽检计数。上述复检工具由该节点按会话授权，适用于工作台内的 Agent。

浏览器复检用例还需要将 `VIDEOSTUDIO_ALTERNATE` 指向另一段至少 1.2 秒的可用视频。设 `VIDEOSTUDIO_REVIEW_VISUAL=1` 时，用 MDN 的 CC0 红花原片和本地 LTX 生成的白花片段，核对指定画面的修复。集成测试见 `tests/integration/test_videostudio_review.py`。可选的 `VIDEOSTUDIO_REPORTER` 是[中新社记者郭超凯、徐朋朋的报道](https://commons.wikimedia.org/w/index.php?oldid=761637282)的 34.3 至 70.9 秒片段，按 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 转码后，在测试中添加字幕进行遮挡检查。

## 独立命令行

在 Linux 上用本地视频新建草稿，交给 MCP 客户端或本地模型剪辑，最后由 FFmpeg 输出带字幕的 MP4。基础工具可以直接调用，无需达芬奇、GPU 或模型服务。原片始终留在指定的素材目录。

## 直接打开这台机器上的示例

把 [示例配置](/data/zjr/videostudio/demo/mcp.json) 的 `mcpServers.videostudio` 项合入支持 stdio 的 MCP 客户端即可。配置指向已剪好的第 3 版，包含一段 90 帧的花朵视频和一句中文字幕。用下面的命令可以独立读取它。

```bash
export PATH="/data/zjr/videostudio/bin:$PATH"
demo=/data/zjr/videostudio/demo
videostudio call get_timeline --session "$demo/draft.json" \
  --media-root "$demo/media" --workspace "$demo/history"
```

## 新建一个自己的草稿

在其他环境使用 Python 3.12，在项目根目录执行 `python -m pip install -e '.[videostudio]'`。确保 PATH 里有 FFmpeg 和 ffprobe，FFmpeg 支持 libx264、AAC、libass 和 xfade，系统有可用的中文字体。

下面用演示原片创建新草稿。替换 `media` 和 `--video` 就能使用自己的视频。多次指定 `--video` 会按顺序生成多个镜头。素材路径相对于素材目录。

```bash
media=/data/zjr/videostudio/demo/media
work=$(mktemp -d /data/zjr/videostudio/edit-XXXXXX)
videostudio init --session "$work/draft.json" --media-root "$media" \
  --video mdn-cc0-flower.mp4

options=(--session "$work/draft.json" --media-root "$media"
         --workspace "$work/history" --output-dir "$work/renders")
videostudio call get_timeline "${options[@]}"
videostudio call cut_clip "${options[@]}" \
  --args '{"base_version":1,"shot":1,"start_s":0.4,"end_s":3.4}'
videostudio call add_subtitle "${options[@]}" \
  --args '{"base_version":2,"text":"风吹花开","start_s":0.4,"end_s":2.6}'
videostudio call render_video "${options[@]}" --args '{"base_version":3}'
```

成片在 `$work/renders/v3/videostudio.mp4`，同目录附有 SRT 和校验回执。视频时长按实际帧率对齐。每次编辑使用上一步返回的 `base_version`，版本不符时重新读取时间线。同一版本只能在同一个输出目录渲染一次。

## MCP 客户端

将命令配置为 `videostudio`，参数使用 `serve` 和上例的 `options`，每个参数单独列出，路径使用绝对路径。客户端通过标准输入输出与子进程通信。只指定 `--session` 和 `--media-root` 时可读取和查找素材，`--workspace` 增加编辑权限，`--output-dir` 增加渲染权限。工具只接收镜头号、素材 ID、时间等参数，无法指定新的目录。

| 工具 | 使用方式 |
| --- | --- |
| `get_timeline` | 读取版本、帧率、时长和字幕区间。镜头从 1 开始，每页最多 24 个 |
| `get_shot_frame` | 传入 `shot` 查看对应原片区间的中间帧，返回 JPEG |
| `search_clips` | 默认在草稿内查素材 ID、标题、标签和描述。空查询列出素材。可选视觉模式见下文 |
| `cut_clip` | 保留当前镜头内的 `[start_s, end_s)`，后续主轨镜头前移。独立字幕和旁白保留绝对时间，超出成片范围会拒绝写入 |
| `replace_clip` | 传入 `shot`、`source_id` 和原片上的 `source_start_s`，保持目标镜头的时长和速度 |
| `add_transition` | 对 `after_shot` 后的切点设置时长 `duration_s` 的叠化。两边素材须有额外画面，原片首尾相接时可先裁出余量 |
| `add_subtitle` | 字幕使用剪辑后时间线的绝对秒数。第一条字幕轨上已有文字的区间会拒绝重叠写入 |
| `render_video` | 指定版本，生成 H.264 和 AAC 成片。验证帧数、音轨、时长和完整解码后交付 |

每个工作区对应一份初始草稿。编辑保存为带版本和内容摘要的 RFC 6902 补丁，重启后使用相同的工作区继续编辑。保留初始草稿和素材。删除工作区会丢失本地修改。已有工作台会话也能作为输入，但本地改动不会自动写回在线会话。

## 可选模型

在项目根目录运行本机模型。下列命令中的 `GPU` 指一张空闲的显卡编号，两个模型同时运行时分别指定不同的显卡。服务只监听本机，前台运行时用 Ctrl+C 停止。模型权重和运行环境沿用[本地部署指南](local-deployment.md)。

- **自然语言剪辑**使用 `127.0.0.1:18974` 上的 Qwen3.6-27B。运行 `bash scripts/studio.sh serve-planning-model --gpu "$GPU"`，就绪后在前面定义过 `options` 的终端运行下方命令。模型会按需要调用工具，结果中的 `tools`、`edits`、`video` 记录实际执行内容。
- **视觉检索**使用 `127.0.0.1:18975` 上的 Qwen3-VL-Embedding-8B。运行 `/data/zjr/camcat_studio/local-models-venv/bin/python -B scripts/serve_videostudio_search.py --gpu "$GPU"`。给 `serve`、`ask` 或 `call` 加上 `--visual-search`。每次在主轨的一页镜头中比较 2048 维向量，每个镜头取中间最多 5 秒的无声视频。可用 `first_shot` 翻页。检索向量只在本次调用中使用。

```bash
videostudio ask "${options[@]}" --instruction '查看第一个镜头，在前 0.3 秒加字幕「初夏」，然后导出 MP4。'
videostudio call search_clips "${options[@]}" --visual-search \
  --args '{"query":"红色小花","reference_shot":1,"limit":3}'
```

访问凭证默认取自项目已有的本机模型配置，也可以分别设置环境变量 `VIDEOSTUDIO_MODEL_API_KEY` 和 `VIDEOSTUDIO_EMBEDDING_API_KEY`。请把凭证留在本机。连接外部剪辑软件和打包 OTIOZ 的步骤见[可选达芬奇联动](resolve-mcp.md)。
