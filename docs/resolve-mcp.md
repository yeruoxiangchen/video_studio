# 从 videostudio 交付到 DaVinci Resolve

直接在本地编辑 MP4 可以查看 [videostudio MCP 使用指南](videostudio.md)。本页介绍可选的交付包和达芬奇工程联动。

要把整条草稿交给剪辑师，先在 Linux 上执行 [整条时间线导出](#整条时间线导出)。只改一个镜头时，可以直接按播放头定位。

在达芬奇里停到要改的镜头，输入「把当前镜头换成城市夜景，保留原声」。客户端读取播放头下的片段，匹配 videostudio 主视频轨，并生成现有 Agent 能接收的 JSON。比如播放头在第 2 个镜头、草稿版本为 7 时，输出如下。

```json
{"base_version":7,"instruction":"把第2个镜头换成城市夜景，保留原声"}
```

| 命令 | 执行结果 |
| --- | --- |
| `headless`、`probe` | 在 Linux 前台启动 Studio，再通过原生脚本读取应用版本和当前工程 |
| `open-project` | 按完整名称打开已有工程，核对当前工程 ID |
| `status`、`inspect` | 检查原生服务，读取时间线和当前片段 |
| `prepare` | 生成改稿请求，供审阅 |
| `revise` | 提交一次 videostudio 改稿，产生新版本，再准备本地视频和覆盖计划 |
| `plan` | 用已有的 videostudio 版本准备视频和计划，适合离线运行 |
| `apply` | 导入本地媒体，在达芬奇时间线副本的 V2 上写入并回读 |
| `export` | 本地生成可播放预览和可搬到另一台剪辑机的交付目录 |
| `package` | 把已有目录打成达芬奇能导入的 OTIOZ 时间线，另附预览和字幕 |
| `serve` | 通过本地标准输入输出给 MCP 客户端提供指定草稿的工具 |
| `ask` | 用本机多模态模型根据自然语言选择工具，输出文字、调用记录和交付回执 |
| `assemble` | 导入交付包，在指定工程内新建多镜头时间线并回读 |
| `render`、`render-status` | 按渲染预设启动一个任务，再按任务 ID 查询进度 |

**本地导出无需 Studio 授权。** Linux 上已实测 Qwen 通过 videostudio MCP 读取草稿时间线、查看镜头和导出 OTIOZ。OpenTimelineIO 回读覆盖了切点、帧率和分轨。

**达芬奇原生 MCP 需要 Studio 授权才能操作工程。** 在 Linux 上实测 Studio 21.2.2，`status` 能列出 19 个原生工具。主程序停在 `Activation` 时，`status.running` 为 `false`，`probe` 返回 `tool_failed`。激活后先用 `probe` 读取应用版本，再用测试工程验证时间线导入、读写和渲染。

## 运行位置

- **剪辑机**运行 videostudio 的 Python 客户端。客户端通过本机标准输入输出启动 `ResolveMCP`，协商协议，检查 `get_resolve_status` 和 `run_script`。读写操作使用固定脚本。写入时将已校验的本地路径、工程标识和帧范围编码为数据。模型可以从 videostudio 暴露的工具中选择操作，脚本由客户端生成。
- **Linux 服务器**继续运行 videostudio API、LangGraph、检索和模型服务。两边通过已有的会话响应和改稿请求传递信息，达芬奇端无需对外开放端口。项目名和时间线名称留在本地快照里。
- **版本依据**为 [Blackmagic 的 21.1 公告](https://www.blackmagicdesign.com/media/partial/release/20260908-03)和[桌面版功能表](https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_Studio_21_Features.pdf#page=4)。目标是 Studio 21.1 及以上。接入时参考了[原生 MCP 工具清单](https://github.com/ismael-joffroy-chandoutis/comfyui-cinema-pipeline/blob/main/docs/12-davinci-resolve-native-mcp.md)和[脚本返回格式记录](https://github.com/dmmdea/davinci-resolve-cli/blob/main/docs/09-resolve-21-1.md)。

## 在剪辑机上连接

在仓库根目录使用 Python 3.12 虚拟环境。已有 videostudio 环境可安装 `videostudio` 可选依赖。打开 Studio 的项目和时间线，再执行以下命令。

```bash
python -m pip install -e '.[videostudio]'
videostudio status
videostudio inspect
```

也可在已有项目环境中用 `PYTHONPATH=apps/api python -m videostudio` 代替 `videostudio`。`status` 显示服务版本、工具名和软件状态。`inspect` 读取当前项目、时间线、帧率、起止帧、播放头时码、音视频轨道数和当前片段。播放头落在空隙时，`clip` 为空。

程序按操作系统查找原生可执行文件。Linux 默认使用 `/opt/resolve/bin/ResolveMCP`。自定义安装时在剪辑机的环境变量或项目根目录的 `.env` 中设置 `CAMCAT_RESOLVE_MCP_PATH` 为绝对路径。`CAMCAT_RESOLVE_TIMEOUT_SECONDS` 默认 30 秒，覆盖启动、握手和调用。缺少可执行程序时返回 `resolve_mcp_missing`，缺少工具时返回 `missing_tools`。

## Linux 无界面启动

videostudio 和 Studio 可以在同一台 Linux 主机上运行。使用已安装并激活的 Studio 21.1+，先完成本机脚本访问配置。根据 [Resolve 脚本说明](https://wheheohu.github.io/bmd_doc/ResolveAPI/21.1.0/intro)，`-nogui` 可以关闭编辑界面并保留脚本 API。首次启动仍可能弹出激活窗口，请在能看到窗口的桌面会话中完成授权。

本次 Linux 用户目录安装的原生命令路径是 `/data/zjr/camcat_studio/resolve_mcp/blackmagic/resolve-21.2.2/bin/ResolveMCP`。启动和查询时使用同一账户及相同配置。

第一个终端运行下列命令，已有 Studio 实例时直接去第二个终端。启动命令使用 `ResolveMCP` 同目录的 `resolve`，默认执行 `/opt/resolve/bin/resolve -nogui`。应用输出直接留在该终端。

```bash
videostudio headless
```

第二个终端使用同一用户、同一虚拟环境和相同显示配置。先检查连接。

```bash
videostudio probe --wait 90
```

`probe` 通过只读的 `run_script` 返回软件名称、版本、当前工程和时间线。后两者可为 `null`。默认只查一次，`--wait` 最多允许 300 秒，启动期间只重试读取。缺少程序或 SDK 时立即报错。若返回 `resolve_not_ready`，检查第一个终端的启动日志、Studio 授权和本机脚本权限。

如果当前没有工程，可以打开当前工程库文件夹中已有的测试工程，随后执行下文的 `assemble`。

```bash
export RESOLVE_PROJECT='videostudio 测试'
videostudio open-project --project "$RESOLVE_PROJECT"
```

已打开同名工程时只回读标识。另有工程正在使用时，先保存工作，再显式传入 `--from-id` 和 `probe` 返回的 `project.id` 才能切换。来源 ID 不符或原工程正在渲染时停止。切换操作只执行一次，超时后用 `probe` 核对结果。连接检查和打开工程均不要求当前已有时间线。

## 整条时间线导出

从 videostudio API 获取最新会话响应。Linux 端只需要项目依赖、FFmpeg、ffprobe 和本地素材目录。`MEDIA_ROOT` 下每个用到的文件按会话里的 `storage_key` 放置，包括配音音频。临时上传需在保留期内处理。请选择新的输出目录，已有目录不会被覆盖。

```bash
export CAMCAT_URL=http://127.0.0.1:18960
export WORK=/data/zjr/camcat_studio/resolve_mcp/delivery-01
mkdir -p "$WORK"
curl -fsS "$CAMCAT_URL/api/v1/editing/sessions/$SESSION_ID" > "$WORK/session.json"
videostudio export --session "$WORK/session.json" \
  --media-root "$MEDIA_ROOT" --output-dir "$WORK/bundle"
```

| 交付文件 | 用途 |
| --- | --- |
| `preview.mp4` | 已混音、烧录字幕的 H.264 预览。导出时逐帧计数并检查能否完整解码 |
| `shot-0000.mov` 等 | 以主轨切点分段的 ProRes 画面。转场、调色、叠加效果已合成到画面里，镜头可以单独移动或替换 |
| `audio-00.wav` 等 | 48 kHz、24 位 PCM。第 1 条为按原音量处理的主轨声音，其后每条非空音轨各有一份整段文件，静音区间保留。配音和音乐可以分别调节 |
| `captions.srt` | 有字幕时生成。按帧边界转成毫秒，重叠的双语字幕按时间区间合并为多行 |
| `timeline.json` | 会话版本、画布、镜头切点、轨道角色、字幕位置和文件摘要，路径均相对于交付目录 |

原始素材和短期播放链接不会复制到交付包。用于组装的会话响应可能含临时链接，请在可信环境里通过 API 重新取得，或单独保管。转码后的镜头只包含成片可见区间，调整切点时可用的素材余量有限。

### 打包为可编辑的 OTIOZ

在项目环境中安装 `python -m pip install -e '.[videostudio]'` 后，使用上一步的 `$WORK` 目录。只需要文件时直接运行下面的命令。

```bash
videostudio package --session "$WORK/session.json" --bundle "$WORK/bundle" \
  --output-dir "$WORK/portable"
```

在达芬奇里选择「文件 → 导入 → 时间线」，打开输出目录中的 `.otioz`。[Blackmagic 导入指南](https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_18.5_New_Features_Guide.pdf#page=10)说明了媒体自动解包和关联过程。文件内含一条逐镜头可编辑的视频轨，以及原声、配音等独立音轨。请在导入窗口核对帧率和分辨率。有字幕时另外导入同目录的 `captions.srt`，起点对齐时间线首帧。可对照 `preview.mp4` 检查声音和字幕。打包阶段用 OpenTimelineIO 回读切点、帧数和媒体路径，实际导入仍需在达芬奇中验收。

### 用自然语言检查和交付

`ask` 使用项目本机 `127.0.0.1:18974` 的 Qwen3.6-27B 规划服务。访问配置取自进程环境的 `CAMCAT_LOCAL_MODELS_API_KEY` 或项目数据目录下的 `config/local-models.env`。本地模型收到工具摘要和所选镜头的中间帧 JPEG。一次调用只处理一个会话版本。

```bash
videostudio ask --session "$WORK/session.json" --bundle "$WORK/bundle" \
  --output-dir "$WORK/agent-delivery" \
  --instruction '检查第一个镜头的画面，描述主体，然后打包为达芬奇 OTIOZ。'
```

查看输出里的 `tools`、`viewed_shots` 和 `delivery`。如需把同一份草稿交给其他 MCP 客户端，配置客户端用以下参数启动子进程，使用 stdio 传输。会话 JSON 必须用文件传入。建议使用绝对路径。

```bash
videostudio serve --session "$WORK/session.json" --bundle "$WORK/bundle"
```

| 启动选项 | 暴露的工具和影响 |
| --- | --- |
| 默认 | `get_timeline` 分页读取镜头和音轨，`get_shot_frame` 返回指定镜头中间帧，`resolve_probe` 通过原生 MCP 只读检查应用 |
| `--output-dir 新目录` | 增加 `export_otioz`，仅向指定的新目录写入。重复导出会停止 |
| `--allow-assemble 工程全名` | 增加 `assemble_in_resolve`，允许在已打开的指定测试工程内新建一次时间线，依赖 Studio 原生 MCP |

这两个选项对交付包模式的 `ask`、`call` 和 `serve` 都生效。客户端启动时固定路径和工程，模型只传镜头编号或版本。修改本地会话或交付清单后需重新导出并启动。服务校验本地会话文件，请在操作前从 videostudio 获取最新版本。真实写入结果看 `assembly` 回执，出现通信异常时先核对已有工程和交付目录。

### 在剪辑机上组装和渲染

将整个 `bundle` 目录移到剪辑机，放在达芬奇可以长期访问的位置。打开测试工程。下面在该目录的上一级运行，`session.json` 对应导出时的同一版本，`RESOLVE_PROJECT` 为当前工程的完整名称。

```bash
videostudio assemble --bundle bundle --session session.json \
  --project "$RESOLVE_PROJECT" > assembly.json
videostudio render --receipt assembly.json --preset "$LOCAL_PRESET" \
  --output-dir ./render-01 > job.json
videostudio render-status --job job.json
```

1. `assemble` 校验会话版本和文件摘要后新建时间线，按绝对帧位置放置 V1 镜头和独立音轨，最后切回原时间线。若已有同名时间线则停止。回读检查媒体 ID、画面切点、音轨范围、字幕文字和时码。
2. 字幕采用[社区实测的空轨导入方式](https://github.com/rinste/davinci-whisper-subtitles/blob/main/README.md)，先导入 SRT，交给 `AppendToTimeline` 时只传媒体对象。该路径受软件版本影响，回读不符会停止并留下新时间线供核查。
3. 先审阅新时间线，再选择达芬奇里已有的本地渲染预设 `LOCAL_PRESET`。预设决定最终编码和字幕呈现。命令会设置项目当前的渲染预设、单片模式和输出位置，使用新目录以免覆盖旧文件。按[脚本 API 的任务 ID 接口](https://gist.github.com/X-Raym/2f2bf453fc481b9cca624d7ca0e19de8)只启动刚创建的任务。`job.json` 表示已启动，完成情况以 `render-status` 的实际返回为准。

如出现通信超时，请先查看达芬奇媒体池、时间线和渲染队列，避免重复创建。用于检查的工程应保持打开，写入期间避免手动切换工程。

## 准备一次改稿

指定与达芬奇时间线对应的 videostudio 会话。下面的例子使用本机开发 API，`SESSION_ID` 为该剪辑会话的 UUID。通过管道读取会话可避免把带临时媒体链接的响应写入磁盘。

```bash
export CAMCAT_URL=http://127.0.0.1:18960
curl -fsS "$CAMCAT_URL/api/v1/editing/sessions/$SESSION_ID" |
  videostudio prepare --session - --instruction '把当前镜头换成城市夜景，保留原声'
```

1. 只接受指令中出现一次「当前镜头」。选择达芬奇 V1 的片段，以时间线起始帧为零点。直接比较帧位置，支持带非零起点和丢帧时码的时间线。
2. 复用 videostudio 的 `us_range_to_frames` 分别对齐片段起止边界。帧率、轨道或切点不一致，播放头位于空隙，都会停止生成请求。
3. 输出为 `AgentEditRequest`，可审阅后交给同一会话的 `POST /api/v1/editing/sessions/{session_id}/agent`。若会话版本已变，重新获取会话并定位镜头。命令本身不会提交请求或修改达芬奇。

## 从改稿到写入

准备 FFmpeg 和 ffprobe，确保命令行可以找到它们。下例使用共享素材目录，目录内的相对路径需与 videostudio 的 `storage_key` 一致。先把 `SESSION_ID` 和 `MEDIA_ROOT` 设为对应的会话 UUID 和素材目录。每次改稿请选一个新的工作目录。

```bash
export WORK=/data/zjr/camcat_studio/resolve_mcp/revisions/shot-01
mkdir -p "$WORK"
export SESSION_URL="$CAMCAT_URL/api/v1/editing/sessions/$SESSION_ID"
videostudio inspect > "$WORK/timeline.json"
curl -fsS "$SESSION_URL" |
  videostudio revise --session - --snapshot "$WORK/timeline.json" \
    --api-url "$CAMCAT_URL" --instruction '把当前镜头换成素材库里的城市夜景，保留原声' \
    --media-root "$MEDIA_ROOT" --output-dir "$WORK" > "$WORK/plan.json"
```

`revise` 通过原有 Agent 接口提交改稿。检索、画面复审和重选沿用 videostudio 服务器上的 LangGraph 分支，触发条件取决于服务器配置和识别出的意图。客户端核对会话、新版本、目标镜头和其他主轨片段。若改稿已提交但媒体准备失败，用最新会话执行 `plan`，避免重复提交。

如已在工作台完成改稿，可跳过 `revise`。以下命令可在 Linux 上使用保存的快照和最新会话响应离线运行。

```bash
videostudio plan --session "$WORK/session.json" --snapshot "$WORK/timeline.json" \
  --media-root "$MEDIA_ROOT" --output-dir "$WORK" > "$WORK/plan.json"
```

两条命令均可将 `--media-root "$MEDIA_ROOT"` 换成 `--download`，使用会话自带的有效公网 HTTPS 播放地址。内网对象存储请使用本地目录映射。只支持有来源和授权记录的素材库视频以及非临时生成视频。保留时限为 4 小时的上传文件不会被长期复制。当前版本支持变速，遇到额外空间变换会提示停止。

计划中的 `media_path` 指向本地 ProRes MOV，只有一条视频流。它按片段的源区间和目标帧率转码，逐帧计数后才发布。剪辑机需要能持续访问该路径。先检查视频和计划，确认播放头仍在原镜头，执行期间请保持当前时间线稳定。

```bash
curl -fsS "$SESSION_URL" |
  videostudio apply --session - --plan "$WORK/plan.json"
```

写入前核对传入的会话版本、媒体摘要、工程和片段 ID、帧率与切点。执行时创建副本，导入媒体，使用 [AppendToTimeline 的纯视频模式](https://gist.github.com/X-Raym/2f2bf453fc481b9cca624d7ca0e19de8) 指定 V2 和绝对起始帧。源范围采用 [Resolve 21 实测的左闭右开区间](https://github.com/samuelgursky/davinci-resolve-mcp/issues/82)，回读帧数与计划必须完全一致。回读还检查媒体对应关系、V1 及音轨片段布局，并尝试切回原时间线。声音校验覆盖轨道及片段结构，听感与混音仍需试听。

V2 锁定、停用、上层有重叠片段或同名副本已存在时停止。一次调用涉及多个达芬奇操作，中途失败可能留下媒体池素材或部分完成的副本。出现 `apply_uncertain` 或 `readback_failed` 时，先按提示核查副本。程序不会自动重试或删除媒体。

## 本地测试和真实联调

把 `inspect` 的输出保存为 `timeline.json`，把 videostudio 会话响应保存为 `session.json`。两份文件只在本地临时使用。显式提供快照时，客户端离线处理这两份文件。

```bash
videostudio prepare --snapshot timeline.json --session session.json \
  --instruction '把当前镜头换成城市夜景，保留原声'
```

安装 `dev` 和 `videostudio` 可选依赖后，第一条测试检查本地逻辑。将 `CAMCAT_RESOLVE_TEST_MEDIA` 指向包含 [MDN 授权视频](open-video-library.json) 的目录可同时启用真实 FFmpeg 测试。第二条测试在 Studio 已打开时间线时读取真实工程。

```bash
CAMCAT_RESOLVE_TEST_MEDIA=/data/zjr/camcat_studio/runtime/acceptance \
  python -m pytest -q apps/api/tests/unit/test_resolve_*.py tests/integration/test_resolve_export_real.py
CAMCAT_RESOLVE_EXTERNAL=1 python -m pytest -q tests/integration/test_resolve_mcp_real.py
```

只验证无界面连接时，给第二条命令加 `-k test_native_probe` 即可。若需测试打开已有工程，设置 `CAMCAT_RESOLVE_OPEN_EXTERNAL=1`、`CAMCAT_RESOLVE_PROJECT` 并使用 `-k test_native_open_project`。测试会再次独立读取当前工程，核对工程标识。

本地规划服务就绪后，可以让模型自己读取画面、发起导出并用 OpenTimelineIO 回读生成的时间线。

```bash
CAMCAT_RESOLVE_MODEL_EXTERNAL=1 CAMCAT_RESOLVE_SESSION="$WORK/session.json" \
  CAMCAT_RESOLVE_BUNDLE="$WORK/bundle" python -m pytest -q tests/integration/test_resolve_local_agent.py
```

额外的真实写入测试会改动测试工程，需显式开启。设置 `CAMCAT_RESOLVE_EXTERNAL=1` 和最新会话响应路径 `CAMCAT_RESOLVE_SESSION`，再按需单独执行相应测试。

- `CAMCAT_RESOLVE_WRITE_EXTERNAL=1` 和 `CAMCAT_RESOLVE_PLAN` 指定已审阅的计划文件，测试会创建达芬奇副本并导入媒体。
- `CAMCAT_RESOLVE_AGENT_EXTERNAL=1`、`CAMCAT_TEST_API_URL` 和 `CAMCAT_RESOLVE_INSTRUCTION` 用于提交一次真实改稿，会产生新的 videostudio 版本。
- `CAMCAT_RESOLVE_ASSEMBLY_EXTERNAL=1`、`CAMCAT_RESOLVE_BUNDLE` 和 `CAMCAT_RESOLVE_PROJECT` 用于新建时间线。另设 `CAMCAT_RESOLVE_RENDER_EXTERNAL=1`、`CAMCAT_RESOLVE_OUTPUT` 和 `CAMCAT_RESOLVE_PRESET` 会在组装后启动一个真实渲染任务并查询进度。
