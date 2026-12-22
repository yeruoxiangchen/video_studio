# VideoStudio 编程剪辑

在剪辑助手中打开「编程剪辑」，输入需求并发送。确认画面后，打开「剪辑程序与审片记录」查看 Python 和每次反馈。再次输入要求可继续改同一个工程。需要源工程时，从导出卡片下载 ZIP。

## 可以直接试的需求

- 生成一段 3 秒横屏短片。固定机位拍早晨木桌上的白色陶瓷杯，杯口有细细的热气向上飘。直接导出。
- 制作一条横屏风光短片，只用生成画面。两个镜头各 3 秒，转场前总时长 6 秒。先展示朝阳照亮的雪山山峰，再展示一艘红色小船漂在平静的湖面上。无字幕，无配乐。两个镜头之间加 0.5 秒叠化。用 Remotion 导出成片。
- 上传两段素材后输入「先展示锦鲤游动，再切到热茶杯。只给平均画面亮度最低的镜头提亮 10%，两个镜头之间加 0.5 秒叠化。用 Remotion 导出成片」。
- 上传一段原片后输入「第一个镜头只保留第 0.5 秒到第 3.5 秒，给这个镜头提亮 10%，导出」。下一轮输入「删除时间线第 1 秒到第 2 秒，其他画面沿用上次调色」。
- 对已有草稿输入「自动审片并修复，目标是先出现红花再出现白花，只使用上传素材」。需要人工确认时加上「只看预览，暂不导出」。

从多条上传素材中按分镜选片时，可以直接粘贴下面的需求。镜头编号从 1 开始，每格选择一段原片。

```text
从上传的素材里选 2 段，每段完整保留，不重复，保持原速。直接硬切，不加字幕，不加配乐。导出成片。

### 镜头 1
- 描述：清晨的雪山上有阳光照下来。

### 镜头 2
- 描述：一艘红色小船漂在湖面上。
```

## 运行

沿用已配置的文本、视频理解、存储和渲染服务。开启 `CAMCAT_VIDEOSTUDIO_MCP_ENABLED=true`。只使用上传文件和生成服务时可设置 `CAMCAT_LIBRARY_RETRIEVAL_ENABLED=false`。生成还需要配置 `CAMCAT_VIDEO_GENERATION_URL`、`CAMCAT_VIDEO_GENERATION_MODEL`。检索服务离线时，工作台不能从素材库补片。

常规导出使用社区 [shotcut-mcp](https://github.com/NoBanks/shotcut-mcp) 0.2.1 和 MLT。Dockerfile 安装运行依赖。宿主机开发可使用 Python 3.12 安装 `pip install -e '.[videostudio]'`，确保 FFmpeg、ffprobe 和 melt 可执行。如使用 Shotcut 自带的 melt，可设置 `VIDEOSTUDIO_MELT_BIN` 为其绝对路径。

Remotion 导出可选。Linux 下准备 Node.js 22.13+、npm 和 Chrome Headless Shell 所需系统库，选择全新的运行目录。下列命令以已经配置好的项目为例，首次准备会下载依赖。后续复用运行目录时只需设置路径并加载 Compose 配置。

```bash
export VIDEOSTUDIO_REMOTION_DIR=/data/zjr/videostudio/remotion-4.0.551
scripts/prepare_remotion.sh
```

也可以在准备前用 `VIDEOSTUDIO_HEADLESS_SHELL` 指向现有 `chrome-headless-shell` 可执行文件。准备脚本会保留浏览器同目录的配套文件。Compose 以只读方式挂载工具目录，渲染缓存按任务隔离。

已配好项目的 `.env`、数据目录并直连模型服务时，可按下面的方式启动。主 Compose 文件默认依赖 Milvus，这里用 `--no-deps` 跳过检索服务，先单独启动数据库和对象存储，执行迁移。仅使用 Shotcut 时，把第一行改成 `studio=(docker compose -f docker-compose.yml)`。

```bash
studio=(docker compose -f docker-compose.yml -f infra/compose.remotion.yml)
export CAMCAT_LIBRARY_RETRIEVAL_ENABLED=false CAMCAT_VIDEOSTUDIO_MCP_ENABLED=true
"${studio[@]}" up -d --wait postgres minio
"${studio[@]}" run --rm --no-deps --build migrate
"${studio[@]}" up -d --no-deps --build api worker render-worker web
```

使用项目内模型网关时还需启动 `provider-gateway`。已启用素材库的完整部署可按项目原有方式启动，额外加载 `infra/compose.remotion.yml` 即可。

## 请求和执行

向 `POST /api/v1/editing/sessions/{session_id}/agent/stream` 发送当前版本。前端开关对应 `code_mode`，也可在指令开头写「编程剪辑」。手动传入的 `shotcut_plan` 与编程剪辑互斥。

```json
{
  "base_version": 1,
  "code_mode": true,
  "instruction": "第一个镜头只保留第0.5秒到第3.5秒，提亮10%，导出成片。"
}
```

1. LangGraph 读取当前项目。创作任务复用原有分镜、项目素材、可选检索、生成和混音。导演先看初剪，按问题发起换片、重排、生成或字幕调整，比较两个版本。尚有问题时保存草稿并暂停自动发布。
2. 读取实际视频帧的亮度以及已分析的动作、构图和对白。模型可写循环与条件。明确指定先后关系时，先排镜头再按新编号调色。还原打乱的剧情时，先根据首尾字幕和原声衔接对片段分组。匹配充分时由 SciPy 选择声音衔接最平滑的顺序，其他情况交给模型按剧情排序。分镜选片会用视频并排对照来检查候选。
3. [Monty](https://github.com/pydantic/monty) 在子进程中运行受限 Python。脚本获得 `shots` 和 `arrange`、`edit`、`clear_effects` 三个入口。脚本只能提出操作，不能直接访问宿主文件、网络或项目凭据。工作台用会话内的 MCP 工具修改草稿，用独立 stdio 进程运行外部 Shotcut MCP。
4. 视觉模型抽样检查渲染预览，程序校验可识别的区间、亮度参数、叠化时长、音频峰值等。按分镜完整选片时，先对照每个镜头的时段审片。发现不符或看不清的地方，再单独回放对应片段。只有复看仍发现明确冲突才要求换片。短叠化可能落在两次采样之间，因此额外用帧数核对重叠时长。编程环节最多尝试三次，每次从相同快照开始。三次未通过就保留原版本。
5. 通过后写入 `state.metadata.code_revision`，记录源码、效果、审片反馈及时间线摘要。版本冲突返回 HTTP 409。回退创建新版本，恢复当时的源码与效果。普通剪辑改动时间线后，旧程序不再自动套用。
6. 从 `completed` 事件取得 `render_job_id`，通过 `GET /api/v1/jobs/{id}` 查看结果。成功后读取 `result.download_url` 和 `result.shotcut_download_url`。

## 工程与边界

逐帧编辑示例和坐标约定见[视频处理](video-processing.md)。模型可读取每个镜头的 `fps` 和 `frame_count`。单镜头、单效果且前后时钟可对齐时，复检同时读取关键帧和邻帧的亮度、色度与画面差异。明确的帧段或移动起止位置与计划冲突时会带着原因重新规划。

- 一次处理 1 至 64 个主轨镜头，最多 8 次时间线操作、32 个效果。针对完整原片的叙事排序最多对 16 段作首尾比对，分镜并排对照最多 8 格。存在联动音轨、字幕轨或转场时，单独重排主轨和删除整段时间线会被拒绝。
- 只有按原顺序还原片段时才使用整段的声音衔接优化。独立录制、重复配乐或更换过音轨的片段可能缺少有效的衔接线索，建议核对人物动作和故事顺序。
- 单镜头横移复检会参考实际背景位移。启用 `CAMCAT_CAMERA_GENERATION_ENABLED` 与 `CAMCAT_GENERATED_DEPTH_GUIDE_ENABLED` 且提供 minWM 和深度生成后端时，最长 5 秒的明确横移修复可先生成运镜样片，再用深度引导重拍。参考图和相机引导互斥。已有授权运镜参考另由 `CAMCAT_MOTION_REFERENCE_ENABLED` 控制。
- 解压后使用 Shotcut 打开 `edit.mlt`。有配音、字幕或复杂轨道的原时间线会先合成底片。ZIP 包可能保留裁掉的素材，分享前请核对内容。临时原片及关联工程沿用四小时有效期。
- `program.txt` 是本轮在工作台内运行的 Python，`revision.json` 是对应审片记录。导出使用已确认的操作，不会再次执行存档代码。
- 指定 Remotion 时，通过 OpenTimelineIO 和官方 CLI 导入分镜、混音并渲染。在 `remotion/` 执行 `npm ci`、`npm run dev`，打开 `VideoStudio` 合成。可以继续编写 React 图层。原生标题和叠化可在 Shotcut 工程中修改。逐帧效果已合成到素材，调整这些参数需用原片在 VideoStudio 重新导出。

## 回归入口

- `apps/api/tests/unit/test_code_agent.py` 覆盖实际 Python 执行、参数校验、时间线继承、镜头顺序和审片逻辑。
- `tests/integration/test_code_session.py` 使用 `VIDEOSTUDIO_TEST_API` 和 `CAMCAT_RESOLVE_TEST_MEDIA/mdn-cc0-flower.mp4` 测试真实连续编辑、冲突与回退。
- `tests/integration/test_shotcut_external.py` 和 `tests/integration/test_code_project.py` 使用真实外部进程。后者还需设置 `VIDEOSTUDIO_REMOTION_TEMPLATE`、`VIDEOSTUDIO_REMOTION_NODE`、`VIDEOSTUDIO_REMOTION_BROWSER`，对应工具目录的 `remotion`、`node`、`browser/chrome-headless-shell`。
- `apps/web/e2e/videostudio.spec.ts` 中的 Code Agent 用例通过浏览器上传、剪辑、播放和下载工程。设置 `VIDEOSTUDIO_CODE_TEST=1`、`CAMCAT_E2E_BASE_URL`、`CAMCAT_E2E_API_BASE` 以及指向原片的 `VIDEOSTUDIO_E2E_MEDIA`。
