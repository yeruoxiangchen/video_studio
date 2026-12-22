# VideoStudio 编程剪辑

在剪辑助手中打开「编程剪辑」，输入需求并发送。确认画面后，打开「剪辑程序与审片记录」查看 Python 和每次反馈。再次输入要求可继续改同一个工程。需要源工程时，从导出卡片下载 ZIP。

## 让助手试几种剪法

在编程剪辑里，把「两版择优，」或「三版择优，」放在需求开头。比如上传两条视频后输入下面这句。

> 两版择优，直接调用 Shotcut MCP，让第一个镜头和下一个镜头自然叠化，时长由你决定，保留顺序。

「多版择优」与三版相同。每次从同一工程版本写程序，逐个执行、渲染、审片。已通过的操作组合和字节完全相同的成片会去重。最多尝试五次，只保存获选程序和比较记录。没有合格版本时保留原工程。固定脚本只执行一次，明确指定参数或可用素材有限时也可能只得到一版。

两两比较时分别观察开头、中段和结尾，再同步播放并交换位置。中段优先包含改动的转场、特效或标题。每次最多取 15 秒。每个维度只有两次偏好一致才计票。用户明确要求连续动作、等长短片完整取样且一版几乎全程静止时，优先保留运动版本。其余按有效净票选择，平票留先通过的程序。单个叠化还会比对转场中三个时刻的像素和源帧，避免稀疏抽帧漏掉短转场。

[旁白成片](narrated.md)会保留不同的分镜与低分辨率视频，适合对照长素材的不同讲法。

## 可以直接试的需求

- 直接调用 Shotcut MCP，把第二个镜头移到最前面，给移动后的镜头整体提亮 10%，再和下一个镜头叠化 0.3 秒。
- 自定义逐帧特效。从画面中央向外扩张一圈黄色圆环，初始半径为画面高度的 10%，每秒增加 5%，保留原片和原声。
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

## 让程序读取工程，再写特效

开启「编程剪辑」后，用自然语言提出需求即可。展开「剪辑程序与审片记录」可以核对模型本轮调用的原生工具、生成的代码和审片意见。下面的程序先查询真实工程，给第一段加可编辑的原生滤镜，再逐帧绘制一个红色圆点。

```python
clips = shotcut("get_timeline")["clips"]
shotcut("apply_filter", producer_id=clips[0]["producer_id"],
        filter_name="brightness", params={"level": 1.1})

def effect(frame, t):
    h, w = frame.shape[:2]
    cv2.circle(frame, (int(w * (t / 4 % 1)), h // 2), max(2, h // 50), (0, 0, 255), -1)
    return frame

edit("python_fx", shot=1)
```

- 每次尝试都会用当前主轨片段创建临时 Shotcut 工程。模型可以直接调用 `get_timeline`、`project_info`、`move_clip`、`remove_clip`、`trim_clip`、`apply_filter`、`set_transition`、`append_text_overlay`。路径、工程创建、素材导入和交付由工作台管理。先移动或删除镜头，再剪切和添加滤镜。移动后重新查询镜头顺序。上轮保留的效果在合并草稿时按镜头身份继承。
- `effect(frame, t)` 每次收到一帧可写的 BGR uint8 数组，`t` 为镜头内秒数，从零起算。返回与输入同形状的数值数组。支持向量运算、切片、条件语句和部分 [NumPy、OpenCV 函数](../apps/api/camcat/domain/pixel_code.py)。按画面宽高计算位置，以适应预览和正式导出的分辨率。每个程序定义一个函数，可用于多个镜头或时间段。允许一个固定次数的循环，例如 `for i in range(8)`，次数须为 1 至 64 的整数常量。
- 自定义处理位于画布适配之后、常规逐帧工具及原生滤镜之前。沿用 `first_frame`、`last_frame` 或 `start_s`、`end_s` 控制范围。音轨通过原来的 FFmpeg 图处理。预览按请求核对改动区域的重心、宽度变化速度、指定颜色和通道移动方向。代码异常、非法输出或整个区间的像素都没变化会触发重新编程。
- 自定义处理使用 Linux 子进程，依赖 `libseccomp.so.2`。载入库后启用系统调用白名单，关闭文件打开、网络访问和新进程创建。单镜头上限为 9000 帧，每帧最多 8,847,360 像素。子进程使用 90 秒 CPU 时间预算和 1.5 GiB 虚拟地址空间上限。请在隔离的工作容器里处理模型代码。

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
3. [Monty](https://github.com/pydantic/monty) 运行剪辑脚本。脚本读取 `shots`，通过 `shotcut` 直接调用外部 stdio MCP 服务，再根据工具的实际返回值继续执行。已有的 `arrange`、`edit` 和 `clear_effects` 入口继续可用。工作台把可复现的变更合入当前版本的草稿。
4. 视觉模型抽样检查渲染预览，程序校验可识别的区间、亮度参数、叠化时长、音频峰值等。按分镜完整选片时，先对照每个镜头的时段审片。发现不符或看不清的地方，再单独回放对应片段。只有复看仍发现明确冲突才要求换片。短叠化可能落在两次采样之间，因此额外用帧数核对重叠时长。编程环节最多尝试三次，每次从相同快照开始。三次未通过就保留原版本。
5. 通过后写入 `state.metadata.code_revision`，记录源码、效果、审片反馈及时间线摘要。版本冲突返回 HTTP 409。回退创建新版本，恢复当时的源码与效果。普通剪辑改动时间线后，旧程序不再自动套用。
6. 从 `completed` 事件取得 `render_job_id`，通过 `GET /api/v1/jobs/{id}` 查看结果。成功后读取 `result.download_url` 和 `result.shotcut_download_url`。

## 工程与边界

逐帧编辑示例和坐标约定见[视频处理](video-processing.md)。模型可读取每个镜头的 `fps` 和 `frame_count`。单镜头、单效果且前后时钟可对齐时，复检同时读取关键帧和邻帧的亮度、色度与画面差异。明确的帧段或移动起止位置与计划冲突时会带着原因重新规划。

- 一次处理 1 至 64 个主轨镜头，最多 8 次时间线操作、32 个效果。针对完整原片的叙事排序最多对 16 段作首尾比对，分镜并排对照最多 8 格。存在联动音轨、字幕轨或转场时，单独重排主轨和删除整段时间线会被拒绝。
- 只有按原顺序还原片段时才使用整段的声音衔接优化。独立录制、重复配乐或更换过音轨的片段可能缺少有效的衔接线索，建议核对人物动作和故事顺序。
- 单镜头横移复检会参考实际背景位移。启用 `CAMCAT_CAMERA_GENERATION_ENABLED` 与 `CAMCAT_GENERATED_DEPTH_GUIDE_ENABLED` 且提供 minWM 和深度生成后端时，最长 5 秒的明确横移修复可先生成运镜样片，再用深度引导重拍。参考图和相机引导互斥。已有授权运镜参考另由 `CAMCAT_MOTION_REFERENCE_ENABLED` 控制。
- 解压后使用 Shotcut 打开 `edit.mlt`。有配音、字幕或复杂轨道的原时间线会先合成底片。ZIP 包可能保留裁掉的素材，分享前请核对内容。临时原片及关联工程沿用四小时有效期。
- `program.txt` 保存本轮源码，`revision.json` 保存原生调用顺序、参数和审片记录。导出重放已确认的操作，只在隔离子进程里按交付分辨率重新计算已审核的逐帧函数。
- 指定 Remotion 时，通过 OpenTimelineIO 和官方 CLI 导入分镜、混音并渲染。在 `remotion/` 执行 `npm ci`、`npm run dev`，打开 `VideoStudio` 合成。可以继续编写 React 图层。原生标题和叠化可在 Shotcut 工程中修改。逐帧效果已合成到素材，调整这些参数需用原片在 VideoStudio 重新导出。

## 回归入口

- `tests/integration/test_direct_shotcut.py` 在外部 Shotcut MCP 进程验证重排后的 ID、跨工具参数、动态反色和音轨保留。设置 `CAMCAT_RESOLVE_TEST_MEDIA` 指向包含 `mdn-cc0-flower.mp4` 的目录。`apps/api/tests/unit/test_program_effect.py` 覆盖逐帧代码的允许范围、时间窗和画面测量。
- 浏览器用例 `Code Agent directly edits Shotcut` 使用至少 4 秒、顶部没有红色物体的原片。用例检查工具记录，再解码 MP4，检查第 1 秒和第 3 秒的红条宽度是否分别接近画宽的 20% 和 60%。
- 试用新的变形效果时，可输入「自定义逐帧特效。让画面像水波一样左右扭动，每一行的水平偏移按正弦波变化，一个画面高度内恰好两个波长，振幅是画面宽度的 4%，相位每秒增加一圈。越界像素从另一侧循环补入。」在 `program.txt` 中核对模型计算的位移，再检查主体在不同高度的位移方向和周期。
- `apps/api/tests/unit/test_code_agent.py` 覆盖实际 Python 执行、参数校验、时间线继承、镜头顺序和审片逻辑。
- `tests/integration/test_code_session.py` 使用 `VIDEOSTUDIO_TEST_API` 和 `CAMCAT_RESOLVE_TEST_MEDIA/mdn-cc0-flower.mp4` 测试真实连续编辑、冲突与回退。
- `tests/integration/test_shotcut_external.py` 和 `tests/integration/test_code_project.py` 使用真实外部进程。后者还需设置 `VIDEOSTUDIO_REMOTION_TEMPLATE`、`VIDEOSTUDIO_REMOTION_NODE`、`VIDEOSTUDIO_REMOTION_BROWSER`，对应工具目录的 `remotion`、`node`、`browser/chrome-headless-shell`。
- `apps/web/e2e/videostudio.spec.ts` 中的 Code Agent 用例通过浏览器上传、剪辑、播放和下载工程。设置 `VIDEOSTUDIO_CODE_TEST=1`、`CAMCAT_E2E_BASE_URL`、`CAMCAT_E2E_API_BASE` 以及指向原片的 `VIDEOSTUDIO_E2E_MEDIA`。

## 精确编辑和多素材合成

- 在新项目里，明确的单镜头帧区间、秒区间、左右分区以及带位置的移动加滤镜可以直接编译为可检查的程序。分段降音量和黑白效果能分别保留各自时间范围。未能完整识别的复合要求继续由代码模型规划。
- 输入「调用 Shotcut MCP 把最后一个镜头移到最前面，只把调整后排第二的镜头左右镜像」。程序先移动、重读时间线，再按移动后的位置应用镜像。上下翻转与左右镜像使用不同工具。
- 对 90 秒内、未变速、时间戳与恒定帧率吻合的单镜头，明确要求自动剪掉纯黑故障时可检测唯一的内部黑场。多处黑场或片头片尾黑场需要指定时间。检查按 96×54 亮度下采样，亮度低于 12 的像素超过 98.5% 且连续至少 0.18 秒才记为候选。
- 单镜头人物请求可以通过自然语言选取跟踪打码或主体保色。指定衣服颜色时，先找整个人，再用衣着文字与局部颜色排除冲突候选。多个同色目标仍建议明确位置或给起始框。主体保色会检查预览是否大面积变白或变黑，分段去色会单独核对边界内外帧。
- 人物入画后，检测器可能需要等待几帧才能看清衣服。首次定位后，跟踪服务用独立的 SAM 记忆向前回看最多 3 秒，RGB 帧与待写遮罩的预算为 192 MiB。相邻遮罩的重叠、面积或衣着颜色不符合条件时停止。工程跟踪记录中的 `backfilled_frames` 给出补回的帧数，`first` 从 1 开始计数。隐私打码仍需逐帧复核进出画面与遮挡位置。
- 模型生成的逐帧代码中，NumPy 两个切片原地交换可能因共享内存而覆盖原值。执行前会识别形如 `a[:,:,0], a[:,:,2] = a[:,:,2], a[:,:,0]` 的对称赋值，将右侧两个切片分别复制，工程保存修正后的实际程序。
- 本地脚本还可以使用[多素材时间线与局部返修](composition.md)进行商业短片合成，输出可继续修改的工程、MP4 和 EDL。

### 用有颜色的素材做回归

`scripts/benchmark_scoped_edits.py` 使用同一段 30 fps、90 帧的视频，分别测试限时去色、左右分区和中部独立通道操作。它比较实际解码画面和参考结果，同时统计原片直接交付会得到的误差。原片与目标太接近时标为 `inconclusive`，避免误计为成功。

```bash
PYTHONPATH=apps/api:. python -m scripts.benchmark_scoped_edits \
  --api http://127.0.0.1:18960 --source "$corpus/flower.mp4" --out "$results"
```

每项生成独立工程和成片，`scores.jsonl` 记录目标区域与受保护区域的最坏单帧平均绝对误差。缩放到最长边 480 像素后，允许的误差上限分别为 10 和 7，颜色通道范围为 0 到 255。使用画面变化明显且颜色丰富的素材。

交换通道时，额外统计目标区域里原始红蓝差值至少为 32 的像素。至少 90% 的这些像素应当出现红蓝强弱关系反转，记录在 `reversed_fraction` 中。缺少这类像素，或原片在目标区域的最坏单帧平均误差不超过 10 时，结果记为 `inconclusive`。

## 比较机制的回归测试

按[长片回放说明](narrated.md#真实长片回放)准备四部黄石原片。下面的命令直接调用配置好的视频审片服务。每次指定空的新目录。

```bash
python scripts/benchmark_program_judge.py "$MEDIA" "$RESULTS"
```

每部原片取三个有时间标注的片段，每段三秒。分别生成逐镜定格、只保留左上九分之一、镜头逆序和完全相同四种对照。保持镜头内部时间正向。前面三项按目标维度统计选对、选错和弃权。相同画面要求三个维度均无稳定偏好。每个目录的 `judgments.json` 记录两次意见、每个时间段的观察、模型票，以及运动检查生效后的判断。原始 `range` 题的首镜跨了切点，专门保留作困难样例。`range_safe` 只将首镜入点从 20 秒移到 22.4 秒，单列观察。四部素材都参与过开发分析。这组题检查已知差异的识别，观众偏好可用回放页的盲选另行收集。

运行 `tests/integration/test_program_comparison.py` 需提供配置完毕的对象存储、文本和视觉服务及 Shotcut MCP。给 `VIDEOSTUDIO_AUDITION_MEDIA` 指定目录，其中放入 `clip-bison.mp4` 和 `clip-water.mp4`。两段都取对应原片 12.3 秒起的四秒，640×360、30 fps，保留音频。
