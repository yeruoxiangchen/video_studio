# videostudio MCP

## 在原工作台里使用

Compose 默认设置 `CAMCAT_VIDEOSTUDIO_MCP_ENABLED=true`。更新 API 镜像和网页后，在原来的「剪辑需求」输入框发指令。直接运行 Python 服务时安装 `pip install '.[videostudio]'` 并显式开启同名环境变量。设为 `false` 可切回原有的直接调用路径。

1. 上传至少四秒的素材，等分析完成后进入编辑计划。可以输入「把第1个镜头裁剪到0.4秒至3.4秒，再在0.4秒到2.6秒添加字幕『风吹花开』」。空时间线会按上传顺序把每条原片作为一个镜头。裁剪时间相对当前镜头，字幕时间相对剪完后的时间线。
2. 在同一项目继续输入「在第0秒到0.3秒添加字幕『春天』，然后导出视频」。每轮成功编辑只新增一个版本。时间范围、字幕重叠或版本冲突会阻止整轮写入。导出任务通过原渲染队列回到网页。
3. 在空项目输入「生成一段2秒横屏视频，固定机位，一朵白色小花在微风里轻轻摇动。不要字幕，导出视频」。生成需要工作台的规划、视频生成和视觉质检服务。已有的生成策略、质检和重试仍由 LangGraph 控制。

工作台使用 MCP SDK 的进程内传输。每次请求只绑定当前会话，模型可从实际工具列表选择裁剪、替换画面、叠化和添加字幕。最多执行八步。模型只接收镜头编号、素材 ID 和时间等摘要。生成与导出由图中相应节点授权。工具记录出现在网页执行记录和 `GET /api/v1/graph-runs/{id}` 的 `node_trace[].mcp_calls`。

浏览器用例在 `apps/web/e2e/videostudio.spec.ts`。用 `VIDEOSTUDIO_E2E_MEDIA` 指向授权视频。要运行实际生成用例，另设 `VIDEOSTUDIO_E2E_GENERATE=1`。在 `apps/web` 下运行 `npm run e2e -- videostudio.spec.ts`。测试连接的网页和 API 地址分别由 `CAMCAT_E2E_BASE_URL` 和 `CAMCAT_E2E_API_BASE` 指定。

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
