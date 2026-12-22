# VideoStudio 逐帧处理与成片验收

要跟随物体轮廓处理画面，或按成片反馈调亮度、模糊和打码强度，参见 [目标跟踪与成片反馈](tracking.md)。

## 直接使用

上传视频后进入编辑计划。选「Shotcut 直接处理」，在「处理方式」里选效果。「应用范围」可选整个镜头、单帧、指定帧段或镜头内秒数。点击「添加操作」后按参数导出。也可以开启「编程剪辑」，直接输入需求。

- 只把第一个镜头的第 36 帧变成黑白，其他帧和原声保留。
- 从 0.5 秒到 2.5 秒，模糊画面正中间的区域，宽高各占一半。
- 以镜头 1 为主画面，镜头 2 作为画中画，左边距从 5% 匀速移到 55%，宽高各占 40%。
- 把第一个镜头从 1 秒到 2 秒的音量降低 12 分贝，画面保持原样。

下例是同一份操作清单的三种用法。在 [CLI](videostudio.md) 中作为 `--plan` 文件，在 `POST /api/v1/editing/sessions/{id}/agent/stream` 中作为 `shotcut_plan` 字段，或在编程剪辑中通过 `edit('工具名', shot=1, ...)` 调用。API 仍需提交 `base_version` 和 `instruction`。明确的操作清单与 `code_mode=true` 分别使用。

```json
{
  "actions": [
    {"tool":"grade","shot":1,"first_frame":31,"gain":0.7},
    {"tool":"mosaic","shot":1,"start_s":1.5,"end_s":2.5,"x":0.1,"y":0.25,
     "w":0.3,"h":0.4,"to_x":0.55,"strength":24},
    {"tool":"pip","shot":1,"source_shot":2,"x":0.65,"y":0.06,"w":0.3,"h":0.3}
  ]
}
```

### 坐标和执行顺序

1. 先剪切和重排。镜头与帧号都从 1 计。帧号按项目帧率计算，原片与项目帧率不同会先重采样。帧段包含末帧，单填 `first_frame` 只改一帧。秒数区间含起点、不含终点。30 fps 的第 31 帧对应 1 秒。
2. 以剪切后的顺序指定 `shot` 和 `source_shot`。图层镜头只提供画面，声音来自主镜头。图层从指定区间的首帧入场，过短时停在最后一帧。图层编号在本轮处理过程中保持稳定。图层本身不能同时作为处理目标。
3. 先做人像分割，然后按顺序应用画面效果。变速、倒放、定格使用变速前的时间范围，每个镜头三选一。最终进入 Shotcut 的主轨跳过图层素材。原生亮度、裁边、淡入淡出和转场应用在处理过的镜头上。最后按成片时间加标题。
4. 下载 MP4 或解压 ZIP。原生滤镜和转场可在 `edit.mlt` 中编辑。逐帧效果已合成到 `media/fx-*.mp4`，`frame-effects.json` 记录操作和主轨编号映射。修改这些参数需要原素材。工程及相应视频遵循项目的保留规则。

| 操作 | 主要参数 |
| --- | --- |
| `grade` | `gain`、`contrast`、`saturation` 为 0–3 倍，`gamma` 为 0.1–4，默认均为 1 |
| `track_blur`、`track_mosaic`、`track_pop`、`track_focus`、`track_matte` | 按描述或起始框跟踪单一主体。依次为模糊目标、马赛克、保留主体颜色、虚化背景、输出黑白遮罩。需启动[跟踪服务](tracking.md) |
| `mono`、`invert`、`sepia`、`vintage`、`sharpen`、`denoise`、`vignette` | 黑白、反色、褐色、复古、锐化、降噪、暗角 |
| `blur`、`mosaic` | `strength` 为 2–96 的整数，表示输出像素尺度。矩形由左上角 `x,y` 与宽高 `w,h` 定义，均为画面比例。可填 `to_x,to_y` 线性移动。运动轨迹由端点决定 |
| `mirror`、`flip`、`rotate`、`zoom` | 左右镜像、上下翻转、顺时针从 `degrees` 到 `end_degrees`、围绕 `x,y` 从 `start_zoom` 到 `end_zoom` 放大 1–8 倍。旋转保持画布大小 |
| `pip`、`chroma_key` | 复用矩形与 `source_shot`，图层等比填充并居中裁切。可调 `opacity`，抠像可设 `key` 与 `similarity` |
| `background_gray`、`background_blur`、`background_replace` | 前景为人，背景去色、虚化或换成 `source_shot`。建议复核发丝、遮挡与快动作。每个镜头上限 9000 帧 |
| `speed`、`reverse`、`freeze`、`audio_gain` | `rate` 0.25–4 倍，音频随速保音高。慢放通过重采样补帧。倒放反转音画且限制缓冲区大小。定格保留原声。增益 `db` 范围为 −96 至 +12 |

### 外部依赖

时间线、转场、标题和最终渲染经第三方 [shotcut-mcp](https://github.com/NoBanks/shotcut-mcp) 与 MLT 执行。VideoStudio 把受限操作编译成 FFmpeg 滤镜，模型没有任意滤镜、文件路径或命令执行接口。普通滤镜只需已有依赖。人像背景处理另需 [OpenCV Zoo PP-HumanSeg](https://huggingface.co/opencv/human_segmentation_pphumanseg) 的 ONNX 权重。

```bash
MODEL=$(python scripts/prepare_portrait_model.py /data/zjr/videostudio/models)
export VIDEOSTUDIO_SEGMENTER="$MODEL"
export CAMCAT_LIBRARY_RETRIEVAL_ENABLED=false
studio=(docker compose -f docker-compose.yml -f infra/compose.portrait.yml)
"${studio[@]}" up -d --wait postgres minio
"${studio[@]}" run --rm --no-deps migrate
"${studio[@]}" up -d --build --no-deps api worker render-worker web
```

用 [编程剪辑](code-agent.md) 中的 Remotion 配置时再叠加 `-f infra/compose.remotion.yml`。模型按 SHA-256 校验并只读挂载。缺少模型时返回配置错误。人像分割、移动矩形与绿幕抠像分别针对人像、用户指定轨迹和纯色背景。涉及隐私时请人工逐帧确认遮挡。

## 复现成片评测

这是项目自建的功能评测。判断依据是解码后的画面和波形。使用相同操作重复处理不同素材可以暴露分辨率、颜色和运动差异，分数不能直接代表创意、美感或公开榜单排名。

从项目根目录运行。设置好 `PYTHONPATH=apps/api:.` 和上面的模型变量。下载 [Intel sample-videos](https://github.com/intel-iot-devkit/sample-videos) 中 `scripts/frame_fx_corpus.py` 的 `EXTRACTS` 所列原文件和 [MDN flower](https://github.com/mdn/interactive-examples/tree/13024db581b08fae11a0ca229497198b9b0534e7/live-examples/media/cc0-videos)，花朵文件命名为 `mdn-cc0-flower.mp4`。本机保留的 `narration.wav` 和六段自生成素材可选。重跑原协议可直接复用本轮 `corpus/` 和 `sources.json`。每轮指定新的输出目录。

```bash
export PYTHONPATH=apps/api:.
export NUMPY_MADVISE_HUGEPAGE=0
root=/data/zjr/videostudio/my-eval
python -m scripts.frame_fx_corpus "$root/inputs" "$root/corpus"
python -m scripts.benchmark_frame_fx "$root/corpus" "$root/renders" --workers 3
python -m scripts.score_frame_fx "$root/corpus" "$root/renders"
python -m scripts.benchmark_frame_agent --api http://127.0.0.1:18960 "$root/corpus" "$root/agent"
```

- 初始化时可给 `frame_fx_corpus` 增加 `--takes 目录`，该目录内为 `take-1.mp4` 至 `take-6.mp4`。仅运行一类时给 `benchmark_frame_fx` 增加 `--only region` 等参数。
- `protocol.json` 固定目标区间、位置和工具。每个输入先用同一导出链路生成原样对照。评分器比较修改区与保护区、缩放和旋转关键帧、前景和背景人工框、时序映射、增益和变速后的音调。对照片也参加评分，用来发现假通过。
- `scores.json` 中每个案例只计一次。音轨为空、目标区纹理或色度不足时可能不足以量化目标，仍按未通过记录。规则和阈值见 `scripts/score_frame_fx.py`。
- `benchmark_frame_agent` 单独走真实上传、分析、语言指令、Monty 编程、预览复检、版本落库、渲染和下载。每个需求从独立会话开始。保存实际脚本、审片意见、项目 ZIP、MP4 及 `scores.jsonl`。按工作台默认画布导出，评分降采样到长边 512，像素强度在不同画布下的可见程度会变。
- 设置 `VIDEOSTUDIO_FRAME_TEST=1` 与 `VIDEOSTUDIO_E2E_MEDIA` 可运行浏览器单帧用例。它检查面板与编程剪辑导出的指定帧和左右邻帧。
