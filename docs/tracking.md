# VideoStudio 目标跟踪、精细分割与成片反馈

上传视频，打开「编程剪辑」输入中文需求，或在「Shotcut 直接处理」面板选工具。导出区显示目标出现的帧数、部分未检出区间、历次实测值和采用的版本。下载 MP4 看成片，打开工程包中的 `frame-effects.json` 看实际参数。

## 可以直接试的操作

| 想要的成片 | 编程剪辑调用示例 |
| --- | --- |
| 只让穿橙色马甲的工人保留颜色 | `edit('track_pop', shot=1, target='worker in an orange vest')` |
| 保持指定人物清楚，跟随人物虚化背景 | `edit('track_focus', shot=1, target='person', pick='left')` |
| 给穿绿外套的顾客打码，成片细节保留比例上限为 45% | `edit('track_mosaic', shot=1, target='woman in a green coat', pad=3, target_detail=0.45)` |
| 从第 2 秒起跟踪框内人脸，处理到第 8 秒，固定模糊强度 | `edit('track_blur', shot=1, x=0.38, y=0.17, w=0.24, h=0.34, start_s=2, end_s=8, strength=26)` |
| 导出白色小狗、黑色背景的遮罩视频 | `edit('track_matte', shot=1, target='small black dog')` |
| 以 48% 为平均亮度目标，导出后根据测量调整 | `edit('grade', shot=1, target_luma=0.48)` |

在现有 [API 和 CLI](video-processing.md) 中也能用同一份清单。下例适合人脸模糊。手写清单时用英文目标描述，编程剪辑会把中文需求转成工具参数。

```json
{"actions":[{"tool":"track_blur","shot":1,"target":"human face","pad":5,"strength":2,"target_detail":0.35}]}
```

- 每个镜头支持一个跟踪主体或一次人像分割，放在该镜头逐帧操作的第一步。时间范围按剪切后项目帧率计算，每次跟踪最多 9000 帧。需要切换人物时先拆分镜头。
- 文本模式由 [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 提供候选，[SigLIP](https://huggingface.co/google/siglip-base-patch16-224) 复核外观。`pick` 默认 `best`，可在接近的候选间选 `left`、`right` 或 `largest`。入画前会等待，始终未找到目标则报错。
- 框选模式用处理区间第一帧的左上角 `x,y` 和宽高 `w,h`，相对输出画布取 0–1 比例，与 `target` 互斥。多个相似人、小目标或要求指定身份时，优先给框。`pad` 以输出像素为单位外扩遮罩 0–48 像素。
- [SAM 2.1 Video](https://huggingface.co/docs/transformers/en/model_doc/sam2_video) 逐帧传播遮罩。跟踪输入长边最多 960 像素。模型在本机推理，FFV1 灰度遮罩回到合成器。文本模式在丢失后尝试重新检测，另存临时记忆，原跟踪恢复时优先使用原目标。遮罩有软边，发丝和透明材质需要人工查看。
- FFmpeg 用遮罩合成目标或背景，第三方 [shotcut-mcp](https://github.com/NoBanks/shotcut-mcp) 与 MLT 负责时间线和渲染。逐帧画面已经合成进 ZIP 的 `media/fx-*.mp4`。需要独立遮罩时使用 `track_matte`。未检出时目标模糊和打码保留原画面，保色和背景虚化按整个画面都是背景处理。遮罩输出为黑色。

## 自动调整的依据

1. 每个镜头只设置一种反馈目标。`grade.target_luma` 控制抽样灰度均值，容差为 ±0.025。`target_detail` 控制模糊或马赛克区域的细节保留上限，两种目标的范围均为 0.05–0.95。跟踪模糊、打码或背景虚化省略强度和目标时默认上限为 0.45。只给 `strength` 就固定强度，同时给上限时把强度当作初值。
2. 导出后解码实际 MP4，每段均匀选取最多 32 帧。细节指标是区域内水平、垂直相邻灰度差均值相对原片的比例，跨帧取第 75 百分位。测量时避开遮罩边界，另查保护区域的变化。测量信号不足或保护区灰度绝对误差的第 95 百分位超过 8 时标为 `unmeasurable`。
3. 复用同一次导出的跟踪遮罩，最多渲染三版。仅当所有可比目标都未退步且至少一个改善时替换上一版。`met` 表示测量达标，`limit` 表示达到强度或次数限制仍需复核。标题、转场或同一镜头叠加影响对齐的画面操作时记为 `combined`，保留初始参数。
4. 编程剪辑另有视觉审片。预览和正式导出各自测量，正式结果以工程包和任务返回的 `tracking`、`feedback` 为准。`trials` 包含参数和测量值，`selected` 从 0 计。`gaps` 最多列出前八段，以处理区间首帧为 1。`visible` 只计有遮罩的帧。自动调参聚焦强度和亮度，人物身份、漏遮和复现失败仍需检查，尤其是隐私打码。

## 本地启动

在项目根目录使用独立的 Python 3.11 模型环境。依赖版本见 [requirements](../services/local_models/tracking-requirements.txt)，锁定的模型修订和 SHA-256 见 [模型清单](../infra/tracking-models.lock.json)。按机器选择对应的 PyTorch 构建。缓存、临时文件和权重放在数据盘。

```bash
root=/data/zjr/videostudio/tracking
export TMPDIR="$root/tmp" TORCH_HOME="$root/torch" HF_HOME="$root/hf"
export HF_HUB_CACHE="$HF_HOME/hub" TORCH_EXTENSIONS_DIR="$root/extensions" MPLCONFIGDIR="$root/mpl"
export XDG_CACHE_HOME="$root/cache" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$TORCH_HOME" "$HF_HUB_CACHE" "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
python3.11 -m venv "$root/venv"
"$root/venv/bin/python" -m pip install -r services/local_models/tracking-requirements.txt
"$root/venv/bin/python" scripts/prepare_tracking_models.py "$root/models"
"$root/venv/bin/python" -m services.local_models.tracking_server --models "$root/models" --port 18974
```

服务只监听本机，`GET /health` 返回 `ready` 和 `busy`。每个实例串行执行，支持 `--device cpu`。使用已有 VideoStudio 配置，在另一个终端为 API 和渲染进程设置服务地址。本机直接运行时为 `http://127.0.0.1:18974`。这次 Linux rootless Docker 使用以下配置，其他容器环境请改成容器能访问的受信任宿主地址。模型端口只供内部使用。

```bash
export VIDEOSTUDIO_TRACK_URL=http://10.0.2.2:18974
export CAMCAT_LIBRARY_RETRIEVAL_ENABLED=false
studio=(docker compose -f docker-compose.yml -f infra/compose.tracking.yml)
"${studio[@]}" up -d --wait postgres minio
"${studio[@]}" run --rm --no-deps migrate
"${studio[@]}" up -d --build --no-deps api worker render-worker web
```

同时使用 [人像分割](video-processing.md) 或 [Remotion](code-agent.md) 时保留对应的 Compose 文件。只做亮度或矩形区域的反馈时使用现有渲染环境即可。`POST /v1/mask` 接收区间视频和选择条件。每次提交最多 512 MiB，调用方等待上限 1200 秒，渲染任务另受项目超时约束。

## 复现

使用 API 的 Python 3.12 环境并配置好 [Shotcut](videostudio.md)。以下命令从宿主机运行。准备 [Long-RVOS](https://huggingface.co/datasets/iSEE-Laboratory/Long-RVOS) 验证集中的 `JPEGImages`、`Annotations` 和 `meta_expressions.json`。另下载 [Intel IoT sample-videos](https://github.com/intel-iot-devkit/sample-videos) 中 `scripts/benchmark_long_edits.py` 列出的五个 MP4。每次选新的输出目录。

```bash
export PYTHONPATH=apps/api:.
export VIDEOSTUDIO_TRACK_URL=http://127.0.0.1:18974
root=/data/zjr/videostudio/tracking
python -m scripts.benchmark_tracking "$root/valid" "$root/paired"
python -m scripts.score_tracking "$root/paired"
python -m scripts.benchmark_long_edits "$root/inputs" "$root/exports"
python -m scripts.score_long_edits "$root/exports"
export VIDEOSTUDIO_TRACK_MEDIA="$root/inputs/head-pose-face-detection-female.mp4"
python -m pytest tests/integration/test_tracked_video_external.py
```

13 个序列固定为 6 个开发样本和 7 个评估样本。取目标 1 从首个标注开始的所有可用帧，按 5 fps 重建，固定短语与首帧标注外接框分别运行。评分排除提示帧，先在可见标注上算每条视频的平均 IoU、轮廓匹配 F 值，再逐视频等权平均。轮廓容差为图像对角线的 0.8%。另参考 [Long-RVOS 论文](https://arxiv.org/abs/2505.12702) 计算时间和时空重叠，缺少该目标标注视为离画。该子集和短语用于本地回归。

五段长片测试保存首版、最终版和参数记录。`score_long_edits` 独立解码检查帧数与画幅。工地和商场各取 12 处人工选点，比对马甲的色彩保留、头部与远处货架的像素变化。其他三条每秒取一帧，测整体亮度、人脸中心纹理及远处墙面的变化、圆桌白色遮罩面积。结果写入 `pixel-audit.json`。这些坐标仅对应指定原片、起点及画幅。
