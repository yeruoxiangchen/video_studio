# VideoStudio 分镜创作 Plus

新建空项目，点「分镜创作 Plus」，输入要拍的内容。也可以直接把「自动创作 Plus，」写在剪辑需求开头。上传一张参考图会指定第一镜的起始画面。

- **文字创作**  自动创作 Plus，生成一条 4 秒横屏短片，两个镜头各 2 秒。第一镜拍木桌上的白瓷杯。第二镜从上一镜尾帧接着拍同一只白瓷杯。不要字幕，不要配乐，导出视频。
- **产品近景**  添加产品参考图后输入「自动创作 Plus，生成一条 4 秒短片，两个镜头。第一镜从参考图开始。第二镜沿用第一镜的同一件产品，切到近景。只看草稿」。
- **多轮修改**  在当前时间线上输入「自动优化成片 Plus，只把第二个镜头改成第一镜产品的特写，保留第一镜和字幕」。明确限定修复镜头时使用原来的范围约束和版本检查。

## 服务配置

沿用既有规划服务、多模态审片服务、视频生成 Worker、对象存储、FFmpeg 与渲染队列。启用工作台的 MCP 集成。下面是同一台 Linux 主机上使用 rootless Docker 的地址示例，实际端口及宿主机地址按部署调整。

```dotenv
CAMCAT_VIDEOSTUDIO_MCP_ENABLED=true
CAMCAT_VIDEO_GENERATION_URL=http://10.0.2.2:24704
CAMCAT_VIDEO_GENERATION_MODEL=ltxv13b
CAMCAT_KEYFRAME_COMFY_URL=http://10.0.2.2:24707
CAMCAT_KEYFRAME_CHECKPOINT=sd_xl_base_1.0.safetensors
CAMCAT_KEYFRAME_TIMEOUT_SECONDS=180
CAMCAT_CREATION_CANDIDATES=2
```

图片服务复用 [ComfyUI](https://github.com/Comfy-Org/ComfyUI) 内置节点和 [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)。将兼容权重放在 ComfyUI 的 `models/checkpoints` 下。无需自定义节点。视频服务继续使用原有 `/api/jobs` 和 `/api/uploads` 协议。两者地址不同。修改配置后重建并更新 API 和 Worker。可关闭素材检索，只使用本次上传或生成的内容。

图片服务在受信任的内网运行。用户文本只进入提示词字段，固定工作流由服务端构造。参考图片使用 ComfyUI 临时目录，输出使用 PreviewImage。部署方应配置图片及视频服务各自的临时文件清理。项目自己的临时对象由 MinIO 生命周期清理。素材库不会收录用户参考图或生成候选。

## 镜头如何衔接

| 需求 | 执行方法 |
| --- | --- |
| 独立场景 | 共享全片风格，先生成静态分镜，审查通过后再图生视频 |
| 指定第一帧 | 按输出方向适配参考图并审查，出现矛盾会暂停，避免替用户改图 |
| 同一主体换景 | 从已选中的参考镜头截取画面，用 SDXL 图生图生成新构图，左右对照核验主体。要求近景时先定位主体，按画幅收紧构图 |
| 接续动作 | 从前一镜实际采用区间的末尾取帧，作为新镜头的首帧 |
| 特定运镜 | 在运镜服务已配置且没有指定画面参考时，允许第一轮就使用轨迹加深度或已有运镜参考 |
| 已有素材 | 保留来源、时长与使用比例约束。只用原片的项目不会触发图像和视频生成 |

编号明确的分镜优先按用户原话审查。明确换成另一件物品时，解除规划模型误加的主体引用。同一主体换景时，审片服务对照左侧的参考帧和右侧的候选视频，核对外观结构、相对大小及视角。运动测量只使用候选本身。

首帧生成最多两次。首次失败后结合视觉反馈修订画面描述。已有指定首帧或尾帧时只检查一次。候选数配置接受 1 或 2。设为 2 时，主体复用、续拍和运镜镜头可生成两个视频候选。独立镜头第一次通过即停止，未通过才追加。全片返修每轮只重拍一个候选。选片先比较要求符合度，再比较画面质量，平分时优先第一条。视觉复检使用实际播放区间，明确横移指令会核对背景位移。

时间线合成后继续按原工作流审片。发现问题时可以调整字幕、声音、剪辑点、替换或重拍镜头。修复后重新渲染，通过版本比较才接受。剩余问题会阻止自动导出。打开「查看分镜和修改记录」查看参考关系、首帧评语和候选选择。调用现有 `POST /api/v1/editing/sessions/{id}/agent/stream`，传入版本、指令和可选的 `query_image_base64`。查询 `GET /api/v1/graph-runs/{id}` 的 `review_cut` 节点，在 `cut_review.scenes[].creation` 读取记录。旧项目无需迁移。

参考图与相机深度目前在视频 Worker 中互斥。转动时可能出现零件变形，复审也可能把透视变化误判为结构变化。遇到这类问题，打开候选评语和草稿查看原片。产品的隐藏面、精细商标、人物跨场景的一致性仍需人工核对。导出画幅由时间线决定，LTX 13B 横屏原始候选为 832×480。

## 复现实验

- `tests/integration/test_creation_plus.py` 读取 `VIDEOSTUDIO_TEST_COMFY`，真实执行文生图和图生图。额外提供 `VIDEOSTUDIO_TEST_VISUAL` 和 `VIDEOSTUDIO_PLUS_TEAPOT` 后，验证审片服务能拒绝把红茶壶当成蓝色公交车。
- `tests/integration/test_plus_storage.py` 读取 `VIDEOSTUDIO_TEST_MINIO`，在独立测试存储上并发创建临时桶，检查生命周期后删除该桶。
- 浏览器运行 `apps/web/e2e/videostudio.spec.ts` 的 Plus 用例。设置 `VIDEOSTUDIO_PLUS_TEST=1`、`CAMCAT_E2E_BASE_URL`、`CAMCAT_E2E_API_BASE` 和 `VIDEOSTUDIO_PLUS_TEAPOT`。产品用例使用白桌上红茶壶的 PNG，可以复用图片集成用例的输出。检查项目版本、逐镜审查、成片全帧解码和下载时长。输出目录包含 `review.json` 与实际下载的 MP4。
- 开启 `VIDEOSTUDIO_REGENERATE=1` 后，白杯用例会继续要求第二镜换成青苹果，检查第一镜在时间线中逐字段不变、第二镜使用新素材、版本只增加一次，并下载 `retake.mp4`。
- 将 `VIDEOSTUDIO_PRODUCT_MP4` 和 `VIDEOSTUDIO_CUP_MP4` 分别指向上述浏览器下载的 `product.mp4` 与 `plus.mp4`，把 `retake.mp4` 留在白杯视频同目录。运行 `pytest -q -s tests/integration/test_creation_plus_media.py`，逐帧检查红色主体是否出框、第二镜宽度中位数是否至少增加 15%，并分段计算白杯重拍前后的像素差。这两个判断只适用于上述固定样例。红色区域的大小无法证明产品细节完全相同。
