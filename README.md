<h1 align="center">Video Studio</h1>

<p align="center"><strong>对话式视频创作工作台</strong></p>

<p align="center">
  用自然语言查找素材、剪辑改稿、生成视频和制作多语言版本。<br>
  在同一工作区预览画面、校订字幕、试听配音，确认后导出成片。
</p>

<p align="center">
  <a href="#演示"><strong>演示</strong></a> ·
  <a href="#功能">功能</a> ·
  <a href="#系统实现">系统实现</a> ·
  <a href="#本地运行">本地运行</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-356B9C?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/C%2B%2B-315E8D?style=flat-square&amp;logo=cplusplus&amp;logoColor=white" alt="C++" />
  <img src="https://img.shields.io/badge/TypeScript-2563A8?style=flat-square&amp;logo=typescript&amp;logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/React-167086?style=flat-square&amp;logo=react&amp;logoColor=white" alt="React" />
  <img src="https://img.shields.io/badge/FastAPI-097F71?style=flat-square&amp;logo=fastapi&amp;logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LangGraph-58469B?style=flat-square&amp;logo=langgraph&amp;logoColor=white" alt="LangGraph" />
  <img src="https://img.shields.io/badge/PostgreSQL-315E8D?style=flat-square&amp;logo=postgresql&amp;logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/Milvus-5751AD?style=flat-square&amp;logo=milvus&amp;logoColor=white" alt="Milvus" />
  <img src="https://img.shields.io/badge/MinIO-B32748?style=flat-square&amp;logo=minio&amp;logoColor=white" alt="MinIO" />
  <img src="https://img.shields.io/badge/FFmpeg-31783D?style=flat-square&amp;logo=ffmpeg&amp;logoColor=white" alt="FFmpeg" />
  <img src="https://img.shields.io/badge/ComfyUI-5938A0?style=flat-square" alt="ComfyUI" />
  <img src="https://img.shields.io/badge/Docker%20Compose-176BA7?style=flat-square&amp;logo=docker&amp;logoColor=white" alt="Docker Compose" />
</p>

## 演示

### 视频生成｜从雪坡到浪尖

滑手压弯扬起雪粉，画面随即切到夕阳下翻卷的海浪。两个镜头均由 LTX 生成。

https://github.com/user-attachments/assets/83e88d11-d9e3-4283-a72e-73849488219a

### 剪辑与译制｜天问一号

截取中文原片的第 3 至 20 秒，将片头的记者出镜画面换成火星公转示意动画，再切回现场报道，全程配上英文字幕和旁白。[演示素材署名](docs/demos/README.md#来源)

<table align="left" width="48%">
<tr><th width="385">中文原片 · 36.6 秒</th></tr>
<tr><td width="385">

https://github.com/user-attachments/assets/4ed456b2-7894-4693-940e-c007f0a46938

</td></tr>
</table>

<table align="right" width="48%">
<tr><th width="385">英文成片 · 17 秒</th></tr>
<tr><td width="385">

https://github.com/user-attachments/assets/790da4ef-9a95-4313-8dda-b489dd8dfc5e

</td></tr>
</table>

<br clear="all">

## 功能

- **对话剪辑与多轮改稿**　上传原片后，用文字指定裁剪、镜头替换、排序或原声保留。可预览多轨时间线、修改局部片段并回滚版本。
- **多模态素材检索**　按文字或参考图查找镜头，结合画面、字幕和标签定位到素材的具体时间段。
- **视频生成**　工作台可接入本地 LTX 和 Wan 服务，支持文字、参考图和运镜条件。生成片段可单独导出，也可用于剪辑中的补镜或换镜。
- **字幕翻译与配音**　对话和译制面板可触发同一套后台任务。支持时间戳转录、术语翻译、字幕校订、逐句配音与原声对照。
- **成片导出**　确认项目版本后，后台合成画面、音轨和字幕。工作台可预览和下载 MP4，译制任务也可交付双语字幕、术语表和 ZIP。

## 系统实现

- **Agent 编排与版本控制**　LangGraph 组织需求理解、素材检索和剪辑决策。后端把操作应用到时间线副本，校验素材引用、时间范围和轨道，再通过 PostgreSQL 的 CAS 提交新版本与审计补丁。
- **检索与上下文**　统一编码文本、图像和视频，经 Milvus 向量召回、关键词召回与标签过滤后融合重排。规划时按原片组织镜头目录、时间段和候选证据，减少重复上下文。
- **生成与复审**　本地生成服务按文字、参考图和运镜条件组织镜头提示词，经 ComfyUI 提交生成任务。Agent 对目标剪辑和生成片段抽帧复审，按问题补查素材、局部改剪或重新生成。
- **译制与媒体执行**　后台 Worker 复用 faster-whisper 时间戳转录，由 Qwen 完成术语约束翻译，Piper 逐句生成配音。C++ / pybind11 批量抽帧，FFmpeg 按所选时间线版本合成并校验输出。
- **接口与存储**　React / TypeScript 工作区通过 FastAPI 提交任务，使用 SSE 接收进度。PostgreSQL 保存任务和版本，MinIO 存储素材与成片。分析、译制和渲染由独立 Worker 处理，支持取消和重试。

[系统架构](docs/architecture.md) · [译制编排](docs/agent-localization.md) · [媒体处理与导出校验](docs/render-verification.md)

## 本地运行

仓库提供剪辑、检索、译制和渲染的工作台与 Compose 配置。上方生成样片来自另行配置的本地生成服务。按部署指南准备模型、数据库和对象存储后，在仓库根目录运行。[环境配置及远程访问](docs/local-deployment.md)

```bash
bash scripts/studio.sh setup
bash scripts/studio.sh compose up -d
bash scripts/studio.sh status
```

默认访问 `http://127.0.0.1:18962`。通过 `CAMCAT_STUDIO_DATA` 配置素材、模型和运行数据目录。[译制操作与交付](docs/business-delivery.md)

## 来源与许可

工作区沿用 CamCat 的 Nova 布局。源码采用 MIT 许可，演示媒体与音色适用各自条款。[上游 CamCat](https://github.com/Kehan-Peng/CamCat-Agentic-Cut-Platform) · [代码许可](LICENSE) · [媒体清单](docs/media-licenses.json) · [译制依赖许可](docs/localization-notices.md)
