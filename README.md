<h1 align="center">Video Studio</h1>

<p align="center"><strong>对话式剪辑与视频译制工作台</strong></p>

<p align="center">
  上传原片，用对话选镜、裁剪与多轮改稿。<br>
  在同一条时间线上对照原声、字幕与英文配音，确认后导出成片。
</p>

<p align="center">
  <a href="#演示"><strong>观看演示</strong></a> ·
  <a href="#本地运行">本地运行</a> ·
  <a href="#系统实现">系统实现</a> ·
  <a href="#评测记录">评测记录</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-356B9C?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TypeScript-2563A8?style=flat-square&amp;logo=typescript&amp;logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/React-167086?style=flat-square&amp;logo=react&amp;logoColor=white" alt="React" />
  <img src="https://img.shields.io/badge/FastAPI-097F71?style=flat-square&amp;logo=fastapi&amp;logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LangGraph-58469B?style=flat-square&amp;logo=langgraph&amp;logoColor=white" alt="LangGraph" />
  <img src="https://img.shields.io/badge/PostgreSQL-315E8D?style=flat-square&amp;logo=postgresql&amp;logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/Milvus-5751AD?style=flat-square&amp;logo=milvus&amp;logoColor=white" alt="Milvus" />
  <img src="https://img.shields.io/badge/FFmpeg-31783D?style=flat-square&amp;logo=ffmpeg&amp;logoColor=white" alt="FFmpeg" />
  <img src="https://img.shields.io/badge/Docker-176BA7?style=flat-square&amp;logo=docker&amp;logoColor=white" alt="Docker" />
</p>

<p align="center">
  <a href="docs/images/showcase/workbench.webp">
    <img src="docs/images/showcase/workbench.webp" width="100%" alt="剪辑工作台实拍。左侧素材和执行记录，中间视频预览与多轨时间线，右侧是剪辑对话。" />
  </a>
</p>

## 演示

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/demos/04-editing-workflow.mp4"><img src="docs/images/showcase/editing.webp" width="100%" alt="从太空看地球的剪辑成片画面，点击观看多轮剪辑录屏" /></a><br />
      <strong>对话剪辑与多轮改稿</strong><br />
      把原片剪成 17 秒，再通过一条指令缩到 9 秒、精简字幕并保留中文原声。<br />
      <a href="docs/demos/04-editing-workflow.mp4">操作录屏</a> · <a href="docs/demos/05-editing-comparison.mp4">两版成片对照</a>
    </td>
    <td width="50%" valign="top">
      <a href="docs/demos/07-tianwen-english.mp4"><img src="docs/images/showcase/dubbing.webp" width="100%" alt="带英文字幕的火星画面，点击观看天问一号译制成片" /></a><br />
      <strong>视频译制与英文配音</strong><br />
      把现场中文报道译成英文字幕和配音，片头替换为火星画面后切回原片。<br />
      <a href="docs/demos/07-tianwen-english.mp4">英文成片</a> · <a href="docs/demos/01-agent-workflow.mp4">译制流程录屏</a>
    </td>
  </tr>
</table>

### 天问一号英文成片

这段 13 秒的英文短片取自一段中文现场报道。片头用火星资料画面替换记者出镜的镜头，再切回原片，解说贯穿两个镜头。

[观看英文成片](docs/demos/07-tianwen-english.mp4) · [观看中文原报道（00:34 起）](https://www.chinanews.com/sh/shipin/cns/2020/07-22/news863089.shtml) · [更多样片与素材来源](docs/demos/README.md)

## 本地运行

按部署指南准备模型、数据库和对象存储后，从仓库根目录运行。工作台默认地址为 `http://127.0.0.1:18962`。[环境配置及远程访问](docs/local-deployment.md)

```bash
bash scripts/studio.sh setup
bash scripts/studio.sh compose up -d
bash scripts/studio.sh status
```

<p align="center">
  <img src="docs/images/showcase/runtime.webp" width="100%" alt="实际部署状态。Docker Compose 中的 API、存储、媒体处理 Worker 均在运行，工作台 API 返回 ready。" />
</p>

<details>
<summary>开发检查与版本记录</summary>

```bash
bash scripts/studio.sh unit
bash scripts/studio.sh lint
bash scripts/studio.sh contracts --check
bash scripts/studio.sh test-web
bash scripts/studio.sh build-web
```

可通过 `CAMCAT_STUDIO_DATA` 设置模型、素材、缓存与运行数据目录，默认值为 `/data/zjr/camcat_studio/`。[版本与发布记录](docs/versions.md) · [简历对应的固定版本](https://github.com/yeruoxiangchen/video_studio/tree/resume-20261116)

</details>

## 跟着做一次

上传中文原片，等画面分析和语音识别完成后，在聊天区连续发送两条指令。

**剪辑与译制**

> 截取原片第 3 秒到第 20 秒，剪成 17 秒横屏视频。片头记者出镜的部分换成与解说相关的资料画面，再切回原片。把记者解说翻译成英文字幕，并用英文配音替换中文原声。

**按原话改稿**

> 在当前版本上，剪掉开头的“看点。”和结尾的“第二亮点的话”，只保留中间完整的解说。

在「译制」面板点「听原声」，就能逐句与英文配音对照。确认后导出 MP4，也可下载含原文、译文、双语 SRT、术语表和交付清单的 ZIP。[操作录屏与更多演示](docs/demos/README.md) · [面板操作与交付流程](docs/business-delivery.md)

## 系统实现

- **理解素材与检索镜头**　faster-whisper 为原片解说生成带时间戳的文字。Qwen 提取素材库的视觉与文本特征，Milvus 向量召回结合关键词、标签过滤和重排，定位可替换的素材片段。
- **编辑与版本管理**　LangGraph 将聊天要求转成时间线操作。画面、解说与字幕分别保留源时间和成片时间，所以替换镜头时能保留解说，再次裁剪时也能同步字幕。每轮改稿保存版本，支持冲突检测与回滚。
- **字幕翻译与配音**　聊天和面板共用译制任务。Qwen 按字幕、术语表和时间窗生成译文，Piper 逐句生成英文配音。原文或时长变更后，工作台会标出需要更新的译文与音频。
- **异步渲染与导出**　分析、译制和渲染使用独立 Worker。C++ 与 FFmpeg 批量抽帧，渲染期间报告进度，取消或超时后回收编码进程。字幕、音轨和导出文件绑定同一版本。

工作区使用 React 与 TypeScript，FastAPI 提供接口，PostgreSQL 保存项目与版本，MinIO 存储媒体。剪辑规划和字幕翻译支持通过 Go 网关调用模型。[系统架构](docs/architecture.md) · [译制编排](docs/agent-localization.md) · [媒体处理与耗时](docs/native-pipeline-performance.md) · [Go 网关联调](docs/go-gateway.md)

## 评测记录

以下为 v7 固定开发样本的回归结果。公开基准、组件质量和端到端交付分别计分。

| 评测内容 | 样本与结果 |
| --- | --- |
| 剪辑选片与排序 | AgenticVBench 选片、排序各 2 题，4 题的 reward 均为 1 |
| 中文识别与中译英 | 20 条 FLEURS 录音，识别 CER **6.29%**，识别后翻译 BLEU **23.86**、chrF++ **50.46** |
| 英文配音 | 用人工校订中文所对应的译文生成配音，回识别 WER **2.76%** |
| 视频交付与并发 | 5/5 段视频完成识别、翻译、配音及导出。4 个客户端并发运行 10 分钟，8/8 条流程完成 |

另用文字、视觉和音频模型评审剪辑、翻译及配音产物，并在三个固定的 Repurpose 样本上检查再剪辑方案。[质量指标与实验条件](docs/localization-quality-20261115.md) · [公开基准](docs/public-benchmarks.md) · [端到端验证](docs/localization-verification.md) · [模型评审协议](docs/model-judge-evaluation.md)

## 来源与许可

工作台基于 CamCat 扩展，沿用 Nova 工作区布局，扩展了对话译制、按原话改稿、逐句试听与交付流程。源码采用 MIT 许可，示例视频、模型与音色按各自条款使用。[上游 CamCat](https://github.com/Kehan-Peng/CamCat-Agentic-Cut-Platform) · [代码许可](LICENSE) · [演示素材署名](docs/demos/README.md#来源) · [媒体清单](docs/media-licenses.json) · [译制依赖许可](docs/localization-notices.md)
