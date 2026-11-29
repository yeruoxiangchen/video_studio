# ![剪辑工作台](https://github.com/user-attachments/assets/c7318a8d-7b2c-4f92-b72b-032676206cc6)

用一段话剪辑视频、替换镜头，把中文解说译成英文字幕和配音。在同一条时间线上对照试听、按原话改稿，确认后导出成片。

[视频演示](#天问一号英文成片) · [跟着做一次](#跟着做一次) · [系统实现](#系统实现) · [评测记录](#评测记录) · [本地运行](#本地运行)

## 天问一号英文成片

这段 13 秒的英文短片取自一段中文现场报道。片头用火星资料画面替换记者出镜的镜头，再切回原片，解说贯穿两个镜头。

https://github.com/user-attachments/assets/33016077-112b-4c79-9c0f-3691a73a5c94

<table align="left" width="48%">
<tr><th width="385">操作录屏 · 4:51</th></tr>
<tr><td width="385">

https://github.com/user-attachments/assets/135bd2cd-2683-401c-9f84-67027e597da0

</td></tr>
</table>

<table align="right" width="48%">
<tr><th width="385">中文原片 · 0:37</th></tr>
<tr><td width="385">

https://github.com/user-attachments/assets/4ed456b2-7894-4693-940e-c007f0a46938

</td></tr>
</table>

<br clear="all">

## 跟着做一次

上传中文原片，等画面分析和语音识别完成后，在聊天区连续发送两条指令。

**剪辑与译制**

> 截取原片第 3 秒到第 20 秒，剪成 17 秒横屏视频。片头记者出镜的部分换成与解说相关的资料画面，再切回原片。把记者解说翻译成英文字幕，并用英文配音替换中文原声。

**按原话改稿**

> 在当前版本上，剪掉开头的“看点。”和结尾的“第二亮点的话”，只保留中间完整的解说。

在「译制」面板点「听原声」，就能逐句与英文配音对照。确认后导出 MP4，也可下载含原文、译文、双语 SRT、术语表和交付清单的 ZIP。[操作录屏时间点与更多演示](docs/demos/README.md) · [面板操作与交付流程](docs/business-delivery.md)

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

## 本地运行

按部署指南准备模型、数据库和对象存储后，从仓库根目录运行。工作台默认地址为 `http://127.0.0.1:18962`。[环境配置及远程访问](docs/local-deployment.md)

```bash
bash scripts/studio.sh setup
bash scripts/studio.sh compose up -d
bash scripts/studio.sh status
```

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

## 来源与许可

工作台基于 CamCat 扩展，沿用 Nova 工作区布局，扩展了对话译制、按原话改稿、逐句试听与交付流程。源码采用 MIT 许可，示例视频、模型与音色按各自条款使用。[上游 CamCat](https://github.com/Kehan-Peng/CamCat-Agentic-Cut-Platform) · [代码许可](LICENSE) · [演示素材署名](docs/demos/README.md#来源) · [媒体清单](docs/media-licenses.json) · [译制依赖许可](docs/localization-notices.md)
