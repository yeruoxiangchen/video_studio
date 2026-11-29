# 离线 LLM／VLM／音频模型评审

协议：`eval/judge_v1.json`，入口：`scripts/run_model_judge.sh`。
代码、协议和依赖版本随运行归档；素材、模型、日志、抽帧和报告都在 `/data/zjr/camcat_studio`。

## 固定输入

复用 2026-11-15 已验收的真实产物：20 个 MSR-VTT 查询的 Top-1 结果、4 道
AgenticVBench 选片／排序成片、20 条 FLEURS 识别、40 条翻译（人工原文输入与 ASR
输入分别统计）、20 条配音、5 段译制视频，共 109 项。原有客观指标不重新生成或覆盖。
检索的语义相关性评分与 Recall@5 分别报告。

新增 3 个 Repurpose 开发样本：`music-bts-butter-highlight-teaser`、
`talk-greta-un-climate-2019`、`silent-piper`。选择依据是固定数据版本中源 MP4 大小最小的三项，
选择发生在生成和评分之前。源视频、原始 brief 和 rubric 均固定版本并校验 SHA。
媒体下载仅供本地评测；上游未提供明确媒体再分发许可，因此不上传源片或成片到 Git。

## 评审链路

- 文本／画面：OpenEvals 0.2.5 + LangChain ChatOpenAI 结构化输出，调用既有
  Qwen3.6-27B Q4 原生 llama.cpp 服务。依据实际文字、带时间戳画面和明确量表给出 1–5 分。
  字幕项目额外提供三张单帧，避免只从缩略图评价字体。
- 配音：官方 Qwen2-Audio-7B-Instruct 实际接收 16 kHz 音频，评审可懂度、自然度和可闻伪影。
  转录文本只作为期望发音内容，音频是实际模型输入。该模型评分和回识别 WER 分别报告。
- 每个可评维度须引用本次提供的文字或时间戳 ID；证据不足记 `null`。
  格式、网络和推理错误单列，缺失样本也列出，不能计为零分或从分母消失。
- 隐藏生成模型名称、历史 reward 和检索标准标签；对同一任务使用独立 Judge 请求。
  旧剪辑产物的规划模型与本次 Judge 同属 Qwen3.6，报告保留这一偏好风险。
- 两条显式翻译校准用例检查是否能区分正确翻译和否定含义颠倒；这只是接口与评分方向检查。
  `human-review.csv` 用于人工听看抽查，不把模型评分当成人工一致性结论。

## Repurpose 的执行口径

新样本通过独立的 headless 适配器运行：原始 brief + 源视频 + Whisper 时间戳转录 →
既有 Qwen3.5-9B 视觉服务生成剪辑 JSON → 来源范围／总时长校验 →
既有 Whisper、Piper 和 FFmpeg 工具链生成真实成片 → Qwen3.6 评审。
生成阶段不提供 rubric、标准剪辑范围或参考答案；范围校验失败时最多反馈修正两次。
模型草案由确定性时长编排器调整到目标预算：保持选片顺序，优先调整中间片段，
仅裁剪或补充实际源素材上下文；不变速、不补黑帧。保留 `raw-plan.json` 与
`budget-adjustments.json` 记录每处源时间范围变化，内容质量继续接受评审。

这是新增的本地执行适配器，尚未走产品的 HTTP／LangGraph 全链路。
保持原始任务要求，支持片段裁剪、原声、ASS 字幕与片尾、Piper 单人旁白。
FFprobe 检查时长、分辨率、编码和双声道；内容评审参考原始 rubric。
上游完整 Repurpose verifier 使用 Gemini／Opus，并含音画同步等检查；本地报告只标注
**适配评分与格式检查子集**，不把它写成官方 Repurpose reward。

## 运行与恢复

```bash
bash scripts/run_model_judge.sh setup
bash scripts/run_model_judge.sh prepare
bash scripts/run_model_judge.sh start
watch -n 10 bash scripts/run_model_judge.sh status
bash scripts/run_model_judge.sh stop
```

若检查到明确失败，修复后使用 `start --retry-errors` 显式恢复。相同输入、模型版本、
量表与评审实现的成功回执会复用；实现或模型改变会使缓存键变化。失败队列不自动重启。
可通过 `CAMCAT_JUDGE_TAG` 选择独立归档名。

默认输出：`/data/zjr/camcat_studio/benchmarks/runs/model_judge/judge_v1_20261123/`，
包含 `status.json`、`inputs.json`、`protocol.json`、`source-receipts.json`、
`calibration.json`、`scores/`、`evidence/`、`repurpose/`、`summary.json`、
`report.md` 和 `human-review.csv`。

最多同时使用两张空闲 GPU，启动剩余显存要求 22528 MiB：Q4 Judge 上限 21135 MiB，
视觉模型 allocator 上限 86%。完成文字、画面与 Repurpose 后释放两者，再重新选空卡加载
音频 Judge（allocator 84%）。音频模型下载在 CPU 后台进行。仅释放本队列启动的进程。

## 参考实现

- [OpenEvals](https://github.com/langchain-ai/openevals)：结构化 Judge 和多模态消息。
- [AgenticVBench](https://github.com/PhiloLabs/agentic-vbench)：公开任务、rubric 与原始验证器。
- [Qwen2-Audio](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)：实际音频条件推理。
