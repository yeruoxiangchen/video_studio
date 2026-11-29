# 2026-11-23 离线模型评审队列修复

用户在 `audio_model_prepare` 阶段看到 `92/112` 和 `scored: 89`。
查验结果为：89 项文字／画面评分成功，3 个 Repurpose 在转录入口失败，20 项配音评分尚待音频权重下载。
当时两张视觉／文本模型已经释放，GPU 均为空闲。

## 根因与修改

`judge_repurpose_media.py` 在模块顶层导入 `judge_protocol.validate_plan`，间接引入 Pydantic。
ASR 独立环境只需 Whisper，未安装 Pydantic，导致还未调用转录便退出。
将该导入移到实际需要计划校验的 `render()`，保留 ASR 环境隔离，无需向其中追加不相关依赖。

原进度的 `completed` 表示已尝试的任务，包含失败项；原监视输出没有列出 Repurpose 失败。
新增只读状态模块，分别统计成功评分、失败、待处理和已处理数量，显示逐项失败信息、
音频权重总量／已下载量以及完整分片数量。下载阶段每 10 秒更新一次队列心跳。

## 真实验证

- 新增实际 `asr-venv` CLI 入口回归，修改前稳定复现 `ModuleNotFoundError: pydantic`，修改后通过。
- 两项进度计数回归覆盖“89 成功＋3 失败＋20 待处理”和同一失败不重复计数。
- 本次聚焦检查共 11 项通过；Ruff 与 shell 语法检查通过。
- 同一批真实源视频重新转录：BTS 49.2 秒／6 个转录段，Greta 141.8 秒／45 段，
  Piper 21.3 秒／1 段。这里只验证转录程序执行及返回数据，转录内容质量由后续评测分析。

## 恢复与证据

失败记录和原运行状态已存档到本次输出的
`attempts/asr_dependency_20261123T041057Z/`。成功评分不重算，已下载的完整权重分片保留，
使用 `start --retry-errors` 显式恢复队列，
重新执行三个 Repurpose，然后运行剩余音频评审。

后续恢复时还发现源时间与成片总时长混淆：模型把源视频结束位置 32 秒当作输出时长 32 秒，
实际仅选出 21.52 秒。增加实际源范围的确定性时长编排，并保留原始草案及调整记录；
已保存的首次模型草案可直接编排和真实渲染，避免重复生成。新增 3 项预算回归，聚焦检查累计 14 项通过。

下载改用支持 Range 的 HTTP 通道（禁用 Xet 和 hf_transfer）。实际检查了两个不同偏移的
请求，均返回正确 `Content-Range`；完整分片继续复用，未完成分片由 HTTP 客户端续传。
此前 SDK 默认 Xet 通道在恢复时重建了部分未完成文件，导致磁盘进度回退；已完成的完整分片保留。

运行目录：`/data/zjr/camcat_studio/benchmarks/runs/model_judge/judge_v1_20261123/`。
CPU 实测记录：该目录的 `asr-recovery.json`，详细日志为
`/data/zjr/camcat_studio/judge/checks/repurpose-asr-recovery-20261123.log`。
