# VideoStudio architecture

[旁白成片](narrated.md) 在任务目录内保留各原片的低帧率预览。长旁白先核对短标题，再生成共用混音的候选。双向评审可复用 Qwen3-VL-Reranker 复查局部画面。工作进程根据台词和观察结果回查遗漏区间，整组渲染相邻镜头，验证边界和音轨后决定是否采纳。回放脚本在交付之后读取人工标注。任务沿用现有上传保留期和存储接口。

[分镜创作 Plus](creation-plus.md) 复用 plan_film、assemble_film 和 review_cut。规划时建立按镜头编号校验的参考关系，组装时由 ComfyUI 提供首帧，视频 Worker 生成候选，审片服务检查实际画面。选中的镜头携带参考关系和审片证据进入版本化时间线。

[目标跟踪与精细分割](tracking.md)在可选本机服务中执行。Grounding DINO 与 SigLIP 选目标，SAM 2.1 逐帧传播。DINOv2 Small 在每次跟踪会话内独立保存首个可靠前景的参考特征。原轨迹和备选轨迹分开传播，已拒绝的轨迹须通过外观复核才能恢复。多候选时编程剪辑可以把原片、候选特写及预览交给视觉模型，按用户要求重新选框并重剪。识别结果与复核事件写入工程回执。渲染端校验 FFV1 遮罩并在本次任务内复用。VideoStudio 解码 Shotcut 导出的 MP4 测量亮度或局部细节，最多试三版，保留达到目标或误差较小的版本。任务结果和工程清单记录跟踪间断与参数试验。

[逐帧视频处理](video-processing.md)在剪切后按项目帧率定位。FFmpeg 处理受影响的镜头，OpenCV DNN 按需提供人像遮罩。第三方 shotcut-mcp 管理时间线和 MLT 导出。预览与交付使用同一份操作清单，临时遮罩在合成后清理。

[VideoStudio 编程剪辑](code-agent.md)在 LangGraph 的版本提交前运行。Monty 收集操作，MCP 执行剪辑，预览复检通过后写入同一版工程。渲染队列读取已审核的参数，按任务生成 MP4 和工程包。模型生成的程序可通过 stdio 直接查询和修改本轮 Shotcut 工程，读取工具返回值并继续决策。变更按稳定镜头身份合并到草稿。编写的新逐帧函数在 Linux 隔离子进程中运行，FFmpeg 通过管道传输画面并保留独立音轨。

```mermaid
flowchart LR
    UI["Nova-derived CamCat web"] --> API["FastAPI"]
    API --> PG[(PostgreSQL sessions/jobs/library metadata)]
    API --> S3[(MinIO / S3)]
    API --> LG["LangGraph harness"]
    LG --> GW["CamCat provider gateway"]
    GW --> EMB["Bailian hosted Qwen3-VL Embedding"]
    GW --> RR["Bailian hosted Qwen3-VL Reranker"]
    GW --> LLM["Bailian hosted Qwen VL / ASR"]
    LG --> MV[(Milvus)]
    API --> Q["PostgreSQL job queue"]
    Q --> W["Worker"]
    W --> FF["FFmpeg / ffprobe"]
    W --> GW
    W --> MV
    W --> S3
```

PostgreSQL is authoritative for licensed library metadata, projects, jobs, editing sessions, immutable state versions, patches and audit events. User originals are never `Asset` or `Segment` rows: their temporary MinIO references live only in the four-hour analysis job/session context. One PostgreSQL-advisory-lock maintenance leader deletes the known expired object keys without bucket scans, redacts job payload/results, audit patch values and every state version, and marks the session expired. MinIO's `temporary/` lifecycle rule is the durable deletion backstop. Successful and non-render job runtimes are removed immediately; failed render runtimes retain bounded diagnostic evidence for 24 hours before maintenance removes them.

Jobs use idempotency keys, bounded attempts, exponential backoff, leases and heartbeat renewal. An expired lease is eligible for `SKIP LOCKED` reclaim; an exhausted job becomes `dead_letter`. API cancellation is observed at every progress/checkpoint boundary. Ingestion derives asset and segment UUIDs from licensed provenance and time ranges, overwrites deterministic object keys, publishes Milvus rows only after segment analysis, and removes partial database/vector/object state when its retry budget is exhausted.

## Editing policy

The source-video analyzer uses FFprobe, scene detection, ASR, FFmpeg blur measurement and frame signatures. LangGraph receives these transient source candidates plus supplemental Milvus results and emits typed V2 domain commands. The reducer validates the resulting multi-track project and enforces user footage as the primary story, including the configured external-material ratio. The source shape plus platform intent selects 16:9, 9:16, 3:4, 4:3 or 1:1.

Each graph node is emitted as a numbered SSE event and persisted in `graph_runs`; the replay endpoint accepts an event cursor. The final command batch is written by the graph's explicit `persistence` node and remains atomic and versioned. The repository derives the RFC 6902 audit patch internally. `/jobs/{id}` polling remains the recovery source of truth for analysis and render tasks.

## State concurrency

An edit request contains `base_version` and typed domain commands. The reducer validates them and computes the authoritative V2 state; the repository derives an RFC 6902-style audit patch, then executes a compare-and-swap update:

```sql
UPDATE editing_sessions
SET current_version = :base_version + 1
WHERE id = :id AND current_version = :base_version;
```

Exactly one concurrent writer can update the row. A zero-row update becomes HTTP 409 with expected/current versions and the latest patch metadata. The successful transaction appends `state_versions`, `state_patches`, and an audit event. Rollback computes a compensating patch to a historical document and appends a newer version; history is never deleted.

## Retrieval

The same Qwen3-VL-Embedding-8B model embeds every original video segment and text/image query into a 2048-dimensional MRL space. A separate real direct-video analysis request produces Pydantic-validated scene, action, people, composition, event, tag and risk facts. Dense HNSW, Milvus-native BM25 and scalar/tag/event recall execute independently. CamCat unions by stable segment UUID, applies weighted RRF plus relevance/freshness/compactness signals, and sends only the bounded candidates—with metadata intact—to Qwen3-VL-Reranker-8B. Route scores, ranks, visual facts, license and source URL remain visible in API responses.

## Security modes

`local-single-user` ignores the browser's claimed user ID and binds all records to the configured local owner. `multi-user` accepts identity only from a trusted reverse proxy whose shared secret matches configuration; permanent library ingestion additionally requires an administrator key. User uploads always use the transient endpoint. Nginx provides the same-origin API proxy, request limiting, request-body cap, CSP, MIME-sniffing protection, referrer policy and permissions policy. The API performs container magic checks, FFprobe validation and per-owner quota checks before persistence.
