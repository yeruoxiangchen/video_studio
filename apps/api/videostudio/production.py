"""Storyboard planning, session-bound footage acquisition and first-cut assembly."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from camcat.agent.direction import (
    Board,
    FilmPlan,
    Policy,
    Scene,
    durations,
    structured,
    within_budget,
)
from camcat.agent.errors import AgentInputError
from camcat.agent.video_generation import (
    REFERENCE_SELECTION_SYSTEM,
    CameraStep,
    MotionReferenceChoice,
    chosen_guide_index,
    explicit_camera_slide,
)
from camcat.agent.visual_edit import primary_segments
from camcat.domain.commands import (
    AddTrack,
    DomainEditCommand,
    RegisterSource,
    UpdateCanvas,
    UpdateGoal,
    UpdateTitle,
)
from camcat.domain.project import (
    Canvas,
    EditingProjectV2,
    MediaSourceRef,
    StrictModel,
    TextSegment,
    TextStyle,
    TextTrack,
    VideoSegment,
    VideoTrack,
)
from camcat.editing.text import mask_quoted_text, negated_prefix
from camcat.retrieval.service import RetrievalService
from camcat.services.generation_prompt import rewrite_ltx_prompt
from camcat.services.object_store import ObjectStore
from camcat.services.providers import QwenChatClient
from camcat.services.video_generation import MotionGuide, VideoGenerationService
from camcat.services.visual_edit_review import VisualEditReviewer

from videostudio.creation import Reference, Shoot, design_film, plus_requested
from videostudio.delivery import authorized, generate_source
from videostudio.sound import soundtrack


class Selection(StrictModel):
    shot: int
    duration_us: int
    query: str


@dataclass(frozen=True)
class Take:
    ref: MediaSourceRef
    start: int
    end: int
    description: str

    def card(self, index: int) -> dict[str, Any]:
        return {
            "id": index,
            "origin": self.ref.origin,
            "seconds": round((self.end - self.start) / 1e6, 3),
            "description": self.description[:260],
        }


def catalog(project: EditingProjectV2) -> list[Take]:
    result = []
    for ref in project.sources:
        if ref.origin not in {"user_upload", "generated_video"}:
            continue
        duration = int(
            ref.metadata.get("duration_us")
            or float(ref.metadata.get("duration_seconds") or 0) * 1e6
        )
        cuts = [
            s
            for s in project.metadata.get("source_segments", [])
            if s.get("media_id") == ref.source_id
        ]
        for cut in cuts:
            start = max(0, round(float(cut["start_time"]) * 1e6))
            end = min(duration, round(float(cut["end_time"]) * 1e6))
            if end - start >= 200000:
                desc = str(cut.get("description_text", "")) + " " + str(cut.get("transcript", ""))
                result.append(Take(ref, start, end, desc))
        if duration and (not cuts or len(cuts) > 1):
            result.append(Take(ref, 0, duration, str(ref.metadata.get("filename", ""))))
    return result


def available(options: list[Take], occupied: list[VideoSegment], length: int) -> dict[int, Take]:
    """Only return unused intervals; never mask reuse by sourcing an overlapping scene."""
    found = {}
    for index, take in enumerate(options, 1):
        start = take.start
        for c in sorted(occupied, key=lambda s: s.source_start_us):
            if c.source_id != take.ref.source_id:
                continue
            if c.source_start_us >= start + length:
                break
            start = max(start, c.source_start_us + c.source_duration_us)
        if start + length <= take.end:
            found[index] = Take(take.ref, start, take.end, take.description)
    return found


def has_uploads(project: EditingProjectV2) -> bool:
    return any(s.origin == "user_upload" for s in project.sources)


def check_budget(project: EditingProjectV2, policy: Policy) -> bool:
    refs = {s.source_id: s for s in project.sources}
    clips = primary_segments(project)
    return within_budget(
        [refs[c.source_id].origin for c in clips],
        [c.timeline_duration_us for c in clips],
        has_uploads(project) and not (policy.stock_only or policy.generated_only),
        policy.ratio,
    )


PLAN_INSTRUCTIONS = (
    "You are directing a short film. Produce an executable shot list for the brief, using the "
    "catalogue where it fits. Write a one-sentence narrative arc and a title. The numbered "
    "order, subjects, colours, duration and exclusions in the brief are binding. Each "
    "scene.picture describes ONLY the concrete visible subject, action, framing and necessary "
    "attributes for judging its pixels, in the user's language. Never include rendering, "
    "captions, audio or duration in picture. Give an English video generation prompt per scene, "
    "including subject, action, motion and consistent photographic style, even if a retrieval "
    "shot is planned. Prefer different views with a clear progression. Number candidates from 1 "
    "and set candidate to 0 if no catalogue item matches. project means an actual catalogue id. "
    "library means retrieve real licensed footage. generate means synthesize a missing visual. "
    "Use auto when unsure. Respect explicit sourcing in the user brief. Split new scenes longer "
    "than 7.5 seconds. Return positive durations in seconds. Write concise, natural captions in "
    "the user's language if allowed. Use lyrical 2 to 6 character title phrases for Chinese "
    "short films. Avoid implying a physical transformation between two separate shots. "
    "Omit shot numbers. Preserve literal caption text when "
    "given. Choose a music mood or none. For an existing film, keep exactly one scene per "
    "existing time slot in the same order, with the desired visuals, accounting for requested "
    "corrections. Preserve the original story except where the user requested a change. Do not "
    "copy a wrong existing image into the requirements."
)


def requested_pictures(brief: str) -> list[str]:
    """Bind an unambiguous visual sequence to a recut, independently of the old goal."""
    text = mask_quoted_text(brief)
    pattern = re.compile(
        r"(首先|先|然后|接着|再|最后)\s*(?:展示|呈现|切到|切换到|出现|看|拍摄|拍)"
        r"([^，,。；;\n]{1,300})"
    )
    result: list[str] = []
    for match in pattern.finditer(text):
        prefix = re.split(r"[，,。；;\n]", text[: match.start()])[-1]
        if negated_prefix(prefix) or bool(result) == (match[1] in {"先", "首先"}):
            return []
        picture = match[2].strip()
        if not picture or re.search(r"字幕|标题|导出|剪辑|提亮|调色", picture):
            return []
        result.append(picture)
    return result if len(result) >= 2 else []


def requests_motion_reference(brief: str, picture: str) -> bool:
    if re.search(
        r"(?:不要|不使用|禁止|不用|无需|不许).{0,6}(?:运镜参考|参考|引导)"
        r"|(?:no|without|avoid|do not use) (?:motion )?(?:reference|guide)",
        mask_quoted_text(brief),
        re.I,
    ):
        return False
    return bool(
        re.search(
            r"第一人称|主观视角|跟拍|跟随|平移|横移|推进|抬镜|运镜|手持|穿行"
            r"|\b(?:pov|first.person|tracking|truck[s]?|dolly|dollies|handheld|tilt[s]?)\b",
            mask_quoted_text(picture),
            re.I,
        )
    )


def tracking_repair(
    brief: str, picture: str, *, has_image: bool, enabled: bool, duration_us: int
) -> Literal["slide_left", "slide_right"] | None:
    if has_image or not enabled or duration_us > 5_000_000:
        return None
    if not requests_motion_reference(brief, picture):
        return None
    requested = explicit_camera_slide(brief)
    observed = explicit_camera_slide(picture)
    return requested if requested and observed in (None, requested) else None


def description_for_generator(prompt: str, picture: str, feedback: str, grounded: bool) -> str:
    if feedback and feedback != prompt:
        prompt += ". Revision for this shot: " + feedback
    if not grounded:
        return prompt[:1850] + ". Clean footage, no titles, lettering, watermark or captions."
    if re.search(r"第一人称|主观视角|\b(?:pov|first.person)\b", picture, re.I):
        prompt = (
            "First-person camera viewpoint. The lens itself moves at eye level. "
            "Describe the view ahead and the motion of the surroundings, not a person "
            "seen from behind. " + prompt
        )
    return prompt


class Production:
    def __init__(
        self,
        session: str,
        version: int,
        brief: str,
        policy: Policy,
        *,
        root: Path,
        store: ObjectStore,
        llm: QwenChatClient,
        reviewer: VisualEditReviewer,
        retrieval: RetrievalService | None,
        generator: VideoGenerationService | None,
        initial_image: str | None = None,
    ):
        self.session = session
        self.version = version
        self.brief = brief
        self.policy = policy
        self.root = root
        self.store = store
        self.llm = llm
        self.reviewer = reviewer
        self.retrieval = retrieval if policy.library else None
        self.generator = generator if policy.generate else None
        self.initial_image = initial_image
        self.board: Board | None = None
        self.references: dict[int, Reference] = {}
        self.root.mkdir(parents=True, exist_ok=True)

    def plan(self, project: EditingProjectV2) -> FilmPlan:
        plan = self._plan(project)
        if plus_requested(self.brief) and self.policy.generate:
            if self.generator is None and not project.sources:
                raise AgentInputError(
                    "分镜创作 Plus 需要配置视频生成服务。", code="director_config"
                )
            design = design_film(self.llm, plan, self.brief)
            return plan.model_copy(update={"design": design})
        return plan

    def _plan(self, project: EditingProjectV2) -> FilmPlan:
        clips = primary_segments(project)
        if clips and self.policy.focus and self.policy.focus > len(clips):
            raise AgentInputError("指定的镜头不存在。", code="director_focus")
        if len(clips) > 12:
            raise AgentInputError("一次导演审片支持最多 12 个镜头。", code="director_count")
        data = {
            "brief": self.brief,
            "policy": self.policy.model_dump(),
            "available": {
                "library": self.retrieval is not None,
                "generate": self.generator is not None,
            },
            "catalogue": [t.card(i) for i, t in enumerate(catalog(project)[:60], 1)],
            "existing": [
                {"shot": i, "picture": s.reason, "seconds": s.timeline_duration_us / 1e6}
                for i, s in enumerate(clips, 1)
            ],
            "previous_goal": project.goal if clips else "",
        }
        required = len(clips) if clips else self.policy.count
        requested = requested_pictures(self.brief) if clips else []
        if requested and len(requested) == len(clips):
            # The old order describes the problem, so do not use it as the target.
            data["previous_goal"] = ""
            data["required_pictures_in_order"] = requested
        else:
            requested = []
        instructions = PLAN_INSTRUCTIONS
        if plus_requested(self.brief):
            instructions += (
                " For shot requirements use the user's actual wording. Keep a closer view "
                "of the same subject recognizable. Do not invent a macro view, a specific "
                "feature to isolate, or a depth of field. For a requested change of angle "
                "describe a gentle camera orbit around the subject in the video prompt."
            )
        for _ in range(2):
            plan = structured(self.llm, FilmPlan, instructions, data)
            if max(self.policy.sources, default=0) > len(plan.scenes):
                data["correction"] = "Include a scene for every numbered shot in the brief."
                continue
            if (
                not clips
                and self.policy.captions_required
                and not any(scene.caption.strip() for scene in plan.scenes)
            ):
                data["correction"] = "The user requires captions. Supply the requested text."
                continue
            if required and len(plan.scenes) != required:
                data["correction"] = f"Return exactly {required} shots."
                continue
            if requested:
                plan = plan.model_copy(
                    update={
                        "story": "，然后".join(requested)[:320],
                        "scenes": [
                            scene.model_copy(update={"picture": picture})
                            for scene, picture in zip(plan.scenes, requested, strict=True)
                        ],
                    }
                )
            total = self.policy.total_us or round(sum(s.seconds for s in plan.scenes) * 1e6)
            if total > 90_000_000 and not clips:
                data["correction"] = "A single film can be up to 90 seconds."
                continue
            if clips:
                lengths = [s.timeline_duration_us for s in clips]
            else:
                lengths = durations(
                    [s.seconds for s in plan.scenes],
                    total,
                    project.canvas.fps_num,
                    project.canvas.fps_den,
                )
            if not clips and any(
                v > 7_500_000
                and (s.source == "generate" or not project.sources and not self.retrieval)
                for s, v in zip(plan.scenes, lengths, strict=True)
            ):
                data["correction"] = (
                    "Split the sequence. Each generated shot must be at most 7.5 seconds."
                )
                continue
            return plan.model_copy(
                update={
                    "scenes": [
                        s.model_copy(update={"seconds": v / 1e6})
                        for s, v in zip(plan.scenes, lengths, strict=True)
                    ]
                }
            )
        raise AgentInputError(
            "分镜数量与要求不一致，或单个生成镜头超过 7.5 秒。", code="director_plan"
        )

    def search(
        self, shot: int, scene: Scene, length: int, exclude: set[str], query: str = ""
    ) -> Take | None:
        service = self.retrieval
        if service is None:
            return None
        parameters = Selection(shot=shot, duration_us=length, query=query or scene.picture)

        def retrieve() -> Take | None:
            matches = service.search(
                query_text=parameters.query,
                query_image_base64=None,
                filters={
                    "minimum_duration_seconds": length / 1e6,
                    "excluded_segment_ids": sorted(exclude),
                },
                top_k=6,
            )
            for result in matches:
                e = result.entity
                duration = round((float(e["end_time"]) - float(e["start_time"])) * 1e6)
                if (
                    duration < length
                    or result.segment_id in exclude
                    or not all(e.get(k) for k in ("source_url", "license_name", "storage_key"))
                ):
                    continue
                ref = MediaSourceRef(
                    source_id=result.segment_id,
                    origin="licensed_library",
                    storage_key=e["storage_key"],
                    retention_class="library",
                    metadata={
                        "license_name": e["license_name"],
                        "source_url": e["source_url"],
                        "duration_us": duration,
                        "reranker_score": result.reranker_score,
                        "routes": result.route_ranks,
                    },
                )
                return Take(ref, 0, duration, str(e.get("description_text", "")))
            return None

        return authorized("search_library", self.version, parameters, retrieve)

    def motion_reference(
        self, scene: Scene, length: int, portrait: bool, feedback: str
    ) -> MotionGuide | None:
        if (
            not self.generator
            or not self.generator.camera_enabled
            or not requests_motion_reference(self.brief, scene.picture + " " + scene.prompt)
        ):
            return None
        guides = self.generator.motion_guides(length, portrait=portrait)
        if not guides:
            return None
        choice = structured(
            self.llm,
            MotionReferenceChoice,
            REFERENCE_SELECTION_SYSTEM,
            {
                "instruction": scene.picture,
                "previous_review": feedback,
                "reference_generator": self.generator.depth_model,
                "candidates": [
                    {"number": i, "description": g.description, "seconds": g.frames / g.fps}
                    for i, g in enumerate(guides, 1)
                ],
            },
        )
        index = chosen_guide_index(choice, len(guides))
        return guides[index] if index is not None else None

    def generate(
        self,
        project: EditingProjectV2,
        shot: int,
        scene: Scene,
        length: int,
        attempt: int,
        feedback: str = "",
    ) -> Take:
        if self.generator is None:
            raise AgentInputError(
                "没有符合要求的备用画面，当前任务不能生成新镜头。", code="director_source"
            )
        portrait = project.canvas.height > project.canvas.width
        upload = self.initial_image if shot == 1 else None
        spec = self.board.frames[shot - 1] if self.board else None
        anchored = bool(upload or (spec and spec.link != "new"))
        slide = tracking_repair(
            self.brief,
            scene.picture,
            has_image=anchored,
            enabled=(attempt > 1 or self.board is not None)
            and self.generator.camera_enabled
            and self.generator.generated_depth_enabled,
            duration_us=length,
        )
        guide = (
            None if anchored or slide else self.motion_reference(scene, length, portrait, feedback)
        )
        base = json.dumps(
            [self.session, self.version, shot, attempt, scene.prompt, feedback], ensure_ascii=False
        )
        if not self.board or not spec:
            return self._render_take(
                project, shot, scene, length, attempt, feedback, upload, slide, guide, 0, ""
            )
        ref = self.references.get(spec.reference)
        if spec.reference and (clips := primary_segments(project)):
            active = clips[spec.reference - 1]
            source = next(s for s in project.sources if s.source_id == active.source_id)
            ref = Reference(source, active.source_start_us, active.source_duration_us)
        shoot = Shoot(
            board=self.board,
            shot=shot,
            scene=scene,
            length=length,
            portrait=portrait,
            version=self.version,
            attempt=attempt,
            scope=base,
            root=self.root,
            generator=self.generator,
            reviewer=self.reviewer,
            llm=self.llm,
            feedback=feedback,
            brief=self.brief,
        )

        def render(image: str | None, index: int) -> MediaSourceRef:
            return self._render_take(
                project,
                shot,
                scene,
                length,
                attempt,
                feedback,
                image,
                slide,
                guide,
                index,
                self.board.style if self.board else "",
            ).ref

        source = shoot.run(
            upload=upload,
            motion=bool(guide or slide),
            ref=ref,
            render=render,
            persistent=not has_uploads(project),
        )
        return Take(source, 0, int(source.metadata["duration_us"]), scene.picture)

    def _render_take(
        self,
        project: EditingProjectV2,
        shot: int,
        scene: Scene,
        length: int,
        attempt: int,
        feedback: str,
        image: str | None,
        slide: Literal["slide_left", "slide_right"] | None,
        guide: MotionGuide | None,
        candidate: int,
        style: str,
    ) -> Take:
        assert self.generator is not None
        portrait = project.canvas.height > project.canvas.width
        grounded = self.generator.prompt_strategy == "grounded" and self.generator.model in {
            "ltxv13b",
            "ltx23_22b",
        }
        prompt = description_for_generator(scene.prompt, scene.picture, feedback, grounded)
        if style:
            prompt = f"{prompt}. Visual style: {style}"
        if grounded:
            prompt = rewrite_ltx_prompt(
                self.llm,
                prompt,
                model=self.generator.model,
                duration_us=length,
                initial_image=image,
                camera=explicit_camera_slide(scene.picture),
            )
        scope = json.dumps(
            [self.session, self.version, shot, attempt, prompt, guide.id if guide else slide],
            ensure_ascii=False,
        )
        if candidate:
            fingerprint = hashlib.sha256((image or "").encode()).hexdigest()[:20]
            scope += f"/plus/{candidate}/{fingerprint}"
        depth_guide = None
        if slide:
            preview = generate_source(
                self.generator.generate,
                base_version=self.version,
                session_id=self.session,
                scope=scope + "/camera",
                prompt=prompt,
                negative_prompt="",
                portrait=portrait,
                duration_us=length,
                persistent=False,
                attempt=attempt,
                camera_path=[CameraStep(motion=slide, weight=1)],
            )
            depth_guide = self.generator.camera_guide(preview)
            scope += "/camera-depth"
        source = generate_source(
            self.generator.generate,
            base_version=self.version,
            session_id=self.session,
            scope=scope,
            prompt=prompt,
            negative_prompt="",
            portrait=portrait,
            duration_us=length,
            persistent=not candidate and not has_uploads(project),
            attempt=attempt,
            initial_image=image,
            motion_guide=guide,
            generated_depth_guide=depth_guide,
        )
        source.metadata["generation_prompt_strategy"] = "grounded" if grounded else "baseline"
        return Take(source, 0, int(source.metadata["duration_us"]), scene.picture)

    def music(self, project: EditingProjectV2, length: int, mood: str) -> list[DomainEditCommand]:
        with TemporaryDirectory(dir=self.root) as tmp:
            ref, track = authorized(
                "compose_music",
                self.version,
                Selection(shot=0, duration_us=length, query=mood),
                lambda: soundtrack(
                    self.store,
                    Path(tmp) / "score.wav",
                    self.session,
                    length,
                    mood,
                    persistent=not has_uploads(project),
                    under_speech=has_uploads(project),
                ),
            )
        return [RegisterSource(source=ref), AddTrack(track=track)]

    def assemble(
        self, project: EditingProjectV2, plan: FilmPlan, canvas: Canvas
    ) -> list[DomainEditCommand]:
        self.board = plan.design
        if self.board:
            self.board.validate_shots(len(plan.scenes))
        self.references.clear()
        if primary_segments(project):
            return []
        if project.timeline.tracks:
            raise AgentInputError("项目已有独立轨道，请先在主轨建立剪辑。", code="director_tracks")
        commands: list[DomainEditCommand] = [
            UpdateGoal(goal=self.brief),
            UpdateTitle(title=plan.title),
        ]
        if canvas != project.canvas:
            commands.append(UpdateCanvas(canvas=canvas))
            project = project.model_copy(update={"canvas": canvas})
        refs = {r.source_id: r for r in project.sources}
        clips: list[VideoSegment] = []
        cues: list[TextSegment] = []
        inputs = catalog(project)
        p = self.policy
        primary = has_uploads(project) and not (p.generated_only or p.stock_only)
        lengths = [round(s.seconds * 1e6) for s in plan.scenes]
        total = sum(lengths)
        head = 0
        stock_used = non_original = 0
        for i, (scene, length) in enumerate(zip(plan.scenes, lengths, strict=True), 1):
            candidates = available(inputs, clips, length)
            take = None
            must_use_original = primary and non_original + length > round(total * max(0.5, p.ratio))
            allow_stock = self.retrieval and (
                not primary or stock_used + length <= round(total * p.ratio)
            )
            required_source = p.sources.get(i)
            choice = required_source or scene.source
            if p.stock_only:
                choice = "library"
            elif p.generated_only or (
                i == 1 and self.initial_image and not primary and not required_source
            ):
                choice = "generate"
            elif p.originals_only or must_use_original:
                choice = "project"
            if required_source and required_source != choice:
                raise AgentInputError(
                    f"第 {i} 个镜头的来源和素材限制冲突。", code="director_source"
                )
            if choice == "project" or (choice == "auto" and (scene.candidate or primary)):
                eligible = {
                    k: v
                    for k, v in candidates.items()
                    if not (must_use_original or p.originals_only or required_source == "project")
                    or v.ref.origin == "user_upload"
                }
                take = eligible.get(scene.candidate) or next(iter(eligible.values()), None)
                if not take and (
                    must_use_original or p.originals_only or required_source == "project"
                ):
                    raise AgentInputError(
                        f"第 {i} 个镜头缺少足够长的未用原片，无法满足原片占比。",
                        code="director_footage",
                    )
            if (
                not take
                and allow_stock
                and required_source != "generate"
                and (choice != "generate" or not self.generator)
            ):
                take = self.search(i, scene, length, set(refs))
            if (
                not take
                and self.generator
                and not p.stock_only
                and required_source != "library"
                and length <= 7_500_000
            ):
                take = self.generate(project, i, scene, length, 1)
            if not take and not required_source and not p.generated_only and not p.stock_only:
                take = next(iter(candidates.values()), None)
            if not take:
                raise AgentInputError(
                    f"第 {i} 个镜头没有可用素材，请补充原片或允许生成。", code="director_source"
                )
            self.references[i] = Reference(take.ref, take.start, length)
            if take.ref.source_id not in refs:
                commands.append(RegisterSource(source=take.ref))
                refs[take.ref.source_id] = take.ref
            if take.ref.origin == "licensed_library":
                stock_used += length
            if take.ref.origin != "user_upload":
                non_original += length
            clips.append(
                VideoSegment(
                    segment_id=f"film-{i}",
                    source_id=take.ref.source_id,
                    timeline_start_us=head,
                    timeline_duration_us=length,
                    source_start_us=take.start,
                    source_duration_us=length,
                    reason=scene.picture,
                    audio_volume=1 if take.ref.origin == "user_upload" and not p.mute else 0,
                )
            )
            if p.captions and scene.caption.strip():
                size = round(min(canvas.width, canvas.height) * 0.047)
                cues.append(
                    TextSegment(
                        segment_id=f"film-caption-{i}",
                        start_us=head,
                        duration_us=length,
                        text=scene.caption.strip(),
                        style=TextStyle(size=size, border_width=max(1, size / 19), y=0.88),
                    )
                )
            head += length
        music_commands: list[DomainEditCommand] = []
        if p.music and (p.music_required or plan.music != "none" or not primary):
            music_commands = self.music(
                project, total, plan.music if plan.music != "none" else "calm"
            )

        def build_tracks() -> list[DomainEditCommand]:
            assembled = commands.copy()
            assembled.append(
                AddTrack(track=VideoTrack(track_id="film", name="主画面", segments=clips))
            )
            if cues:
                assembled.append(
                    AddTrack(track=TextTrack(track_id="film-captions", name="字幕", segments=cues))
                )
            assembled.extend(music_commands)
            return assembled

        return authorized("assemble_timeline", self.version, plan, build_tracks)
