from __future__ import annotations

import json
import logging
import math
import re
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast
from uuid import UUID

from langgraph.graph import END, START, StateGraph
from pydantic import TypeAdapter, ValidationError

from camcat.agent.caption_repair import (
    protected_caption_terms,
    repair_caption_text,
    retains_caption_terms,
)
from camcat.agent.context import (
    compact_materials,
    plan_with_materials,
    planning_snapshot,
    prompt_schema,
    recoverable_prefix,
    source_duration_limits,
)
from camcat.agent.contract import (
    CommandProposal,
    InitialCommandProposal,
    PrimaryClipProposal,
    RefinementCommandProposal,
    RevisionCommandProposal,
    command_proposal_schema,
    refinement_proposal_schema,
)
from camcat.agent.cut_review import review_request
from camcat.agent.direction import FilmPlan, Policy, direct_request
from camcat.agent.errors import AgentInputError, EditPlanRejected
from camcat.agent.intent import EmptyProjectAction, RequirementIntent
from camcat.agent.narrative import narrative_ordering_requested
from camcat.agent.persistence import StatePersistenceService
from camcat.agent.scope import editing_retrieval_filters
from camcat.agent.scoped_edit import (
    ClipGain,
    PictureSwap,
    RemoveCaptions,
    edit_adapter,
    picture_candidates,
    revision_candidates,
    scoped_commands,
    select_timeline_edit,
    verify_edit_target,
)
from camcat.agent.sequence import (
    SEQUENCE_SYSTEM,
    SourceSequenceProposal,
    material_aliases,
    sequence_commands,
    sequence_payload,
    source_filenames,
)
from camcat.agent.sequence_evidence import (
    EVIDENCE_SEQUENCE_SYSTEM,
    EvidenceSequenceProposal,
    evidence_materials,
    resolve_evidence,
)
from camcat.agent.shot_repair import ExistingShotRequest, RepairDecision
from camcat.agent.storyboard import select_storyboard, storyboard_slots
from camcat.agent.trace import attach_failure_trace, capture_tools
from camcat.agent.video_generation import (
    CAMERA_TOOL_INSTRUCTIONS,
    FIXED_ORBIT_SYSTEM,
    GENERATION_SYSTEM,
    LTX_CAMERA_INSTRUCTIONS,
    LTX_DISTILLED_PROMPT_INSTRUCTIONS,
    ORBIT_TOOL_INSTRUCTIONS,
    PICTURE_REQUIREMENT_POLICY,
    REFERENCE_SELECTION_SYSTEM,
    REFERENCE_TOOL_INSTRUCTIONS,
    SHOT_OBSERVATION_INSTRUCTIONS,
    WAN_CAMERA_INSTRUCTIONS,
    CameraGenerationDecision,
    CameraStep,
    GenerateCameraVideo,
    GenerateReferenceVideo,
    GenerateVideo,
    GenerationDecision,
    MotionReferenceChoice,
    RefineCameraVideo,
    RenderOrbit,
    ShotQuestion,
    chosen_guide_index,
    explicit_camera_slide,
    explicit_generation_seconds,
    native_camera_requested,
    requested_picture_checks,
    requires_orbit_illustration,
    supports_orbit_illustration,
)
from camcat.agent.visual_edit import (
    AskUser,
    ReplacePicture,
    SearchMaterial,
    VisualFeedback,
    VisualRequirement,
    VisualRevisionDecision,
    VisualVerdict,
    explicit_visual_requirement,
    primary_segments,
    review_segment,
    separate_embedded_audio,
)
from camcat.domain.commands import (
    AddAudioSegment,
    AddTrack,
    DomainEditCommand,
    InsertSegment,
    RegisterSource,
    RemoveSegment,
    ReplaceSegmentMedia,
    SetRenderPolicy,
    SetSegmentTransform,
    SetVideoAudioVolume,
    UpdateCanvas,
    UpdateTextSegment,
)
from camcat.domain.project import (
    AudioSegment,
    AudioTrack,
    Canvas,
    EditingProjectV2,
    MediaSourceRef,
    TextSegment,
    TextTrack,
    Transform,
    VideoSegment,
    VideoTrack,
)
from camcat.domain.reducer import reduce_commands
from camcat.domain.render_policy import RenderingPolicy
from camcat.editing.captions import source_captions as _source_captions
from camcat.editing.cutaway import (
    DIALOGUE_CAPTIONS,
    MIN_STOCK_SPEED,
    cutaway_commands,
    explicit_opening_subject,
    permits_generation_fallback,
    validate_cutaway,
)
from camcat.editing.linked_audio import (
    linked_background_audio_commands,
    linked_source_audio_updates,
)
from camcat.editing.policies import (
    choose_aspect_ratio,
    explicit_external_ratio,
    explicit_source_range,
    prepare_source_candidates,
    requested_aspect_ratio,
    requests_export,
)
from camcat.editing.requirements import (
    delivery_constraints,
    explicit_music_policy,
    validate_delivery,
)
from camcat.editing.spoken_edges import quoted_edge_trim, spoken_edge_commands
from camcat.editing.text import instruction_clauses, negated_prefix
from camcat.localization.source_draft import source_video_commands
from camcat.retrieval.service import RankedMaterial, RetrievalService
from camcat.schemas import EditingSessionResponse
from camcat.services.cutaway import CutawayObservation, choose_illustration, observe_opening
from camcat.services.generation_prompt import rewrite_ltx_prompt
from camcat.services.narrative import NativeNarrativePlanner
from camcat.services.object_store import ObjectStore
from camcat.services.picture_selection import choose_picture
from camcat.services.providers import ProviderOutputError, QwenChatClient
from camcat.services.review_context import ShotObservationContext
from camcat.services.shot_repair import submit_shot_effect
from camcat.services.telemetry import capture_provider_calls
from camcat.services.video_generation import (
    VIDEO_PROFILES,
    VideoGenerationService,
    frames_for_window,
)
from camcat.services.visual_edit_review import VisualEditReviewer
from camcat.timeline.compiler import TimelineCompilerV2
from camcat.timeline.frames import us_range_to_frames

if TYPE_CHECKING:
    from videostudio.director import Director


class VisibleTimelineError(ValueError):
    """A planned text/audio track would fail the native compiler's visible bounds."""


class RequestedSourceRangeError(ValueError):
    """A structurally valid plan does not honor the user's absolute source crop."""


class CaptionRewriteError(ValueError):
    """A caption rewrite changes the script or fails to shorten the wording."""


class CamCatState(TypedDict, total=False):
    mode: Literal["search", "edit"]
    query_text: str
    query_image_base64: str
    explicit_filters: dict[str, Any]
    top_k: int
    current_document: dict[str, Any]
    plan_version: int
    base_version: int
    intent: dict[str, Any]
    filters: dict[str, Any]
    ranked_materials: list[dict[str, Any]]
    source_materials: list[dict[str, Any]]
    domain_commands: list[dict[str, Any]]
    simulated_document: dict[str, Any]
    cut_review: dict[str, Any]
    code_mode: bool
    code_review: dict[str, Any]
    shotcut_plan: dict[str, Any] | None
    film_plan: dict[str, Any]
    final_answer: str
    route_sequence: list[str]
    node_trace: list[dict[str, Any]]
    session_id: str
    owner_id: str
    persistence_reason: str
    persisted_version: int
    persisted_document: dict[str, Any]
    planning_recovery: str | None
    cutaway_evidence: dict[str, Any]
    cutaway_selected_id: str
    cutaway_selection_reason: str
    cutaway_generate: bool
    cutaway_visual_requirement: dict[str, Any]
    cutaway_stock_id: str
    generated_video_source: dict[str, Any]
    generated_followup_source: dict[str, Any] | None
    generated_first_us: int
    generated_visual_checks: list[str]
    generated_observation_questions: list[dict[str, str]]
    camera_refinement: dict[str, Any]
    standalone_generation_us: int
    generation_attempts: list[dict[str, Any]]
    existing_generated_edit: bool
    defer_render: bool
    render_job_id: str
    shot_repair_action: Literal["apply_local", "new_take"]
    shot_repair_history: list[dict[str, Any]]
    generated_visual_requirement: dict[str, Any]
    spoken_edges: tuple[str, str]
    visual_feedback: dict[str, Any]
    visual_review_history: list[dict[str, Any]]
    shot_observations: dict[str, Any]
    review_context_usage: dict[str, Any]
    visual_searches: int
    visual_repairs: int
    visual_action: Literal["search_material", "replace_picture"]
    candidate_observations: list[dict[str, Any]]
    editing_context_usage: dict[str, Any]


class CamCatGraph:
    def __init__(
        self,
        *,
        llm: QwenChatClient,
        retrieval: RetrievalService,
        persistence: StatePersistenceService | None = None,
        narrative: NativeNarrativePlanner | None = None,
        visual_reviewer: VisualEditReviewer | None = None,
        video_generation: VideoGenerationService | None = None,
        library_retrieval_enabled: bool = True,
        videostudio_mcp_enabled: bool = False,
        review_store: ObjectStore | None = None,
        preview_root: Path | None = None,
    ) -> None:
        self.llm = llm
        self.retrieval = retrieval
        self.persistence = persistence or StatePersistenceService()
        self.narrative = narrative
        self.visual_reviewer = visual_reviewer
        self.video_generation = video_generation
        self.library_retrieval_enabled = library_retrieval_enabled
        self.videostudio_mcp_enabled = videostudio_mcp_enabled
        self.review_store = review_store
        self.preview_root = preview_root
        graph = StateGraph(CamCatState)
        graph.add_node(
            "understand_requirement", self._traced("understand_requirement", self.understand)
        )
        graph.add_node("plan_query", self._traced("plan_query", self.plan_query))
        graph.add_node("retrieve_material", self._traced("retrieve_material", self.retrieve))
        graph.add_node("generate_video", self._traced("generate_video", self.generate_video))
        graph.add_node(
            "generate_edit_plan", self._traced("generate_edit_plan", self.generate_commands)
        )
        graph.add_node(
            "generate_subtitles", self._traced("generate_subtitles", self.generate_subtitles)
        )
        graph.add_node("validate_project", self._traced("validate_project", self.validate_project))
        graph.add_node(
            "review_visual_edit", self._traced("review_visual_edit", self.review_visual_edit)
        )
        graph.add_node(
            "revise_visual_edit", self._traced("revise_visual_edit", self.revise_visual_edit)
        )
        graph.add_node(
            "repair_generated_shot",
            self._traced("repair_generated_shot", self.repair_generated_shot),
        )
        graph.add_conditional_edges(
            "repair_generated_shot",
            lambda state: state["shot_repair_action"],
            {"apply_local": "validate_project", "new_take": "generate_video"},
        )
        graph.add_node("persistence", self._traced("persistence", self.persist))
        graph.add_node("review_cut", self._traced("review_cut", self.review_cut))
        if videostudio_mcp_enabled:
            from videostudio.code_run import needs_film
            from videostudio.live import eligible
            from videostudio.shotcut import requested as shotcut_requested

            graph.add_node("shotcut_edit", self._traced("shotcut_edit", self.shotcut_edit))
            graph.add_edge("shotcut_edit", "persistence")
            graph.add_node("plan_film", self._traced("plan_film", self.plan_film))
            graph.add_node("assemble_film", self._traced("assemble_film", self.assemble_film))
            graph.add_edge("plan_film", "assemble_film")
            graph.add_edge("assemble_film", "review_cut")
            graph.add_node("code_edit", self._traced("code_edit", self.code_edit))
            graph.add_edge("code_edit", "persistence")
            graph.add_conditional_edges(
                "review_cut",
                lambda s: (
                    "code_edit"
                    if s.get("code_mode") and not s["cut_review"]["remaining"]
                    else "persistence"
                ),
                {"code_edit": "code_edit", "persistence": "persistence"},
            )

            def start_edit(state: CamCatState) -> str:
                if (
                    state.get("mode") != "edit"
                    or not state.get("current_document")
                    or state.get("defer_render")
                ):
                    return "general"
                instruction = state.get("query_text", "")
                if state.get("code_mode"):
                    project = EditingProjectV2.model_validate(state["current_document"])
                    return (
                        "film"
                        if needs_film(project, instruction, bool(state.get("query_image_base64")))
                        else "code"
                    )
                if state.get("shotcut_plan") is not None or (
                    shotcut_requested(instruction) and not state.get("query_image_base64")
                ):
                    return "shotcut"
                if direct_request(instruction):
                    return "film"
                if state.get("query_image_base64"):
                    return "general"
                if review_request(instruction):
                    return "cut"
                return "tools" if eligible(instruction) else "general"

            graph.add_node("videostudio", self._traced("videostudio", self.studio_edit))
            graph.add_conditional_edges(
                START,
                start_edit,
                {
                    "tools": "videostudio",
                    "code": "code_edit",
                    "shotcut": "shotcut_edit",
                    "general": "understand_requirement",
                    "cut": "review_cut",
                    "film": "plan_film",
                },
            )
            graph.add_conditional_edges(
                "videostudio",
                lambda state: "validate" if state.get("domain_commands") else "general",
                {"validate": "validate_project", "general": "understand_requirement"},
            )
        else:
            graph.add_edge("review_cut", "persistence")
            graph.add_edge(START, "understand_requirement")
        graph.add_edge("understand_requirement", "plan_query")
        graph.add_edge("plan_query", "retrieve_material")
        graph.add_node(
            "select_cutaway_material",
            self._traced("select_cutaway_material", self.select_cutaway_material),
        )
        graph.add_conditional_edges(
            "retrieve_material",
            self._route_after_retrieval,
            {
                "search": END,
                "edit": "generate_edit_plan",
                "generate": "generate_video",
                "inspect": "review_visual_edit",
                "choose_cutaway": "select_cutaway_material",
            },
        )
        graph.add_conditional_edges(
            "select_cutaway_material",
            lambda state: "generate" if state.get("cutaway_generate") else "edit",
            {"generate": "generate_video", "edit": "generate_edit_plan"},
        )
        graph.add_edge("generate_video", "generate_edit_plan")
        graph.add_edge("generate_edit_plan", "generate_subtitles")
        graph.add_edge("generate_subtitles", "validate_project")
        graph.add_conditional_edges(
            "validate_project",
            lambda state: (
                "review" if self._visual_requirement(state) else self._delivery_route(state)
            ),
            {"review": "review_visual_edit", "accept": "persistence", "cut": "review_cut"},
        )
        graph.add_conditional_edges(
            "review_visual_edit",
            lambda state: (
                self._delivery_route(state)
                if (route := self._route_after_review(state)) == "accept"
                else route
            ),
            {
                "accept": "persistence",
                "cut": "review_cut",
                "repair_generated": "repair_generated_shot",
                "revise": "revise_visual_edit",
                "next_cutaway": "select_cutaway_material",
            },
        )
        graph.add_conditional_edges(
            "revise_visual_edit",
            lambda state: state["visual_action"],
            {"search_material": "revise_visual_edit", "replace_picture": "validate_project"},
        )
        graph.add_edge("persistence", END)
        self.compiled = graph.compile()

    def invoke(self, state: CamCatState) -> CamCatState:
        return cast(CamCatState, self.compiled.invoke(self._initial(state)))

    def stream(self, state: CamCatState) -> Any:
        return self.compiled.stream(self._initial(state), stream_mode="values")

    @staticmethod
    def _initial(state: CamCatState) -> CamCatState:
        return {
            **state,
            "route_sequence": [],
            "node_trace": [],
            "explicit_filters": state.get("explicit_filters", {}),
        }

    def code_edit(self, state: CamCatState) -> dict[str, Any]:
        from videostudio.code_run import produce

        from camcat.domain.commands import SetCodeRevision

        if self.review_store is None or self.preview_root is None or self.visual_reviewer is None:
            raise AgentInputError("代码剪辑需要配置素材存储和视觉审片服务。", code="code_config")
        project = EditingProjectV2.model_validate(
            state.get("simulated_document") or state["current_document"]
        )
        seed = source_video_commands(project)
        draft = reduce_commands(project, seed).project if seed else project
        snapshot = EditingSessionResponse(
            editing_session_id=UUID(state["session_id"]),
            state_version=state["base_version"],
            state=draft,
            updated_at=datetime.now(UTC),
        )
        brief = state["query_text"]
        cut, receipt = produce(
            snapshot,
            brief,
            store=self.review_store,
            root=self.preview_root,
            llm=self.llm,
            reviewer=self.visual_reviewer,
            prepared=bool(state.get("film_plan")),
        )
        command = SetCodeRevision(revision=receipt)
        updated = reduce_commands(cut.state, [command]).project
        edits = [*seed, *cut.commands, command]
        message = f"剪辑程序已通过审片，共尝试 {receipt.attempts} 次。{receipt.feedback[-1]}"
        changes: CamCatState = {
            "domain_commands": [
                *state.get("domain_commands", []),
                *(c.model_dump(mode="json") for c in edits),
            ],
            "simulated_document": updated.model_dump(mode="json", by_alias=True),
            "intent": state.get("intent")
            or RequirementIntent(search_query="", operation_scope="structural").model_dump(
                mode="json"
            ),
            "code_review": {
                "backend": receipt.backend,
                "attempts": receipt.attempts,
                "feedback": receipt.feedback,
                "summary": message,
            },
            "route_sequence": [*state.get("route_sequence", []), "code_edit"],
            "final_answer": message,
        }
        return {**changes, **self.validate_project({**state, **changes})}

    def shotcut_edit(self, state: CamCatState) -> dict[str, Any]:
        from videostudio.shotcut import Plan, plan_edit

        project = EditingProjectV2.model_validate(state["current_document"])
        seed = source_video_commands(project)
        draft = reduce_commands(project, seed).project if seed else project
        if not primary_segments(draft):
            raise AgentInputError("请先上传要处理的视频。", code="shotcut_empty")
        plan = (
            Plan.model_validate(state["shotcut_plan"])
            if state.get("shotcut_plan") is not None
            else plan_edit(self.llm, draft, state["query_text"])
        )
        return {
            "intent": RequirementIntent(search_query="", operation_scope="structural").model_dump(
                mode="json"
            ),
            "route_sequence": ["shotcut_edit"],
            "shotcut_plan": plan.model_dump(mode="json"),
            "domain_commands": [command.model_dump(mode="json") for command in seed],
            "simulated_document": draft.model_dump(mode="json", by_alias=True),
            "final_answer": "Shotcut 将单独导出成片和可编辑工程。后续指令仍从网页草稿开始。",
        }

    def studio_edit(self, state: CamCatState) -> dict[str, Any]:
        from videostudio.live import execute_edits

        project = EditingProjectV2.model_validate(state["current_document"])
        seed = source_video_commands(project)
        draft = reduce_commands(project, seed).project if seed else project
        if not primary_segments(draft):
            return {}
        snapshot = EditingSessionResponse(
            editing_session_id=UUID(state["session_id"]),
            state_version=state["base_version"],
            state=draft,
            updated_at=datetime.now(UTC),
        )
        edits = execute_edits(snapshot, instruction=state["query_text"], llm=self.llm)
        if not edits:
            return {}
        commands = [*seed, *edits]
        updated = reduce_commands(project, commands).project
        return {
            "intent": RequirementIntent(search_query="", operation_scope="structural").model_dump(
                mode="json"
            ),
            "route_sequence": ["videostudio"],
            "domain_commands": [c.model_dump(mode="json") for c in commands],
            "simulated_document": updated.model_dump(mode="json", by_alias=True),
            "final_answer": "已按指定镜头和时间范围更新剪辑。",
        }

    def understand(self, state: CamCatState) -> dict[str, Any]:
        if state.get("mode") == "edit" and state.get("current_document"):
            edges = quoted_edge_trim(state.get("query_text", ""))
            if edges:
                return {
                    "spoken_edges": edges,
                    "intent": RequirementIntent(
                        search_query="", operation_scope="structural"
                    ).model_dump(mode="json"),
                    "final_answer": "按当前草稿的原声定位两处台词。",
                }
        schema = RequirementIntent.model_json_schema()
        schema["required"] = [*schema["required"], "opening_cutaway_subject"]
        document = state.get("current_document")
        project = EditingProjectV2.model_validate(document) if document else None
        user = state.get("query_text", "用参考图片寻找相似素材")
        if project and state.get("mode") == "edit" and not state.get("query_image_base64"):
            focus = select_timeline_edit(
                self.llm, project, user, state.get("plan_version", state.get("base_version", 0))
            )
            if focus and (not isinstance(focus, PictureSwap) or self.visual_reviewer is not None):
                picture = isinstance(focus, PictureSwap)
                scoped_intent = RequirementIntent(
                    search_query=focus.description if isinstance(focus, PictureSwap) else "",
                    operation_scope="structural"
                    if picture or isinstance(focus, RemoveCaptions)
                    else "refine",
                    timeline_edit=focus,
                    visual_requirement=(
                        VisualRequirement(shot=focus.shot, description=focus.description)
                        if isinstance(focus, PictureSwap)
                        else None
                    ),
                    delivery_constraints=delivery_constraints(user),
                ).model_dump(mode="json")
                scoped_intent["external_material_ratio_limit"] = (
                    0.0
                    if isinstance(focus, PictureSwap) and focus.pool == "uploads"
                    else explicit_external_ratio(user)
                )
                return {"intent": scoped_intent, "final_answer": "已定位本次改稿需要的轨道。"}
        schema["properties"].pop("timeline_edit")
        for unused in ("ClipGain", "RemoveCaptions", "PictureSwap", "ClarifyTarget"):
            schema.get("$defs", {}).pop(unused, None)
        can_replace_opening = bool(
            self.video_generation
            and state.get("mode") == "edit"
            and any(
                ref.get("origin") == "user_upload" for ref in (document or {}).get("sources", [])
            )
        )
        picture_hint = ""
        if can_replace_opening:
            schema["required"].extend(["opening_cutaway_source", "opening_picture_clauses"])
            picture_hint = (
                " For an opening replacement, opening_picture_clauses copies exact user phrases "
                "describing the NEW picture, its objects, motion, order, exclusions and framing. "
                "Exclude the original shot being removed, cut-back, overall duration, soundtrack, "
                "captions and export. Use [] for other requests."
            )
        else:
            schema["properties"].pop("opening_picture_clauses")
        empty_project = bool(
            state.get("mode") == "edit"
            and document
            and not document.get("sources")
            and not document.get("timeline", {}).get("tracks")
            and self.video_generation
        )
        if empty_project:
            schema["required"].append("standalone_video_requested")
            if state.get("query_image_base64"):
                picture_hint += (
                    " An image is attached. Requests to animate it or use it as the first "
                    "frame are standalone video generation. Requests to find similar material "
                    "use the image for search."
                )
        available_guide = any(
            ref.get("origin") == "generated_video"
            and (
                ref.get("metadata", {}).get("generation_backend") == "minwm_wan21"
                or ref.get("metadata", {}).get("camera_guide_job_id")
            )
            for ref in (state.get("current_document") or {}).get("sources", [])
        )
        refinement_hint = ""
        if available_guide:
            schema["required"].append("camera_refinement")
            refinement_hint = (
                " The current project has a generated camera reference. Set camera_refinement "
                "to the requested shot and appearance only for an explicit request to regenerate "
                "that existing shot using LTX with its motion as reference. Otherwise return null."
            )
        else:
            schema["properties"].pop("camera_refinement")
        schema["required"].append("preview_only")
        refinement_hint += (
            " Set preview_only only when the user explicitly wants just a draft or forbids export."
        )
        if any(
            ref.get("origin") == "generated_video"
            for ref in (state.get("current_document") or {}).get("sources", [])
        ):
            schema["required"].append("generated_look_edit")
            refinement_hint += (
                " The current timeline contains generated footage. For a request to modify the "
                "visible look, exposure, color, or a localized visual event of a CURRENT generated "
                "shot while retaining its content, set generated_look_edit to that shot and the "
                "entire requested change including its time window. For generating a new scene, "
                "LTX rephotography, replacements, material search, audio or text edits use null."
            )
        else:
            schema["properties"].pop("generated_look_edit")
        result = self.llm.json_completion(
            system=(
                "You are CamCat's requirement-understanding node. Return strict JSON with "
                "search_query, target_duration_seconds, style, event_type, tags, platform, "
                "story_arc, pacing, operation_scope, planning_mode, caption_language, "
                "caption_operation, video_transform_requested, response_summary, "
                "and delivery_constraints. planning_mode is source_sequence only when the "
                "requested edit solely selects/orders complete uploaded originals, without "
                "additional effects, speed changes, new audio or text. For other editing "
                "operations use commands. opening_cutaway_subject identifies the person or object "
                "shown at the start whose picture should be replaced with related B-roll until "
                "the cut back. This edit may include a crop, aspect ratio and captions. Return "
                "null for other edits, including additional effects or new cutaway music. "
                "Set opening_cutaway_source to generate only when the user explicitly requests "
                "a newly AI-generated replacement video or B-roll for that source opening. "
                "When the opening uses newly generated footage AND the rest of the film has "
                "subtitles, dubbing or an export, opening_cutaway_source is still generate. "
                "Generating only subtitles, dubbing or a final export does not generate footage. "
                "Use library_then_generate when asked to search for existing footage FIRST and "
                "generate a replacement only if no suitable clip is available. "
                "Use library for all other requests, for negations of generation, and when "
                "the user asks about generation without requesting it. "
                "standalone_video_requested is true for an explicit request to synthesize a new "
                "video directly from a scene description, independent of uploaded footage. It is "
                "false for edits, cutaways, exports, material search, and subtitle generation. "
                "caption_language is null unless the user explicitly requests a target subtitle "
                "language or supplies replacement caption words in that language. The language "
                "of the editing instruction alone never requests caption translation. "
                "caption_operation is shorten for requests for shorter caption wording, "
                "rewrite for other wording edits, translate for explicit translation, and "
                "keep when no caption wording change is requested. "
                "video_transform_requested is true only for an explicit request to move, "
                "scale/zoom, rotate or change the opacity of the video frame. A reference image, "
                "energetic style "
                "or an output aspect ratio alone does not request a transform; the renderer "
                "fits and centers the source automatically. "
                "delivery_constraints has transitions/subtitles (auto|allow|forbid), "
                "full_source_clips and use_all_sources (booleans), "
                "preserve_color and preserve_audio (boolean or null; null when unspecified), "
                "and clip_count (integer or null). "
                "Follow explicit prohibitions and the latest correction. full_source_clips means "
                "each selected original file in its entirety at original speed; clip_count is "
                "only an explicitly required number of video clips, otherwise null. "
                "operation_scope must be structural for splitting a clip, inserting or deleting "
                "segments, reordering, adding tracks, or replacing media. Use refine for changes "
                "to existing timing, subtitles, transforms or audio settings. "
                "Set visual_requirement only when the user explicitly asks for visible content "
                "in one output shot, such as replacing the opening with a rainy street. It has "
                "shot (1 for opening, 'last' for ending, 1-based ordinal for a named shot) and "
                "description (the specific visible requirement, in the user's language). Use "
                "null for general editing, multi-shot storyboards, timing-only and subtitle edits. "
                "An explicit first/last-shot content requirement still applies to original-only "
                "edits and to the source_sequence planning mode. "
                "Use auto for unspecified subtitle and transition preferences; a publishing "
                "goal alone never prohibits them. Keep existing source in/out points is "
                "different from using entire source files. Return the fields at the top "
                "level, without wrappers, schema annotations or invented reference URLs. "
                "User footage is always primary." + refinement_hint + picture_hint
            ),
            user=user,
            response_schema=schema,
        )
        try:
            result = RequirementIntent.model_validate(result).model_dump(mode="json")
        except ValidationError:
            raise ProviderOutputError("requirement understanding returned invalid fields") from None
        result["timeline_edit"] = None
        if empty_project and not result["standalone_video_requested"]:
            routing = EmptyProjectAction.model_validate(
                self.llm.json_completion(
                    system=(
                        "The user is in an EMPTY video project, with no footage or timeline. "
                        "Choose generate_scene for a request to synthesize new footage from a "
                        "description or animate a supplied image, even if the user also asks "
                        "to export it. Choose "
                        "retrieve_or_edit for searching existing footage, editing supplied "
                        "material, subtitles, translation, or a general question."
                    ),
                    user=state["query_text"],
                    response_schema=EmptyProjectAction.model_json_schema(),
                    temperature=0,
                )
            )
            result["standalone_video_requested"] = routing.action == "generate_scene"
        if (
            self.visual_reviewer is not None
            and not result.get("timeline_edit")
            and result["visual_requirement"] is None
            and (declared := explicit_visual_requirement(state.get("query_text", "")))
        ):
            result["visual_requirement"] = declared.model_dump(mode="json")
        project_payload = state.get("current_document")
        project = EditingProjectV2.model_validate(project_payload) if project_payload else None
        source_media = project.metadata.get("source_media", []) if project else []
        if (
            project
            and self.visual_reviewer
            and not (
                result.get("timeline_edit")
                or result.get("generated_look_edit")
                or result.get("camera_refinement")
                or state.get("mode") != "edit"
            )
        ):
            shots = primary_segments(project)
            generated_ids = {s.source_id for s in project.sources if s.origin == "generated_video"}
            numbers = [i for i, shot in enumerate(shots, 1) if shot.source_id in generated_ids]
            if numbers:
                route = ExistingShotRequest.model_validate(
                    self.llm.json_completion(
                        system=(
                            "Choose whether this is an in-place visual change to one EXISTING "
                            "generated shot. Adding a visible event or changing exposure, light or "
                            "color while keeping the original scene/camera is modify_picture=true. "
                            "Finding a different shot, generating a fresh scene, editing the cut, "
                            "audio or subtitles is false. Select its one-based shot number; an "
                            "ending change in a one-shot movie still selects shot 1."
                        ),
                        user=json.dumps(
                            {
                                "request": state["query_text"],
                                "total_shots": len(shots),
                                "generated_shot_numbers": numbers,
                            },
                            ensure_ascii=False,
                        ),
                        response_schema=ExistingShotRequest.model_json_schema(),
                        temperature=0,
                    )
                )
                if route.modify_picture and route.shot in numbers:
                    result["generated_look_edit"] = {
                        "shot": route.shot,
                        "description": state["query_text"][:400],
                    }
        if project and not result["opening_cutaway_subject"] and not result.get("timeline_edit"):
            result["opening_cutaway_subject"] = explicit_opening_subject(
                state.get("query_text", "")
            )
        if result["opening_cutaway_subject"] and permits_generation_fallback(user):
            result["opening_cutaway_source"] = "library_then_generate"
        elif result["opening_cutaway_source"] == "library_then_generate":
            result["opening_cutaway_source"] = "library"
        first = source_media[0] if source_media else {}
        has_timeline = project is not None and any(
            track.segments for track in project.timeline.tracks
        )
        width = project.canvas.width if project and has_timeline else int(first.get("width") or 0)
        height = (
            project.canvas.height if project and has_timeline else int(first.get("height") or 0)
        )
        result["aspect_ratio"] = choose_aspect_ratio(
            state.get("query_text", ""),
            width,
            height,
        )
        result["external_material_ratio_limit"] = explicit_external_ratio(
            state.get("query_text", "")
        )
        if (result.get("timeline_edit") or {}).get("pool") == "uploads":
            result["external_material_ratio_limit"] = 0.0
        result["delivery_constraints"] = delivery_constraints(
            state.get("query_text", ""),
            result.get("delivery_constraints"),
            standalone_generation=empty_project and bool(result.get("standalone_video_requested")),
        ).model_dump()
        return {
            "intent": result,
            "final_answer": str(result.get("response_summary", "已理解需求。")),
        }

    def plan_query(self, state: CamCatState) -> dict[str, Any]:
        if state.get("spoken_edges"):
            return {"route_sequence": []}
        intent = state["intent"]
        filters = dict(state.get("explicit_filters", {}))
        if focused := intent.get("timeline_edit"):
            return {
                "filters": filters,
                "route_sequence": ["timeline_edit", "candidate_windows"]
                if focused["type"] == "replace_picture"
                else ["timeline_edit"],
            }
        if state.get("mode") == "edit" and (refine := intent.get("camera_refinement")):
            if (
                self.video_generation is None
                or self.video_generation.model != "ltxv13b"
                or self.visual_reviewer is None
            ):
                raise AgentInputError(
                    "请配置 LTX 和视觉质检服务。", code="generation_configuration"
                )
            return {
                "camera_refinement": refine,
                "route_sequence": ["refine_camera_video", "visual_review"],
            }
        if (
            state.get("mode") == "edit"
            and self.visual_reviewer
            and (look := intent.get("generated_look_edit"))
        ):
            project = EditingProjectV2.model_validate(state["current_document"])
            requirement = VisualRequirement.model_validate(look)
            segment = review_segment(project, requirement)
            source = next(ref for ref in project.sources if ref.source_id == segment.source_id)
            if source.origin == "generated_video":
                return {
                    "existing_generated_edit": True,
                    "simulated_document": state["current_document"],
                    "domain_commands": [],
                    "generated_video_source": source.model_dump(mode="json"),
                    "generated_visual_requirement": look,
                    "generated_visual_checks": [
                        requirement.description,
                        "其余时段保留原镜头的主体、运动和构图。",
                    ],
                    "route_sequence": ["review_visual_edit", "repair_generated_shot"],
                }
        subject = intent.get("opening_cutaway_subject")
        generate = intent.get("opening_cutaway_source") == "generate"
        if state.get("mode") == "edit" and intent.get("standalone_video_requested"):
            project = EditingProjectV2.model_validate(state["current_document"])
            if not project.sources and not project.timeline.tracks:
                if self.video_generation is None or self.visual_reviewer is None:
                    raise AgentInputError(
                        "请配置视频生成和视觉质检服务。", code="generation_configuration"
                    )
                seconds = explicit_generation_seconds(state.get("query_text", ""))
                if seconds is None:
                    reference_enabled = (
                        self.video_generation.camera_enabled
                        and self.video_generation.reference_enabled
                    )
                    seconds = float(
                        intent.get("target_duration_seconds") or (5.0 if reference_enabled else 7.5)
                    )
                duration_us = round(seconds * 1e6)
                frames_for_window(duration_us)
                return {
                    "standalone_generation_us": duration_us,
                    "route_sequence": ["video_generation", "visual_review"],
                }
        if state.get("mode") == "edit" and subject and state.get("current_document"):
            project = EditingProjectV2.model_validate(state["current_document"])
            instruction = state.get("query_text", "")
            crop = explicit_source_range(instruction)
            sources = [s for s in project.sources if s.origin == "user_upload"]
            if crop and len(sources) == 1 and not any(t.segments for t in project.timeline.tracks):
                if self.narrative is None:
                    raise AgentInputError("定位片头出镜需要视觉模型服务", code="cutaway_vision")
                if generate and (self.video_generation is None or self.visual_reviewer is None):
                    raise AgentInputError(
                        "生成片头需要配置视频生成和视觉质检服务。", code="generation_configuration"
                    )
                constraints = delivery_constraints(instruction, intent.get("delivery_constraints"))
                evidence = observe_opening(
                    self.narrative,
                    sources[0],
                    crop,
                    subject,
                    instruction,
                    include_dialogue=constraints.subtitles == "allow",
                    source_description=next(
                        (
                            (m.get("visual_semantics") or {}).get("description", "")
                            for m in project.metadata.get("source_media", [])
                            if m.get("media_id") == sources[0].source_id
                        ),
                        "",
                    ),
                )
                return {
                    "cutaway_evidence": evidence.model_dump(mode="json"),
                    "intent": {**intent, "search_query": evidence.material_query},
                    "filters": filters,
                    "route_sequence": ["video_generation", "visual_review"]
                    if generate
                    else [
                        "dense",
                        "bm25",
                        "scalar",
                        "business_fusion",
                        "qwen_vl_rerank",
                    ],
                }
        if state.get("mode") == "edit" and generate:
            raise AgentInputError(
                "请指定一段原片的起止时间和需替换的片头出镜对象。",
                code="generation_scope",
            )
        if intent.get("event_type"):
            filters.setdefault("event_type", str(intent["event_type"]))
        if isinstance(intent.get("tags"), list) and intent["tags"]:
            filters.setdefault("tags", [str(item) for item in intent["tags"]])
        return {
            "filters": filters,
            "route_sequence": ["dense", "bm25", "scalar", "business_fusion", "qwen_vl_rerank"],
        }

    def retrieve(self, state: CamCatState) -> dict[str, Any]:
        focused = state.get("intent", {}).get("timeline_edit") or {}
        if (
            state.get("spoken_edges")
            or state.get("existing_generated_edit")
            or focused.get("type") in {"remove_caption_track", "set_clip_gain"}
        ):
            return {"ranked_materials": [], "source_materials": []}
        query = str(state.get("intent", {}).get("search_query") or state.get("query_text") or "")
        originals_only = state.get("mode") == "edit" and (
            state.get("intent", {}).get("external_material_ratio_limit") == 0
            or focused.get("pool") == "uploads"
        )
        external_search = not originals_only and self._route_after_retrieval(state) != "generate"
        if focused.get("pool") == "search" and not self.library_retrieval_enabled:
            external_search = False
        if external_search and not self.library_retrieval_enabled:
            raise AgentInputError("素材库检索服务当前处于关闭状态。", code="retrieval_disabled")
        materials = (
            self.retrieval.search(
                query_text=query or None,
                query_image_base64=state.get("query_image_base64"),
                filters=state.get("filters", {}),
                top_k=int(state.get("top_k", 8)),
            )
            if external_search
            else []
        )
        ranked = _ranked_payload(materials)
        source_segments = []
        if state.get("current_document"):
            project = EditingProjectV2.model_validate(state["current_document"])
            source_segments = cast(
                list[dict[str, Any]], project.metadata.get("source_segments", [])
            )
        sources = prepare_source_candidates(source_segments)
        return {
            "ranked_materials": ranked,
            "source_materials": sources,
            "final_answer": (
                f"{state.get('final_answer', '')} 已召回并重排 {len(ranked)} 个候选片段。"
            ),
        }

    @staticmethod
    def _route_after_retrieval(
        state: CamCatState,
    ) -> Literal["search", "edit", "generate", "inspect", "choose_cutaway"]:
        if state.get("mode", "search") == "search":
            return "search"
        if state.get("existing_generated_edit"):
            return "inspect"
        if state.get("standalone_generation_us") or state.get("camera_refinement"):
            return "generate"
        if state.get("cutaway_evidence"):
            return (
                "generate"
                if state["intent"].get("opening_cutaway_source") == "generate"
                else "choose_cutaway"
            )
        return "edit"

    @staticmethod
    def _route_after_review(
        state: CamCatState,
    ) -> Literal["accept", "repair_generated", "revise", "next_cutaway"]:
        if state["visual_feedback"]["verdict"] == "matches":
            return "accept"
        if state.get("generated_video_source"):
            return "repair_generated"
        return "next_cutaway" if state.get("cutaway_evidence") else "revise"

    def select_cutaway_material(self, state: CamCatState) -> dict[str, Any]:
        assert self.narrative is not None
        project = EditingProjectV2.model_validate(state["current_document"])
        evidence = CutawayObservation.model_validate(state["cutaway_evidence"])
        instruction = state["query_text"]
        opening = evidence.span.cut_us - evidence.span.start_us
        rejected = {item["source_id"] for item in state.get("visual_review_history", [])}
        candidates, _ = self._candidate_registry(state, project)
        eligible = [
            item
            for item in candidates
            if item["origin"] == "licensed_library"
            and item["media_type"] == "video"
            and item["source_duration_us"] >= MIN_STOCK_SPEED * opening
            and item["source_id"] not in rejected
        ]
        if len(rejected) >= 2 and eligible:
            raise AgentInputError(
                "两段资料镜头未通过画面复核，请补充更具体的素材要求。", code="cutaway_review"
            )
        try:
            selected, reason = choose_illustration(self.narrative, evidence, eligible, instruction)
        except AgentInputError as error:
            if (
                error.error_code != "cutaway_material"
                or state["intent"].get("opening_cutaway_source") != "library_then_generate"
                or not permits_generation_fallback(instruction)
            ):
                raise
            if self.video_generation is None or self.visual_reviewer is None:
                raise AgentInputError(
                    "素材库没有匹配镜头。请配置视频生成和画面复核后再试。",
                    code="generation_configuration",
                ) from None
            return {"cutaway_generate": True, "cutaway_selection_reason": error.public_message}
        result: dict[str, Any] = {
            "cutaway_selected_id": selected["source_id"],
            "cutaway_selection_reason": reason,
        }
        if any(
            re.search(r"复核|核对|质检|\b(?:review|verify)\b", clause, re.I)
            and not negated_prefix(clause)
            for clause, _ in instruction_clauses(instruction)
        ):
            if self.visual_reviewer is None:
                raise AgentInputError("请配置画面复核服务。", code="cutaway_vision")
            picture = "，".join(_opening_picture_clauses(state)) or evidence.material_query
            result["cutaway_visual_requirement"] = VisualRequirement(
                shot=1, description=picture[:400]
            ).model_dump(mode="json")
        return result

    def generate_video(self, state: CamCatState) -> dict[str, Any]:
        assert self.video_generation is not None
        instruction = state["query_text"]
        standalone = state.get("standalone_generation_us", 0)
        initial_image = (state.get("query_image_base64") or None) if standalone else None
        duration_us = standalone
        refinement = state.get("camera_refinement")
        guide = None
        if refinement:
            current = EditingProjectV2.model_validate(state["current_document"])
            segment = review_segment(current, VisualRequirement.model_validate(refinement))
            source_ref = next(ref for ref in current.sources if ref.source_id == segment.source_id)
            guide = self.video_generation.camera_guide(source_ref)
            duration_us = (guide.params.frames - 1) * 1_000_000 // guide.params.fps
        elif not standalone:
            span = CutawayObservation.model_validate(state["cutaway_evidence"]).span
            duration_us = span.cut_us - span.start_us
            limit = explicit_external_ratio(instruction, default=1)
            if duration_us > limit * (span.end_us - span.start_us):
                raise AgentInputError("生成镜头会超过指定的补充画面占比。", code="cutaway_budget")
        frames_for_window(duration_us, model=self.video_generation.model)
        attempts = state.get("generation_attempts", [])
        feedback = state.get("visual_feedback") or {}
        previous = feedback.get("evidence") if attempts else None
        picture_clauses = _opening_picture_clauses(state)
        picture_instruction = (
            "；".join(picture_clauses)
            if not standalone and not refinement and picture_clauses
            else instruction
        )
        slide = explicit_camera_slide(picture_instruction)
        orbit_allowed = not standalone and supports_orbit_illustration(instruction)
        portrait = state["intent"]["aspect_ratio"] in {"9:16", "3:4"}
        references = (
            self.video_generation.motion_guides(duration_us, portrait=portrait)
            if self.video_generation.camera_enabled
            and not (guide or orbit_allowed or initial_image)
            else []
        )
        motion_guide = None
        reference_reason = None
        if references:
            candidates = [
                {"number": i, "description": item.description, "seconds": item.frames / item.fps}
                for i, item in enumerate(references, start=1)
            ]
            proposal = self.llm.json_completion(
                system=REFERENCE_SELECTION_SYSTEM,
                user=json.dumps(
                    {
                        "instruction": picture_instruction,
                        "candidates": candidates,
                        "reference_generator": self.video_generation.depth_model,
                        "previous_review": previous,
                    },
                    ensure_ascii=False,
                ),
                response_schema=MotionReferenceChoice.model_json_schema(),
                temperature=0,
            )
            try:
                choice = MotionReferenceChoice.model_validate(proposal)
                index = chosen_guide_index(choice, len(references))
            except ValueError as error:
                raise ProviderOutputError("planner returned an invalid reference choice") from error
            if index is not None:
                motion_guide = references[index]
                reference_reason = choice.reason
        camera = (
            LTX_CAMERA_INSTRUCTIONS
            if self.video_generation.model in {"ltxv13b", "ltx23_22b"}
            else WAN_CAMERA_INSTRUCTIONS
        )
        if self.video_generation.model == "ltx23_22b":
            camera = camera.replace("LTX-Video 13B", "LTX-2.3 22B")
        system = GENERATION_SYSTEM + " " + camera
        response_model: type[
            RenderOrbit
            | GenerationDecision
            | GenerateVideo
            | CameraGenerationDecision
            | GenerateReferenceVideo
            | RefineCameraVideo
        ]
        purpose = "standalone video" if standalone else "opening cutaway"
        if initial_image:
            response_model = GenerateVideo
            purpose = "animate the supplied image as the first frame"
            system += (
                " The supplied image is the first frame. Describe how the objects and "
                "camera move from that composition. Preserve its visible identity and scene "
                "unless the user requests a change."
            )
        elif guide:
            response_model = RefineCameraVideo
            purpose = "refine the selected timeline shot using its full motion guide"
            system = (
                "Call refine_camera_video. LTX receives the entire original video as a guide. "
                "Write the English prompt for that same continuous shot, preserving the original "
                "scene and each movement in order. Apply the requested visual changes. Return "
                "two to five observable visual checks in the user's language, including each "
                "requested movement and its visible landmarks. Use prior review feedback if given."
            )
        elif orbit_allowed and requires_orbit_illustration(instruction):
            response_model = RenderOrbit
            system = FIXED_ORBIT_SYSTEM
        elif orbit_allowed:
            response_model = GenerationDecision
            system += " " + ORBIT_TOOL_INSTRUCTIONS
        elif motion_guide:
            response_model = GenerateReferenceVideo
            system = REFERENCE_TOOL_INSTRUCTIONS
        elif self.video_generation.camera_enabled:
            response_model = CameraGenerationDecision
            system += " " + CAMERA_TOOL_INSTRUCTIONS
            if slide:
                system += f" This brief explicitly requires {slide} with lateral parallax."
            if self.video_generation.generated_depth_enabled and duration_us <= 5_000_000:
                system += (
                    " When a new controlled camera path is required and no catalog guide fits, "
                    "the service automatically finishes the final picture with depth. It makes a "
                    "preview for this specific scene, extracts its depth with Video Depth Anything "
                    "and sends that guide to Wan for the final picture. Use only one finishing "
                    "model. A request explicitly for native minWM needs no finish."
                )
            else:
                system += " Set finish_with_depth=false for this configuration."
            if self.video_generation.model == "ltxv13b":
                system += (
                    " Set finish_with_ltx=true when the user explicitly asks for LTX to produce "
                    "the final camera shot. This passes the complete motion guide to LTX."
                )
        else:
            response_model = GenerateVideo
        if not VIDEO_PROFILES[self.video_generation.model].supports_negative_prompt and not (
            guide or motion_guide
        ):
            system += " " + LTX_DISTILLED_PROMPT_INSTRUCTIONS
        if standalone:
            system += (
                " Write visual_checks as verbatim substrings of the user's original brief. "
                "Cover each requested visible feature separately. Do not add stylistic, "
                "quality or timing requirements of your own. Keep the same release criteria "
                "on every take. The generation prompt may describe how to achieve them."
                f" {PICTURE_REQUIREMENT_POLICY}"
            )
        try:
            raw = self.llm.json_completion(
                system=system + SHOT_OBSERVATION_INSTRUCTIONS,
                user=json.dumps(
                    {
                        "instruction": picture_instruction,
                        "shot_duration_seconds": duration_us / 1e6,
                        "purpose": purpose,
                        "aspect_ratio": state["intent"]["aspect_ratio"],
                        "previous_review": previous,
                        **({"selected_guide": motion_guide.description} if motion_guide else {}),
                        **(
                            {
                                "original_shot": guide.params.prompt,
                                "camera_path": [
                                    move.model_dump() for move in guide.params.camera_path
                                ],
                            }
                            if guide
                            else {}
                        ),
                    },
                    ensure_ascii=False,
                ),
                response_schema=response_model.model_json_schema(),
                temperature=0,
            )
            decision = response_model.model_validate(raw)
            action = (
                decision.action
                if isinstance(decision, (GenerationDecision, CameraGenerationDecision))
                else decision
            )
        except ValidationError as error:
            raise ProviderOutputError(
                "video generation planning returned invalid tool arguments"
            ) from error
        if slide and response_model is CameraGenerationDecision:
            if isinstance(action, GenerateVideo):
                action = GenerateCameraVideo(
                    **action.model_dump(exclude={"tool", "continuation"}),
                    tool="generate_camera_video",
                    camera_path=[CameraStep(motion=slide, weight=1)],
                )
            elif isinstance(action, GenerateCameraVideo):
                action = action.model_copy(
                    update={
                        "camera_path": [
                            CameraStep(motion=slide, weight=move.weight)
                            if move.motion in ("pan_left", "pan_right", "slide_left", "slide_right")
                            else move
                            for move in action.camera_path
                        ]
                    }
                )
        if (
            isinstance(action, GenerateCameraVideo)
            and action.finish_with_ltx
            and self.video_generation.model != "ltxv13b"
        ):
            raise AgentInputError("当前生成服务尚未启用 LTX。", code="generation_configuration")
        attempt = len(attempts) + 1
        if (
            isinstance(action, GenerateCameraVideo)
            and action.finish_with_depth
            and (
                action.finish_with_ltx
                or not self.video_generation.generated_depth_enabled
                or duration_us > 5_000_000
            )
        ):
            raise AgentInputError(
                "这次请求的运镜精修组合不受支持。", code="generation_configuration"
            )
        finish_depth = bool(
            isinstance(action, GenerateCameraVideo)
            and self.video_generation.generated_depth_enabled
            and duration_us <= 5_000_000
            and not action.finish_with_ltx
            and not native_camera_requested(instruction)
        )
        scope = json.dumps([state["session_id"], state["base_version"], instruction, attempt])
        first_us = duration_us
        ltx_direct = isinstance(action, GenerateVideo) and self.video_generation.model in {
            "ltxv13b",
            "ltx23_22b",
        }
        grounded = ltx_direct and self.video_generation.prompt_strategy == "grounded"
        generate = self.video_generation.generate
        orbit = self.video_generation.orbit_illustration
        if self.videostudio_mcp_enabled:
            from videostudio.delivery import generate_source

            generate = partial(generate_source, generate, base_version=state["base_version"])
            orbit = partial(generate_source, orbit, base_version=state["base_version"])
        if isinstance(action, RenderOrbit):
            source = orbit(
                session_id=state["session_id"],
                scope=scope,
                motion=action.motion,
                duration_us=duration_us,
                portrait=portrait,
                attempt=attempt,
            )
            continued = None
        else:
            followup = (
                action.continuation
                if isinstance(action, GenerateVideo) and standalone and duration_us >= 4_000_000
                else None
            )
            first_us = round(duration_us * 0.6) if followup else duration_us
            prompt = action.prompt
            followup_prompt = followup.prompt if followup else ""
            if grounded:
                prompt = rewrite_ltx_prompt(
                    self.llm,
                    prompt,
                    model=self.video_generation.model,
                    duration_us=first_us,
                    initial_image=initial_image,
                    image_rewriter=self.narrative.client if self.narrative else None,
                    camera=slide,
                )
                if followup:
                    followup_prompt = rewrite_ltx_prompt(
                        self.llm,
                        followup_prompt,
                        model=self.video_generation.model,
                        duration_us=duration_us - first_us,
                        continuation=True,
                    )
            keep_negative = (
                not grounded or VIDEO_PROFILES[self.video_generation.model].supports_negative_prompt
            )
            source = generate(
                session_id=state["session_id"],
                scope=scope,
                prompt=prompt,
                negative_prompt=action.negative_prompt if keep_negative else "",
                duration_us=first_us,
                portrait=portrait,
                attempt=attempt,
                persistent=bool(standalone or refinement),
                initial_image=initial_image,
                camera_path=action.camera_path if isinstance(action, GenerateCameraVideo) else None,
                guide=guide,
                motion_guide=motion_guide,
            )
            if motion_guide:
                source.metadata["motion_guide_choice"] = reference_reason
            if isinstance(action, GenerateCameraVideo) and (action.finish_with_ltx or finish_depth):
                preview = self.video_generation.camera_guide(source)
                source = generate(
                    session_id=state["session_id"],
                    scope=scope + ("/camera-depth" if finish_depth else "/ltx"),
                    prompt=action.prompt,
                    negative_prompt=action.negative_prompt,
                    duration_us=first_us,
                    portrait=portrait,
                    attempt=attempt,
                    persistent=bool(standalone),
                    generated_depth_guide=preview if finish_depth else None,
                    guide=preview if action.finish_with_ltx else None,
                )
            continued = (
                generate(
                    session_id=state["session_id"],
                    scope=scope + "/continuation",
                    prompt=followup_prompt,
                    negative_prompt=followup.negative_prompt if keep_negative else "",
                    duration_us=duration_us - first_us,
                    portrait=portrait,
                    attempt=attempt,
                    persistent=True,
                    reference=(source, first_us - 1_000_000 // self.video_generation.profile.fps),
                    camera_finish=followup.camera_finish,
                )
                if followup
                else None
            )
        visual = state["intent"].get("visual_requirement")
        checks = action.visual_checks
        if standalone:
            checks = state.get("generated_visual_checks") or requested_picture_checks(
                instruction, checks
            )
        description = "；".join(checks)[:400]
        if not standalone and not refinement and picture_clauses:
            description = picture_instruction[:400]
        elif visual:
            description = visual["description"]
        requirement = (
            VisualRequirement.model_validate(refinement)
            if refinement
            else VisualRequirement(shot=1, description=description)
        )
        results = [source, continued] if continued else [source]
        if ltx_direct:
            for item in results:
                item.metadata["generation_prompt_strategy"] = "grounded" if grounded else "baseline"
        return {
            "generated_video_source": source.model_dump(mode="json"),
            "generated_followup_source": continued.model_dump(mode="json") if continued else None,
            "generated_first_us": first_us,
            "generated_visual_checks": checks,
            "generated_observation_questions": (
                state.get("generated_observation_questions")
                or [question.model_dump(mode="json") for question in action.observation_questions]
            ),
            "generated_visual_requirement": requirement.model_dump(mode="json"),
            "generation_attempts": [
                *attempts,
                {
                    "jobs": [
                        {
                            "job_id": item.metadata["generation_job_id"],
                            "seed": item.metadata["seed"],
                            "backend": item.metadata.get("generation_backend"),
                            "prompt_strategy": item.metadata.get("generation_prompt_strategy"),
                            "camera_guide_job_id": item.metadata.get("camera_guide_job_id"),
                        }
                        for item in results
                    ],
                },
            ],
        }

    def generate_commands(self, state: CamCatState) -> dict[str, Any]:
        project = EditingProjectV2.model_validate(state["current_document"])
        if raw_focus := state.get("intent", {}).get("timeline_edit"):
            action = edit_adapter.validate_python(raw_focus)
            if isinstance(action, (ClipGain, RemoveCaptions)):
                verify_edit_target(project, state.get("query_text", ""), action)
                local = scoped_commands(project, action)
                revised = reduce_commands(project, local).project if local else project
                return {
                    "domain_commands": [c.model_dump(mode="json") for c in local],
                    "simulated_document": revised.model_dump(mode="json", by_alias=True),
                    "planning_recovery": "timeline_edit",
                    "editing_context_usage": {
                        "action": action.type,
                        "tracks": len(project.timeline.tracks),
                        "model_plan_calls": 0,
                    },
                    "final_answer": "指定片段已经是这个音量。"
                    if not local
                    else "已更新指定配音片段的音量。"
                    if isinstance(action, ClipGain)
                    else "已移除指定字幕轨，保留其余轨道。",
                }
            if isinstance(action, PictureSwap):
                verify_edit_target(project, state.get("query_text", ""), action)
                return self._scoped_picture(state, project, action)
            raise AgentInputError(action.question, code="edit_target")
        if refine := state.get("camera_refinement"):
            target = review_segment(project, VisualRequirement.model_validate(refine))
            refined_source = MediaSourceRef.model_validate(state["generated_video_source"])
            replacement_commands: list[DomainEditCommand] = [
                RegisterSource(source=refined_source),
                ReplaceSegmentMedia(
                    segment_id=target.segment_id,
                    source_id=refined_source.source_id,
                    source_start_us=target.source_start_us,
                    source_duration_us=target.source_duration_us,
                ),
            ]
            return {
                "domain_commands": [edit.model_dump(mode="json") for edit in replacement_commands],
                "simulated_document": reduce_commands(
                    project, replacement_commands
                ).project.model_dump(mode="json", by_alias=True),
                "final_answer": "已用 LTX 按原运镜重新生成所选镜头。",
            }
        if duration_us := state.get("standalone_generation_us"):
            source = MediaSourceRef.model_validate(state["generated_video_source"])
            first_us = state["generated_first_us"]
            ranges = [(source, 0, first_us)]
            if continued := state.get("generated_followup_source"):
                ranges.append((MediaSourceRef.model_validate(continued), first_us, duration_us))
            shots = [
                VideoSegment(
                    segment_id=f"generated-shot-{index + 1}",
                    source_id=ref.source_id,
                    timeline_start_us=start,
                    timeline_duration_us=end - start,
                    source_start_us=0,
                    source_duration_us=end - start,
                    audio_volume=0,
                    reason="AI 生成镜头",
                )
                for index, (ref, start, end) in enumerate(ranges)
            ]
            generated_edits: list[DomainEditCommand] = [
                UpdateCanvas(
                    canvas=_canvas_for_ratio(state["intent"]["aspect_ratio"], project.canvas)
                ),
                *[RegisterSource(source=ref) for ref, _, _ in ranges],
                AddTrack(
                    track=VideoTrack(track_id="generated-picture", name="画面", segments=shots)
                ),
            ]
            draft = reduce_commands(project, generated_edits).project
            return {
                "domain_commands": [edit.model_dump(mode="json") for edit in generated_edits],
                "simulated_document": draft.model_dump(mode="json", by_alias=True),
                "final_answer": f"已生成 {duration_us / 1e6:g} 秒视频并放入时间线。",
            }
        if edges := state.get("spoken_edges"):
            edge_commands = spoken_edge_commands(project, *edges)
            revised = reduce_commands(project, edge_commands).project
            return {
                "domain_commands": [c.model_dump(mode="json") for c in edge_commands],
                "simulated_document": revised.model_dump(mode="json", by_alias=True),
                "final_answer": "已从当前版本剪去首尾台词，并同步调整画面、音轨和字幕。",
            }
        candidates, registry = self._candidate_registry(state, project)
        intent = state["intent"]
        external_ratio_limit = float(intent.get("external_material_ratio_limit", 0.25))
        if external_ratio_limit == 0:
            candidates = [item for item in candidates if item["origin"] == "user_upload"]
        candidates = compact_materials(candidates, project)
        requirements = delivery_constraints(
            state.get("query_text", ""), intent.get("delivery_constraints")
        )
        current_policy = RenderingPolicy.model_validate(project.metadata.get("render_policy") or {})
        requested_policy = {
            key: getattr(requirements, key)
            for key in ("preserve_color", "preserve_audio")
            if getattr(requirements, key) is not None
        }
        render_policy = current_policy.model_copy(update=requested_policy)
        source_durations = source_duration_limits(project, candidates)
        originals = [item for item in candidates if item["origin"] == "user_upload"]
        primary_source_ids = sorted({item["source_id"] for item in originals})
        if not primary_source_ids:
            raise AgentInputError("剪辑任务缺少用户原片，请重新上传", code="source_required")
        initial_edit = not any(track.segments for track in project.timeline.tracks)
        requested_ratio = requested_aspect_ratio(state.get("query_text", ""))
        aspect_ratio = (
            intent.get("aspect_ratio", "16:9")
            if initial_edit
            else requested_ratio
            or choose_aspect_ratio("", project.canvas.width, project.canvas.height)
        )
        canvas = (
            _canvas_for_ratio(aspect_ratio, project.canvas)
            if initial_edit or requested_ratio
            else project.canvas
        )
        if state.get("cutaway_evidence") and self.narrative is not None:
            evidence = CutawayObservation.model_validate(state["cutaway_evidence"])
            span = evidence.span
            opening = span.cut_us - span.start_us
            limit = explicit_external_ratio(state.get("query_text", ""), default=1)
            if opening > limit * (span.end_us - span.start_us):
                raise AgentInputError("整段替换会超过指定的外部素材占比", code="cutaway_budget")
            if generated := state.get("generated_video_source"):
                replacement = MediaSourceRef.model_validate(generated)
                available_us = int(replacement.metadata["duration_us"])
                reason = "AI 生成资料画面"
            else:
                replacement = registry[state["cutaway_selected_id"]]
                available_us = int(replacement.metadata["duration_us"])
                reason = state["cutaway_selection_reason"]
            edits: list[DomainEditCommand] = []
            if canvas != project.canvas:
                edits.append(UpdateCanvas(canvas=canvas))
            if render_policy != current_policy:
                edits.append(SetRenderPolicy(policy=render_policy))
            edits.extend(cutaway_commands(span, replacement, available_us, reason=reason))
            if evidence.captions and requirements.subtitles != "forbid":
                edits.append(
                    AddTrack(
                        track=TextTrack(
                            track_id=DIALOGUE_CAPTIONS,
                            name="原片解说字幕",
                            segments=evidence.captions,
                        )
                    )
                )
            draft = reduce_commands(project, edits).project
            return {
                "domain_commands": [edit.model_dump(mode="json") for edit in edits],
                "simulated_document": draft.model_dump(mode="json", by_alias=True),
                "cutaway_stock_id": replacement.source_id,
                "final_answer": f"资料画面覆盖片头 {opening / 1e6:g} 秒，切回原片并保留解说。",
            }
        video_source_policy: dict[str, Any] = {
            "primary_source_ids": primary_source_ids,
            "external_material_ratio_limit": external_ratio_limit,
        }
        source_range = (
            explicit_source_range(state.get("query_text", ""))
            if len(primary_source_ids) == 1
            else None
        )
        if source_range:
            video_source_policy["requested_primary_source_range"] = {
                "source_id": primary_source_ids[0],
                "source_start_us": source_range[0],
                "source_end_us": source_range[1],
            }
        duration = intent.get("target_duration_seconds")
        if isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0:
            duration_us = round(duration * 1_000_000)
            video_source_policy.update(
                target_duration_us=duration_us,
                max_library_video_us_at_target=int(duration_us * external_ratio_limit),
            )
        compact_revision = not initial_edit and intent.get("operation_scope") == "refine"
        allow_video_transform = intent.get("video_transform_requested") is not False
        structural_revision = intent.get("operation_scope") == "structural"
        proposal_type: type[CommandProposal] = (
            InitialCommandProposal
            if initial_edit
            else RevisionCommandProposal
            if compact_revision
            else CommandProposal
        )
        response_schema = (
            refinement_proposal_schema(
                project, RevisionCommandProposal, allow_video_transform=allow_video_transform
            )
            if compact_revision
            else command_proposal_schema(proposal_type, allow_video_transform=allow_video_transform)
        )
        command_types = response_schema["properties"]["commands"]["items"]["discriminator"][
            "mapping"
        ]
        payload: dict[str, Any] = {
            "instruction": state.get("query_text", ""),
            "project": planning_snapshot(project),
            "materials": candidates,
            "contract": {
                "time_unit": "integer microseconds",
                "output_aspect_ratio": aspect_ratio,
                "video_source_policy": video_source_policy,
                "allowed_commands": list(command_types),
                "forbidden": ["RFC6902", "complete timeline replacement", "FFmpeg", "frames"],
                "response_schema": prompt_schema(response_schema),
                "delivery_constraints": requirements.model_dump(),
            },
        }
        system = (
            "You are CamCat's domain-command planning node. Return strict JSON with a commands "
            "array matching the supplied command contract. Use only stable source_id values from "
            "materials, integer microseconds, and stable anchors; never return array indexes, "
            "patch "
            "paths, a whole replacement timeline, frames, or renderer instructions. "
            "Build the main video from video_source_policy.primary_source_ids. For an empty "
            "timeline, use add_track with the initial uploaded-video segments in its segments "
            "array. Reference images guide optional licensed-library cutaways. Trim them to "
            "max_library_video_us_at_target and keep the library fraction of the actual video "
            "at or below external_material_ratio_limit. Keep the uploaded video if no library "
            "clip fits the budget. Use target_duration_us as the requested length when supplied. "
            "Use enough ranges from the uploaded video to reach that length within the budget."
        )
        system += (
            " Follow response_schema exactly, including each command, track and segment type tag. "
            "Use timeline_start_us for placement. The original media range is source_start_us "
            "and source_duration_us. Omit optional default fields."
            " Video transform x/y are translation offsets: centered placement is x=0,y=0, "
            "scale_x=1,scale_y=1. x=0.5,y=0.5 shifts by half the canvas and is not centered. "
            " Commands are applied in order to the supplied project. Add every new video, audio "
            "or text track before referencing it. Update or remove only existing tracks and "
            "segments. Use supplied source IDs only; do not invent music sources. "
            "If validation_error is supplied, return a corrected replacement commands array; "
            "the previous invalid proposal was not applied."
            " Transitions connect consecutive video segments on the same track, in forward "
            "timeline order, and are strictly shorter than both segments. A single segment "
            "has no transition. Remove affected transitions before reordering or deleting clips. "
            "repair_context reports the last valid simulated prefix and legal transition pairs; "
            "use it to correct the full proposal against the original project."
            " Check video_duration_us_by_origin when correcting the source mix. "
            "CamCat generates subtitles from source speech. "
            "Keep commands minimal for the requested edit. Preserve the audio for visual or "
            "subtitle edits. Add new music or sound effects when requested, and put their "
            "segments directly in add_track if the audio track is new. For non-looping audio use "
            "equal source_duration_us and timeline_duration_us, within the measured source window. "
            "For a repeating music/ambient bed whose source excerpt is shorter than the output, "
            "set loop=true explicitly. Audio fade_in_us + fade_out_us must not exceed "
            "timeline_duration_us. CamCat derives video timeline duration from the original "
            "media range and speed. All time fields use integer microseconds. "
            "Every audio and text segment must end within the visible video timeline. "
            "Use repair_context.visible_timeline_end_us to trim tracks to the actual video end."
            " SplitSegment.at_source_us is an ABSOLUTE position in the original source media. "
            "For a midpoint split use repair_context.tracks[].segments[].midpoint_source_us "
            "exactly. A timeline offset from the clip start maps to source_start_us plus "
            "offset_us times speed. A split preserves the clip's total duration."
            " TrimSegment.source_start_us is also ABSOLUTE in the original source, never "
            "relative to the current clip. If requested_primary_source_range is supplied, "
            "the uploaded video's source ranges must cover that exact interval in order; "
            "do not keep the old source_start_us merely to shorten the timeline. Preserve "
            "the project canvas and unrelated settings unless the user requests a change."
            " For requested storyboard slots, match every slot's subject direction, camera "
            "angle and motion against the material's shot evidence. Similar settings alone "
            "are insufficient. Record each selected clip's matching evidence in its reason. "
            "Do not infer a match from filenames or invent unsupported camera movement."
            " Honor delivery_constraints: forbidden transitions or subtitles must be absent. "
            "For full_source_clips select the complete file range source_start_us=0 and the "
            "listed material source_duration_us, speed=1. analyzed_windows are evidence, "
            "not a restriction to crop the file. Obey clip_count and use_all_sources when set. "
            "Visual descriptions tagged whole_media describe the whole original, not an exact "
            "window. Use filename to match the user's references to uploaded files. "
            "A dissolve additionally needs unused source frames before the incoming clip and "
            "after the outgoing clip; a clip starting at source time zero has no incoming handle."
        )
        if not initial_edit:
            payload["repair_context"] = _planning_repair_context(project, [])
            system += (
                " Revise existing subtitles with update_text_segment. Compare proposed values "
                "with the existing segment: copying its original values has no effect. "
                "To shorten subtitles, rewrite their actual text more concisely while keeping "
                "the meaning and language. Keep each caption in its ORIGINAL language even "
                "when the editing instruction uses a different language; an English caption "
                "stays English under Chinese editing instructions. Translate only when the "
                "user explicitly requests translation. Reducing display duration alone does not "
                "shorten "
                "the words. For tighter pacing, edit the existing video timing while retaining "
                "the requested source coverage. A title or goal change does not implement a "
                "requested video or subtitle edit. When changing video timing, revise the "
                "affected audio and text ranges to fit the new visible video. Preserve valid "
                "requested video/caption changes while repairing their dependent durations."
            )
        if compact_revision:
            system += (
                " Start with the compact "
                "existing-segment contract and retain the current tracks and sources. For a "
                "requested insertion, new track, reordering, split, deletion, source replacement "
                "or other operation outside the supplied contract, return requires_full_plan=true "
                "and commands=[] to request the full native contract. For compact edits return "
                "requires_full_plan=false with only the necessary existing-segment commands."
            )
        declared_slots = (
            storyboard_slots(state.get("query_text", ""))
            if initial_edit and getattr(self.llm, "source_evidence_enabled", False)
            else []
        )
        explicit_original_storyboard = (
            bool(declared_slots)
            and explicit_music_policy(state.get("query_text", "")) == "forbid"
            and intent.get("video_transform_requested") is not True
        )
        explicit_original_narrative = (
            self.narrative is not None
            and requirements.use_all_sources
            and narrative_ordering_requested(state.get("query_text", ""))
            and explicit_music_policy(state.get("query_text", "")) == "forbid"
            and intent.get("video_transform_requested") is not True
        )
        full_original_sequence = (
            initial_edit
            and (
                intent.get("planning_mode") == "source_sequence"
                or explicit_original_storyboard
                or explicit_original_narrative
            )
            and requirements.full_source_clips
            and requirements.transitions == "forbid"
            and requirements.subtitles == "forbid"
            and external_ratio_limit == 0
            and source_range is None
            and all(source_durations.get(source_id, 0) > 0 for source_id in primary_source_ids)
        )
        sequence_count = (
            requirements.clip_count
            if requirements.clip_count is not None
            else len(primary_source_ids)
            if requirements.use_all_sources
            else None
        )
        grounded_sequence = full_original_sequence and bool(
            getattr(self.llm, "source_evidence_enabled", False)
        )
        slots = declared_slots if grounded_sequence else []
        native_narrative = (
            grounded_sequence
            and not slots
            and self.narrative is not None
            and requirements.use_all_sources
            and narrative_ordering_requested(state.get("query_text", ""))
        )
        if slots:
            if sequence_count is not None and sequence_count != len(slots):
                raise AgentInputError(
                    "The explicit clip count differs from the storyboard slot count.",
                    code="storyboard_invalid",
                )
            sequence_count = len(slots)
        if full_original_sequence:
            response_schema = SourceSequenceProposal.schema_for_sources(
                primary_source_ids, sequence_count, source_filenames(project)
            )
            payload = sequence_payload(
                state.get("query_text", ""),
                originals,
                count=sequence_count,
                use_all_sources=requirements.use_all_sources,
            )
            system = SEQUENCE_SYSTEM
            if grounded_sequence and not slots:
                payload["materials"] = evidence_materials(payload["materials"])
                response_schema = EvidenceSequenceProposal.schema_for_materials(
                    payload["materials"], sequence_count
                )
                system = EVIDENCE_SEQUENCE_SYSTEM
        repair_primary_clip = False
        retained_prefix: list[DomainEditCommand] = []
        planning_recovery = None
        planning_context_usage: dict[str, Any] = {}
        caption_corrections: dict[str, str] = {}
        caption_protection = (
            protected_caption_terms(self.llm, project)
            if not initial_edit and intent.get("caption_operation") == "shorten"
            else {}
        )
        if caption_protection:
            payload["protected_caption_terms"] = caption_protection
            system += (
                " Retain EVERY protected_caption_terms entry as a whole name or numeric fact "
                "in its caption. Shorten surrounding phrasing instead."
            )
        narrative_selection: SourceSequenceProposal | None = None
        for attempt in range(3):
            if native_narrative:
                assert self.narrative is not None
                if narrative_selection is None:
                    narrative_selection = self.narrative.plan(
                        project=project,
                        instruction=state.get("query_text", ""),
                        originals=originals,
                        count=sequence_count,
                        use_all_sources=requirements.use_all_sources,
                    )
                result = narrative_selection.model_dump(mode="json")
                planning_recovery = "native_multimodal_narrative"
            elif slots:
                if self.narrative is not None:
                    if narrative_selection is None:
                        narrative_selection = self.narrative.plan_storyboard(
                            project=project, slots=slots, originals=originals
                        )
                    result = narrative_selection.model_dump(mode="json")
                    planning_recovery = "native_multimodal_storyboard"
                else:
                    result = select_storyboard(
                        self.llm, self.retrieval.reranker, slots, payload["materials"]
                    ).model_dump(mode="json")
            elif repair_primary_clip:
                result = self.llm.json_completion(
                    system=(
                        "Choose the uploaded footage and source range for CamCat's main story. "
                        "Return source_id, source_start_us and source_duration_us from the "
                        "available footage in integer microseconds. Use the requested duration "
                        "when supplied."
                    ),
                    user=json.dumps(
                        {
                            "instruction": payload["instruction"],
                            "materials": originals,
                            "video_source_policy": video_source_policy,
                            "validation_error": payload["validation_error"],
                            "repair_context": payload["repair_context"],
                        },
                        ensure_ascii=False,
                    ),
                    response_schema=PrimaryClipProposal.schema_for_sources(primary_source_ids),
                )
            else:
                result = plan_with_materials(
                    self.llm, system, payload, response_schema, usage=planning_context_usage
                )
            commands: list[DomainEditCommand] | None = None
            model_commands: list[DomainEditCommand] = []
            source_set_verified = False
            try:
                if proposal_type is RevisionCommandProposal:
                    revision = RevisionCommandProposal.model_validate(
                        {
                            "commands": result.get("commands"),
                            "requires_full_plan": result.get("requires_full_plan", False),
                        }
                    )
                    if revision.requires_full_plan:
                        structural_revision = True
                        proposal_type = CommandProposal
                        response_schema = command_proposal_schema(
                            proposal_type, allow_video_transform=allow_video_transform
                        )
                        payload["contract"]["response_schema"] = prompt_schema(response_schema)
                        payload["contract"]["allowed_commands"] = list(
                            response_schema["properties"]["commands"]["items"]["discriminator"][
                                "mapping"
                            ]
                        )
                        system += (
                            " The full native contract is now available. Return its commands "
                            "directly and omit the compact routing flag requires_full_plan."
                        )
                        result = self.llm.json_completion(
                            system=system,
                            user=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                            response_schema=response_schema,
                        )
                parsed: list[DomainEditCommand]
                if repair_primary_clip:
                    choice = PrimaryClipProposal.model_validate(result)
                    parsed = [
                        _primary_clip_command(
                            project,
                            choice,
                            originals,
                            video_source_policy.get("target_duration_us"),
                        )
                    ]
                elif full_original_sequence:
                    selection = (
                        resolve_evidence(
                            EvidenceSequenceProposal.model_validate(result), payload["materials"]
                        )
                        if grounded_sequence and not slots and not native_narrative
                        else SourceSequenceProposal.model_validate(result)
                    )
                    parsed = sequence_commands(
                        selection,
                        project,
                        source_durations,
                        set(primary_source_ids),
                        count=sequence_count,
                        use_all_sources=requirements.use_all_sources,
                    )
                else:
                    raw_commands = result.get("commands")
                    if retained_prefix:
                        if result.get("repair_mode") not in {"replace_suffix", "replace_all"}:
                            raise ValueError(
                                "specify whether to replace the suffix or the full plan"
                            )
                        if result["repair_mode"] == "replace_suffix" and isinstance(
                            raw_commands, list
                        ):
                            raw_commands = [*retained_prefix, *raw_commands]
                    proposal = proposal_type.model_validate({"commands": raw_commands})
                    parsed = list(proposal.commands)
                    model_commands = list(parsed)
                if not allow_video_transform:
                    parsed = [c for c in parsed if not isinstance(c, SetSegmentTransform)]
                    if initial_edit:
                        for index, command in enumerate(parsed):
                            if isinstance(command, AddTrack) and isinstance(
                                command.track, VideoTrack
                            ):
                                track = command.track.model_copy(
                                    update={
                                        "segments": [
                                            s.model_copy(update={"transform": Transform()})
                                            for s in command.track.segments
                                        ]
                                    }
                                )
                                parsed[index] = command.model_copy(update={"track": track})
                            elif isinstance(command, InsertSegment) and isinstance(
                                command.segment, VideoSegment
                            ):
                                parsed[index] = command.model_copy(
                                    update={
                                        "segment": command.segment.model_copy(
                                            update={"transform": Transform()}
                                        )
                                    }
                                )
                if caption_corrections:
                    updated_ids = set()
                    for index, command in enumerate(parsed):
                        if (
                            isinstance(command, UpdateTextSegment)
                            and command.segment_id in caption_corrections
                        ):
                            parsed[index] = command.model_copy(
                                update={"text": caption_corrections[command.segment_id]}
                            )
                            updated_ids.add(command.segment_id)
                    parsed.extend(
                        UpdateTextSegment(segment_id=identifier, text=text)
                        for identifier, text in caption_corrections.items()
                        if identifier not in updated_ids
                    )
                if not initial_edit:
                    parsed = linked_source_audio_updates(project, parsed)
                referenced = _referenced_source_ids(parsed)
                existing_sources = {item.source_id for item in project.sources}
                registrations = [
                    RegisterSource(source=registry[source_id])
                    for source_id in sorted(referenced - existing_sources)
                    if source_id in registry
                ]
                if referenced - existing_sources - set(registry):
                    raise ValueError(
                        "domain commands reference a source outside the supplied material set"
                    )
                source_set_verified = True
                commands = [
                    *(
                        [SetRenderPolicy(policy=render_policy)]
                        if render_policy != current_policy
                        else []
                    ),
                    *(
                        [UpdateCanvas(canvas=canvas)]
                        if initial_edit or canvas != project.canvas
                        else []
                    ),
                    *registrations,
                    *parsed,
                ]
                reduced = reduce_commands(project, commands)
                if not initial_edit:
                    linked_audio = linked_background_audio_commands(project, reduced.project)
                    if linked_audio:
                        commands.extend(linked_audio)
                        reduced = reduce_commands(project, commands)
                        planning_recovery = "linked_background_audio_after_video_trim"
                validate_delivery(
                    reduced.project, requirements, source_durations, set(primary_source_ids)
                )
                TimelineCompilerV2.validate_source_ranges(reduced.project, source_durations)
                self._validate_external_ratio(reduced.project, external_ratio_limit)
                if source_range:
                    _validate_requested_source_range(
                        reduced.project, primary_source_ids[0], source_range
                    )
                after_captions = _source_captions(reduced.project)
                pending_captions = {
                    caption.segment_id
                    for key, caption in _source_captions(project).items()
                    if caption != after_captions.get(key)
                }
                _validate_visible_bounds(reduced.project, pending_text_ids=pending_captions)
                _validate_caption_revision(
                    project,
                    reduced.project,
                    intent.get("caption_language"),
                    str(intent.get("caption_operation") or "keep"),
                    caption_protection,
                )
            except (ValidationError, ValueError) as exc:
                if isinstance(exc, RequestedSourceRangeError):
                    planning_recovery = "source_range_after_plan_validation_failure"
                feedback = _validation_feedback(exc)
                if str(exc) == "commands did not change the project":
                    feedback += (
                        "; every proposed value equals the original project. Compare the "
                        "previous_output to project and repair_context, then change the "
                        "requested timing or caption content. Do not repeat the same values "
                        "or change unrelated titles/goals to create a version."
                    )
                context = _planning_repair_context(project, commands or [])
                logging.getLogger(__name__).warning(
                    "planner_validation_failed %s",
                    json.dumps(
                        {
                            "attempt": attempt + 1,
                            "error": feedback,
                            "context": {
                                **context,
                                "tracks": [
                                    {
                                        **track,
                                        "segments": [
                                            {
                                                key: value
                                                for key, value in item.items()
                                                if key != "text"
                                            }
                                            for item in track["segments"]
                                        ],
                                    }
                                    for track in context["tracks"]
                                ],
                            },
                        },
                        ensure_ascii=False,
                    ),
                )
                video_usage = context["video_duration_us_by_origin"]
                library_over_budget = video_usage["licensed_library"] > (
                    external_ratio_limit + 1e-9
                ) * sum(video_usage.values())
                primary_clip_error = (
                    video_usage["user_upload"] == 0
                    or library_over_budget
                    or isinstance(exc, VisibleTimelineError)
                )
                last_primary_recovery = (
                    attempt == 1
                    and initial_edit
                    and source_set_verified
                    and not repair_primary_clip
                    and not requirements.full_source_clips
                    and not requirements.use_all_sources
                    and requirements.clip_count is None
                    and (
                        primary_clip_error or context.get("failed_command_type") == "set_transition"
                    )
                )
                caption_ids = (
                    {
                        command.segment_id
                        for command in parsed
                        if isinstance(command, UpdateTextSegment)
                    }
                    if commands is not None
                    else set()
                )
                last_caption_recovery = (
                    attempt == 1
                    and not initial_edit
                    and isinstance(exc, CaptionRewriteError)
                    and bool(caption_ids)
                    and not caption_corrections
                )
                if attempt and not (last_primary_recovery or last_caption_recovery):
                    raise EditPlanRejected(feedback) from exc
                if (
                    not initial_edit
                    and caption_ids
                    and not caption_corrections
                    and (
                        isinstance(exc, CaptionRewriteError)
                        or (
                            str(exc) == "commands did not change the project"
                            and intent.get("caption_operation") in {"shorten", "rewrite"}
                        )
                    )
                ):
                    try:
                        caption_corrections = repair_caption_text(
                            self.llm,
                            project,
                            caption_ids,
                            str(state.get("query_text", "")),
                            operation=str(intent.get("caption_operation") or "rewrite"),
                            requested_language=intent.get("caption_language"),
                            protected_terms=caption_protection,
                        )
                    except (ValidationError, ValueError) as repair_error:
                        raise EditPlanRejected(_validation_feedback(repair_error)) from repair_error
                    payload["caption_text_repairs"] = caption_corrections
                payload["validation_error"] = feedback
                payload["previous_output"] = result
                payload["repair_context"] = (
                    {
                        "allowed_material_ids": list(
                            material_aliases(primary_source_ids, source_filenames(project))
                        ),
                        "clip_count": sequence_count,
                        "use_all_sources": requirements.use_all_sources,
                    }
                    if full_original_sequence
                    else context
                )
                if last_primary_recovery:
                    planning_recovery = "primary_after_plan_validation_failure"
                repair_primary_clip = (
                    initial_edit
                    and source_set_verified
                    and (primary_clip_error or last_primary_recovery)
                )
                if not initial_edit and not structural_revision:
                    proposal_type = RefinementCommandProposal
                    response_schema = refinement_proposal_schema(
                        project, allow_video_transform=allow_video_transform
                    )
                    payload["repair_context"] = _planning_repair_context(project, [])
                    payload["contract"]["response_schema"] = prompt_schema(response_schema)
                    payload["contract"]["allowed_commands"] = list(
                        response_schema["properties"]["commands"]["items"]["discriminator"][
                            "mapping"
                        ]
                    )
                    system += (
                        " Repair this revision without deleting the existing uploaded video. "
                        "Retain its tracks and sources. Use the schema's existing segment IDs "
                        "for trimming, audio adjustments and caption edits. Return delta edits "
                        "rather than recreating tracks or clips."
                    )
                if structural_revision and not initial_edit and not repair_primary_clip:
                    retained_prefix = recoverable_prefix(model_commands, commands or [], context)
                    if retained_prefix:
                        payload["previous_output"] = {
                            "validated_prefix_length": len(retained_prefix),
                            "failed_and_remaining": [
                                c.model_dump(mode="json", exclude_defaults=True) | {"type": c.type}
                                for c in model_commands[len(retained_prefix) :]
                            ],
                        }
                        # Keep the original project available for replace_all; repair_context
                        # describes the simulated prefix, including any newly created objects.
                        response_schema = {
                            **response_schema,
                            "properties": {
                                **response_schema["properties"],
                                "commands": {
                                    **response_schema["properties"]["commands"],
                                    "minItems": 0,
                                },
                                "repair_mode": {
                                    "type": "string",
                                    "enum": ["replace_suffix", "replace_all"],
                                },
                            },
                            "required": [*response_schema.get("required", []), "repair_mode"],
                        }
                        system += (
                            " For this retry use repair_mode=replace_suffix and return only "
                            "commands following the validated prefix in repair_context. "
                            "If that prefix must change, use replace_all and return all "
                            "commands against the original project. All results are revalidated."
                        )
                continue
            return {
                "domain_commands": [item.model_dump(mode="json") for item in commands],
                "simulated_document": reduced.project.model_dump(mode="json", by_alias=True),
                "final_answer": str(result.get("summary", "剪辑命令已生成。")),
                "planning_recovery": planning_recovery,
                **(
                    {"editing_context_usage": planning_context_usage}
                    if planning_context_usage
                    else {}
                ),
            }
        raise AssertionError("unreachable")

    def _scoped_picture(
        self, state: CamCatState, project: EditingProjectV2, focus: PictureSwap
    ) -> dict[str, Any]:
        assert self.visual_reviewer is not None
        requirement = VisualRequirement(shot=focus.shot, description=focus.description)
        target = review_segment(project, requirement)
        rows, registry = self._candidate_registry(state, project)
        # Individual analysis windows may be shorter than the shot. Keep each original's
        # measured full range available in addition to its time-specific observations.
        whole = compact_materials([r for r in rows if r["origin"] == "user_upload"], project)
        rows = (
            [r for r in rows if r["origin"] == "licensed_library"]
            + [r for r in rows if r["origin"] == "user_upload"]
            + whole
        )
        ratio = float(state["intent"].get("external_material_ratio_limit", 0.25))
        eligible = picture_candidates(rows, target, ratio)
        if focus.pool == "library":
            eligible = [r for r in eligible if r["origin"] == "licensed_library"]
        unique: dict[tuple[str, int, int], dict[str, Any]] = {}
        for row in eligible:
            unique.setdefault(
                (row["source_id"], row["source_start_us"], row["source_duration_us"]), row
            )
        shots = primary_segments(project)
        index = shots.index(target)
        source, start, readings = choose_picture(
            self.llm,
            self.visual_reviewer,
            requirement=requirement,
            target=target,
            candidates=list(unique.values()),
            registry=registry,
            version=state.get("plan_version", state.get("base_version", 0)),
            neighbours=[s.reason[:100] for s in shots[max(0, index - 1) : index + 2]],
        )
        original = next(s for s in project.sources if s.source_id == target.source_id)
        measured = next(
            (
                m.get("has_audio")
                for m in project.metadata.get("source_media", [])
                if m.get("media_id") == original.source_id
            ),
            original.metadata.get("has_audio"),
        )
        has_audio = bool(target.audio_volume) and (
            measured if isinstance(measured, bool) else self.visual_reviewer.has_audio(original)
        )
        commands = separate_embedded_audio(project, target, target, has_audio=has_audio)
        if not any(s.source_id == source.source_id for s in project.sources):
            commands.append(RegisterSource(source=source))
        commands.append(
            ReplaceSegmentMedia(
                segment_id=target.segment_id,
                source_id=source.source_id,
                source_start_us=start,
                source_duration_us=target.source_duration_us,
            )
        )
        after = reduce_commands(project, commands).project
        if source.origin == "licensed_library":
            self._validate_external_ratio(after, ratio)
        return {
            "domain_commands": [c.model_dump(mode="json") for c in commands],
            "simulated_document": after.model_dump(mode="json", by_alias=True),
            "candidate_observations": readings,
            "editing_context_usage": {
                "action": focus.type,
                "candidate_windows": len(unique),
                "inspected_windows": len(readings),
            },
            "planning_recovery": "scoped_picture",
            "final_answer": "已替换指定镜头，保留该时段原声及其他轨道。",
        }

    def generate_subtitles(self, state: CamCatState) -> dict[str, Any]:
        if (
            state.get("spoken_edges")
            or state.get("camera_refinement")
            or state.get("intent", {}).get("timeline_edit")
        ):
            return {"final_answer": state["final_answer"]}
        original = EditingProjectV2.model_validate(state["current_document"])
        project = EditingProjectV2.model_validate(state["simulated_document"])
        commands = _parse_commands(state["domain_commands"])
        requirements = delivery_constraints(
            state.get("query_text", ""), state.get("intent", {}).get("delivery_constraints")
        )
        if requirements.subtitles == "forbid":
            return {
                "domain_commands": state["domain_commands"],
                "simulated_document": project.model_dump(mode="json", by_alias=True),
                "final_answer": state.get("final_answer", "") + " 按要求保留无字幕时间线。",
            }
        text_tracks = [item for item in project.timeline.tracks if isinstance(item, TextTrack)]
        if state.get("cutaway_evidence") and any(
            t.track_id == DIALOGUE_CAPTIONS for t in text_tracks
        ):
            return {"final_answer": state.get("final_answer", "")}
        track = (
            text_tracks[0] if text_tracks else TextTrack(track_id="text-captions", name="Captions")
        )
        existing = {item.segment_id: item for item in track.segments}
        original_ids = {
            item.segment_id
            for old_track in original.timeline.tracks
            if isinstance(old_track, TextTrack)
            for item in old_track.segments
        }
        captions = _source_captions(project)
        for key, before in _source_captions(original).items():
            edited = existing.get(before.segment_id)
            if edited is None:
                if before.segment_id in original_ids:
                    captions.pop(key, None)
                continue
            after = captions.get(key)
            if before == after:
                captions.pop(key)
                continue
            commands.append(RemoveSegment(track_id=track.track_id, segment_id=edited.segment_id))
            del existing[edited.segment_id]
            if after is not None:
                captions[key] = after.model_copy(
                    update={"text": edited.text, "style": edited.style}
                )

        added = 0
        for caption in captions.values():
            if caption.segment_id in existing or any(
                caption.start_us < item.start_us + item.duration_us
                and item.start_us < caption.start_us + caption.duration_us
                for item in existing.values()
            ):
                continue
            if not text_tracks and not added:
                commands.append(AddTrack(track=track))
            next_cue = min(
                (item for item in existing.values() if item.start_us > caption.start_us),
                key=lambda item: item.start_us,
                default=None,
            )
            commands.append(
                InsertSegment(
                    track_id=track.track_id,
                    segment=caption,
                    before_segment_id=next_cue.segment_id if next_cue else None,
                )
            )
            existing[caption.segment_id] = caption
            added += 1
        reduced = reduce_commands(original, commands)
        return {
            "domain_commands": [item.model_dump(mode="json") for item in commands],
            "simulated_document": reduced.project.model_dump(mode="json", by_alias=True),
            "final_answer": f"{state.get('final_answer', '')} 已生成 {added} 条字幕。",
        }

    def validate_project(self, state: CamCatState) -> dict[str, Any]:
        commands = _parse_commands(state["domain_commands"])
        project = EditingProjectV2.model_validate(state["current_document"])
        if not commands and state.get("planning_recovery") == "timeline_edit":
            requested = edit_adapter.validate_python(state["intent"]["timeline_edit"])
            if (
                isinstance(requested, ClipGain)
                and not scoped_commands(project, requested)
                and EditingProjectV2.model_validate(state["simulated_document"]) == project
            ):
                return {"domain_commands": [], "simulated_document": state["current_document"]}
            raise EditPlanRejected("未应用指定的局部改动。")
        reduced = reduce_commands(project, commands)
        expected = EditingProjectV2.model_validate(state["simulated_document"])
        if reduced.project != expected:
            raise ValueError("command simulation is nondeterministic")
        focus = state.get("intent", {}).get("timeline_edit") or {}
        local_controls = focus.get("type") in {"remove_caption_track", "set_clip_gain"}
        requirements = delivery_constraints(
            state.get("query_text", ""),
            None if local_controls else state.get("intent", {}).get("delivery_constraints"),
        )
        if (
            requirements.preserve_audio
            and not state.get("existing_generated_edit")
            and (visual := self._visual_requirement(state))
        ):
            audio_commands = self._restore_visual_audio(project, reduced.project, visual)
            if audio_commands:
                commands.extend(audio_commands)
                reduced = reduce_commands(project, commands)
        _validate_visible_bounds(reduced.project)
        candidates, _ = self._candidate_registry(state, reduced.project)
        durations = source_duration_limits(reduced.project, candidates)
        primary = {s.source_id for s in reduced.project.sources if s.origin == "user_upload"}
        if state.get("cutaway_evidence"):
            evidence = CutawayObservation.model_validate(state["cutaway_evidence"])
            validate_cutaway(reduced.project, evidence.span, state["cutaway_stock_id"])
        if focus.get("type") == "remove_caption_track":
            # Removing one language is compatible with other caption tracks remaining.
            requirements = requirements.model_copy(update={"subtitles": "auto"})
        if local_controls:
            narrow = edit_adapter.validate_python(focus)
            assert isinstance(narrow, (ClipGain, RemoveCaptions))
            if (
                reduced.project
                != reduce_commands(project, scoped_commands(project, narrow)).project
            ):
                raise EditPlanRejected("本次改动超出了指定轨道或片段。")
        validate_delivery(reduced.project, requirements, durations, primary)
        TimelineCompilerV2.validate_source_ranges(reduced.project, durations)
        return {
            "domain_commands": [command.model_dump(mode="json") for command in commands],
            "simulated_document": reduced.project.model_dump(mode="json", by_alias=True),
        }

    def _visual_requirement(self, state: CamCatState) -> VisualRequirement | None:
        raw = (
            state.get("generated_visual_requirement")
            or state.get("cutaway_visual_requirement")
            or state.get("intent", {}).get("visual_requirement")
        )
        if self.visual_reviewer is not None and raw and not state.get("spoken_edges"):
            return VisualRequirement.model_validate(raw)
        return None

    def _restore_visual_audio(
        self, original: EditingProjectV2, draft: EditingProjectV2, requirement: VisualRequirement
    ) -> list[DomainEditCommand]:
        target = review_segment(draft, requirement)
        before = primary_segments(original)
        end = target.timeline_start_us + target.timeline_duration_us
        if not before:
            originals = {item.source_id for item in draft.sources if item.origin == "user_upload"}
            if target.source_id in originals:
                return []
            if any(
                audio.source_id in originals
                and audio.volume
                and not audio.loop
                and audio.timeline_start_us <= target.timeline_start_us
                and audio.timeline_start_us + audio.timeline_duration_us >= end
                for track in draft.timeline.tracks
                if isinstance(track, AudioTrack)
                for audio in track.segments
            ):
                return (
                    [SetVideoAudioVolume(segment_id=target.segment_id, audio_volume=0)]
                    if target.audio_volume
                    else []
                )
            raise AgentInputError(
                "需要明确片头对应的原声音频范围，请指定从原片哪一段取声。",
                code="visual_review_clarification",
            )
        sound = next(
            (
                clip
                for clip in before
                if clip.timeline_start_us <= target.timeline_start_us
                and clip.timeline_start_us + clip.timeline_duration_us >= end
            ),
            None,
        )
        if sound is None:
            raise AgentInputError(
                "要替换的画面横跨原时间线中的多个片段，请确认原声范围。",
                code="visual_review_clarification",
            )
        offset = target.timeline_start_us - sound.timeline_start_us
        if (
            target.source_id == sound.source_id
            and target.speed == sound.speed
            and target.source_start_us == sound.source_start_us + round(offset * sound.speed)
        ):
            return []
        has_audio = False
        if sound.audio_volume:
            media: dict[str, Any] = next(
                (
                    item
                    for item in original.metadata.get("source_media", [])
                    if item.get("media_id") == sound.source_id
                ),
                {},
            )
            measured = media.get("has_audio")
            if not isinstance(measured, bool):
                assert self.visual_reviewer is not None
                source = next(
                    item for item in original.sources if item.source_id == sound.source_id
                )
                measured = self.visual_reviewer.has_audio(source)
            has_audio = measured
        return separate_embedded_audio(draft, target, sound, has_audio=has_audio)

    def review_visual_edit(self, state: CamCatState) -> dict[str, Any]:
        requirement = self._visual_requirement(state)
        assert requirement is not None and self.visual_reviewer is not None
        draft = EditingProjectV2.model_validate(state["simulated_document"])
        target = review_segment(draft, requirement)
        source = next(item for item in draft.sources if item.source_id == target.source_id)
        observation_update: dict[str, Any] = {}
        if checks := state.get("generated_visual_checks"):
            selected = (
                primary_segments(draft) if state.get("standalone_generation_us") else [target]
            )
            registry = {item.source_id: item for item in draft.sources}
            shots = [(registry[segment.source_id], segment) for segment in selected]
            instruction = generated_picture_instruction(state, requirement, checks)
            questions = [
                ShotQuestion.model_validate(q)
                for q in state.get("generated_observation_questions", [])
            ]
            context = ShotObservationContext(
                shots,
                instruction=instruction,
                requirement=requirement.description,
                checks=checks,
                questions=questions,
                model=self.visual_reviewer.client.model,
                scope=state.get("session_id", draft.project_id),
                canvas=draft.canvas.model_dump(),
            )
            history = state.get("shot_repair_history", [])
            context.restore(
                state.get("shot_observations", {}), history[-1] if history else {}, registry
            )
            raw = self.visual_reviewer.review_generation(
                shots,
                checks,
                requirement,
                user_instruction=instruction,
                observation_questions=questions,
                observation_context=context,
            )
            observation_update = {
                "shot_observations": context.snapshot,
                "review_context_usage": {
                    "mode": context.mode if context.reused else "fresh",
                    "retained_windows": len(context.windows)
                    if context.reused and context.mode == "unchanged_windows"
                    else 0,
                    "scope": "insert" if state.get("cutaway_evidence") else "shot",
                },
            }
            has_audio = False
        else:
            known = next(
                (
                    r
                    for r in state.get("candidate_observations", [])
                    if (r["source_id"], r["start_us"], r["duration_us"], r["requirement"])
                    == (
                        source.source_id,
                        target.source_start_us,
                        target.source_duration_us,
                        requirement.description,
                    )
                ),
                None,
            )
            if known:
                raw = {"verdict": known["verdict"], "evidence": known["evidence"]}
                has_audio = bool(known["has_audio"])
            else:
                raw, has_audio = self.visual_reviewer.review(
                    source=source, segment=target, requirement=requirement
                )
        try:
            verdict = VisualVerdict.model_validate(raw)
        except ValidationError as error:
            raise ProviderOutputError("visual shot review returned invalid feedback") from error
        feedback = VisualFeedback(
            **verdict.model_dump(),
            segment_id=target.segment_id,
            source_id=target.source_id,
            source_start_us=target.source_start_us,
            source_duration_us=target.source_duration_us,
            timeline_start_us=target.timeline_start_us,
            timeline_duration_us=target.timeline_duration_us,
            has_audio=has_audio,
        ).model_dump(mode="json")
        return {
            **observation_update,
            "visual_feedback": feedback,
            "visual_review_history": [*state.get("visual_review_history", []), feedback],
        }

    def repair_generated_shot(self, state: CamCatState) -> dict[str, Any]:
        assert self.visual_reviewer is not None
        requirement = self._visual_requirement(state)
        assert requirement is not None
        draft = EditingProjectV2.model_validate(state["simulated_document"])
        segments = (
            primary_segments(draft)
            if state.get("standalone_generation_us")
            else [review_segment(draft, requirement)]
        )
        registry = {item.source_id: item for item in draft.sources}
        shots = [(registry[seg.source_id], seg) for seg in segments]
        history = state.get("shot_repair_history", [])
        review = state["visual_feedback"]["evidence"]
        full_allowed = (
            not state.get("existing_generated_edit")
            and len(state.get("generation_attempts", [])) < 2
        )
        local_allowed = sum(item["action"] == "apply_local" for item in history) < 2
        if not (local_allowed or full_allowed):
            raise AgentInputError(
                "修复预算已用完，最新画面复核意见：" + review, code="generation_visual_review"
            )
        instruction = generated_picture_instruction(
            state, requirement, state.get("generated_visual_checks", [])
        )
        observation = self.visual_reviewer.locate_repair(shots, instruction, review)
        source, segment = shots[observation.shot - 1]
        effect = (
            observation.bind(
                source_start_us=segment.source_start_us,
                duration_us=segment.source_duration_us,
                timeline_duration_us=segment.timeline_duration_us,
            )
            if observation.tool != "new_take"
            else None
        )
        allowed = ["ask_user"]
        if (
            local_allowed
            and effect
            and source.metadata.get("shot_effect") != effect.model_dump(mode="json")
        ):
            allowed.append("apply_local")
        if full_allowed:
            allowed.append("new_take")
        schema = RepairDecision.model_json_schema()
        schema["properties"]["action"]["enum"] = allowed
        decision = RepairDecision.model_validate(
            self.llm.json_completion(
                system=(
                    "You edit generated footage. Prefer apply_local when an effect can fix "
                    "the issue and preserve good content. Use new_take for wrong movement, "
                    "framing or scene. Use ask_user when the request is ambiguous or no "
                    "available action can fix it. Avoid repeating an ineffective effect. "
                    "Explain your decision in the user's language."
                ),
                user=json.dumps(
                    {
                        "request": instruction,
                        "review": review,
                        "observation": observation.model_dump(),
                        "prior_repairs": [
                            {
                                "action": item["action"],
                                "segment_id": item["segment_id"],
                                "tool": item["observation"]["tool"],
                                "start_ms": item["observation"]["start_ms"],
                                "end_ms": item["observation"]["end_ms"],
                            }
                            for item in history
                        ],
                        "available_actions": allowed,
                    },
                    ensure_ascii=False,
                ),
                response_schema=schema,
                temperature=0,
            )
        )
        if decision.action not in allowed or decision.action == "ask_user":
            if not full_allowed and not state.get("existing_generated_edit"):
                raise AgentInputError(
                    f"已生成 {len(state.get('generation_attempts', []))} 版，画面复核仍未通过。"
                    f"未导出成片。复核意见：{review}",
                    code="generation_visual_review",
                )
            raise AgentInputError(decision.reason, code="generation_visual_review")
        entry = {
            **decision.model_dump(),
            "observation": observation.model_dump(),
            "segment_id": segment.segment_id,
            "source_id": source.source_id,
        }
        updates: dict[str, Any] = {
            "shot_repair_action": decision.action,
            "shot_repair_history": [*history, entry],
        }
        if decision.action == "new_take":
            return updates
        assert effect is not None
        derivative, job_id = submit_shot_effect(
            state["owner_id"], state["session_id"], source, effect
        )
        commands = (
            TypeAdapter(list[DomainEditCommand]).validate_python(state["domain_commands"])
        ) + [
            RegisterSource(source=derivative),
            ReplaceSegmentMedia(
                segment_id=segment.segment_id,
                source_id=derivative.source_id,
                source_start_us=segment.source_start_us,
                source_duration_us=segment.source_duration_us,
            ),
        ]
        entry.update(job_id=job_id, result_source_id=derivative.source_id)
        updates.update(
            domain_commands=[item.model_dump(mode="json") for item in commands],
            simulated_document=reduce_commands(
                EditingProjectV2.model_validate(state["current_document"]), commands
            ).project.model_dump(mode="json", by_alias=True),
        )
        followup = state.get("generated_followup_source")
        key = (
            "generated_followup_source"
            if followup and followup["source_id"] == source.source_id
            else "generated_video_source"
        )
        updates[key] = derivative.model_dump(mode="json")
        if state.get("cutaway_stock_id") == source.source_id:
            updates["cutaway_stock_id"] = derivative.source_id
        return updates

    def revise_visual_edit(self, state: CamCatState) -> dict[str, Any]:
        requirement = self._visual_requirement(state)
        assert requirement is not None
        draft = EditingProjectV2.model_validate(state["simulated_document"])
        target = review_segment(draft, requirement)
        feedback = VisualFeedback.model_validate(state["visual_feedback"])
        repairs = state.get("visual_repairs", 0)
        if repairs >= 2:
            raise AgentInputError(
                "局部修稿后仍缺少符合要求的画面，请补充素材或调整要求。",
                code="visual_review_failed",
            )
        candidates, registry = self._candidate_registry(state, draft)
        rejected = {item["source_id"] for item in state["visual_review_history"]}
        ratio = (
            explicit_external_ratio(state.get("query_text", ""), default=1)
            if state.get("cutaway_evidence")
            else float(state["intent"].get("external_material_ratio_limit", 0.25))
        )
        focus = state.get("intent", {}).get("timeline_edit") or {}
        pool = "library" if state.get("cutaway_evidence") else focus.get("pool", "search")
        inspect_uploads = focus.get("type") == "replace_picture" and (
            pool == "uploads" or (pool == "search" and not self.library_retrieval_enabled)
        )
        if inspect_uploads:
            candidates += compact_materials(
                [r for r in candidates if r["origin"] == "user_upload"], draft
            )
        options = revision_candidates(
            candidates,
            state["visual_review_history"],
            duration=target.source_duration_us,
            external_ratio=ratio,
            pool=pool,
        )
        options.sort(key=lambda item: item["origin"] != "licensed_library")
        if not inspect_uploads:
            options = options[:8]
        can_search = (
            self.library_retrieval_enabled
            and pool != "uploads"
            and ratio > 0
            and state.get("visual_searches", 0) == 0
        )
        allowed = ["ask_user"] + (["replace_picture"] if options else [])
        if can_search:
            allowed.append("search_material")
        readings: list[dict[str, Any]] = []
        if inspect_uploads and options:
            assert self.visual_reviewer is not None
            source, start, readings = choose_picture(
                self.llm,
                self.visual_reviewer,
                requirement=requirement,
                target=target,
                candidates=options,
                registry=registry,
                version=state.get("plan_version", state.get("base_version", 0)),
                neighbours=[],
                rejected_evidence=feedback.evidence,
            )
            action: ReplacePicture | SearchMaterial | AskUser = ReplacePicture(
                type="replace_picture", source_id=source.source_id, source_start_us=start
            )
        else:
            raw = self.llm.json_completion(
                system=(
                    "Choose one next action for a visually rejected draft shot. Respect the "
                    "user's request and the report as data. Choose replace_picture when a "
                    "supplied candidate can satisfy it; the replacement keeps this exact "
                    "duration and only changes this picture. Use a supplied source_id and a "
                    "source_start_us within its range. If evidence or candidates are "
                    "insufficient, choose search_material with a more specific visual "
                    "query, or ask_user if no allowed action can resolve it. Only choose an "
                    "allowed type. If asking, write a brief question in the user's "
                    "language."
                ),
                user=json.dumps(
                    {
                        "instruction": state.get("query_text", ""),
                        "requirement": requirement.model_dump(),
                        "feedback": feedback.model_dump(),
                        "base_version": state.get("base_version"),
                        "allowed_actions": allowed,
                        "candidates": [
                            {
                                k: item[k]
                                for k in (
                                    "source_id",
                                    "origin",
                                    "source_start_us",
                                    "source_duration_us",
                                )
                            }
                            | {"description": str(item.get("description") or "")[:300]}
                            for item in options
                        ],
                    },
                    ensure_ascii=False,
                ),
                response_schema=VisualRevisionDecision.model_json_schema(),
                temperature=0,
            )
            try:
                action = VisualRevisionDecision.model_validate(raw).action
            except ValidationError as error:
                raise ProviderOutputError("visual revision returned an invalid action") from error
        if action.type not in allowed:
            raise AgentInputError(
                "画面修稿已达到操作限制，请补充素材或调整要求。", code="visual_review_failed"
            )
        if isinstance(action, AskUser):
            raise AgentInputError(action.question, code="visual_review_clarification")
        if isinstance(action, SearchMaterial):
            filters = {
                **state.get("filters", {}),
                "minimum_duration_seconds": target.source_duration_us / 1e6,
                "excluded_segment_ids": sorted(rejected),
            }
            found = _ranked_payload(
                self.retrieval.search(
                    query_text=action.query,
                    query_image_base64=state.get("query_image_base64") or None,
                    filters=filters,
                    top_k=int(state.get("top_k", 8)),
                )
            )
            found_ids = {item["segment_id"] for item in found}
            return {
                "ranked_materials": found
                + [
                    item
                    for item in state["ranked_materials"]
                    if item["segment_id"] not in found_ids
                ],
                "visual_searches": 1,
                "visual_action": action.type,
            }

        if not any(
            item["source_id"] == action.source_id
            and item["source_start_us"] <= action.source_start_us
            and action.source_start_us + target.source_duration_us
            <= (item["source_start_us"] + item["source_duration_us"])
            for item in options
        ):
            raise AgentInputError(
                "修稿引用的素材或时间范围无效，请重新指定。", code="visual_review_failed"
            )
        replacement = registry[action.source_id]
        commands = _parse_commands(state["domain_commands"])
        commands.extend(
            separate_embedded_audio(draft, target, target, has_audio=feedback.has_audio)
        )
        if replacement.source_id not in {source.source_id for source in draft.sources}:
            commands.append(RegisterSource(source=replacement))
        commands.append(
            ReplaceSegmentMedia(
                segment_id=target.segment_id,
                source_id=action.source_id,
                source_start_us=action.source_start_us,
                source_duration_us=target.source_duration_us,
            )
        )
        original = EditingProjectV2.model_validate(state["current_document"])
        revised = reduce_commands(original, commands).project
        if review_segment(revised, requirement).timeline_duration_us != target.timeline_duration_us:
            raise AgentInputError(
                "换片后镜头时长发生变化，请选择其他素材。", code="visual_review_failed"
            )
        self._validate_external_ratio(revised, ratio)
        primary = [s.source_id for s in revised.sources if s.origin == "user_upload"]
        if len(primary) == 1 and (
            source_range := explicit_source_range(state.get("query_text", ""))
        ):
            _validate_requested_source_range(revised, primary[0], source_range)
        return {
            "domain_commands": [command.model_dump(mode="json") for command in commands],
            **(
                {
                    "candidate_observations": [*state.get("candidate_observations", []), *readings],
                    "editing_context_usage": {
                        **state.get("editing_context_usage", {}),
                        "repair_inspected_windows": len(readings),
                    },
                }
                if readings
                else {}
            ),
            "simulated_document": revised.model_dump(mode="json", by_alias=True),
            "visual_repairs": repairs + 1,
            "visual_action": action.type,
            **({"cutaway_stock_id": action.source_id} if state.get("cutaway_evidence") else {}),
        }

    @staticmethod
    def will_export(state: CamCatState) -> bool:
        requested = requests_export(state.get("query_text", ""))
        if state.get("defer_render") or state.get("intent", {}).get("preview_only"):
            return False
        if state.get("code_review"):
            return requests_export(state["query_text"]) is not False and not re.search(
                r"只(?:要|做|看|生成)?(?:草稿|预览)|暂不导出|先别导出", state["query_text"]
            )
        if state.get("film_plan"):
            return (
                Policy.read(state.get("query_text", "")).export
                and state.get("cut_review", {}).get("remaining") == []
            )
        if state.get("planning_recovery") == "timeline_edit" and not state.get("domain_commands"):
            return False
        return requested is True or (
            requested is None and bool(state.get("generated_video_source"))
        )

    def _delivery_route(self, state: CamCatState) -> str:
        return "cut" if self.videostudio_mcp_enabled and self.will_export(state) else "accept"

    def _director(self, state: CamCatState) -> Director:
        from videostudio.director import Director

        if self.review_store is None or self.preview_root is None or self.visual_reviewer is None:
            raise AgentInputError(
                "自动创作需要配置存储、预览目录和多模态审片服务。", code="director_config"
            )
        return Director(
            state["session_id"],
            state["base_version"],
            state["query_text"],
            Policy.read(state["query_text"]),
            root=self.preview_root,
            store=self.review_store,
            llm=self.llm,
            reviewer=self.visual_reviewer,
            retrieval=self.retrieval if self.library_retrieval_enabled else None,
            generator=self.video_generation,
            initial_image=state.get("query_image_base64"),
        )

    def plan_film(self, state: CamCatState) -> dict[str, Any]:
        project = EditingProjectV2.model_validate(state["current_document"])
        plan = self._director(state).plan(project)
        return {
            "film_plan": plan.model_dump(mode="json"),
            "route_sequence": ["plan_film"],
            "intent": RequirementIntent(search_query="", operation_scope="structural").model_dump(
                mode="json"
            ),
        }

    def assemble_film(self, state: CamCatState) -> dict[str, Any]:
        project = EditingProjectV2.model_validate(state["current_document"])
        canvas = _canvas_for_ratio(requested_aspect_ratio(state["query_text"]), project.canvas)
        commands = self._director(state).assemble(
            project, FilmPlan.model_validate(state["film_plan"]), canvas
        )
        draft = reduce_commands(project, commands).project if commands else project
        changes: CamCatState = {
            "domain_commands": [c.model_dump(mode="json") for c in commands],
            "simulated_document": draft.model_dump(mode="json", by_alias=True),
        }
        validated = self.validate_project({**state, **changes}) if commands else dict(changes)
        return {**validated, "route_sequence": [*state["route_sequence"], "assemble_film"]}

    def review_cut(self, state: CamCatState) -> dict[str, Any]:
        from videostudio.review import review_cut

        if self.review_store is None or self.preview_root is None:
            raise AgentInputError("成片复检需要配置素材存储和预览目录。", code="review_storage")
        request = review_request(state.get("query_text", ""))
        project = EditingProjectV2.model_validate(
            state.get("simulated_document") or state["current_document"]
        )
        snapshot = EditingSessionResponse(
            editing_session_id=UUID(state["session_id"]),
            state_version=state["base_version"],
            state=project,
            updated_at=datetime.now(UTC),
        )
        if state.get("film_plan"):
            corrections, detail = self._director(state).review(
                project, FilmPlan.model_validate(state["film_plan"])
            )
        else:
            corrections, report = review_cut(
                snapshot,
                root=self.preview_root,
                store=self.review_store,
                reviewer=self.visual_reviewer,
                target=request.target if request else self._visual_requirement(state),
                repair=bool(request and request.repair),
            )
            detail = {**report.model_dump(mode="json"), "summary": report.summary()}
        draft = reduce_commands(project, corrections).project if corrections else project
        updates: CamCatState = {
            "intent": state.get("intent")
            or RequirementIntent(search_query="", operation_scope="structural").model_dump(
                mode="json"
            ),
            "domain_commands": [
                *state.get("domain_commands", []),
                *(c.model_dump(mode="json") for c in corrections),
            ],
            "simulated_document": draft.model_dump(mode="json", by_alias=True),
            "route_sequence": [*state.get("route_sequence", []), "review_cut"],
            "cut_review": detail,
            "final_answer": (state.get("final_answer", "") + " " + detail["summary"]).strip(),
        }
        if corrections:
            validated = self.validate_project({**state, **updates})
            updates["domain_commands"] = validated["domain_commands"]
            updates["simulated_document"] = validated["simulated_document"]
        return dict(updates)

    def persist(self, state: CamCatState) -> dict[str, Any]:
        if state.get("mode") != "edit":
            return {}
        plan_version = state.get("plan_version", state["base_version"])
        unchanged = state.get("planning_recovery") == "timeline_edit" and not state.get(
            "domain_commands"
        )
        shotcut_plan = state.get("shotcut_plan")
        export = shotcut_plan is not None or self.will_export(state)
        if state.get("generated_video_source") or unchanged or export or state.get("cut_review"):
            deliver = self.persistence.deliver
            if shotcut_plan is not None:
                deliver = partial(deliver, shotcut_plan=shotcut_plan)
            elif export and self.videostudio_mcp_enabled:
                from videostudio.delivery import render_video

                deliver = partial(render_video, deliver)
            version, document, job = deliver(
                session_id=state["session_id"],
                owner_id=state["owner_id"],
                base_version=state["base_version"],
                plan_version=plan_version,
                commands=TypeAdapter(list[DomainEditCommand]).validate_python(
                    state["domain_commands"]
                ),
                reason=state.get("persistence_reason") or state["query_text"],
                export=export,
            )
            return {
                "persisted_version": version,
                "persisted_document": document,
                **({"render_job_id": job} if job else {}),
            }
        version, document = self.persistence.persist(
            session_id=state["session_id"],
            owner_id=state["owner_id"],
            base_version=int(state["base_version"]),
            commands=_parse_commands(state["domain_commands"]),
            reason=state.get("persistence_reason") or state.get("query_text", "agent edit"),
            **({"plan_version": plan_version} if plan_version != state["base_version"] else {}),
        )
        return {"persisted_version": version, "persisted_document": document}

    @staticmethod
    def _candidate_registry(
        state: CamCatState, project: EditingProjectV2
    ) -> tuple[list[dict[str, Any]], dict[str, MediaSourceRef]]:
        existing = {item.source_id: item for item in project.sources}
        candidates: list[dict[str, Any]] = []
        registry = dict(existing)
        for item in state.get("source_materials", []):
            source_id = str(item["media_id"])
            source = existing[source_id]
            candidates.append(
                {
                    "source_id": source_id,
                    "origin": "user_upload",
                    "media_type": "video",
                    "source_start_us": round(float(item["start_time"]) * 1_000_000),
                    "source_duration_us": round(
                        (float(item["end_time"]) - float(item["start_time"])) * 1_000_000
                    ),
                    "description": item.get("description_text", ""),
                    "transcript": item.get("transcript", ""),
                    "quality_score": item.get("quality_score", 0.5),
                }
            )
        for item in state.get("ranked_materials", []):
            entity = item["entity"]
            source_id = str(item["segment_id"])
            duration_us = round(
                (float(entity["end_time"]) - float(entity["start_time"])) * 1_000_000
            )
            source = MediaSourceRef(
                source_id=source_id,
                origin="licensed_library",
                storage_key=str(entity["storage_key"]),
                retention_class="library",
                metadata={
                    "duration_us": duration_us,
                    "license_name": entity.get("license_name"),
                    "source_url": entity.get("source_url"),
                },
            )
            registry[source_id] = source
            candidates.append(
                {
                    "source_id": source_id,
                    "origin": "licensed_library",
                    "media_type": "video",
                    "source_start_us": 0,
                    "source_duration_us": duration_us,
                    "description": entity.get("description_text", ""),
                    "reranker_score": item["reranker_score"],
                }
            )
        for item in cast(list[dict[str, Any]], project.metadata.get("audio_library", [])):
            source_id = str(item["id"])
            audio_duration_us = item.get("duration_us")
            source_range = {"source_start_us": 0}
            measured: dict[str, Any] = {}
            if isinstance(audio_duration_us, int) and audio_duration_us > 0:
                source_range["source_duration_us"] = audio_duration_us
                measured["duration_us"] = audio_duration_us
            source = MediaSourceRef(
                source_id=source_id,
                origin="licensed_library",
                storage_key=str(item["storage_key"]),
                retention_class="library",
                metadata={
                    "license_name": item["license_name"],
                    "source_url": item["source_url"],
                    "media_type": "audio",
                    "kind": item["kind"],
                    **measured,
                },
            )
            registry.setdefault(source_id, source)
            candidates.append(
                {
                    "source_id": source_id,
                    "origin": "licensed_library",
                    "media_type": "audio",
                    "role": item["kind"],
                    "description": item.get("title", ""),
                    "tags": item.get("tags", []),
                    **source_range,
                }
            )
        return candidates, registry

    @staticmethod
    def _validate_external_ratio(project: EditingProjectV2, limit: float) -> None:
        duration_by_origin = _video_duration_by_origin(project)
        if not duration_by_origin["user_upload"]:
            raise ValueError("user footage must remain the primary story")
        if duration_by_origin["licensed_library"] / sum(duration_by_origin.values()) > limit + 1e-9:
            raise ValueError("licensed-library duration exceeds the requested ratio limit")

    @staticmethod
    def _traced(name: str, function: Any) -> Any:
        def wrapped(state: CamCatState) -> dict[str, Any]:
            started = time.perf_counter()
            with capture_provider_calls() as calls, capture_tools() as tools:
                try:
                    result = function(state)
                    return {
                        **result,
                        "node_trace": [
                            *state.get("node_trace", []),
                            {
                                "node_name": name,
                                "status": "completed",
                                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                                "provider_calls": calls,
                                **({"mcp_calls": tools} if tools else {}),
                                **(
                                    {"cut_review": result["cut_review"]}
                                    if "cut_review" in result
                                    else {}
                                ),
                                **(
                                    {"editing_context": result["editing_context_usage"]}
                                    if "editing_context_usage" in result
                                    else {}
                                ),
                                **(
                                    {"review_context": result["review_context_usage"]}
                                    if "review_context_usage" in result
                                    else {}
                                ),
                            },
                        ],
                    }
                except Exception as error:
                    trace = [
                        *state.get("node_trace", []),
                        {
                            "node_name": name,
                            "status": "failed",
                            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                            "provider_calls": calls,
                            **({"mcp_calls": tools} if tools else {}),
                        },
                    ]
                    attach_failure_trace(error, trace)
                    raise

        return wrapped


def _opening_picture_clauses(state: CamCatState) -> list[str]:
    instruction = state.get("query_text", "")
    fragments = state.get("intent", {}).get("opening_picture_clauses", [])
    grounded = {s for s in fragments if s and s in instruction}
    for clause, _ in instruction_clauses(instruction):
        if clause not in instruction:
            continue
        for fragment in tuple(grounded):
            prefix, found, _ = clause.partition(fragment)
            if found and negated_prefix(prefix):
                grounded.discard(fragment)
                grounded.add(prefix + fragment)
    return sorted(grounded, key=lambda text: (instruction.index(text), -len(text)))


def generated_picture_instruction(
    state: CamCatState, requirement: VisualRequirement, checks: list[str]
) -> str:
    if state.get("standalone_generation_us") or not state.get("cutaway_evidence"):
        return state["query_text"]
    return "；".join(
        _opening_picture_clauses(state) or dict.fromkeys([requirement.description, *checks])
    )


def _ranked_payload(materials: list[RankedMaterial]) -> list[dict[str, Any]]:
    return [
        {
            "segment_id": item.segment_id,
            "score": item.score,
            "reranker_score": item.reranker_score,
            "entity": item.entity,
            "route_scores": item.route_scores,
            "route_ranks": item.route_ranks,
        }
        for item in materials
    ]


def _primary_clip_command(
    project: EditingProjectV2,
    choice: PrimaryClipProposal,
    originals: list[dict[str, Any]],
    target_duration_us: int | None,
) -> AddTrack | InsertSegment:
    ranges = [item for item in originals if item["source_id"] == choice.source_id]
    if not ranges:
        raise ValueError("primary clip must select an uploaded source")
    start_us = min(item["source_start_us"] for item in ranges)
    end_us = max(item["source_start_us"] + item["source_duration_us"] for item in ranges)
    duration_us = min(target_duration_us or choice.source_duration_us, end_us - start_us)
    segment = VideoSegment(
        segment_id=f"primary-{project.project_id}",
        source_id=choice.source_id,
        timeline_start_us=0,
        timeline_duration_us=duration_us,
        source_start_us=max(start_us, min(choice.source_start_us, end_us - duration_us)),
        source_duration_us=duration_us,
    )
    for track in project.timeline.tracks:
        if isinstance(track, VideoTrack):
            return InsertSegment(track_id=track.track_id, segment=segment)
    return AddTrack(
        track=VideoTrack(track_id=f"video-{project.project_id}", name="主视频", segments=[segment])
    )


def _validate_caption_revision(
    before: EditingProjectV2,
    after: EditingProjectV2,
    requested_language: str | None,
    operation: str,
    protected_terms: dict[str, list[str]] | None = None,
) -> None:
    """Validate the observed script error and meaningful wording reduction."""
    originals = {
        segment.segment_id: segment.text
        for track in before.timeline.tracks
        if isinstance(track, TextTrack)
        for segment in track.segments
    }
    shortened = False
    for track in after.timeline.tracks:
        if not isinstance(track, TextTrack):
            continue
        for segment in track.segments:
            old = originals.get(segment.segment_id, "")
            if not retains_caption_terms(
                segment.text, (protected_terms or {}).get(segment.segment_id, [])
            ):
                raise CaptionRewriteError(
                    f"caption {segment.segment_id} omitted a protected original "
                    "name or numeric fact"
                )
            shortened |= bool(old) and sum(character.isalnum() for character in segment.text) < sum(
                character.isalnum() for character in old
            )
            if operation == "keep" and segment.text == old:
                continue
            if (
                requested_language is None
                and old.isascii()
                and any(character.isalpha() for character in old)
                or bool(requested_language and requested_language.startswith("en"))
            ) and any("\u3400" <= character <= "\u9fff" for character in segment.text):
                raise CaptionRewriteError(
                    f"caption {segment.segment_id} introduced Chinese text while rewriting an "
                    "ASCII caption without a requested target language. Use the original "
                    "text from project and shorten its original-language words instead of "
                    "translating."
                )
    if operation == "shorten" and originals and not shortened:
        raise CaptionRewriteError(
            "Caption wording was not shortened. Reduce its letters/words in the original "
            "language; deleting punctuation or changing display duration alone is insufficient."
        )


def _video_duration_by_origin(project: EditingProjectV2) -> dict[str, int]:
    origins = {item.source_id: item.origin for item in project.sources}
    durations = {"user_upload": 0, "licensed_library": 0}
    for track in project.timeline.tracks:
        if isinstance(track, VideoTrack):
            for segment in track.segments:
                origin = origins[segment.source_id]
                durations[origin] = durations.get(origin, 0) + segment.timeline_duration_us
    return durations


def _validate_visible_bounds(
    project: EditingProjectV2, *, pending_text_ids: set[str] | None = None
) -> None:
    fps_num, fps_den = project.canvas.fps_num, project.canvas.fps_den
    frames = [
        sum(
            us_range_to_frames(
                segment.timeline_start_us, segment.timeline_duration_us, fps_num, fps_den
            )
        )
        for track in project.timeline.tracks
        if isinstance(track, VideoTrack)
        for segment in track.segments
    ]
    if not frames:
        return
    frame_count = max(frames)
    for track in project.timeline.tracks:
        if isinstance(track, AudioTrack):
            for audio in track.segments:
                if (
                    sum(
                        us_range_to_frames(
                            audio.timeline_start_us, audio.timeline_duration_us, fps_num, fps_den
                        )
                    )
                    > frame_count
                ):
                    raise VisibleTimelineError("audio segment exceeds the visible timeline")
        elif isinstance(track, TextTrack):
            for text in track.segments:
                if pending_text_ids and text.segment_id in pending_text_ids:
                    continue
                if (
                    sum(us_range_to_frames(text.start_us, text.duration_us, fps_num, fps_den))
                    > frame_count
                ):
                    raise VisibleTimelineError("text segment exceeds the visible timeline")


def _planning_repair_context(
    project: EditingProjectV2, commands: list[DomainEditCommand]
) -> dict[str, Any]:
    current = project
    failed: dict[str, Any] = {}
    for index, command in enumerate(commands):
        try:
            current = reduce_commands(project, commands[: index + 1]).project
        except ValueError as error:
            if str(error) == "commands did not change the project":
                continue
            failed = {"failed_command_index": index, "failed_command_type": command.type}
            break
    tracks = []
    pairs = []
    for track in current.timeline.tracks:
        segments = [
            {
                "segment_id": item.segment_id,
                "start_us": item.start_us
                if isinstance(item, TextSegment)
                else item.timeline_start_us,
                "duration_us": item.duration_us
                if isinstance(item, TextSegment)
                else item.timeline_duration_us,
                **({"text": item.text} if isinstance(item, TextSegment) else {}),
                **(
                    {"source_id": item.source_id}
                    if isinstance(item, (VideoSegment, AudioSegment))
                    else {}
                ),
                **(
                    {
                        "source_start_us": item.source_start_us,
                        "source_duration_us": item.source_duration_us,
                        "speed": item.speed,
                        "midpoint_source_us": item.source_start_us + item.source_duration_us // 2,
                    }
                    if isinstance(item, VideoSegment)
                    else {}
                ),
            }
            for item in track.segments
        ]
        tracks.append({"track_id": track.track_id, "type": track.type, "segments": segments})
        if isinstance(track, VideoTrack):
            for left, right in zip(track.segments[:-1], track.segments[1:], strict=True):
                maximum = min(left.timeline_duration_us, right.timeline_duration_us) - 1
                if maximum > 0:
                    pairs.append(
                        {
                            "track_id": track.track_id,
                            "left_segment_id": left.segment_id,
                            "right_segment_id": right.segment_id,
                            "max_duration_us": maximum,
                        }
                    )
    return {
        **failed,
        "tracks": tracks,
        "allowed_transitions": pairs,
        "source_ids": [source.source_id for source in current.sources],
        "video_duration_us_by_origin": _video_duration_by_origin(current),
        "visible_timeline_end_us": max(
            (
                segment.timeline_start_us + segment.timeline_duration_us
                for track in current.timeline.tracks
                if isinstance(track, VideoTrack)
                for segment in track.segments
            ),
            default=0,
        ),
        "existing_transitions": [
            edge.model_dump(mode="json") for edge in current.timeline.transitions
        ],
    }


def _referenced_source_ids(commands: list[DomainEditCommand]) -> set[str]:
    referenced: set[str] = set()
    for command in commands:
        if isinstance(command, (InsertSegment, AddAudioSegment)):
            if isinstance(command.segment, (VideoSegment, AudioSegment)):
                referenced.add(command.segment.source_id)
        elif isinstance(command, AddTrack):
            referenced.update(
                segment.source_id
                for segment in command.track.segments
                if isinstance(segment, (VideoSegment, AudioSegment))
            )
        elif isinstance(command, ReplaceSegmentMedia):
            referenced.add(command.source_id)
    return referenced


def _validation_feedback(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        messages = []
        for detail in error.errors(include_input=False, include_context=False, include_url=False):
            path = ".".join(str(part) for part in detail["loc"]) or "project"
            messages.append(f"{path}: {detail['msg']}")
        return "; ".join(messages).replace("\n", " ")
    return str(error).replace("\n", " ")


def _parse_commands(value: Any) -> list[DomainEditCommand]:
    if not isinstance(value, list) or not value:
        raise ValueError("domain command output must contain a nonempty commands array")
    return TypeAdapter(list[DomainEditCommand]).validate_python(value)


def _canvas_for_ratio(value: Any, current: Canvas) -> Canvas:
    dimensions = {
        "16:9": (1920, 1080),
        "9:16": (1080, 1920),
        "3:4": (1080, 1440),
        "4:3": (1440, 1080),
        "1:1": (1080, 1080),
    }
    width, height = dimensions.get(str(value), (current.width, current.height))
    if current.width * height == current.height * width:
        return current
    return Canvas(
        width=width,
        height=height,
        fps_num=current.fps_num,
        fps_den=current.fps_den,
    )


def _validate_requested_source_range(
    project: EditingProjectV2,
    source_id: str,
    requested: tuple[int, int],
) -> None:
    clips = sorted(
        (
            clip
            for track in project.timeline.tracks
            if isinstance(track, VideoTrack)
            for clip in track.segments
            if clip.source_id == source_id
        ),
        key=lambda clip: clip.timeline_start_us,
    )
    ranges = [
        (clip.source_start_us, clip.source_start_us + clip.source_duration_us) for clip in clips
    ]
    if (
        not ranges
        or ranges[0][0] != requested[0]
        or ranges[-1][1] != requested[1]
        or any(left[1] != right[0] for left, right in zip(ranges, ranges[1:], strict=False))
    ):
        raise RequestedSourceRangeError(
            f"requested source range for {source_id} is {requested} in absolute microseconds; "
            f"observed source intervals: {ranges}. Use the requested start and end, not the "
            "previous clip offset."
        )


__all__ = ["CamCatGraph", "CamCatState", "editing_retrieval_filters"]
