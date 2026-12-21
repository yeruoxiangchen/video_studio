"""Structured generation tools and instructions for the editing Agent."""

import re
from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from camcat.domain.project import StrictModel
from camcat.editing.text import instruction_clauses, negated_prefix
from camcat.media.orbit import OrbitMotion

_GENERATION_LENGTH = re.compile(
    r"(?:生成|制作)\s*(?:一[段条个]\s*)?(?P<before>\d{1,4}(?:\.\d+)?)\s*秒(?:钟)?"
    r"\s*(?:的\s*)?(?:(?:横屏|竖屏|短)\s*)?(?:视频|短片|镜头)"
    r"|(?:总)?时长\s*(?:为|是|设为)?\s*(?P<after>\d{1,4}(?:\.\d+)?)\s*秒"
    r"|^(?P<framing>\d{1,4}(?:\.\d+)?)\s*秒(?:钟)?\s*(?:的\s*)?"
    r"(?:横屏|竖屏)(?:\s*(?:视频|短片|镜头))?$"
)
_PICTURE_QUALIFIER = re.compile(
    r"允许|可选|不要求|禁止|不准|不得|不要|无需|不必|"
    r"\b(?:may|optional|permitted|forbidden|without|not|no)\b",
    re.IGNORECASE,
)


def explicit_generation_seconds(instruction: str) -> float | None:
    """Read an unambiguous total duration, leaving in-shot timestamps to the planner."""
    durations: set[float] = set()
    for clause, corrected in instruction_clauses(instruction):
        if corrected:
            durations.clear()
        for match in _GENERATION_LENGTH.finditer(clause):
            if not negated_prefix(clause[: match.start()]):
                durations.add(float(match["before"] or match["after"] or match["framing"]))
    return durations.pop() if len(durations) == 1 else None


class MotionShot(StrictModel):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    negative_prompt: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)]


ObservationFocus = Literal[
    "camera_motion", "relative_motion", "subject_motion", "event_order", "brief_event", "appearance"
]


class ShotQuestion(StrictModel):
    focus: ObservationFocus
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class CheckedPicture(StrictModel):
    visual_checks: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
    ] = Field(min_length=2, max_length=5)
    observation_questions: list[ShotQuestion] = Field(min_length=1, max_length=5)


class ContinuationShot(MotionShot):
    camera_finish: Literal["none", "tilt_up"] = "none"


class GenerateVideo(MotionShot, CheckedPicture):
    tool: Literal["generate_video"]
    continuation: ContinuationShot | None = None


class CameraStep(StrictModel):
    motion: Literal[
        "forward",
        "backward",
        "slide_left",
        "slide_right",
        "pan_left",
        "pan_right",
        "tilt_up",
        "tilt_down",
    ]
    weight: int = Field(ge=1, le=10)


def explicit_camera_slide(instruction: str) -> Literal["slide_left", "slide_right"] | None:
    """Bind an unambiguous lateral camera command. Leave compound yaw paths to the planner."""
    directions: set[str] = set()
    for clause, corrected in instruction_clauses(instruction):
        if corrected:
            directions.clear()
        if negated_prefix(clause):
            continue
        if re.search(r"摇镜|摇摄|转向|\bpan(?:ning)?\b", clause, re.I):
            return None
        if not re.search(
            r"相机|摄像机|摄影机|机位|镜头|\bcamera\b|"
            r"^(?:请|先)?(?:向|往|朝|从|横移|平移)|^(?:please\s+)?(?:truck|dolly|track|slide)\b",
            clause,
            re.I,
        ):
            continue
        for chinese, english in (("左", "left"), ("右", "right")):
            movement = r"(?:横向平移|水平平移|横移|平移)"
            direction = rf"(?:朝|往|向){chinese}"
            if re.search(
                rf"{direction}(?:侧|边)?{movement}|{movement}(?:到)?{direction}|"
                rf"\b(?:trucks?|trucking|dolly|dollies|dollying|tracks?|tracking|slides?|sliding)"
                rf"\s+(?:to\s+the\s+)?{english}\b",
                clause,
                re.I,
            ):
                directions.add(english)
    if directions == {"right"}:
        return "slide_right"
    if directions == {"left"}:
        return "slide_left"
    return None


def native_camera_requested(instruction: str) -> bool:
    return any(
        not negated_prefix(clause)
        and re.search(
            r"(?:只要|仅需|只用|仅用).*(?:预演|预览|minwm)|"
            r"(?:preview|previs|minwm)\s+only|\bonly\s+(?:minwm|the preview)\b",
            clause,
            re.I,
        )
        for clause, _ in instruction_clauses(instruction)
    )


def requested_picture_checks(instruction: str, proposed: list[str]) -> list[str]:
    """Ground checks in the brief and preserve the qualifiers around selected spans."""
    if not proposed or any(check not in instruction for check in proposed):
        return [instruction]
    qualified = [
        clause for clause, _ in instruction_clauses(instruction)
        if clause in instruction and _PICTURE_QUALIFIER.search(clause)
    ]
    return list(dict.fromkeys(
        next((clause for clause in qualified if check in clause), check) for check in proposed
    ))


PICTURE_REQUIREMENT_POLICY = (
    "An explicitly permitted choice is optional and can be absent. Permission for mild camera "
    "motion allows a stationary shot as well as a mildly moving shot. Apply any limits if "
    "the optional action occurs. Judge required features and explicit prohibitions strictly. "
    "For any criterion or outstanding finding, keep its meaning in the original user brief."
)


class GenerateCameraVideo(MotionShot, CheckedPicture):
    tool: Literal["generate_camera_video"]
    camera_path: list[CameraStep] = Field(min_length=1, max_length=4)
    finish_with_ltx: bool = False
    finish_with_depth: bool = False


class RefineCameraVideo(MotionShot, CheckedPicture):
    tool: Literal["refine_camera_video"]


class CameraGenerationDecision(StrictModel):
    action: Annotated[GenerateVideo | GenerateCameraVideo, Field(discriminator="tool")]


class GenerateReferenceVideo(MotionShot, CheckedPicture):
    tool: Literal["generate_reference_video"]


class MotionReferenceChoice(StrictModel):
    candidate: int = Field(ge=0)
    reason: str = Field(min_length=1, max_length=400)


def chosen_guide_index(choice: MotionReferenceChoice, count: int) -> int | None:
    if choice.candidate > count:
        raise ValueError("reference number outside presented catalog")
    return choice.candidate - 1 if choice.candidate else None


REFERENCE_SELECTION_SYSTEM = (
    "Choose a motion reference for one continuous video shot. Candidate numbers start at 1. "
    "A selected reference uses the depth generator named under reference_generator. "
    "Match the camera viewpoint, camera or subject movement, required landmarks, and their "
    "order. Reference videos control geometry and camera movement only; appearance, "
    "lighting and weather are generated separately. If a candidate fits, select its number. "
    "Select 0 if none fits, or if the user explicitly requests an incompatible generator "
    "or prohibits reference guidance. Give one concise reason in the user's language."
)

REFERENCE_TOOL_INSTRUCTIONS = (
    "Call generate_reference_video to create this continuous shot using the selected depth guide. "
    "The guide supplies the spatial composition and the movement of the camera. Describe the "
    "requested appearance and progression in English. Return specific visual checks in the "
    "user's language, covering gait, direction, landmarks, timing and requested events "
    "as applicable."
)


class RenderOrbit(CheckedPicture):
    tool: Literal["render_orbit"]
    motion: OrbitMotion


class GenerationDecision(StrictModel):
    action: Annotated[GenerateVideo | RenderOrbit, Field(discriminator="tool")]


SHOT_OBSERVATION_INSTRUCTIONS = (
    " In the shooting prompt, distinguish camera travel, subject movement in the scene, "
    "and motion inside the frame. Name a visible reference when relative motion matters. "
    "For ordered actions describe the beginning, transition and ending. In observation_questions "
    "select the relevant focus for each question and write one to five short, open questions "
    "in the user's language. Choose relative_motion for parallax, camera_motion for viewpoint "
    "changes, subject_motion for a moving subject relative to a reference, event_order for "
    "a sequence and brief_event for a transient. Pick visible subjects or landmarks from the "
    "brief. Ask which way the SAME landmark moves relative to the frame, how near and far layers "
    "compare, "
    "or what appears first and last, as relevant. For lateral travel, put direction AND relative "
    "speed in one question, e.g. '同一近景与远景在画框内各向哪边移动，谁移动得更快？' "
    "For ordered scenes ask what is visible at successive times, leaving the order open. "
    "For a brief event ask what visibly changes, where and when. Phrase each question with "
    "what, where, when, which way or how; for example '构图怎样变化？'. Ask only questions "
    "needed for this request. Supply neither an expected answer nor a yes/no proposition. "
    "These are observation aids; "
    "the user's original brief defines acceptance. Keep tool names and earlier verdicts out."
)


GENERATION_SYSTEM = (
    "You are the editing Agent's video generation planner. Select a tool to create a silent scene. "
    "Describe the visual appearance, objects, composition, motion with start and end positions, "
    "camera movement or fixed view, and lighting in English. Fit the action into the supplied "
    "shot duration. Describe clear screen action in consecutive beats when needed. Include "
    "their order and make the final requested action visibly complete. For a standalone scene "
    "with several sequential actions, generate_video can use continuation to stage a distinct "
    "final change of view. "
    "The first shot gets 60% of the time. Its last visible frame becomes the second shot's "
    "first-frame reference. Describe a recognizable end composition for the first shot. Tell the "
    "continuation how to move from that composition. Put only the first shot in prompt, and the "
    "later action in continuation.prompt. "
    "Generate legible detail even at night using motivated light. Keep continuation null for a "
    "cutaway or a requested unbroken single shot. "
    "Express requested relative motion using a stable visible frame of reference and "
    "observable positions over time. For a cutaway, include only the replacement picture. "
    "Keep all explicitly requested visible subjects and motion. Omit original narration, "
    "editorial commands, extra cuts, subtitles and any request to modify the source. "
    "Use negative_prompt for visual defects and unwanted movement. Put each required object, "
    "event or ordered motion in a separate visual_checks entry in the user's language. For "
    "example, require visible ocean waves and a horizon at the coast for a road ending by the sea, "
    "then separately check for the camera tilting skyward. Evaluate the visible story and motion. "
    "A first-frame reference guides the next shot, so avoid requiring exactly identical pixels "
    "or adding unrequested single-take constraints. Preserve the original requirement "
    "when using prior review feedback to adjust staging or motion."
)

LTX_DISTILLED_PROMPT_INSTRUCTIONS = (
    "For a shot rendered by LTX-2.3 Distilled, describe only the intended visible scene in "
    "the main and continuation prompts. When the brief rules out graphic overlays, describe "
    "the edge-to-edge photographic composition. Keep visible details the user requested, "
    "including any in-scene markings they want. Keep names of explicitly excluded elements "
    "out of both generation prompts. Preserve those exclusions verbatim in visual_checks "
    "for review. Leave negative_prompt empty for this model. "
    "On a retake, describe the desired replacement composition without quoting the earlier "
    "defect or the prior inspector's transcription."
)

CAMERA_TOOL_INSTRUCTIONS = (
    "Two tools are available. For an explicit camera movement central to the shot, choose "
    "generate_camera_video. It produces a single continuous clip and executes the moves in "
    "camera_path in order. Do not use continuation with this tool. Return the chosen tool and "
    "arguments under action. Each move has a motion and an integer weight from 1 to 10, its "
    "relative share of the time. forward and backward are translations along the viewing "
    "direction. slide_left and slide_right translate, pan_left and pan_right rotate left or "
    "right, and tilt_up and tilt_down rotate upward or downward. For moving forward then "
    'looking up, use [{"motion":"forward","weight":3},{"motion":"tilt_up","weight":2}]. '
    "The prompt describes the visible start and end of the route and scene changes. Include "
    "a separate check for each requested camera move and its observable landmarks. For a fixed "
    "camera or for subject motion without an explicit camera move, choose generate_video."
)

WAN_CAMERA_INSTRUCTIONS = (
    "The available model is Wan 2.2 TI2V-5B. For an explicit upward reframe after entering "
    "the second shot, use continuation.camera_finish=tilt_up for a controlled reframe."
)

LTX_CAMERA_INSTRUCTIONS = (
    "The available model is LTX-Video 13B. Describe physical movement in the prompts. For "
    "forward travel specify stationary foreground details moving toward the sides faster than "
    "the horizon. Include mild footstep bounce when the user asks for running. For a requested "
    "tilt, describe how the visible horizon descends to reveal what's above. Use "
    "continuation.camera_finish=none for the first attempt at a native tilt. Use tilt_up only "
    "if visual feedback says the upward reframe is still needed."
)

ORBIT_TOOL_INSTRUCTIONS = (
    "The action may also be render_orbit. Use that tool for a requested controlled orbital "
    "illustration, or after a failed review when the required orbit is visually missing. "
    "The tool draws a visible arc of Mars around a fixed Sun in a schematic view. Respect any "
    "explicit photorealism or style constraints. Return the selected tool and arguments in action."
)

FIXED_ORBIT_SYSTEM = (
    "Plan the render_orbit tool for a fixed-view opening cutaway. The renderer keeps the Sun "
    "stationary and shows Mars travelling along a visible orbital arc in a fixed camera view. "
    "Choose the requested direction and angular travel, or sensible defaults. Return separate "
    "visual checks in the user's language for the fixed Sun and for Mars moving around it. "
    "Use only criteria required for the replacement picture."
)


def supports_orbit_illustration(instruction: str) -> bool:
    text = instruction.casefold()
    return (
        ("火星" in text or "mars" in text)
        and ("太阳" in text or "sun" in text)
        and ("公转" in text or "绕太阳" in text or "orbit" in text)
    )


def requires_orbit_illustration(instruction: str) -> bool:
    """Use the geometry tool for a fixed orbital view that can be illustrated schematically."""
    clauses = [clause.casefold() for clause, _ in instruction_clauses(instruction)]
    text = " ".join(clauses)
    if not supports_orbit_illustration(text) or any(
        style in text
        for style in ("写实", "实拍", "photoreal", "realistic", "不要示意", "no diagram")
    ):
        return False
    fixed_views = (
        "固定视角",
        "固定机位",
        "镜头固定",
        "fixed camera",
        "static camera",
        "fixed view",
    )
    return any(
        view in clause and not negated_prefix(clause.split(view, 1)[0])
        for clause in clauses
        for view in fixed_views
    )
