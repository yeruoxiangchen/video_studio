"""Keep explicitly requested scopes during planning and vision-based revisions."""

import math
import re
from collections.abc import Sequence

from camcat.agent.errors import AgentInputError
from camcat.domain.frame_effect import Box, FrameAction, Region, Speed, Tracked, Window
from camcat.domain.shotcut import Action
from camcat.editing.text import instruction_clauses, negated_prefix

WARP = (
    r"(?:画面|图像|像素|逐行|逐列|偏移).{0,15}(?:扭曲|扭动|正弦波)"
    r"|(?:波纹|扭曲|水波)(?:特效|效果|滤镜)|位移场|像素重映射|空间变形|\bremap\b"
)
CUSTOM = WARP + (
    r"|"
    r"自定义(?:的|一个|代码|逐帧|视频|画面)*(?:特效|滤镜|处理|效果)"
    r"|自写|自己写|写代码|逐帧编程|像素编程|python_fx|opencv|numpy|custom (?:pixel|effect|filter)"
    r"|(?:红色|蓝色|绿色|RGB|BGR)通道"
    r"|(?:交替|奇数|偶数|分区|分块).{0,12}(?:平移|扭曲|移动|偏移)"
)
FRAME_REQUEST = CUSTOM + (
    r"|"
    r"马赛克|模糊|虚化|背景黑白|黑白|去色|反色|锐化|降噪|暗角|复古|褐色|旋转|翻转|镜像"
    r"|定格|变速|倍速|加速|慢放|倒放|推近|拉远|放大|缩放|画中画|抠像|抠图|绿幕|换背景"
    r"|饱和度|对比度|伽马|跟踪|追踪|打码|遮罩|掩膜"
    r"|\b(?:mono|mosaic|blur|grayscale|zoom|pip|speed|hflip|"
    r"mirror|freeze|reverse|rotate|chroma key)\b"
)
FRAMES = re.compile(r"第\s*(\d+)\s*(?:帧?\s*(?:到|至|[-~～])\s*第?\s*(\d+)\s*)?帧")
SECONDS = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:秒|s)?\s*(?:到|至|[-~～])\s*第?\s*(\d+(?:\.\d+)?)\s*(?:秒|s)"
)
PAN = re.compile(
    r"([左上])边距\s*(?:从|由)\s*(\d+(?:\.\d+)?)\s*([%％]?)"
    r"(?:\s*匀速)?(?:\s*移动|\s*移|\s*变)?\s*(?:到|至)\s*(\d+(?:\.\d+)?)\s*([%％]?)"
)


def frame_arguments(brief: str) -> dict[str, int | float]:
    """Bind literal, unambiguous numeric hints, keeping the code writer in charge of shot choice."""
    matches = []
    for clause, _ in instruction_clauses(brief):
        for match in FRAMES.finditer(clause):
            if not negated_prefix(clause[: match.start()]) and not re.match(
                r"\s*(?:起算|开始计数|开始编号|为起点)", clause[match.end() :]
            ):
                matches.append((match, clause))
    if len(matches) != 1:
        return {}
    match, clause = matches[0]
    args: dict[str, float | int] = {"first_frame": int(match[1])}
    if match[2]:
        args["last_frame"] = int(match[2])
    brightness = re.search(
        r"(提亮|调亮|亮度提高|亮度增加|调暗|降低亮度|亮度降低|变暗)\s*(\d+(?:\.\d+)?)\s*[%％]",
        clause,
    )
    if brightness and not negated_prefix(clause[: brightness.start()]):
        direction = -1 if re.search("暗|降低", brightness[1]) else 1
        args["gain"] = round(1 + direction * float(brightness[2]) / 100, 9)
    return args


def requested_targets(brief: str) -> dict[str, float]:
    """Only bind an absolute goal. Relative brightness changes use a fixed gain."""
    patterns = {
        "target_luma": (
            r"(?:目标(?:平均)?亮度|平均亮度|亮度目标)" r"(?:调至|调到|达到|设为|控制在|为|是)?"
        ),
        "target_detail": r"(?:细节保留(?:比例|比|率)?|保留细节)(?:上限为?|最多|不超过|低于|为)?",
    }
    result = {}
    for key, pattern in patterns.items():
        values = [
            round(float(m[1]) / 100, 9)
            for clause, _ in instruction_clauses(brief)
            for m in re.finditer(pattern + r"\s*(\d+(?:\.\d+)?)\s*[%％]", clause)
            if not negated_prefix(clause[: m.start()])
        ]
        if len(values) == 1:
            result[key] = values[0]
    return result


def moves(brief: str) -> dict[str, float]:
    """Extract one rectangular motion path, including explicit percentage units."""
    result = {}
    for clause, _ in instruction_clauses(brief):
        for match in PAN.finditer(clause):
            if negated_prefix(clause[: match.start()]):
                continue
            axis = "x" if match[1] == "左" else "y"
            if axis in result:
                return {}  # More than one target. Let the planner bind each separately.
            factor = 100 if match[3] or match[5] else 1
            result[axis] = float(match[2]) / factor
            result["to_" + axis] = float(match[4]) / factor
    return result


TARGETS = {
    "mono": r"黑白|去色",
    "invert": r"反色",
    "freeze": r"定格",
    "reverse": r"倒放",
    "mirror": r"左右镜像|水平翻转",
    "flip": r"上下翻转",
    "speed": r"倍速|慢放|加速",
    "grade": r"提亮|调暗|变暗|调亮|亮度|对比度|饱和度|伽马",
    "audio_gain": r"音量|静音",
    "zoom": r"推近|拉远|缩放",
    "rotate": r"旋转",
    "blur": r"模糊",
    "mosaic": r"马赛克",
    "pip": r"画中画",
}
ANCHORS = {
    "正中间": (0.5, 0.5),
    "正中央": (0.5, 0.5),
    "居中": (0.5, 0.5),
    "左上角": (0.0, 0.0),
    "右上角": (1.0, 0.0),
    "左下角": (0.0, 1.0),
    "右下角": (1.0, 1.0),
}


def _targets(clause: str, ops: list[FrameAction]) -> list[FrameAction]:
    names = [key for key, pattern in TARGETS.items() if re.search(pattern, clause)]
    if len(names) != 1 or "背景" in clause:
        return ops
    return [op for op in ops if op.tool in (names[0], "track_" + names[0])]


def _check_position(clause: str, ops: list[FrameAction]) -> None:
    match = re.search("马赛克|模糊|画中画", clause)
    if (
        not match
        or negated_prefix(clause[: match.start()])
        or re.search("移动|移到|移至|从.+到.+角|取消|清除|背景|跟踪|追踪", clause)
    ):
        return
    boxes = [op for op in ops if isinstance(op, Box)]
    for label, (left, top) in ANCHORS.items():
        if label in clause and not any(
            op.w * op.h < 1
            and abs(op.x - left * (1 - op.w)) < 0.002
            and abs(op.y - top * (1 - op.h)) < 0.002
            for op in boxes
        ):
            raise AgentInputError(
                f"矩形的 x、y 指左上角。{label}对应 x={left:g}*(1-w)，y={top:g}*(1-h)。",
                code="program_box",
            )


def _match_time(op: Window, start: float, end: float, fps: float) -> bool:
    if op.first_frame is not None:
        return op.first_frame == math.ceil(start * fps - 1e-7) + 1 and (
            op.last_frame or op.first_frame
        ) == math.ceil(end * fps - 1e-7)
    return op.start_s == start and op.end_s == end


def check_windows(brief: str, actions: Sequence[Action], fps: float = 30) -> None:
    all_ops = [a for a in actions if isinstance(a, FrameAction)]
    for name, value in requested_targets(brief).items():
        if not any(getattr(a, name, None) == value for a in all_ops):
            raise AgentInputError(
                f"请把成片目标 {name}={value:g} 写入对应的 edit 操作。",
                code="program_feedback",
            )
    tracking = any(
        not negated_prefix(clause[: match.start()])
        for clause, _ in instruction_clauses(brief)
        for match in re.finditer(r"跟踪|追踪|跟随.{0,12}打码|精准分割|精细分割", clause)
        if not re.search("取消|停止|清除", clause)
    )
    if tracking:
        wanted = None
        for pattern, name in [
            ("打码|马赛克", "track_mosaic"),
            ("遮罩|掩膜", "track_matte"),
            ("背景.{0,5}(?:黑白|去色)", "track_pop"),
            ("背景.{0,5}(?:模糊|虚化)|虚化背景", "track_focus"),
            ("模糊", "track_blur"),
        ]:
            if re.search(pattern, brief):
                wanted = name
                break
        if not any(isinstance(a, Tracked) and wanted in (None, a.tool) for a in all_ops):
            raise AgentInputError(
                f"请用 {wanted or 'track_ 系列跟踪工具'}，target 填目标的英文描述。",
                code="program_tracking",
            )
    path = moves(brief)
    if path and not any(
        isinstance(op, Box) and all(getattr(op, k) == v for k, v in path.items()) for op in all_ops
    ):
        values = ", ".join(f"{k}={v:g}" for k, v in path.items())
        raise AgentInputError(f"请保留矩形区域的移动起点和终点，{values}。", code="program_pan")
    for clause, _ in instruction_clauses(brief):
        frame_ops = _targets(clause, all_ops)
        _check_position(clause, frame_ops)
        # Avoid off-by-one-second interpretations in prompts such as “第 1 秒到第 2 秒”.
        if not re.search(r"保留|截取|裁剪|剪掉|删除|移除|标题|字幕|转场|叠化", clause):
            for interval in SECONDS.finditer(clause):
                if negated_prefix(clause[: interval.start()]) or not re.search(
                    FRAME_REQUEST + r"|亮度|提亮|调亮|调暗|变暗|音量|静音", clause, re.I
                ):
                    continue
                start, end = map(float, interval.groups())
                if not any(_match_time(a, start, end, fps) for a in frame_ops):
                    raise AgentInputError(
                        f"指定的镜头内区间必须使用 start_s={start:g}, end_s={end:g}，"
                        "不要将秒数减一。分段音量使用 audio_gain，分段亮度使用 grade。",
                        code="program_time_range",
                    )
        for match in FRAMES.finditer(clause):
            if negated_prefix(clause[: match.start()]) or re.search(
                "截取|保留|删掉|删除|切掉|剪掉|分割", clause
            ):
                continue
            if not re.search(FRAME_REQUEST + r"|亮度|提亮|调暗|变暗|调亮|音量", clause, re.I):
                continue
            i, j = int(match[1]), int(match[2] or match[1])
            if not any(a.first_frame == i and (a.last_frame or i) == j for a in frame_ops):
                raise AgentInputError(
                    f"需使用逐帧工具，first_frame={i}, last_frame={j}。亮度用 grade(gain=倍数)。",
                    code="program_frame_range",
                )
        for pattern, tool in [
            (r"马赛克", "mosaic"),
            (r"背景(?:做|进行|变成|调成|改成)?(?:虚化|模糊)", "background_blur"),
            (r"背景(?:变为|变成|调成|改成)?黑白", "background_gray"),
            (r"画中画", "pip"),
        ]:
            found = re.search(pattern, clause)
            if (
                found
                and not negated_prefix(clause[: found.start()])
                and not re.search("清除|取消|保留原", clause)
            ):
                local = tool == "mosaic" and re.search("局部|区域|左上|右上|左下|右下", clause)
                if not any(
                    (a.tool == tool and (not local or (isinstance(a, Region) and a.w * a.h < 1)))
                    or a.tool
                    == {
                        "mosaic": "track_mosaic",
                        "background_blur": "track_focus",
                        "background_gray": "track_pop",
                    }.get(tool)
                    for a in frame_ops
                ):
                    raise AgentInputError(
                        f"请使用 {tool} 并保留请求的区域。", code="program_region"
                    )
        rate = re.search(r"(\d+(?:\.\d+)?)\s*倍速", clause)
        if (
            rate
            and not negated_prefix(clause[: rate.start()])
            and not any(isinstance(a, Speed) and a.rate == float(rate[1]) for a in all_ops)
        ):
            raise AgentInputError(f"请使用 speed，rate={rate[1]}。", code="program_rate")
