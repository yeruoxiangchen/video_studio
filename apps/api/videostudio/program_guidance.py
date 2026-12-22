"""Compile fully specified literals only. The normal writer handles open-ended edits."""

import ast
import re
from pathlib import Path

import cv2
from camcat.agent.errors import AgentInputError
from camcat.editing.text import instruction_clauses, mask_quoted_text, negated_prefix

from videostudio.frame_intent import FRAMES, SECONDS, TARGETS

_LOOK = ("mono", "mirror", "flip", "invert", "freeze", "reverse")
_PRESERVE = re.compile(
    r"(?:保持|保留)?(?:原来[的]?|原|其余|其他|所有|和|的|竖屏|画面|帧|部分|声音|声|样|不变|保持|保留|顺序)+"
    r"|按第\s*1\s*帧开始(?:计数|编号)|直接硬切|导出(?:视频|成片)|不(?:加|做|要)转场"
    r"|(?:[一二三四五六七八九\d]+个)?镜头都完整使用"
)
_VOLUME = re.compile(r"(?:音量|原声)(降低|调低|提高|调高)(\d+(?:\.\d+)?)(?:分贝|dB)", re.I)


def _clauses(brief: str) -> list[str]:
    if mask_quoted_text(brief) != brief:
        return []
    result = []
    for clause, corrected in instruction_clauses(brief):
        if corrected:
            return []
        if not _PRESERVE.fullmatch(clause):
            result.append(re.sub(r"\s+", "", clause))
    return result


def scoped_program(brief: str) -> str | None:
    """A single shot with one time interval and one effect per clause, or fall through."""
    lines = []
    for clause in _clauses(brief):
        body = re.sub(r"^(?:另外|画面)?(?:只|仅)?(?:从|在|把|将)?", "", clause)
        if frame := FRAMES.match(body):
            bounds = f"first_frame={int(frame[1])},last_frame={int(frame[2] or frame[1])}"
            rest = body[frame.end() :]
        elif interval := SECONDS.match(body.removeprefix("第")):
            bounds = f"start_s={float(interval[1])},end_s={float(interval[2])}"
            rest = body.removeprefix("第")[interval.end() :]
        else:
            return None
        rest = re.sub(r"^内?(?:将|把|做|变成|变为|改成|改为)?", "", rest)
        if sound := _VOLUME.fullmatch(rest):
            sign = -1 if sound[1] in ("降低", "调低") else 1
            tool = "audio_gain"
            bounds += f",db={sign * float(sound[2])}"
        else:
            name = next((t for t in _LOOK if re.fullmatch(TARGETS[t], rest)), None)
            if not name:
                return None
            tool = name
        lines.append(f"edit('{tool}',shot=1,{bounds})")
    return "\n".join(lines) or None


def _position(label: str, count: int) -> int:
    if label.startswith("最后"):
        return count
    if label.startswith("最前"):
        return 1
    n = label.strip("第个")
    return int(n) if n.isdigit() else "零一二三四五六七八九十".index(n)


def move_program(brief: str, count: int) -> str | None:
    """Bind the requested post-move effect to a position instead of a stale producer ID."""
    clauses = _clauses(brief)
    if len(clauses) != 2:
        return None
    slot = r"(最后一?个?|最前面?|第(?:[一二三四五六七八九十]|\d{1,2})个?)"
    move = re.fullmatch(
        rf"(?:用|调用)?ShotcutMCP(?:把|将){slot}镜头移(?:至|到){slot}(?:位置)?", clauses[0], re.I
    )
    look = re.fullmatch(rf"只?(?:把|对)?调整后排?{slot}(?:的)?镜头(?:做)?(.+)", clauses[1])
    if not move or not look:
        return None
    src, dst, target = (_position(s, count) for s in (move[1], move[2], look[1]))
    tool = next((t for t in _LOOK if re.fullmatch(TARGETS[t], look[2])), None)
    if not tool or src == dst or min(src, dst, target) < 1 or max(src, dst, target) > count:
        return None
    return (
        "clips = shotcut('get_timeline')['clips']\n"
        f"shotcut('move_clip',producer_id=clips[{src - 1}]['producer_id'],to_position={dst})\n"
        "clips = shotcut('get_timeline')['clips']\n"
        f"edit('{tool}',shot={target})"
    )


def black_cut(brief: str, path: Path, start: float, duration: float) -> tuple[float, float] | None:
    """Locate a single internal fault on the source clock. Refuse uncertain ripple deletes."""
    clauses = _clauses(brief)
    text = "".join(clauses)
    if (
        not re.search("纯黑|黑场", text)
        or not re.search("故障|异常", text)
        or not re.search("剪掉|删除|去掉|切掉|移除", text)
        or negated_prefix(text)
        or not re.fullmatch(
            r"(?:原片|视频|中间|中|有|一处|连续|的|纯黑|画面|黑场|故障|异常|自动|定位|找到|它|并|把"
            r"|这段|剪掉|删除|去掉|切掉|移除|不加额外效果)+",
            text,
        )
        or re.search("秒|帧|字幕|保留黑|转场|淡|开头|结尾|片头|片尾|不剪|不删|不去", text)
    ):
        return None
    problem = AgentInputError(
        "未能在短镜头内唯一定位连续的内部黑场故障，请指定要删除的起止秒数。",
        code="program_black_run",
    )
    if duration > 90:
        raise problem
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 1 <= fps <= 120 or not cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000):
            raise problem
        count = round(fps * duration)
        runs = []
        first = None
        for i in range(count + 1):
            dark = False
            if i < count:
                ok, picture = cap.read()
                if (
                    not ok
                    or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - (start + i / fps) * 1000) > 510 / fps
                ):
                    raise problem
                small = cv2.resize(picture, (96, 54), interpolation=cv2.INTER_AREA)
                dark = (cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) < 12).mean() > 0.985
            if dark and first is None:
                first = i
            if not dark and first is not None:
                if i - first >= 0.18 * fps:
                    runs.append((first, i))
                first = None
        if len(runs) != 1 or runs[0][0] == 0 or runs[0][1] == count:
            raise problem
        return round(runs[0][0] / fps, 6), round(runs[0][1] / fps, 6)
    finally:
        cap.release()


def band_program(brief: str) -> str | None:
    """Generate dimension-preserving NumPy slices for full-height, disjoint edge bands."""
    clauses = _clauses(brief)
    if not clauses or not re.fullmatch("自定义(?:逐帧)?(?:特效|效果|滤镜)", clauses[0]):
        return None
    tools = {
        "mono": "cv2.cvtColor(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)",
        "invert": "cv2.bitwise_not(roi)",
        "mirror": "roi[:,::-1]",
        "flip": "roi[::-1]",
    }
    lines = ["def effect(frame, t):", "    h, w = frame.shape[:2]", "    out = frame.copy()"]
    used: dict[str, float] = {}
    for clause in clauses[1:]:
        if re.fullmatch("全程生效|中间(?:一半)?保持原样", clause):
            continue
        part = re.fullmatch(
            r"(?:画面)?([左右])[侧边](一半|[二三四五六七八九十]分之一|\d{1,2}[%％])"
            r"(?:宽度)?(?:变成|变|改为|做)?(.+)",
            clause,
        )
        if not part or part[1] in used:
            return None
        name = next((t for t in tools if re.fullmatch(TARGETS[t], part[3])), None)
        if not name:
            return None
        size = part[2]
        width = (
            int(size[:-1]) / 100
            if size[-1] in "%％"
            else 0.5
            if size == "一半"
            else 1 / "零一二三四五六七八九十".index(size[0])
        )
        used[part[1]] = width
        if width <= 0 or sum(used.values()) > 1:
            return None
        left, right = (0.0, width) if part[1] == "左" else (1 - width, 1.0)
        region = f"[:,int(w*{left}):int(w*{right})]"
        lines.extend([f"    roi = frame{region}", f"    out{region} = {tools[name]}"])
    if not used or ("中间一半" in brief and set(used.values()) != {0.25}):
        return None
    return "\n".join([*lines, "    return out", "edit('python_fx',shot=1)"])


def subject_tool(brief: str) -> str | None:
    clauses = _clauses(brief)
    if not clauses or negated_prefix(brief):
        return None
    target = r"[\u4e00-\u9fff]{0,16}(?:工人|顾客|行人|运动员|路人|男子|女子|男生|女生|儿童)"
    if (
        len(clauses) == 2
        and re.fullmatch(target + "保留原色", clauses[0])
        and re.fullmatch("背景(?:变成|变为|变)?黑白", clauses[1])
    ):
        return "track_pop"
    if clauses[1:] in ([], ["保留其他人和背景"]) and re.fullmatch(
        r"只?给" + target + "(?:加马赛克|打码)", clauses[0]
    ):
        return "track_mosaic"
    return None


def protect_swaps(source: str) -> str:
    """Snapshot NumPy views in a newly written tuple swap before either output is mutated."""
    if "def effect" not in source:
        return source
    try:
        program = ast.parse(source)
    except (SyntaxError, RecursionError):
        return source  # Let the normal parser report the original error.
    points: list[tuple[int, int]] = []
    for fn in program.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name != "effect":
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            lhs, rhs = node.targets[0], node.value
            if not isinstance(lhs, ast.Tuple) or not isinstance(rhs, ast.Tuple):
                continue
            if (
                len(lhs.elts) != 2
                or len(rhs.elts) != 2
                or not all(
                    isinstance(v, ast.Subscript)
                    and isinstance(v.value, ast.Name)
                    and any(isinstance(i, ast.Slice) for i in ast.walk(v.slice))
                    for v in [*lhs.elts, *rhs.elts]
                )
            ):
                continue
            if [ast.unparse(v) for v in lhs.elts] != [ast.unparse(v) for v in reversed(rhs.elts)]:
                continue
            for v in rhs.elts:
                if v.end_lineno and v.end_col_offset:
                    points.append((v.end_lineno - 1, v.end_col_offset))
    if not points:
        return source
    # Python reports UTF-8 byte offsets. Keep comments, indentation, and the exact
    # code stored in the revision in sync with what the isolated worker executes.
    lines = source.encode().splitlines(keepends=True)
    for row, col in sorted(points, reverse=True):
        lines[row] = lines[row][:col] + b".copy()" + lines[row][col:]
    return b"".join(lines).decode()
