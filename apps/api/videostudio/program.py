"""Run editing logic in Monty, with an optional per-attempt Shotcut session."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from camcat.agent.errors import AgentInputError
from camcat.domain.shotcut import Action, Move, Plan, Remove, Trim
from camcat.editing.text import mask_quoted_text
from pydantic import ValidationError


def code_request(text: str) -> str | None:
    clean = mask_quoted_text(text).strip()
    prefix = re.match(
        r"^(?:请|请帮我|帮我)?\s*(?:(?:用|使用)?(?:编程剪辑|代码剪辑|Code\s*Agent)"
        r"|(?=(?:用|使用)\s*Remotion\b))\s*[：:]?\s*",
        clean,
        re.I,
    )
    if not prefix or re.match(r"(怎么|如何|是什么|能否)", clean[prefix.end() :]):
        return None
    return text.strip()[prefix.end() :].strip() or None


@dataclass(frozen=True)
class Proposal:
    order: list[int] | None
    edits: list[dict[str, Any]]
    effects: Plan
    clear: bool
    shotcut_calls: list[str] = field(default_factory=list)


type NativeCall = Callable[[str, dict[str, Any]], tuple[dict[str, Any], Action | None]]


def _separate(code: str) -> tuple[str, str | None]:
    """Keep the vectorized kernel out of Monty. It has no access to planning variables."""
    if "effect" not in code or "def" not in code:
        return code, None
    lines = code.splitlines()
    effect = None
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and node.name == "effect":
            if effect or node.decorator_list:
                raise ValueError("只能定义一个不带装饰器的 effect(frame, t)。")
            effect = ast.get_source_segment(code, node)
            for i in range(node.lineno - 1, node.end_lineno or node.lineno):
                lines[i] = ""
    return "\n".join(lines), effect


def execute(code: str, shots: list[dict[str, Any]], native: NativeCall | None = None) -> Proposal:
    """Execute once on detached facts with a fresh child interpreter and bounded callbacks."""
    from pydantic_monty import Monty, MontyError

    order: list[int] | None = None
    edits: list[dict[str, Any]] = []
    filters: list[dict[str, Any]] = []
    clear = False
    invalid: list[str] = []
    calls: list[str] = []

    def reject(reason: str) -> None:
        invalid.append(reason)
        raise ValueError(reason)

    def arrange(numbers: list[int]) -> None:
        nonlocal order
        if (
            calls
            or edits
            or filters
            or order is not None
            or type(numbers) is not list
            or not numbers
            or len(numbers) > len(shots)
            or any(type(i) is not int or not 1 <= i <= len(shots) for i in numbers)
            or len(set(numbers)) != len(numbers)
        ):
            reject("arrange needs distinct one-based shot numbers once before edit.")
        order = numbers

    def clear_effects() -> None:
        nonlocal clear
        clear = True

    def edit(tool: str, **kwargs: Any) -> None:
        if (
            type(tool) is not str
            or "base_version" in kwargs
            or "code" in kwargs
            or any(
                type(v) not in (str, int, float) or (isinstance(v, str) and len(v) > 500)
                for v in kwargs.values()
            )
        ):
            reject("Use only named scalar parameters, without base_version.")
        # A scoped native gain has an exact frame equivalent. Keep the native
        # producer filter for whole-clip edits so it stays adjustable in Shotcut.
        if kwargs.keys() & {"start_s", "end_s", "first_frame", "last_frame"}:
            tool = {"volume": "audio_gain", "brightness": "grade"}.get(tool, tool)
        if tool in {"audio_gain", "grade"} and "level" in kwargs:
            key = "db" if tool == "audio_gain" else "gain"
            if key in kwargs:
                reject(f"Choose either level or {key}, never both.")
            kwargs[key] = kwargs.pop("level")
        if tool == "python_fx":
            if not kernel:
                reject("请先定义 def effect(frame, t): 再调用 edit('python_fx',shot=1)。")
            kwargs["code"] = kernel
        action = {"tool": tool, **kwargs}
        if tool in {
            "cut_clip",
            "remove_segment",
            "add_subtitle",
            "add_transition",
            "rewrite_caption",
            "replace_clip",
        }:
            if len(edits) >= 8 or filters:
                reject("Use up to 8 timeline edits before effects.")
            edits.append(action)
        else:
            if len(filters) >= 32:
                reject("Too many effects.")
            filters.append(action)

    def shotcut(tool: str, **args: Any) -> dict[str, Any]:
        nonlocal order
        if not native or type(tool) is not str or len(calls) >= 64:
            reject("当前没有可用的 Shotcut 会话，或调用次数过多。")
        if order is not None and not calls or any(e["tool"] != "cut_clip" for e in edits):
            reject("请先调用 Shotcut，原生移动镜头使用 move_clip。")
        if tool in {"move_clip", "remove_clip", "trim_clip"} and (edits or filters):
            reject("请先调整顺序，再裁剪一次，最后添加效果。")
        assert native is not None
        try:
            response, action = native(tool, args)
        except (TypeError, ValueError, TimeoutError, KeyError, OverflowError) as exc:
            reject(f"Shotcut {tool[:40]}: {str(exc)[:175]}")
            raise
        calls.append(tool)
        if isinstance(action, (Move, Remove)):
            order = order or list(range(1, len(shots) + 1))
            item = order.pop(action.shot - 1)
            if isinstance(action, Move):
                order.insert(action.position - 1, item)
        elif isinstance(action, Trim):
            edit("cut_clip", shot=action.shot, start_s=action.start_s, end_s=action.end_s)
        elif action:
            edit(**action.model_dump(exclude_none=True))
        return response

    if not code.strip() or len(code) > 8192:
        raise AgentInputError("剪辑程序为空或超过 8192 字符。", code="program_size")
    try:
        script, kernel = _separate(code)
        with (
            Monty(max_processes=1, request_timeout=5) as pool,
            pool.checkout(
                limits={
                    "max_memory": 16 * 1024 * 1024,
                    "max_feed_duration_secs": 0.8,
                    "max_turn_duration_secs": 0.5,
                    "max_suspensions": 64,
                    "max_recursion_depth": 48,
                    "max_total_sleep_secs": 0,
                },
            ) as vm,
        ):
            vm.feed_run(
                script + "\nNone",
                inputs={"shots": shots},
                external_lookup={
                    "edit": edit,
                    "arrange": arrange,
                    "clear_effects": clear_effects,
                    "shotcut": shotcut,
                },
                print_callback=lambda *_: None,
            )
        if invalid:
            raise ValueError(invalid[0])
        if kernel and not any(f["tool"] == "python_fx" for f in filters):
            raise ValueError("定义 effect 后必须调用 edit('python_fx',shot=1)。")
        return Proposal(
            order, edits, Plan.model_validate({"actions": filters}, strict=True), clear, calls
        )
    except ValidationError as exc:
        first = exc.errors(include_input=False)[0]
        field = ".".join(map(str, first["loc"]))[:90]
        raise AgentInputError(
            f"请核对效果名称、参数和顺序。{field} {first['msg'][:140]}",
            code="program_effect",
        ) from exc
    except (
        MontyError,
        ValueError,
        TypeError,
        OverflowError,
        TimeoutError,
        SyntaxError,
        RecursionError,
    ) as exc:
        message = invalid[0] if invalid else str(exc).splitlines()[-1][:180] if str(exc) else ""
        raise AgentInputError(f"剪辑程序执行失败。{message}", code="program_error") from exc
