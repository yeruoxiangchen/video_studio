"""Run a model's Python in Monty. Tools collect proposals, never side effects."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from camcat.agent.errors import AgentInputError
from camcat.domain.shotcut import Plan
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


def execute(code: str, shots: list[dict[str, Any]]) -> Proposal:
    """Execute once on detached facts with a fresh child interpreter and bounded callbacks."""
    from pydantic_monty import Monty, MontyError

    order: list[int] | None = None
    edits: list[dict[str, Any]] = []
    filters: list[dict[str, Any]] = []
    clear = False
    invalid: list[str] = []

    def reject(reason: str) -> None:
        invalid.append(reason)
        raise ValueError(reason)

    def arrange(numbers: list[int]) -> None:
        nonlocal order
        if (
            edits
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

    if not code.strip() or len(code) > 8192:
        raise AgentInputError("剪辑程序为空或超过 8192 字符。", code="program_size")
    try:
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
                code + "\nNone",
                inputs={"shots": shots},
                external_lookup={"edit": edit, "arrange": arrange, "clear_effects": clear_effects},
                print_callback=lambda *_: None,
            )
        if invalid:
            raise ValueError(invalid[0])
        return Proposal(order, edits, Plan.model_validate({"actions": filters}, strict=True), clear)
    except ValidationError as exc:
        first = exc.errors(include_input=False)[0]
        field = ".".join(map(str, first["loc"]))[:90]
        raise AgentInputError(
            f"请核对效果名称、参数和顺序。{field} {first['msg'][:140]}",
            code="program_effect",
        ) from exc
    except (MontyError, ValueError, TypeError, OverflowError, TimeoutError) as exc:
        message = invalid[0] if invalid else str(exc).splitlines()[-1][:180] if str(exc) else ""
        raise AgentInputError(f"剪辑程序执行失败。{message}", code="program_error") from exc
