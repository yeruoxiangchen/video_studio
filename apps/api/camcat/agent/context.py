"""Bound planning context while preserving every original source and its measured range."""

from __future__ import annotations

import json
import math
from typing import Any

from camcat.agent.errors import AgentInputError
from camcat.domain.commands import DomainEditCommand
from camcat.domain.project import EditingProjectV2
from camcat.services.providers import QwenChatClient


def material_directory(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """The row number is its one-based lookup reference within this planning call."""
    keys = [
        "source_id",
        "filename",
        "origin",
        "media_type",
        "source_start_us",
        "source_duration_us",
    ]
    entries = [
        [
            *(row.get(k) for k in keys),
            len(row.get("analyzed_windows", [])),
            str(row.get("description") or row.get("role") or "")[:110],
        ]
        for row in rows
    ]
    return {"columns": [*keys, "window_count", "description"], "rows": entries}


def read_material_windows(
    rows: list[dict[str, Any]], *, ref: int, first_window: int
) -> dict[str, Any]:
    if not 1 <= ref <= len(rows):
        raise AgentInputError("素材编号超出了当前工程目录。", code="material_window")
    row = rows[ref - 1]
    windows = row.get("analyzed_windows", [])
    if not 1 <= first_window <= max(1, len(windows)):
        raise AgentInputError("素材没有所请求的分析窗口。", code="material_window")
    return {
        "ref": ref,
        "source_id": row["source_id"],
        "description": str(row.get("description") or "")[:1120],
        **{
            k: row[k]
            for k in (
                "shot",
                "people",
                "actions",
                "environment",
                "role",
                "quality_score",
                "reranker_score",
            )
            if row.get(k) is not None
        },
        "temporal_evidence": row.get("temporal_evidence", [])[:6],
        "first_window": first_window,
        "windows": windows[first_window - 1 : first_window + 3],
    }


def _command_refs(schema: dict[str, Any]) -> dict[str, str]:
    items = schema.get("properties", {}).get("commands", {}).get("items", {})
    return dict(items.get("discriminator", {}).get("mapping", {}))


def command_catalog(schema: dict[str, Any]) -> dict[str, list[str]]:
    catalog = {}
    for name, ref in _command_refs(schema).items():
        definition = schema["$defs"][ref.rsplit("/", 1)[-1]]
        required = definition.get("required", [])
        catalog[name] = [
            field if field in required else "?" + field
            for field in definition.get("properties", {})
            if field != "type"
        ]
    return catalog


def command_details(schema: dict[str, Any], names: list[str]) -> dict[str, Any]:
    refs = _command_refs(schema)
    if not 1 <= len(names) <= 2 or any(name not in refs for name in names):
        raise AgentInputError("命令详情仅支持本轮可用的操作。", code="command_schema")
    commands = {name: {"$ref": refs[name]} for name in names}
    definitions: dict[str, Any] = {}

    def include_refs(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                include_refs(item)
        elif isinstance(value, dict):
            if "$ref" in value:
                key = value["$ref"].rsplit("/", 1)[-1]
                if key not in definitions:
                    definitions[key] = schema["$defs"][key]
                    include_refs(definitions[key])
            for child in value.values():
                include_refs(child)

    include_refs(commands)
    return {"commands": commands, "$defs": definitions}


def plan_with_materials(
    llm: QwenChatClient,
    system: str,
    payload: dict[str, Any],
    schema: dict[str, Any],
    *,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Keep every source in the index; expand measured facts only on a planner tool request."""
    rows = payload["materials"]

    def encode(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    if "contract" not in payload or len(encode(rows)) <= 8_000:
        return llm.json_completion(system=system, user=encode(payload), response_schema=schema)
    stats = usage if usage is not None else {}
    stats.update(mode="material_directory", sources=len(rows))
    for counter in ("window_reads", "returned_windows", "command_reads"):
        stats.setdefault(counter, 0)
    packet = {**payload, "materials": material_directory(rows)}
    request = {
        "type": "object",
        "properties": {
            "read_windows": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "ref": {"type": "integer", "minimum": 1, "maximum": len(rows)},
                        "first_window": {"type": "integer", "minimum": 1},
                    },
                    "required": ["ref", "first_window"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["read_windows"],
        "additionalProperties": False,
    }
    alternatives = [{k: v for k, v in schema.items() if k != "$defs"}, request]
    contract = payload["contract"]
    declaration = contract.get("response_schema", {}) if isinstance(contract, dict) else {}
    catalog = command_catalog(declaration) if getattr(llm, "json_schema_enabled", False) else {}
    if catalog:
        packet["contract"] = {
            **{
                k: v
                for k, v in contract.items()
                if k not in {"response_schema", "allowed_commands"}
            },
            "allowed_command_fields": catalog,
        }
        alternatives.append(
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["read_commands"],
                "properties": {
                    "read_commands": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 2,
                        "items": {"type": "string", "enum": list(catalog)},
                    }
                },
            }
        )
        system += (
            " allowed_command_fields lists each type and its arguments (? means optional). "
            "When nested fields or bounds are unclear, request read_commands with up to two "
            "listed command names for their exact definitions. Use source_start_us and "
            "source_duration_us for video insertions; the server computes timeline duration."
        )
    choice = {
        "$defs": schema.get("$defs", {}),
        "anyOf": alternatives,
    }
    system += (
        " Materials are rows in the stated column order. Row 1 is ref 1. "
        "The directory covers every source. If evidence is insufficient, request "
        "read_windows with up to three ref/first_window pairs (both 1-based); each lookup "
        "returns up to four actual analysis windows. Then output the requested commands. "
        "Always honor full-source coverage and original time ranges."
    )
    evidence: dict[tuple[int, int], dict[str, Any]] = {}
    observed_windows: set[tuple[int, int]] = set()
    definitions: dict[str, Any] = {"commands": {}, "$defs": {}}
    for _ in range(2):
        result = llm.json_completion(system=system, user=encode(packet), response_schema=choice)
        if catalog and "read_commands" in result:
            names = result["read_commands"]
            if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
                raise AgentInputError("请按名称读取命令定义。", code="command_schema")
            detail = command_details(declaration, names)
            stats["command_reads"] += len(set(names) - definitions["commands"].keys())
            for section in definitions:
                definitions[section].update(detail[section])
            packet["command_details"] = definitions
            continue
        if "read_windows" not in result:
            return result
        reads = result["read_windows"]
        if not isinstance(reads, list) or not 1 <= len(reads) <= 3:
            raise AgentInputError("素材查询需要一到三个窗口。", code="material_window")
        for read in reads:
            if (
                not isinstance(read, dict)
                or type(read.get("ref")) is not int
                or type(read.get("first_window")) is not int
            ):
                raise AgentInputError("素材查询需要整数编号和起始窗口。", code="material_window")
            key = (read["ref"], read["first_window"])
            if key not in evidence:
                evidence[key] = read_material_windows(rows, ref=key[0], first_window=key[1])
                uncovered = {(key[0], key[1] + i) for i in range(len(evidence[key]["windows"]))}
                stats["window_reads"] += 1
                stats["returned_windows"] += len(uncovered - observed_windows)
                observed_windows.update(uncovered)
        packet["window_evidence"] = list(evidence.values())
    return llm.json_completion(
        system=system + " Use the available evidence to finish the plan.",
        user=encode(packet),
        response_schema=schema,
    )


def recoverable_prefix(
    proposed: list[DomainEditCommand], applied: list[DomainEditCommand], failure: dict[str, Any]
) -> list[DomainEditCommand]:
    """Only retain client commands that the actual reducer accepted in this exact order."""
    index = failure.get("failed_command_index")
    if not isinstance(index, int) or not proposed or applied[-len(proposed) :] != proposed:
        return []
    cut = index - (len(applied) - len(proposed))
    return proposed[:cut] if 0 < cut < len(proposed) else []


def source_duration_limits(
    project: EditingProjectV2, materials: list[dict[str, Any]]
) -> dict[str, int]:
    limits: dict[str, int] = {}
    for item in materials:
        if item.get("source_duration_us"):
            source_id = str(item["source_id"])
            limits[source_id] = max(
                limits.get(source_id, 0),
                int(item["source_start_us"]) + int(item["source_duration_us"]),
            )
    metadata = {s.source_id: s.metadata for s in project.sources}
    for media in project.metadata.get("source_media", []):
        metadata[str(media["media_id"])] = media
    for source_id, detail in metadata.items():
        duration = detail.get("duration_us")
        seconds = detail.get("duration_seconds")
        if isinstance(duration, int) and duration > 0:
            limits[source_id] = duration
        elif isinstance(seconds, (float, int)) and math.isfinite(seconds) and seconds > 0:
            limits[source_id] = round(seconds * 1_000_000)
    return limits


def planning_snapshot(project: EditingProjectV2) -> dict[str, Any]:
    snapshot = project.model_dump(mode="json", by_alias=True, exclude={"metadata"})
    snapshot["sources"] = [{"source_id": s.source_id, "origin": s.origin} for s in project.sources]
    snapshot["goal"] = project.goal[:600]
    return snapshot


def prompt_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Remove schema annotations, preserving property names and all validation keywords."""

    def compact(value: Any) -> Any:
        if isinstance(value, list):
            return [compact(item) for item in value]
        if not isinstance(value, dict):
            return value
        return {
            key: (
                {name: compact(child) for name, child in item.items()}
                if key in {"properties", "$defs"}
                else compact(item)
            )
            for key, item in value.items()
            if key not in {"title", "description"}
        }

    return dict(compact(schema))


def compact_materials(
    materials: list[dict[str, Any]], project: EditingProjectV2
) -> list[dict[str, Any]]:
    media = {s.source_id: s.metadata for s in project.sources if s.origin == "user_upload"}
    for item in project.metadata.get("source_media", []):
        media[str(item["media_id"])] = item
    grouped: dict[str, list[dict[str, Any]]] = {}
    output: list[dict[str, Any]] = []
    for item in materials:
        if item["origin"] == "user_upload":
            grouped.setdefault(str(item["source_id"]), []).append(item)
        else:
            output.append({**item, "description": str(item.get("description", ""))[:400]})
    # Retain files whose shots were deduplicated: file selection and shot deduplication
    # are different decisions, and a request to reorder every upload needs every file.
    for source_id, detail in media.items():
        if isinstance(detail.get("duration_seconds"), (float, int)):
            grouped.setdefault(source_id, [])
    originals: list[dict[str, Any]] = []
    limits = source_duration_limits(project, materials)
    for source_id, windows in grouped.items():
        detail = media.get(source_id, {})
        if not detail.get("duration_seconds"):
            originals.extend(windows)
            continue
        semantics = detail.get("visual_semantics") or {}
        description = "; ".join(
            str(value)
            for value in (
                semantics.get("description", ""),
                semantics.get("scene", ""),
                semantics.get("composition", ""),
            )
            if value
        )[:1120]
        fallback_description = str(windows[0].get("description", ""))[:400] if windows else ""
        item = {
            "source_id": source_id,
            "origin": "user_upload",
            "media_type": "video",
            "filename": detail.get("filename", ""),
            "source_start_us": 0,
            "source_duration_us": limits[source_id],
            "description": description or fallback_description,
            "quality_score": max(
                (float(w.get("quality_score", 0.5)) for w in windows), default=0.5
            ),
        }
        if detail.get("visual_evidence"):
            item["visual_evidence"] = detail["visual_evidence"]
        if semantics.get("environment"):
            item["environment"] = semantics["environment"]
        shot = {
            key: semantics[key]
            for key in (
                "shot_size",
                "camera_angle",
                "camera_motion",
                "subject_view",
                "subject_motion",
            )
            if semantics.get(key) and semantics[key] != "uncertain"
        }
        if shot:
            item["shot"] = shot
        if semantics.get("temporal_evidence"):
            item["temporal_evidence"] = semantics["temporal_evidence"][:6]
        for key in ("people", "actions"):
            if semantics.get(key):
                item[key] = semantics[key][:6]
        item["analyzed_windows"] = [
            {
                "start_us": w["source_start_us"],
                "duration_us": w["source_duration_us"],
                **({"transcript": str(w["transcript"])[:160]} if w.get("transcript") else {}),
            }
            for w in windows
        ]
        originals.append(item)
    return originals + output
