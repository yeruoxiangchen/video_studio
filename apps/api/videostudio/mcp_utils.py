"""Shared stdio tool boundaries and bounded local JPEG extraction."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from camcat.resolve.context import ResolveError
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import ValidationError

READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)


@contextmanager
def tool_errors() -> Iterator[None]:
    # Keep local paths, signed URLs and raw process errors out of the model context.
    try:
        yield
    except ResolveError as exc:
        raise ToolError(exc.code) from None
    except (OSError, subprocess.SubprocessError, ValidationError, ValueError, OverflowError):
        raise ToolError("local_operation_failed") from None


def jpeg(file: Path, seek_us: int) -> bytes:
    picture = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-ss",
            f"{seek_us / 1e6:.6f}",
            "-i",
            str(file),
            "-an",
            "-frames:v",
            "1",
            "-vf",
            "scale=512:512:force_original_aspect_ratio=decrease",
            "-map_metadata",
            "-1",
            "-c:v",
            "mjpeg",
            "-threads:v",
            "1",
            "-f",
            "image2pipe",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    if not picture.stdout:
        raise ToolError("empty_shot")
    return picture.stdout
