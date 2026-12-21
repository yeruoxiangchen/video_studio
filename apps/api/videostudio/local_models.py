"""Keys for the two explicitly enabled loopback services."""

from __future__ import annotations

import os
from pathlib import Path

from camcat.resolve.context import ResolveError
from dotenv import dotenv_values


def local_key(variable: str) -> str:
    data = Path(os.getenv("CAMCAT_STUDIO_DATA", "/data/zjr/camcat_studio"))
    key = (
        os.getenv(variable)
        or os.getenv("CAMCAT_LOCAL_MODELS_API_KEY")
        or dotenv_values(data / "config/local-models.env", interpolate=False).get(
            "CAMCAT_LOCAL_MODELS_API_KEY"
        )
    )
    if not key:
        raise ResolveError("model_key_missing", f"请配置本机模型的 {variable}。")
    return key
