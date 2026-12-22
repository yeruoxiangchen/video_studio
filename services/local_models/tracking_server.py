"""Run with python -m services.local_models.tracking_server on the model host."""

import argparse
import asyncio
import json
import os
import threading
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch
import uvicorn
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .video_masks import Selection, VideoMasks


def create_app(models: VideoMasks) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None)
    lock = asyncio.Lock()

    @app.get("/health")
    async def health():
        return {"device": models.device, "ready": True, "busy": lock.locked()}

    @app.post("/v1/mask")
    async def mask(request: Request, video: UploadFile, selection: str = Form()):
        try:
            spec = Selection.model_validate_json(selection)
        except ValueError as exc:
            raise HTTPException(422, "Invalid target selection") from exc
        if not video.size or video.size > 512 * 1024**2:
            raise HTTPException(413, "Invalid video size")
        work = TemporaryDirectory(prefix="vs-masks-")
        src = Path(work.name) / "input.mp4"
        dest = Path(work.name) / "mask.mkv"
        try:
            with src.open("xb") as f:
                while data := await video.read(1024**2):
                    f.write(data)
            async with lock:
                cancelled = threading.Event()
                if await request.is_disconnected():
                    raise HTTPException(499, "Cancelled")
                job = asyncio.create_task(
                    asyncio.to_thread(models.run, src, dest, spec, cancelled.is_set)
                )
                try:
                    while not job.done():
                        await asyncio.wait({job}, timeout=0.5)
                        if await request.is_disconnected():
                            cancelled.set()
                    receipt = job.result()
                except InterruptedError as exc:
                    raise HTTPException(499, "Cancelled") from exc
                except ValueError as exc:
                    raise HTTPException(422, str(exc)[:150]) from exc
                finally:
                    cancelled.set()
                    with suppress(Exception):
                        await job
            return FileResponse(
                dest,
                media_type="video/x-matroska",
                headers={"X-VideoStudio-Mask": json.dumps(receipt, separators=(",", ":"))},
                background=BackgroundTask(work.cleanup),
            )
        except BaseException:
            work.cleanup()
            raise

    return app


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--models", type=Path, default=os.getenv("VIDEOSTUDIO_TRACK_MODELS"))
    args.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args.add_argument("--port", type=int, default=18974)
    flags = args.parse_args()
    if not flags.models:
        args.error("Set --models to the prepared tracking model directory.")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    models = VideoMasks(flags.models, flags.device)
    uvicorn.run(create_app(models), host="127.0.0.1", port=flags.port, access_log=False)


if __name__ == "__main__":
    main()
