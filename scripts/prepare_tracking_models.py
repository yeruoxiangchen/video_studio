"""Prepare pinned Grounding DINO, SigLIP, SAM 2 and DINOv2 bundles outside the repository."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "infra/tracking-models.lock.json"


def verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Model checksum mismatch: {path.name}. Existing file preserved.")


def prepare(directory: Path) -> Path:
    for name, info in json.loads(LOCK.read_text()).items():
        folder = directory / name
        folder.mkdir(parents=True, exist_ok=True)
        prefix = f"https://huggingface.co/{info['id']}/resolve/{info['revision']}"
        for filename, digest in info["files"].items():
            path = folder / filename
            if path.exists():
                verify(path, digest)
                continue
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp) / filename
                with (
                    urllib.request.urlopen(f"{prefix}/{filename}", timeout=180) as remote,
                    stage.open("xb") as dest,
                ):
                    shutil.copyfileobj(remote, dest, 1024**2)
                verify(stage, digest)
                os.link(stage, path)
    return directory.resolve()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    print(prepare(cli.parse_args().directory))
