"""Fetch and verify the Apache-2.0 PP-HumanSeg model from OpenCV Zoo."""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

MODEL = "human_segmentation_pphumanseg_2023mar.onnx"
URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/human_segmentation_pphumanseg/"
    + MODEL
)
SHA256 = "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24"


def verify(path: Path) -> None:
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected PP-HumanSeg checksum. Existing files have been preserved.")


def prepare(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory.resolve() / MODEL
    if target.exists():
        verify(target)
        return target
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        model = Path(scratch) / MODEL
        with urllib.request.urlopen(URL, timeout=100) as response, model.open("xb") as dest:
            shutil.copyfileobj(response, dest)
        verify(model)
        os.link(model, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(prepare(parser.parse_args().directory))
