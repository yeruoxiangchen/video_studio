"""Isolated Linux child. stdin carries a job, another pipe supplies BGR, stdout emits BGR."""

import builtins
import ctypes
import errno
import json
import os
import resource
import sys
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np


def restrict() -> None:
    """No file opens, network, process creation, exec, ptrace or new descriptors."""
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 91))
    resource.setrlimit(resource.RLIMIT_AS, (1536 << 20,) * 2)
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    try:
        for name in [
            "read",
            "write",
            "close",
            "exit",
            "exit_group",
            "brk",
            "mmap",
            "munmap",
            "mremap",
            "mprotect",
            "madvise",
            "futex",
            "clock_gettime",
            "getpid",
            "gettid",
            "sched_yield",
            "rt_sigaction",
            "rt_sigprocmask",
            "rt_sigreturn",
            "sigaltstack",
            "getrandom",
        ]:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or lib.seccomp_rule_add(ctx, 0x7FFF0000, number, 0):
                raise RuntimeError("seccomp_rule_add failed")
        if lib.seccomp_load(ctx):
            raise RuntimeError("seccomp_load failed")
    finally:
        lib.seccomp_release(ctx)


def process(source: BinaryIO, job: dict[str, Any]) -> None:
    # -I ignores PYTHONPATH. Only load the trusted, stdlib-only AST policy by local path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "camcat/domain"))
    from pixel_code import BUILTINS, parse_effect

    restrict()
    env = {name: getattr(builtins, name) for name in BUILTINS}
    effects = []
    for first, stop, code in job["effects"]:
        parse_effect(code)
        namespace: dict[str, Any] = {"np": np, "cv2": cv2, "__builtins__": env}
        exec(compile(code, "<effect>", "exec", dont_inherit=True), namespace)
        effects.append((first, stop, namespace["effect"]))
    shape = (job["height"], job["width"], 3)
    changed = [False] * len(effects)
    moments = [[0.0, 0.0, 0.0] for _ in effects]
    widths: list[list[tuple[int, float]]] = [[] for _ in effects]
    size = shape[0] * shape[1] * 3
    for i in range(job["count"]):
        raw = source.read(size)
        if len(raw) != size:
            raise ValueError("incomplete BGR frame")
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        for k, (first, stop, effect) in enumerate(effects):
            if first <= i < stop:
                result = effect(frame.copy(), i / job["fps"])
                if (
                    type(result) is not np.ndarray
                    or result.shape != shape
                    or result.dtype.kind not in "buif"
                    or (result.dtype.kind == "f" and not np.isfinite(result).all())
                ):
                    raise ValueError(
                        "effect must return a finite BGR array with the original H,W,3"
                    )
                output = (
                    result if result.dtype == np.uint8 else np.clip(result, 0, 255).astype(np.uint8)
                )
                changed[k] = changed[k] or not np.array_equal(frame, output)
                if i == stop - 1 or (i - first) % max(1, (stop - first) // 8) == 0:
                    # Isolate the kernel's footprint before downstream grading, scaling and codecs.
                    delta = cv2.absdiff(frame, np.ascontiguousarray(output))
                    mask = cv2.bitwise_not(cv2.inRange(delta, (0, 0, 0), (4, 4, 4)))
                    m = cv2.moments(mask, binaryImage=True)
                    width = cv2.boundingRect(mask)[2]
                    widths[k].append((i, width / shape[1]))
                    moments[k][0] += m["m00"]
                    moments[k][1] += m["m10"] / shape[1]
                    moments[k][2] += m["m01"] / shape[0]
                frame = output
        sys.stdout.buffer.write(np.ascontiguousarray(frame).tobytes())
    sys.stdout.buffer.flush()
    if not all(changed):
        raise ValueError("effect changed no pixels in the requested interval")
    centers = []
    for (n, x, y), extent in zip(moments, widths, strict=True):
        if not n:
            continue
        center = dict(x=round(x / n, 4), y=round(y / n, 4))
        interior = [point for point in extent if 0 < point[1] < 1]
        # Exclude saturation when fitting a ramp. A full-width static bar has rate zero.
        usable = interior if len(interior) >= 3 else extent
        if len(usable) >= 3:
            left, start_width = usable[0]
            right, end_width = usable[-1]
            center["width_rate"] = round((end_width - start_width) * job["fps"] / (right - left), 4)
        centers.append(center)
    print("centers=" + json.dumps(centers), file=sys.stderr)


if __name__ == "__main__":
    try:
        with os.fdopen(int(sys.argv[1]), "rb") as source:
            process(source, json.load(sys.stdin))
    except BaseException as exc:
        print(f"{type(exc).__name__}: {str(exc)[:350]}", file=sys.stderr)
        sys.exit(1)
