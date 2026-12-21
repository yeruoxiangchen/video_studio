"""Recover likely adjacent cuts from the audible ends of uploaded clips."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from camcat.agent.visual_edit import primary_segments
from camcat.domain.project import EditingProjectV2
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.signal import correlate, welch

from videostudio.preview import Previews

type Samples = NDArray[np.float64]


@dataclass(frozen=True)
class Edge:
    delta: Samples
    spectrum: Samples
    level: float
    samples: Samples


def edge(audio: Samples) -> Edge:
    """Audio points into the clip from the cut. Ignore the first 2.5 ms of encoder ringing."""
    samples = audio[:2048]
    delta = np.diff(samples)
    power = np.convolve(delta**2, np.ones(128) / 128, mode="same")
    shape = np.abs(np.fft.rfft(samples[:1024] * np.hanning(1024)))[1:]
    return Edge(
        (delta / np.maximum(np.sqrt(power), 2e-5))[40:1640],
        np.sqrt(shape / max(float(shape.sum()), 1e-8)),
        float(samples[:1024].std()),
        audio,
    )


def affinity(end: Edge, start: Edge) -> float:
    """Allow short overlaps at a cut. Downweight isolated peaks and changes in timbre."""
    if min(end.level, start.level) < 1e-4:
        return 0
    # Reverse both time and derivative sign on the outgoing audio.
    x, y = -end.delta, start.delta
    length = np.arange(len(x), 0, -1)
    product = np.cumsum(x**2)[::-1] * np.cumsum(y**2)[::-1]
    corr = correlate(x[::-1], y)[len(x) - 1 :] / np.sqrt(np.maximum(product, 1e-18))
    peak = float(np.max(corr * np.sqrt(np.minimum(1, length / 300))))
    timbre = float(end.spectrum @ start.spectrum)
    return peak * timbre * math.exp(-0.18 * abs(math.log(end.level / start.level)))


def chains(scores: Samples, *, full: bool) -> list[list[int]]:
    """Allow unmatched ends, abstain on near ties and discard cycles such as looped music."""
    n = len(scores)
    threshold = 0.25 if full else 0.4
    matrix = np.column_stack([scores, np.full((n, n), threshold - 0.06)])
    np.fill_diagonal(matrix, -1)
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    best = matrix[rows, cols].sum()
    following: dict[int, int] = {}
    for i, j in zip(rows, cols, strict=True):
        if j >= n or scores[i, j] < threshold:
            continue
        alternate = matrix.copy()
        alternate[i, j] = -1
        alt = linear_sum_assignment(alternate, maximize=True)
        # Measure ambiguous alternatives globally, allowing another clip to take this place.
        if best - alternate[alt].sum() >= 0.05:
            following[int(i) + 1] = int(j) + 1
    result = []
    for first in sorted(following.keys() - set(following.values())):
        chain = [first]
        while chain[-1] in following:
            chain.append(following[chain[-1]])
        result.append(chain)
    return result


def audio_chains(edges: dict[int, tuple[Edge, Edge]], *, full: bool) -> list[list[int]]:
    if len(edges) < 2:
        return []
    ids = sorted(edges)
    scores = np.array(
        [[affinity(edges[i][1], edges[j][0]) if i != j else 0.0 for j in ids] for i in ids]
    )
    return [[ids[i - 1] for i in chain] for chain in chains(scores, full=full)]


def continuous_order(cost: Samples) -> list[int]:
    """Find an open path through all blocks with SciPy's bounded integer optimizer."""
    n = len(cost)
    if not 2 <= n <= 12 or not np.isfinite(cost).all():
        return []
    if np.ptp(cost[~np.eye(n, dtype=bool)]) < 1e-6:
        return []
    # Each selected arc i -> j consumes one input and output. n-1 such arcs and
    # strictly increasing ranks on every arc exclude disconnected cycles.
    arcs = np.eye(n * n + n)
    rank = arcs[n * n :]
    join = arcs[: n * n].reshape(n, n, -1)
    delta = (rank[:, None, :] - rank[None, :, :] + n * join).reshape(n * n, -1)
    result = milp(
        c=np.r_[cost.ravel(), np.zeros(n)],
        integrality=np.r_[np.ones(n * n), np.zeros(n)],
        bounds=Bounds(0, np.r_[(1 - np.eye(n)).ravel(), np.full(n, n - 1)]),
        constraints=[
            LinearConstraint(join.sum(axis=(0, 1)), n - 1, n - 1),
            LinearConstraint(join.sum(axis=0), 0, 1),
            LinearConstraint(join.sum(axis=1), 0, 1),
            LinearConstraint(delta, -np.inf, n - 1),
        ],
        options={"time_limit": 1.0},
    )
    if not result.success:
        return []
    return [int(i) for i in np.argsort(result.x[-n:])]


def _bands(edge: Edge) -> Samples:
    """Log-band power at several time scales distinguishes similar musical transitions."""
    bands = np.geomspace(4, 448, 24).astype(int)
    levels = []
    for count in (400, 960, 1920, 4000, 8000):
        audio = edge.samples[20 : count + 20]
        size = min(1024, len(audio))
        _, power = welch(audio, fs=16000, nperseg=size, nfft=1024, noverlap=size * 3 // 4)
        levels.append([band.sum() for band in np.split(power, bands)])
    return 10 * np.log10(np.maximum(np.array(levels), 1e-12))


def reconstruct_sound(
    blocks: list[tuple[str, ...]], edges: dict[int, tuple[Edge, Edge]]
) -> list[int]:
    """Suggest one first cut only when enough original joins were independently identified."""
    ids = {int(k) for group in blocks for k in group}
    if edges.keys() != ids or not 3 <= len(blocks) <= 2 * len(ids) / 3:
        return []
    if any(max(a.level, b.level) < 1e-4 for a, b in edges.values()):
        return []
    starts = [edges[int(b[0])][0] for b in blocks]
    ends = [edges[int(b[-1])][1] for b in blocks]
    left, right = np.stack(list(map(_bands, ends))), np.stack(list(map(_bands, starts)))
    gap = np.abs(left[:, None] - right[None, :]).mean(axis=(2, 3))
    # Give a strong 0.5 waveform match roughly the weight of a 6 dB level difference.
    matches = np.array([[affinity(a, b) for b in starts] for a in ends])
    order = continuous_order(gap - 12 * matches)
    return [int(k) for i in order for k in blocks[i]]


def _read(path: Path, start: float, seconds: float) -> Samples:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(start),
        "-threads",
        "1",
        "-i",
        str(path),
        "-t",
        str(seconds),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ]
    samples = subprocess.run(cmd, capture_output=True, timeout=30, check=True).stdout
    return np.frombuffer(samples, dtype="<f4").astype(np.float64)


def read_edges(project: EditingProjectV2, previews: Previews) -> dict[int, tuple[Edge, Edge]]:
    clips = primary_segments(project)
    if len(clips) > 16:
        return {}
    sources = {s.source_id: s for s in project.sources}
    edges = {}
    for index, clip in enumerate(clips, 1):
        ref = sources[clip.source_id]
        if not ref.metadata.get("has_audio") or clip.source_duration_us < 400_000:
            continue
        path = previews.source(ref).local_path
        start = clip.source_start_us / 1e6
        end = start + clip.source_duration_us / 1e6
        # Read the actual sound to EOF for intact originals. Video and audio can end on
        # different packet boundaries. Never look past an intentional trim.
        whole = end + 0.001 >= float(ref.metadata.get("duration_seconds") or math.inf)
        try:
            span = min(0.55, end - start)
            head = _read(path, start, span)
            tail = _read(path, end - span, span + 0.15 if whole else span)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
        if (
            min(len(head), len(tail)) >= 2048
            and np.isfinite(head).all()
            and np.isfinite(tail).all()
        ):
            edges[index] = edge(head), edge(tail[::-1])
    return edges
