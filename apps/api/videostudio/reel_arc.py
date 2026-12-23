"""Plan narrative landmarks across the entire read, before any edit is preferred."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from camcat.agent.direction import structured
from camcat.domain.project import StrictModel
from camcat.services.providers import QwenChatClient
from pydantic import Field

from videostudio.narrated import Evidence, Reel
from videostudio.reel_motion import Span
from videostudio.reel_plan import Story, boundaries, catalog, speech_lines


class Anchor(StrictModel):
    shot: int
    focus: str = Field(max_length=120)
    stage: Literal["setup", "action", "payoff"]
    assets: list[int] = Field(max_length=5)


class Arc(StrictModel):
    moments: list[Anchor] = Field(max_length=12)


def clean_arc(story: Story, d: Evidence, cues: list[Anchor]) -> list[Anchor]:
    """Discard ambiguous assignments. A title card or music bridge is not a spoken event."""
    count = Counter(x.shot for x in cues)
    eligible = {i for i, b in enumerate(story.beats, 1) if b.asset and i not in story.bridges}
    result = []
    for cue in sorted(cues, key=lambda x: x.shot):
        assets = list(dict.fromkeys(i for i in cue.assets if 1 <= i <= len(d.visuals)))
        focus = cue.focus.strip()
        if cue.shot in eligible and count[cue.shot] == 1 and assets and focus:
            result.append(cue.model_copy(update=dict(assets=assets, focus=focus)))
    return result


def spoken_focus(focus: str, spoken: str) -> bool:
    """Keep the verbal goal independent of a potentially wrong visual description."""

    def key(text: str) -> str:
        return "".join(c for c in text.casefold() if c.isalnum())

    needle = key(focus)
    return bool(needle) and needle in key(spoken)


def plan_arc(writer: QwenChatClient, r: Reel, d: Evidence, story: Story) -> list[Anchor]:
    if (r.duration or d.duration) < 24 or len(d.visuals) < 2:
        return []
    spoken = [
        dict(shot=i, spoken=line[:240])
        for i, line in enumerate(speech_lines(story, d.words), 1)
        if line and i not in story.bridges and story.beats[i - 1].asset
    ]
    if len(spoken) < 4:
        return []
    # The guide sees no proposed cuts or machine-generated headlines. The full speech
    # sequence lets it distinguish a preview in the intro from the result being shown.
    response = structured(
        writer,
        Arc,
        "Read the WHOLE voiceover. Identify at most 12 distinct pivotal visual events "
        "across the beginning, middle and end. For each give the shot number of the "
        "line actually describing that event, for focus quote a short EXACT phrase from "
        "the spoken line, copying words verbatim, and IDs that DIRECTLY show it. Include other "
        "takes of the same action. Skip abstract speech, missing subjects, generic "
        "talking heads and loosely related angles. No duplicate shot numbers. "
        "Setup introduces a place, person or object. Action shows a step or change. "
        "Payoff is the specific outcome or reveal to save until it happens, not a "
        "teaser. Respect deliberate flashbacks. Never use printed text as proof.",
        dict(
            brief=r.brief[:1800],
            lines=spoken,
            assets=[dict(asset=a["asset"], view=a["description"][:160]) for a in catalog(d)],
        ),
    )
    lines = speech_lines(story, d.words)
    return [
        cue
        for cue in clean_arc(story, d, response.moments)
        if spoken_focus(cue.focus, lines[cue.shot - 1])
    ]


def reservations(cues: list[Anchor], ordered: bool) -> dict[int, int]:
    """An established subject may recur, even when it reappears in the finale."""
    first: dict[int, int] = {}
    for cue in cues:
        for asset in cue.assets:
            first.setdefault(asset, cue.shot if ordered or cue.stage == "payoff" else 0)
    return first


def audit_arc(r: Reel, d: Evidence, story: Story, cues: list[Anchor]) -> dict[int, float]:
    """Estimated screen time per event. Only a decoded picture check can earn a vote."""
    ticks = boundaries(r, d, story)
    spans = {}
    for cue in cues:
        n = cue.shot
        left, right = ticks[n - 1 : n + 1]
        insert = story.inserts.get(n)
        stop = insert.at if insert else right
        frames = stop - left if story.beats[n - 1].asset in cue.assets else 0
        if insert and insert.asset in cue.assets:
            frames += right - stop
        spans[n] = round(frames / r.fps, 4)
    return spans


def dispute(
    cues: list[Anchor],
    a: dict[int, float],
    b: dict[int, float],
    times: list[float],
    seen: list[Span],
) -> Anchor | None:
    """Spend one extra viewing on a probable omission not already visible in the excerpts."""
    priority = []
    for cue in cues:
        n = cue.shot
        left, right = times[n - 1 : n + 1]
        duration = right - left
        low, high = sorted([a[n], b[n]])
        if high < min(0.8, duration * 0.6) or low >= min(0.5, duration * 0.35) or high - low < 0.4:
            continue
        watched = sum(max(0, min(right, y) - max(left, x)) for x, y in seen)
        priority.append(
            (
                (watched < duration / 2, cue.stage == "payoff", (high - low) / duration, duration),
                cue,
            )
        )
    return max(priority, key=lambda row: row[0])[1] if priority else None


def stable_chain(positions: dict[int, float]) -> set[int]:
    """Only use landmarks shared by *all* longest increasing chains of in-points.

    A point can lie on a longest chain iff its best prefix and suffix join to
    the maximum length. At each rank the single viable point is mandatory.
    """
    if len(positions) < 3:
        return set()
    ordered = sorted(positions)

    def lengths(indices: list[int], direction: int) -> dict[int, int]:
        result: dict[int, int] = {}
        for i in indices:
            result[i] = 1 + max(
                (n for j, n in result.items() if (positions[i] - positions[j]) * direction > 0),
                default=0,
            )
        return result

    prefix = lengths(ordered, 1)
    suffix = lengths(ordered[::-1], -1)
    size = max(prefix.values())
    possible = {i: n for i, n in prefix.items() if n + suffix[i] - 1 == size}
    counts = Counter(possible.values())
    shared = {i for i, n in possible.items() if counts[n] == 1}
    return shared if len(shared) >= 3 else set()
