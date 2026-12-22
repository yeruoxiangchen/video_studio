"""Repair long music beds and cascades of word-length cuts using timed sense groups."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from camcat.agent.direction import structured
from camcat.domain.project import StrictModel
from camcat.services.providers import QwenChatClient
from pydantic import Field

from videostudio.narrated import Evidence, Progress, Reel, ordered_steps
from videostudio.reel_plan import Beat, Story, boundaries, catalog, closing_line, frame_count


@dataclass(frozen=True)
class Phrase:
    start: int
    frame: int | None = None


def requires_retiming(r: Reel, d: Evidence, s: Story) -> bool:
    times = boundaries(r, d, s)
    if times[-1] < 24 * r.fps:
        return False
    if ordered_steps(r):
        return True
    short = sum(b - a < 1.05 * r.fps for a, b in zip(times, times[1:], strict=False))
    gaps = [d.words[0].at, d.duration - d.words[-1].end] + [
        b.at - a.end for a, b in zip(d.words, d.words[1:], strict=False)
    ]
    return short >= max(3, len(s.beats) / 4) or max(gaps) * times[-1] / d.duration >= 7 * r.fps


def phrases(r: Reel, d: Evidence) -> list[Phrase]:
    """Least-cost partition of spoken runs at sentence, clause and breath boundaries."""
    words = d.words
    ordered = ordered_steps(r)
    scale = frame_count(r, d) / d.duration
    result: list[Phrase] = []

    def spoken(left: int, right: int, end: float) -> None:
        if left == right:
            return
        paths: dict[int, tuple[float, list[int]]] = {left: (0.0, [])}
        for j in range(left + 1, right + 1):
            stop = words[j].at if j < right else end
            last = words[j - 1]
            bonus = 0.0
            if j != right:
                if re.search(r"[。！？.!?]$", last.text):
                    bonus = 2.6 if ordered else 1.2
                elif re.search(r"[，；,:;]$", last.text):
                    bonus = 0.7
                bonus += min(0.5, stop - last.end)
                if re.match(r"^[，,.]\d", words[j].text):
                    continue
            choices: list[tuple[float, list[int]]] = []
            for i in range(j - 1, left - 1, -1):
                # A breath after a word cannot turn it into a full phrase.
                spoken_stop = min(stop, last.end + 0.45)
                duration = (spoken_stop - words[i].at) * scale / r.fps
                if i not in paths:
                    continue
                if duration > 8 and choices:
                    break
                cost, prior = paths[i]
                penalty = ((duration - 4) / 2.0) ** 2 + max(0, 1.75 - duration) * 3.0
                if ordered and j != right and not re.search(r"[。！？.!?]$", last.text):
                    penalty += 1.5
                choices.append((cost + 1.4 + penalty - bonus, [*prior, i]))
            if choices:
                paths[j] = min(choices)
        result.extend(Phrase(i) for i in paths[right][1])

    start = 0
    for i in range(len(words) + 1):
        a = words[i - 1].end if i else 0
        b = words[i].at if i < len(words) else d.duration
        gap = (b - a) * scale / r.fps
        if gap < (5.5 if ordered else 6.5):
            continue
        at = a + min(0.6, 0.08 * (b - a)) if i else 0
        spoken(start, i, at)
        count = max(1, round((b - at) * scale / (4 * r.fps)))
        result.extend(Phrase(i, round((at + j * (b - at) / count) * scale)) for j in range(count))
        start = i
    spoken(start, len(words), d.duration)
    return result


class Picture(StrictModel):
    shot: int
    asset: int
    headline: str = Field(max_length=100)


class Sequence(StrictModel):
    shots: list[Picture] = Field(max_length=10)


def repace(r: Reel, d: Evidence, s: Story, writer: QwenChatClient, progress: Progress) -> Story:
    if not requires_retiming(r, d, s):
        return s
    cues = phrases(r, d)
    if len(cues) > 96:
        return s
    times = [
        p.frame
        if p.frame is not None
        else round(d.words[p.start].at * frame_count(r, d) / d.duration)
        for p in cues
    ]
    times[0] = 0
    times.append(frame_count(r, d))
    if any(b - a < 0.3 * r.fps for a, b in zip(times, times[1:], strict=False)):
        return s
    lines = [
        dict(
            shot=i + 1,
            seconds=round((times[i + 1] - times[i]) / r.fps, 2),
            speech=" ".join(
                w.text
                for w in d.words[
                    p.start : (cues[i + 1].start if i + 1 < len(cues) else len(d.words))
                ]
            ),
        )
        for i, p in enumerate(cues)
    ]
    beats: list[Beat] = []
    bridges = {}
    order = (
        "The brief asks for steps in order. The original recording is chronological. "
        "Match the action to the line where it actually happens. Identify the sequence of "
        "steps first. Avoid going backwards in source time or showing the result too early. "
        "For blank lines stay close to the most recent event. "
        if ordered_steps(r)
        else ""
    )
    for first in range(0, len(cues), 8):
        progress(0.481 + 0.008 * first / len(cues))
        batch = lines[first : first + 8]
        sheet = structured(
            writer,
            Sequence,
            order + "Direct this sequence of a film. One record per numbered shot, exact shot IDs. "
            "Choose one relevant picture asset number per shot. Write a headline of TWO "
            "to FOUR words, or up to ten Chinese characters, naming the key subject or action. "
            "Use the client's language. Never copy whole sentences. Anchor to this line. "
            "Preserve requested literal copy. Never title a sentence fragment or borrow a "
            "fact from the following line. For empty speech this is music or ambience: "
            "return an empty headline. Bridge the preceding scene to the next with different "
            "related angles. Establish, build through details, show action and its outcome. "
            "Use the descriptions to keep subjects and actions consistent.",
            dict(
                brief=r.brief,
                preceding=lines[max(0, first - 2) : first],
                shots=batch,
                following=lines[first + len(batch) : first + len(batch) + 2],
                recent_assets=[a.asset for a in beats[-4:]],
                assets=catalog(d),
            ),
        )
        selected = {x.shot: x for x in sheet.shots}
        for j in range(first, first + len(batch)):
            cue = cues[j]
            old = next(b for b in reversed(s.beats) if b.first_word <= cue.start + 1)
            pick = selected.get(j + 1)
            idx = pick.asset if pick else old.asset
            length = times[j + 1] - times[j]
            viable = [i for i, v in enumerate(d.visuals, 1) if v.can_fill(length, r.fps)]
            if not viable:
                return s
            if idx not in viable:
                idx = old.asset if old.asset in viable else viable[0]
            if cue.frame is not None:
                bridges[j + 1] = cue.frame
            title = pick.headline.strip() if pick else ""
            layout: Literal["cinema", "light"] = (
                "cinema"
                if abs(
                    d.visuals[idx - 1].width * r.height / (d.visuals[idx - 1].height * r.width) - 1
                )
                < 0.20
                else "light"
            )
            beats.append(
                Beat(
                    first_word=cue.start + 1,
                    title=title or old.title,
                    asset=idx,
                    layout=layout,
                    sound=old.sound if old.first_word == cue.start + 1 and cue.frame is None else 0,
                )
            )
    cut = closing_line(r.brief, Story(beats=beats, bridges=bridges))
    titles = {b.title for i, b in enumerate(cut.beats, 1) if i not in bridges}
    # Rephrasing cannot silently delete expressly requested lines or sound cues.
    locked = set(re.findall(r'["“「]([^"”」\n]{1,100})["”」]', r.brief))
    if any(b.title in locked and b.title not in titles for b in s.beats):
        return s
    if [b.sound for b in beats if b.sound] != [b.sound for b in s.beats if b.sound]:
        return s
    return cut
