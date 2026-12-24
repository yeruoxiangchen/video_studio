"""Plan a long cut in small chapters. Keep one constrained source path across chapters."""

from __future__ import annotations

import re
from collections import Counter

from camcat.agent.direction import structured
from camcat.domain.project import StrictModel
from camcat.services.providers import QwenChatClient
from pydantic import Field

from videostudio.long_audio import Phrase
from videostudio.narrated import Evidence, Progress, Reel, Visual, ordered_steps
from videostudio.reel_plan import Beat, Story, closing_line, locked_title


class Pick(StrictModel):
    title: str = Field(min_length=1, max_length=60)
    primary: int
    alternate: int
    sound: int = 0


class Chapter(StrictModel):
    shots: list[Pick] = Field(max_length=8)


class EditPlan(StrictModel):
    phrases: list[Phrase]
    titles: list[str]
    choices: list[list[int]]
    sounds: list[int]
    ordered: bool
    versions: dict[str, list[int]]
    scores: dict[str, float]
    selected: str


def route(costs: list[dict[int, float]], ordered: bool) -> list[int]:
    """Viterbi over shortlists. Penalize repeated takes, including across prompts."""
    paths: dict[int, tuple[float, list[int]]] = {0: (0.0, [])}
    for row in costs:
        current: dict[int, tuple[float, list[int]]] = {}
        for take, value in row.items():
            best = None
            for last, (score, path) in paths.items():
                if ordered and last > take:
                    continue
                penalty = 2.5 if last == take else 1.7 if take in path else 0
                result = score + value - penalty
                if best is None or result > best[0]:
                    best = result, path
            if best:
                current[take] = (best[0], best[1] + [take])
        if not current:
            raise ValueError("旁白与素材顺序不兼容。")
        paths = current
    return max(paths.values(), key=lambda p: p[0])[1]


def terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}|[\u3400-\u9fff]{2}", text.casefold())) - {
        "with",
        "into",
        "what",
        "when",
        "from",
        "their",
        "this",
        "that",
        "they",
        "have",
        "there",
        "then",
        "will",
        "about",
        "through",
        "than",
        "just",
        "some",
        "them",
        "before",
        "after",
    }


def quality(v: Visual, seconds: float) -> float:
    stretch = min(1, (v.seconds or seconds) / seconds)
    p = v.profile
    return 0.45 * stretch + (0.15 * min(1, p.motion * 3) - 1.1 * p.dark if p else 0)


def shortlist(d: Evidence, parts: list[Phrase], k: int, ordered: bool) -> list[int]:
    size = len(d.visuals)
    center = (k + 0.5) * size / len(parts)
    goal = terms(parts[k].line)

    def rank(i: int) -> float:
        v = d.visuals[i - 1]
        return len(goal & terms(v.description)) - 0.6 * abs(i - 0.5 - center) / max(6, size / 6)

    # Even a model that returns a bad index always has a monotonic coverage path.
    local = sorted(range(1, size + 1), key=lambda i: abs(i - 0.5 - center))
    chosen = local[: 5 if ordered else 3]
    chosen.extend(sorted(local, key=rank, reverse=True)[:4])
    if not ordered:
        # Include other reels even if their vocabulary is absent from this chapter.
        by_path: dict[str, int] = {}
        for i, v in enumerate(d.visuals, 1):
            if v.path not in by_path or rank(i) > rank(by_path[v.path]):
                by_path[v.path] = i
        chosen.extend(sorted(by_path.values(), key=rank, reverse=True)[:3])
    return list(dict.fromkeys(chosen))


def evaluate(d: Evidence, ids: list[int], scores: list[dict[int, float]]) -> float:
    duplicate = len(ids) - len(set(ids))
    jumps = sum(
        d.visuals[a - 1].path != d.visuals[b - 1].path for a, b in zip(ids, ids[1:], strict=False)
    )
    return round(
        sum(row[take] for take, row in zip(ids, scores, strict=True))
        - duplicate * 2.4
        - 0.12 * jumps,
        4,
    )


def plan(
    r: Reel, d: Evidence, parts: list[Phrase], writer: QwenChatClient, progress: Progress
) -> EditPlan:
    ordered = ordered_steps(r)
    titles: list[str] = []
    sounds = []
    rows: list[dict[int, float]] = []
    other: list[dict[int, float]] = []
    balanced: list[dict[int, float]] = []
    count = len(d.visuals)
    for start in range(0, len(parts), 5):
        progress(0.4 + 0.14 * start / len(parts))
        batch = parts[start : start + 5]
        slots = [shortlist(d, parts, k, ordered) for k in range(start, start + len(batch))]
        keys = list(dict.fromkeys([j for group in slots for j in group]))
        # A short shared pool lets a phrase borrow a matching action from a neighbour.
        keys = list(dict.fromkeys([s[0] for s in slots] + keys))[:26]
        data = dict(
            goal=r.brief[:1450],
            previous=titles[-3:],
            position=[start, len(parts)],
            speech=[p.line[:360] for p in batch],
            next_line=parts[start + len(batch)].line[:200]
            if start + len(batch) < len(parts)
            else "",
            sounds=r.sounds,
            ordered=ordered,
            footage={
                str(i): [
                    d.visuals[i - 1].path[:60],
                    round(d.visuals[i - 1].offset, 1),
                    d.visuals[i - 1].description[:145],
                ]
                for i in sorted(keys)
            },
        )
        prompt = (
            "Edit this chapter. Return exactly ONE shot per entry of speech, in order. "
            "For each, select two different footage IDs that SHOW what is being said. "
            "Primary should be strongest, alternate a second angle. Avoid reuse. If ordered, "
            "keep primary IDs increasing. Distinguish racing, flight, locations and actions. "
            "Use the user language for a concise, unique 2-5 word headline per shot. "
            "Headlines MUST be supported by speech alone. Never caption a visual guess. "
            "No invented facts. For a silent entry use a related cutaway. Sound is a "
            "1-based optional accent number, use 0 normally. Keep the story across chapters."
        )
        # A one-line tail is a single object. If the model drops or adds a line in
        # a larger chapter, keep the source pool and recover unambiguous 1:1 bindings.
        picks = structured(writer, Chapter, prompt, data).shots if len(batch) > 1 else []
        if len(picks) != len(batch):
            picks = [
                structured(
                    writer,
                    Pick,
                    prompt + " Supply exactly one shot.",
                    {**data, "speech": [part.line[:360]]},
                )
                for part in batch
            ]
        for j, (p, choice) in enumerate(zip(batch, picks, strict=True)):
            k = start + j
            title = " ".join(choice.title.split())
            titles.append(locked_title(r.brief, title, title) if title else p.line[:50] or "·")
            sounds.append(choice.sound if 1 <= choice.sound <= len(r.sounds) else 0)
            options = [*slots[j], *(v for v in [choice.primary, choice.alternate] if v in keys)]
            base, flow, alternate = {}, {}, {}
            for id in dict.fromkeys(options):
                v = d.visuals[id - 1]
                loc = abs((id - 0.5) / count - (k + 0.5) / len(parts))
                fit = min(2, len(terms(p.line) & terms(v.description))) * 0.22
                vote = 1.15 if id == choice.primary else 0.63 if id == choice.alternate else 0
                q = quality(v, (p.end - p.start) / r.fps)
                base[id] = q + fit + vote - loc * (1.3 if ordered else 0.22)
                flow[id] = base[id] + 0.7 * q - loc * 0.85
                alternate[id] = base[id] + (0.74 if id == choice.alternate else 0)
            rows.append(base)
            balanced.append(flow)
            other.append(alternate)
    versions: dict[str, list[int]] = {}
    for name, table in list(
        zip(["meaning", "continuity", "contrast"], [rows, balanced, other], strict=True)
    )[: r.versions]:
        path = route(table, ordered)
        if path not in versions.values():
            versions[name] = path
    scores = {name: evaluate(d, ids, balanced) for name, ids in versions.items()}
    return EditPlan(
        phrases=parts,
        titles=titles,
        sounds=sounds,
        ordered=ordered,
        versions=versions,
        scores=scores,
        selected=max(scores, key=lambda name: scores[name]),
        choices=[sorted(row, key=row.__getitem__, reverse=True) for row in rows],
    )


def story(r: Reel, d: Evidence, edit: EditPlan, ids: list[int]) -> Story:
    beats = []
    uses: Counter[int] = Counter()
    for k, (part, key) in enumerate(zip(edit.phrases, ids, strict=True)):
        v = d.visuals[key - 1]
        sound = edit.sounds[k]
        if sound:
            uses[sound] += 1
        beats.append(
            Beat(
                first_word=part.first,
                asset=key,
                title=edit.titles[k],
                layout="upper" if v.profile and v.profile.caption_band == "bottom" else "cinema",
                sound=sound if uses[sound] <= 4 else 0,
            )
        )
    return closing_line(r.brief, Story(beats=beats))
