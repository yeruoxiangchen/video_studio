"""Check generated headlines after pacing, before competing timelines diverge."""

from __future__ import annotations

import re
from collections import Counter

from camcat.agent.direction import structured
from camcat.domain.project import StrictModel
from camcat.services.providers import QwenChatClient
from pydantic import Field

from videostudio.narrated import Evidence, Reel
from videostudio.reel_plan import Story, locked_title, speech_lines
from videostudio.reel_review import background_goal


class Heading(StrictModel):
    shot: int = Field(ge=1)
    phrase: str = Field(max_length=48)


class CopyEdits(StrictModel):
    edits: list[Heading] = Field(max_length=12)


def displaced(title: str, n: int, lines: list[str]) -> list[str]:
    """Look for a title term confined to a distant part of this read."""
    local = " ".join(lines[max(n - 2, 0) : n + 1]).casefold()
    voice = " ".join(lines).casefold()
    words = re.findall(r"[a-z]{3,}", title.casefold())
    # Also catch instrument abbreviations and singular/plural prefixes.
    patterns = {
        word: r"\b" + word
        for word in words
        if word not in {"the", "and", "for", "with", "from", "into", "this", "that"}
    }
    for term in re.findall(r"(?=([\u3400-\u9fff]{2}))", title):
        patterns[term] = term
    return [
        term
        for term, pattern in patterns.items()
        if re.search(pattern, voice) and not re.search(pattern, local)
    ]


def correct_titles(r: Reel, d: Evidence, story: Story, notes: list[Heading]) -> Story:
    lines = speech_lines(story, d.words)
    counts = Counter(x.shot for x in notes)
    beats = list(story.beats)
    for note in notes:
        n = note.shot
        if not 1 <= n <= len(beats) or n in story.bridges or counts[n] != 1:
            continue
        b, line = beats[n - 1], lines[n - 1]
        title = b.title.strip()
        if not b.asset or background_goal(title) or title.casefold() in r.brief.casefold():
            continue
        if not displaced(title, n, lines):
            continue
        phrase = " ".join(note.phrase.split())
        if (
            not phrase
            or not any(c.isalpha() for c in phrase)
            or len(phrase.split()) > 3
            or re.search(r"[.,!?;。，！？]", phrase)
        ):
            continue
        # Preserve quoted copy, including its punctuation. Do not introduce a
        # language switch or accept a substring in the middle of an English word.
        han = r"[\u3400-\u9fff]"
        chinese = bool(re.search(han, phrase))
        if chinese != bool(re.search(han, title)) or locked_title(r.brief, title, phrase) != phrase:
            continue
        if chinese:
            if len(phrase) > 14 or phrase not in line:
                continue
        elif not re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", line, re.IGNORECASE):
            continue
        if phrase.casefold() != title.casefold() and not background_goal(phrase):
            beats[n - 1] = b.model_copy(update={"title": phrase})
    return story.model_copy(update={"beats": beats})


def proofread(writer: QwenChatClient, r: Reel, d: Evidence, story: Story) -> Story:
    if (r.duration or d.duration) < 24:
        return story
    lines = speech_lines(story, d.words)
    rows = [
        dict(shot=i, headline=b.title, spoken=line[:320], check=displaced(b.title, i, lines))
        for i, (b, line) in enumerate(zip(story.beats, lines, strict=True), 1)
        if b.asset and line and i not in story.bridges
    ]
    if len(rows) < 4 or not any(row["check"] for row in rows):
        return story
    result = structured(
        writer,
        CopyEdits,
        "Proofread ONLY the shots with a nonempty check list. A checked headline term "
        "appears elsewhere in the transcript. Is it naming the WRONG subject here? "
        "Leave correct synonyms, credits, names, client copy and ambiguous titles alone. "
        "For a clear displaced subject replace it with a compact noun phrase copied "
        "VERBATIM from that shot's spoken line. Use 1 to 3 words, title case, no article, "
        "punctuation, pronouns, prepositions or incomplete sentences. Choose specific "
        "objects. Never invent words, translate, or borrow words from an adjacent line. "
        "Omit other shots. If uncertain, return an empty edits list.",
        dict(brief=r.brief, shots=rows),
    )
    return correct_titles(r, d, story, result.edits)
