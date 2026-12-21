"""Inspect and recut a real two-shot timeline with timed captions and an original score."""

import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
from camcat.agent.trace import capture_tools
from camcat.config import get_settings
from camcat.domain.project import Canvas, EditingProjectV2, MediaSourceRef, TimelineV2
from camcat.domain.reducer import reduce_commands
from camcat.services.object_store import ObjectStore
from camcat.services.providers import QwenChatClient
from camcat.services.visual_edit_review import VisualEditReviewer

pytestmark = [
    pytest.mark.integration,
    pytest.mark.external,
    pytest.mark.skipif(
        not os.getenv("VIDEOSTUDIO_DIRECTOR_TEST"),
        reason="requires isolated MinIO, two licensed clips and live Qwen",
    ),
]


def test_film_recut_real_evidence_and_music(tmp_path):
    from camcat.agent.direction import FilmPlan, Policy
    from videostudio.director import Director

    settings = get_settings()
    store = ObjectStore(settings)
    store.ensure_bucket()
    key = f"temporary/director-test/{uuid4()}"
    inputs = [
        Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4",
        Path(os.environ["VIDEOSTUDIO_ALTERNATE"]),
    ]
    session = str(uuid4())
    try:
        refs = []
        for i, path in enumerate(inputs):
            obj = f"{key}/{i}.mp4"
            store.upload_file(path, obj, "video/mp4")
            refs.append(
                MediaSourceRef(
                    source_id=f"input{i}",
                    storage_key=obj,
                    origin="user_upload",
                    retention_class="transient_4h",
                    metadata={"duration_seconds": 2},
                )
            )
        brief = (
            "自动创作一条3秒的短片，先展示红色花苞，接着出现白色花朵，"
            "加上轻柔配乐和字幕，只用上传的素材。"
        )
        project = EditingProjectV2(
            project_id=str(uuid4()),
            goal=brief,
            title="花色",
            canvas=Canvas(width=640, height=360, fps_num=30, fps_den=1),
            sources=refs,
            timeline=TimelineV2(),
        )
        plan = FilmPlan.model_validate(
            {
                "title": "花色",
                "story": "红花苞切到白花",
                "music": "calm",
                "scenes": [
                    {
                        "picture": subject,
                        "caption": caption,
                        "candidate": index,
                        "seconds": 1.5,
                        "prompt": subject,
                        "source": "project",
                    }
                    for index, subject, caption in [
                        (1, "红色花苞", "含苞"),
                        (2, "白色花朵", "盛开"),
                    ]
                ],
            }
        )
        director = Director(
            session,
            1,
            brief,
            Policy.read(brief),
            root=tmp_path,
            store=store,
            llm=QwenChatClient(settings),
            reviewer=VisualEditReviewer(settings, object_store=store),
            retrieval=None,
            generator=None,
        )
        with capture_tools() as trace:
            cmds = director.assemble(project, plan, project.canvas)
            draft = reduce_commands(project, cmds).project
            assert project.timeline.tracks == []
            reverse = draft.model_copy(deep=True)
            clips = reverse.timeline.tracks[0].segments
            clips[0], clips[1] = (
                clips[0].model_copy(update={"source_id": "input1"}),
                clips[1].model_copy(update={"source_id": "input0"}),
            )
            edits, report = director.review(reverse, plan)
        print(json.dumps(report, ensure_ascii=False))
        assert report["initial"] and report["rounds"], report
        assert report["rounds"][0]["accepted"] and not report["remaining"], report
        after = reduce_commands(reverse, edits).project
        assert [c.source_id for c in after.timeline.tracks[0].segments] == ["input0", "input1"]
        assert len(after.timeline.tracks[1].segments) == 2
        assert after.timeline.tracks[2].role == "bgm"
        assert report["audio"]["peak_db"] > -60
        tools = [t["tool"] for t in trace]
        assert "swap_shots" in tools and "compose_music" in tools
        assert "generate_video" not in tools and "search_library" not in tools
        assert "temporary/" not in json.dumps(report)
        from videostudio.preview import Previews
        from videostudio.recut import adjust_pacing

        previews = Previews(
            tmp_path, None, dict(zip(["input0", "input1"], inputs, strict=True)), None, None
        )
        for ref in refs:
            previews.source(ref)
        assert not adjust_pacing(draft, 1, 2, 0.2, previews)
        from camcat.domain.commands import SetVideoAudioVolume

        muted = reduce_commands(
            draft,
            [
                SetVideoAudioVolume(segment_id=clip.segment_id, audio_volume=0)
                for clip in draft.timeline.tracks[0].segments
            ],
        ).project
        pacing = adjust_pacing(muted, 1, 2, 0.2, previews)
        assert pacing
        revised = reduce_commands(muted, pacing).project
        video, captions, score = revised.timeline.tracks
        assert video.segments[1].timeline_start_us == captions.segments[1].start_us == 1_700_000
        assert sum(s.duration_us for s in captions.segments) == 3_000_000
        assert sum(s.timeline_duration_us for s in video.segments) == 3_000_000
        assert score == draft.timeline.tracks[2]
        restored = reduce_commands(revised, adjust_pacing(revised, 2, 1, 0.2, previews)).project
        assert restored.timeline == muted.timeline
        assert not adjust_pacing(muted, 1, 2, 1.5, previews)
    finally:
        store.delete_prefix(key + "/")
        store.delete_prefix(f"temporary/localization/{session}/")
