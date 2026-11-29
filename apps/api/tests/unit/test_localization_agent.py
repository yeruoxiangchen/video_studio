"""Pure tool contracts and source preparation; providers are exercised separately."""

import pytest
from camcat.domain.project import EditingProjectV2
from camcat.domain.reducer import reduce_commands
from camcat.editing.captions import source_captions
from camcat.localization.agent import LocalizationAction, may_request_localization, resolve_action
from camcat.localization.source_draft import prepare_edited_dialogue, source_draft_commands
from pydantic import ValidationError
from test_localization import source_project


def test_editing_instructions_keep_the_existing_planner_route():
    assert not may_request_localization("截取前四秒，加上标题")
    assert may_request_localization("把字幕翻译成英文并配音")
    assert may_request_localization("Translate to English and dub it")
    assert may_request_localization("剪掉提到配音的片段")  # Model resolves this ambiguity.


def test_tool_arguments_are_bounded_and_do_not_include_review_or_commands():
    action = LocalizationAction(action="translate_and_dub", target_language="en")
    assert action.allow_duration_rewrite is False
    with pytest.raises(ValidationError):
        LocalizationAction(action="translate", target_language="../path")
    with pytest.raises(ValidationError):
        LocalizationAction(action="dub", confirmed=True)
    with pytest.raises(ValidationError):
        LocalizationAction(action="dub", original_audio_volume=3)


def test_explicit_trim_and_dub_keeps_the_verbatim_edit_without_a_model_round_trip():
    from unittest.mock import Mock

    model = Mock()
    edit = "仅使用我上传的地球科普原片，截取第 3 秒到第 20 秒，剪成 17 秒的 16:9 横屏短片"
    route = resolve_action(edit + "把原文字幕翻译成英文并配音替换原声", source_project(), model)
    assert (route.action, route.target_language, route.original_audio_volume) == (
        "translate_and_dub",
        "en",
        0,
    )
    assert route.edit_instruction == edit + "，添加原文字幕。"
    separate = resolve_action("把当前原文字幕翻译成英文并配音，替换原声。", source_project(), model)
    assert separate.action == route.action and separate.edit_instruction is None
    model.json_completion.assert_not_called()


def test_source_preparation_preserves_an_existing_edit():
    assert source_draft_commands(source_project()) == []


def test_dubbing_a_narrator_preserves_the_original_cutaway_instruction():
    from unittest.mock import Mock

    model = Mock()
    edit = (
        "取原片第 3 秒到第 20 秒，剪成 17 秒横屏视频，"
        "片头记者出镜的部分，改成与其内容相关的资料画面再切回原片"
    )
    route = resolve_action(
        edit + "，把记者解说翻译成英文字幕，并用英文配音替换中文原声。", source_project(), model
    )
    assert route.edit_instruction == edit + "，添加原文字幕。"
    assert (route.action, route.target_language, route.original_audio_volume) == (
        "translate_and_dub",
        "en",
        0,
    )
    model.json_completion.assert_not_called()


def test_source_preparation_uses_actual_asr_cues_and_original_duration():
    project = source_project().model_copy(
        update={"timeline": source_project().timeline.model_copy(update={"tracks": []})}
    )
    project = project.model_copy(
        update={
            "metadata": {
                "source_media": [{"media_id": "original", "duration_seconds": 5}],
                "source_segments": [
                    {
                        "media_id": "original",
                        "start_time": 0,
                        "transcript_cues": [{"start": 1, "end": 3, "text": "实际识别原文"}],
                    }
                ],
            }
        }
    )
    after = reduce_commands(project, source_draft_commands(project)).project
    assert after.timeline.tracks[0].segments[0].timeline_duration_us == 5_000_000
    assert after.timeline.tracks[1].segments[0].text == "实际识别原文"
    assert after.timeline.tracks[1].segments[0].start_us == 1_000_000


def test_missing_speech_does_not_invent_subtitles():
    project = source_project().model_copy(
        update={"timeline": source_project().timeline.model_copy(update={"tracks": []})}
    )
    with pytest.raises(ValueError, match="识别字幕"):
        source_draft_commands(project)


def test_concurrent_edit_is_a_terminal_task_conflict():
    from camcat.domain.state_patch import PatchConflict
    from camcat.worker import FailureCategory, _failure_category

    assert _failure_category(PatchConflict(expected_version=2, current_version=3)) == (
        FailureCategory.DETERMINISTIC_VALIDATION
    )


def test_direct_localization_excludes_overlapping_retrieval_windows_and_groups_speech():
    project = source_project().model_copy(
        update={"timeline": source_project().timeline.model_copy(update={"tracks": []})}
    )
    project = project.model_copy(
        update={
            "metadata": {
                "source_media": [{"media_id": "original", "duration_seconds": 5}],
                "source_segments": [
                    {
                        "media_id": "original",
                        "start_time": 0,
                        "trigger_type": "fixed",
                        "transcript_cues": [{"start": 1, "end": 2, "text": "实际识别"}],
                    },
                    {
                        "media_id": "original",
                        "start_time": 2,
                        "trigger_type": "scene_cut",
                        "transcript_cues": [{"start": 0.1, "end": 1, "text": "原文"}],
                    },
                    {
                        "media_id": "original",
                        "start_time": 0.5,
                        "trigger_type": "event_context",
                        "transcript_cues": [{"start": 0.5, "end": 3, "text": "重叠检索证据"}],
                    },
                ],
            }
        }
    )
    from camcat.domain.localization import collect_cues

    after = reduce_commands(project, source_draft_commands(project)).project
    cues = collect_cues(after, track_id="localization-source")
    assert len(cues) == 1
    assert cues[0].text == "实际识别原文"
    assert (cues[0].start_us, cues[0].duration_us) == (1_000_000, 2_000_000)
    assert len(after.metadata["source_segments"]) == 3


def test_auto_captions_group_and_use_only_trailing_silence_within_the_cut():
    doc = source_project().model_dump(mode="json", by_alias=True)
    doc["metadata"]["source_segments"] = [
        {
            "media_id": "original",
            "start_time": 0,
            "transcript_cues": [
                {"start": 0.5, "end": 1, "text": "Hello"},
                {"start": 1.05, "end": 2, "text": "world"},
                {"start": 4.0, "end": 4.75, "text": "Bye"},
            ],
        }
    ]
    track = doc["timeline"]["tracks"][1]
    track["track_id"] = "text-captions"
    track["segments"] = [
        cue.model_dump(mode="json")
        for cue in source_captions(EditingProjectV2.model_validate(doc)).values()
    ]
    project = EditingProjectV2.model_validate(doc)
    result = reduce_commands(project, prepare_edited_dialogue(project, None)).project
    phrases = next(t for t in result.timeline.tracks if t.track_id == "text-captions").segments
    assert [(cue.text, cue.start_us, cue.duration_us) for cue in phrases] == [
        ("Hello world", 500_000, 3_000_000),
        ("Bye", 4_000_000, 1_000_000),
    ]
    track["segments"][0]["text"] = "Manually corrected"
    assert prepare_edited_dialogue(EditingProjectV2.model_validate(doc), None) == []


def test_only_fresh_machine_captions_with_planner_ids_can_use_asr_timecodes():
    doc = source_project().model_dump(mode="json", by_alias=True)
    track = doc["timeline"]["tracks"][1]
    track["track_id"] = "planner_track"
    doc["metadata"]["source_segments"] = [
        {
            "media_id": "original",
            "start_time": 0,
            "transcript_cues": [
                {"start": 0.5, "end": 1, "text": track["segments"][0]["text"]},
                {"start": 3.1, "end": 4, "text": track["segments"][1]["text"]},
            ],
        }
    ]
    project = EditingProjectV2.model_validate(doc)
    assert prepare_edited_dialogue(project, None) == []
    prepared = reduce_commands(
        project, prepare_edited_dialogue(project, None, fresh_agent_edit=True)
    ).project
    assert [cue.start_us for cue in prepared.timeline.tracks[-1].segments] == [500_000, 3_100_000]
    track["segments"][0]["text"] = "Edited copy"
    assert (
        prepare_edited_dialogue(EditingProjectV2.model_validate(doc), None, fresh_agent_edit=True)
        == []
    )
