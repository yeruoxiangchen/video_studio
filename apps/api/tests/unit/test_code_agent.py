"""Run real Monty programs against in-memory timeline data."""

import pytest
from camcat.agent.errors import AgentInputError


def test_entry_and_output_selection():
    from videostudio.program import code_request

    assert code_request("编程剪辑：按亮度排序") == "按亮度排序"
    assert code_request("请用 Remotion 先拍雨后再拍花") == "用 Remotion 先拍雨后再拍花"
    assert code_request("怎么用 Remotion") is None
    assert code_request("不要用编程剪辑") is None
    assert code_request("加上标题「编程剪辑」") is None


def test_ripple_delete_is_presented_as_a_timeline_edit_not_a_native_tool():
    from videostudio.code_run import author_prompt

    prompt = author_prompt("删除时间线第1秒到第2秒，其他画面沿用上次调色，导出成片。")
    assert "edit('remove_segment'" in prompt
    assert "shotcut('remove_clip'" not in prompt


def test_real_program_branches_on_frame_evidence_and_selects_order():
    from videostudio.program import execute

    result = execute(
        "arrange([2,1])\nfor i, s in enumerate(reversed(shots),1):\n"
        "    if s['luma'] < 90:\n"
        "        edit('brightness', shot=i, level=min(1.6,90/s['luma']))",
        [{"luma": 75}, {"luma": 105}],
    )
    assert result.order == [2, 1]
    assert result.effects.model_dump()["actions"] == [
        {"tool": "brightness", "shot": 2, "level": 1.2}
    ]
    assert not result.edits


def test_mcp_commands_and_mixer_are_separate():
    from videostudio.program import execute

    result = execute(
        "edit('cut_clip',shot=1,start_s=0,end_s=1)\n"
        "edit('add_subtitle',text='雨',start_s=0,end_s=1)\n"
        "edit('volume',shot=1,level=-6)",
        [{"seconds": 2}],
    )
    assert [a["tool"] for a in result.edits] == ["cut_clip", "add_subtitle"]
    assert len(result.effects.actions) == 1


@pytest.mark.parametrize(
    "bad",
    [
        "open('output.mp4', 'wb')",
        "import subprocess",
        "while True: pass",
        "arrange([0])",
        "arrange([1,1])",
        "arrange([])",
        "arrange([2])",
        "edit('render', output_path='other.mp4')",
        "edit('replace_clip',base_version=8)",
        "edit('brightness',shot=1,level=999)",
        "edit('add_clip',clip_path='x')",
        "for i in range(1000): edit('brightness', shot=1, level=1)",
        "edit('title', text='x', start_s=0, end_s=1)\narrange([1])",
    ],
)
def test_invalid_edits_or_unavailable_capabilities_fail_closed(bad):
    from videostudio.program import execute

    with pytest.raises(AgentInputError):
        execute(bad, [{"seconds": 2}])


def test_no_session_state_leaks_after_a_failed_attempt():
    from videostudio.program import execute

    with pytest.raises(AgentInputError):
        execute("index = 1\nedit('volume', shot=index, level=-6)\n1/0", [{}])
    with pytest.raises(AgentInputError):
        execute("arrange([index])", [{}])


def session():
    from datetime import UTC, datetime
    from uuid import uuid4

    from camcat.domain.project import Canvas, EditingProjectV2, MediaSourceRef
    from camcat.domain.reducer import reduce_commands
    from camcat.localization.source_draft import source_video_commands
    from camcat.schemas import EditingSessionResponse

    sources = [
        MediaSourceRef(
            source_id=name,
            origin="user_upload",
            storage_key="private/" + name,
            retention_class="transient_4h",
        )
        for name in ["tea", "koi", "rain"]
    ]
    project = EditingProjectV2(
        project_id=str(uuid4()),
        goal="test",
        title="morning",
        canvas=Canvas(width=640, height=360, fps_num=30, fps_den=1),
        sources=sources,
        metadata={
            "source_media": [dict(media_id=s.source_id, duration_seconds=3) for s in sources]
        },
    )
    return EditingSessionResponse(
        editing_session_id=uuid4(),
        state_version=2,
        updated_at=datetime.now(UTC),
        state=reduce_commands(project, source_video_commands(project)).project,
    )


def test_directed_order_then_mcp_trim_on_original_version():
    from camcat.agent.visual_edit import primary_segments
    from camcat.domain.reducer import reduce_commands
    from videostudio.code_edit import apply_program
    from videostudio.program import execute

    base = session()
    program = execute("arrange([3,1])\nedit('cut_clip',shot=1,start_s=0.5,end_s=2.5)", [{}, {}, {}])
    updated = apply_program(base, program)
    assert [s.source_id for s in primary_segments(updated.state)] == ["rain", "tea"]
    assert primary_segments(updated.state)[0].source_start_us == 500000
    assert reduce_commands(base.state, updated.commands).project == updated.state
    assert len(primary_segments(base.state)) == 3


def test_revisions_retain_effects_only_for_the_matching_timeline():
    from camcat.domain.reducer import reduce_commands
    from videostudio.code_edit import apply_program, previous, remember
    from videostudio.program import execute

    base = session()
    a = "edit('brightness',shot=1,level=1.15)"
    first = apply_program(base, execute(a, [{}, {}, {}]))
    cmd = remember(first, a, "shotcut", ["亮度符合"], 1)
    v3 = reduce_commands(base.state, [cmd]).project
    assert previous(v3).source == a
    next_base = base.model_copy(update={"state": v3, "state_version": 3})
    b = "edit('brightness',shot=1,level=1.3)\nedit('volume',shot=2,level=-6)"
    second = apply_program(next_base, execute(b, [{}, {}, {}]))
    assert [v.level for v in second.effects.actions] == [1.3, -6]
    assert not apply_program(next_base, execute("clear_effects()", [{}] * 3)).effects.actions
    third = apply_program(next_base, execute("arrange([2,1])", [{}] * 3))
    assert previous(third.state) is None
    assert third.effects.actions[0].shot == 2


def test_locked_tracks_do_not_move_under_titles():
    from videostudio.code_edit import apply_program
    from videostudio.program import execute

    base = session()
    updated = apply_program(
        base, execute("edit('add_subtitle',text='开场',start_s=0,end_s=1)", [{}] * 3)
    )
    with pytest.raises(AgentInputError):
        apply_program(
            base.model_copy(update={"state": updated.state}), execute("arrange([2,1])", [{}] * 3)
        )


def test_explicit_interval_cannot_be_reversed_or_applied_to_wrong_shot():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    s = session()
    for action in [
        "arrange([1])",
        "edit('cut_clip', shot=2, start_s=0.5,end_s=2)",
        "edit('cut_clip',shot=1,start_s=0,end_s=1.5)",
    ]:
        with pytest.raises(AgentInputError):
            check_intent(s.state, execute(action, [{}] * 3), "只保留第一个镜头的0.5到2秒", False)
    check_intent(
        s.state,
        execute("edit('cut_clip',shot=1,start_s=0.5,end_s=2)", [{}] * 3),
        "只保留第一个镜头的0.5到2秒",
        False,
    )


def test_noop_and_cross_session_source_are_rejected():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    for action in ["pass", "edit('replace_clip',shot=1,source_id='unrelated')"]:
        with pytest.raises(AgentInputError):
            check_intent(session().state, execute(action, [{}] * 3), "把第一个镜头换成锦鲤", False)


def test_sender_explicitly_opts_in_and_cannot_override_a_manual_plan():
    from camcat.localization.agent import StreamEditRequest
    from pydantic import ValidationError

    req = StreamEditRequest(instruction="加字幕", base_version=2)
    assert not req.code_mode
    with pytest.raises(ValidationError):
        StreamEditRequest.model_validate(
            {**req.model_dump(), "code_mode": True, "shotcut_plan": {"actions": []}}
        )


def test_director_and_revision_are_distinct_routes():
    from videostudio.code_run import needs_film

    base = session().state
    assert not needs_film(base, "只给现有镜头调色", False)
    blank = base.model_copy(
        update={"sources": [], "timeline": base.timeline.model_copy(update={"tracks": []})}
    )
    assert needs_film(blank, "生成一个雨天的短片", False)
    pool = blank.model_copy(update={"sources": base.sources})
    assert needs_film(pool, "自动创作三段短片，缺少雪景就生成", False)
    assert not needs_film(pool, "将上传文件按故事顺序排列", False)
    assert not needs_film(pool, "做一个逐渐分离的红蓝重影，红色通道右移。导出视频。", False)
    assert needs_film(pool, "创作一个滑雪短片，生成缺失镜头，然后加上自定义特效。", False)


def test_reviewed_revision_queues_the_bound_renderer_on_manual_export():
    from camcat.domain.reducer import reduce_commands
    from camcat.services.render_delivery import code_delivery
    from videostudio.code_edit import apply_program, remember
    from videostudio.program import execute

    base = session()
    text = "edit('brightness',shot=1,level=1.2)"
    cut = apply_program(base, execute(text, [{}] * 3))
    cmd = remember(cut, text, "remotion", ["已看成片"], 1)
    doc = reduce_commands(base.state, [cmd]).project
    assert code_delivery(doc, None) == (cut.effects.model_dump(mode="json"), cmd.revision)
    manual = {"actions": []}
    assert code_delivery(doc, manual) == (manual, None)
    next_state = apply_program(base, execute("arrange([2,1])", [{}] * 3)).state
    assert code_delivery(next_state, None) == (None, None)


def test_only_reviewers_can_author_a_code_receipt():
    from camcat.domain.commands import EditCommandBatch
    from pydantic import ValidationError
    from videostudio.code_edit import apply_program, remember
    from videostudio.program import execute

    source = "arrange([1,2])"
    cmd = remember(
        apply_program(session(), execute(source, [{}] * 3)), source, "shotcut", ["OK"], 1
    )
    with pytest.raises(ValidationError):
        EditCommandBatch.model_validate(
            {"base_version": 1, "reason": "manual", "commands": [cmd.model_dump()]}
        )


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (0, 3, [("koi", 0, 3), ("rain", 0, 3)]),
        (1, 2, [("tea", 0, 1), ("tea", 2, 1), ("koi", 0, 3), ("rain", 0, 3)]),
        (2, 7, [("tea", 0, 2), ("rain", 1, 2)]),
        (6, 9, [("tea", 0, 3), ("koi", 0, 3)]),
    ],
)
def test_remove_interval_reflows_and_keeps_external_project_consistent(start, end, expected):
    from camcat.agent.visual_edit import primary_segments
    from camcat.domain.reducer import reduce_commands
    from videostudio.code_edit import apply_program
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    raw = session()
    proposal = execute(f"edit('remove_segment',start_s={start},end_s={end})", [{}] * 3)
    check_intent(raw.state, proposal, f"删除第{start}秒到第{end}秒", False)
    cut = apply_program(raw, proposal)
    assert not cut.effects.actions
    clips = primary_segments(cut.state)
    assert [
        (s.source_id, s.source_start_us / 1e6, s.source_duration_us / 1e6) for s in clips
    ] == expected
    assert reduce_commands(raw.state, cut.commands).project == cut.state
    assert sum(s.timeline_duration_us for s in clips) == (9 - end + start) * 1e6


@pytest.mark.parametrize(
    "action",
    [
        "arrange([1,2,3])",
        "edit('brightness',shot=1,level=1.1)",
        "for i in range(1,4): edit('brightness',shot=i,level=1.5)",
        "edit('volume',shot=1,level=2)",
    ],
)
def test_missing_or_wrong_batch_brightness_is_rejected(action):
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    with pytest.raises(AgentInputError):
        check_intent(session().state, execute(action, [{}] * 3), "每个镜头提亮10%", False)


def test_readable_amount_and_explicit_caption_need_to_match():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    base = session().state
    check_intent(
        base,
        execute("for i in range(1,4): edit('brightness',shot=i,level=1.1)", [{}] * 3),
        "所有镜头亮度提高 10%",
        False,
    )
    with pytest.raises(AgentInputError):
        check_intent(
            base,
            execute("edit('title',start_s=0,end_s=2,text='test')", [{}] * 3),
            "片头加标题「清晨」",
            False,
        )


def test_backend_persists_across_turns_and_respects_negation():
    from videostudio.code_run import select_backend

    assert select_backend("导出Remotion工程", None) == "remotion"
    assert select_backend("不要用 Remotion，导出 Shotcut", "remotion") == "shotcut"
    assert select_backend("只把第一个镜头调暗", "remotion") == "remotion"
    assert select_backend("加个标题“用 Remotion”", None) == "shotcut"


def test_program_preserves_python_indentation_and_quoted_backslashes():
    from videostudio.code_run import Script
    from videostudio.program import execute

    program = Script.model_validate(
        {
            "lines": [
                "edit('add_subtitle',text=r'a\\nb',start_s=0,end_s=1)",
                "for s in shots:",
                "    if s['luma'] < 110:",
                "        edit('brightness',shot=s['shot'],level=1.1)",
            ]
        }
    )
    result = execute(program.code, [{"shot": 1, "luma": 98}, {"shot": 2, "luma": 180}])
    assert result.edits[0]["text"] == r"a\nb"
    assert len(result.effects.actions) == 1


def test_explicit_reorder_without_invented_external_generation():
    from videostudio.code_run import is_sequence

    assert is_sequence("只改变顺序，根据运动方向连接镜头")
    assert not is_sequence("对齐颜色，给第一个镜头加上标题「只调整顺序」")


def test_storyboard_proxy_uses_global_assignment_instead_of_repeating_best_shot():
    from camcat.agent.storyboard import storyboard_slots
    from videostudio.code_sequence import Comparison, assign

    slots = storyboard_slots("### 镜头 1\n- 描述：热茶冒气\n\n### 镜头 2\n- 描述：杯子旁放着一本书")
    choices = [[1, 2, 3], [3, 1, 2]]
    views = [
        Comparison(first=1, second=2, observation="上方近景"),
        Comparison(first=2, second=1, observation="中间有书"),
    ]
    result = assign(slots, choices, views)
    assert len(set(result)) == 2
    assert result in ([1, 3], [2, 1])


def test_structured_story_brief_uses_visual_fields_only_for_selection():
    from videostudio.code_sequence import decision_context

    data = decision_context(
        "## Story overview\nA cup breaks, then a cat runs.\n## Other notes\nUse a shell."
    )
    assert data["story"] == "A cup breaks, then a cat runs."
    assert "shell" not in str(data)
    structured = decision_context("### 分镜 1\n- 描述：走向窗户\n- 景别：中景")
    assert structured["storyboard"][0]["shot_size"] == "中景"
    assert decision_context("按拍摄时间排序")["brief"] == "按拍摄时间排序"


def test_generated_cut_cannot_acquire_an_unrequested_label():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    proposal = execute("edit('title',text='小猫',start_s=0,end_s=1)", [{}] * 3)
    with pytest.raises(AgentInputError):
        check_intent(session().state, proposal, "生成小猫在草地上散步的镜头并导出", True)
    with pytest.raises(AgentInputError):
        check_intent(session().state, proposal, "请不要加标题", True)
    check_intent(session().state, proposal, "加标题「小猫」", True)


@pytest.mark.parametrize(
    ("text", "allow"),
    [
        ("清水中一片绿色树叶，固定镜头", False),
        ("雨天，第一人称视角沿公路向前飞驰", True),
        ("Camera trucks left past the entrance", True),
        ("不要使用参考运镜，镜头向右平移", False),
        ("不要使用参考视频，第一人称穿过树林", False),
    ],
)
def test_only_request_camera_guidance_for_an_eligible_camera_shot(text, allow):
    from videostudio.production import requests_motion_reference

    assert requests_motion_reference(text, text) == allow


def test_raw_frame_reference_is_used_directly_without_baked_captions():
    from videostudio.production import description_for_generator

    text = description_for_generator(
        "A coastal path.", "沿路奔跑，第一人称视角", "更突出海浪", True
    )
    assert "A coastal path." in text and "更突出海浪" in text
    assert "first-person" in text.lower() and "no titles" not in text
    assert description_for_generator("A mug.", "杯子", "", False).startswith("A mug.")


def test_effects_survive_deletion_on_both_halves_and_fades_stay_on_the_edges():
    from camcat.domain.reducer import reduce_commands
    from videostudio.code_edit import apply_program, remember
    from videostudio.program import execute

    base = session()
    source = (
        "edit('brightness',shot=1,level=1.1)\n"
        "edit('fadeInBrightness',shot=1,duration_s=0.2)\n"
        "edit('fadeOutBrightness',shot=1,duration_s=0.2)\n"
    )
    cmd = remember(apply_program(base, execute(source, [{}] * 3)), source, "shotcut", ["ok"], 1)
    later = base.model_copy(
        update={"state": reduce_commands(base.state, [cmd]).project, "state_version": 3}
    )
    change = execute("edit('remove_segment',start_s=1,end_s=2)", [{}] * 3)
    result = apply_program(later, change)
    assert {(a.tool, a.shot) for a in result.effects.actions} == {
        ("brightness", 1),
        ("brightness", 2),
        ("fadeInBrightness", 1),
        ("fadeOutBrightness", 2),
    }


def test_assembly_coverage_constraint_survives_markdown():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    request = "Each clip appears **exactly once**. Use each clip in full."
    with pytest.raises(AgentInputError):
        check_intent(session().state, execute("arrange([2,1])", [{}] * 3), request, False)


def test_generated_film_uses_only_newly_requested_operations():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    with pytest.raises(AgentInputError):
        check_intent(
            session().state,
            execute("edit('cut_clip',shot=1,start_s=0,end_s=2)", [{}] * 3),
            "生成一段三秒横屏单镜头，然后导出",
            True,
        )
    check_intent(
        session().state,
        execute("arrange([1,2,3])", [{}] * 3),
        "生成一段三秒横屏单镜头，然后导出",
        True,
    )


def test_clipped_original_warning_requires_preservation_and_measured_source():
    from videostudio.code_run import Critique, audio_review
    from videostudio.sound import Levels

    good = Levels(peak_db=-6, rms_db=-13, silent=False, clipped=False)
    hot = Levels(peak_db=1.8, rms_db=-10, silent=False, clipped=True)
    view = Critique(observation="镜头衔接自然", correction="")
    assert audio_review(view, hot, False, [hot]).correction
    assert audio_review(view, hot, True, [good]).correction
    retained = audio_review(view, hot, True, [good, hot])
    assert not retained.correction and "原声" in retained.observation
    assert audio_review(view, good, True, []) == view
    fault = Critique(observation="结尾缺失", correction="补上最后一幕")
    assert audio_review(fault, hot, True, [hot]).correction == fault.correction


def test_newly_generated_footage_does_not_get_unrequested_fades():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    action = execute("edit('fadeOutBrightness',shot=1,duration_s=0.5)", [{}] * 3)
    with pytest.raises(AgentInputError):
        check_intent(session().state, action, "一朵花慢慢盛开，导出", True)
    check_intent(session().state, action, "加上画面淡出", True)


def test_pixel_review_asks_about_visible_content_after_parameter_validation():
    from videostudio.code_run import visual_goal

    goal = visual_goal("第一个镜头只保留第0.5秒到第3.5秒，提亮10%，先花朵后蜜蜂，标题「清晨6秒」。")
    assert "0.5" not in goal and "10%" not in goal
    assert "先花朵后蜜蜂" in goal and "清晨6秒" in goal
    assert "街道" in visual_goal("生成3秒雨天街道，车辆驶过")
    assert "workspace" not in visual_goal(
        "### 镜头 1\n- 描述：走向窗户\n## 指示\n/workspace/output\n完整原片范围"
    )


def test_prepared_film_still_requires_an_explicit_program():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    with pytest.raises(AgentInputError):
        check_intent(session().state, execute("pass", [{}] * 3), "直接导出", True)


def test_approved_film_separates_publication_from_extra_effects():
    from videostudio.code_run import only_publish

    assert only_publish("生成五秒的横屏单镜头，镜头向前，直接导出成片")
    assert only_publish("摄像机从左向右移动，不要添加字幕。导出")
    assert not only_publish("生成五秒的横屏单镜头，片尾淡出并加个标题")
    assert not only_publish("生成一段视频。全部镜头提亮10%")
    assert not only_publish("Generate a rainy street, then add a title and a fade.")
    assert not only_publish("用 Remotion 生成后截取前两秒")


def test_narrative_uses_matching_boundary_subtitles_without_disclosing_file_order():
    from camcat.agent.narrative import BoundaryCaptions
    from videostudio.code_sequence import story_cards

    subtitle = "We arrived just in time."
    shots = [
        {"name": "files/10.mov", "shot": 1, "description": "arrive", "dialogue": "hello"},
        {"name": "files/20.mov", "shot": 2, "description": "enter", "dialogue": ""},
        {"name": "files/30.mov", "shot": 3, "description": "walk", "dialogue": ""},
    ]
    blocks, cards = story_cards(
        shots,
        {
            "1": BoundaryCaptions(opening_text=subtitle),
            "2": BoundaryCaptions(),
            "3": BoundaryCaptions(closing_text=subtitle),
        },
    )
    assert set(blocks.values()) == {("3", "1"), ("2",)}
    assert "files/" not in str(cards)
    walk = next(card for card in cards if len(card["sources_in_fixed_order"]) == 2)
    assert blocks[walk["block_id"]] == ("3", "1")
    sources = walk["sources_in_fixed_order"]
    assert [source["description"] for source in sources] == ["walk", "arrive"]
    assert all("shot" not in source for source in sources)
    assert sources[1]["dialogue"] == "hello"


def test_chronological_reorder_of_originals_preserves_every_shot():
    from videostudio.code_run import check_intent, is_sequence
    from videostudio.program import execute

    text = "按照剧情把全部原片排成完整的故事，保留原声。"
    assert is_sequence(text)
    with pytest.raises(AgentInputError):
        check_intent(session().state, execute("arrange([3,1])", [{}] * 3), text, False)
    assert not is_sequence("按剧情选出最精彩的两个镜头")


def test_after_reordering_target_the_actual_darkest_source_and_keep_transition_duration():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    shots = [{"shot": 1, "luma": 87}, {"shot": 2, "luma": 160}, {"shot": 3, "luma": 145}]
    brief = "只给平均画面亮度最低的镜头提亮10%，前两个镜头之间加0.5秒叠化"
    for n, duration in [(1, 0.5), (2, 0.8), (2, None)]:
        code = f"arrange([3,1,2])\nedit('brightness',shot={n},level=1.1)"
        if duration:
            code += f"\nedit('set_transition',shot=1,duration_s={duration})"
        with pytest.raises(AgentInputError):
            check_intent(session().state, execute(code, shots), brief, False, shots)
    correct = execute(
        "arrange([3,1,2])\nedit('brightness',shot=2,level=1.1)\n"
        "edit('set_transition',shot=1,duration_s=0.5)",
        shots,
    )
    check_intent(session().state, correct, brief, False, shots)


def test_direct_tool_call_lines_can_carry_json_padding_without_affecting_loop_bodies():
    from videostudio.code_run import Script

    edit = "edit('brightness',shot=1,level=1.1)"
    assert Script(lines=["arrange([2,1])", "   " + edit]).code == "arrange([2,1])\n" + edit
    assert Script(lines=["if False:", "    " + edit]).code == "if False:\n    " + edit


def test_planned_order_renumbers_evidence_before_running_conditional_python():
    from videostudio.code_run import ordered_program, reordered_facts
    from videostudio.program import execute

    shots = [{"shot": 1, "luma": 87}, {"shot": 2, "luma": 160}, {"shot": 3, "luma": 145}]
    order = [3, 1, 2]
    assert reordered_facts(shots, order) == [
        {"shot": 1, "luma": 145},
        {"shot": 2, "luma": 87},
        {"shot": 3, "luma": 160},
    ]
    edit = (
        "for s in shots:\n    if s['luma'] < 90:\n"
        "        edit('brightness',shot=s['shot'],level=1.1)"
    )
    proposal = execute(ordered_program(order, edit), shots)
    assert proposal.order == order
    assert proposal.effects.actions[0].shot == 2
    assert shots[0]["shot"] == 1


def test_compiling_a_verified_full_order_keeps_every_member_of_a_linked_block():
    from videostudio.code_run import first_story_program
    from videostudio.program import execute

    order = [8, 6, 4, 2, 1, 9, 3, 7, 5, 11, 12, 13, 10]
    text = first_story_program({"story": "An arrival", "recommended_order": order}, len(order))
    assert text and execute(text, [{}] * len(order)).order == order
    assert first_story_program({"story": "An arrival", "recommended_order": order[:-1]}, 13) is None
    assert first_story_program({"recommended_order": order}, len(order)) is None


def test_short_blend_is_checked_in_frames_not_reconstructed_from_sparse_samples():
    from videostudio.code_run import visual_goal

    prompt = visual_goal("先拍花，再拍茶。两个镜头之间加0.5秒叠化。导出成片。")
    assert "先拍花" in prompt and "再拍茶" in prompt
    assert "叠化" not in prompt


def test_ranked_story_supplies_every_shot_once_after_a_partial_order():
    from videostudio.code_sequence import story_ranks

    blocks = {"a": ("3", "2"), "b": ("1",), "c": ("4",)}
    assert story_ranks(blocks, {"a": 5, "b": 1, "c": 10}) == [1, 3, 2, 4]
    with pytest.raises(ValueError):
        story_ranks(blocks, {"a": 1, "b": 0})


@pytest.mark.parametrize(
    ("instruction", "image", "enabled", "length", "expected"),
    [
        ("摄像机从左往右横向平移", False, True, 3, "slide_right"),
        ("镜头向左平移", False, True, 4, "slide_left"),
        ("镜头向左平移", True, True, 4, None),
        ("镜头向左平移", False, False, 4, None),
        ("镜头向左平移", False, True, 6, None),
        ("镜头向左平移，不要运镜参考", False, True, 3, None),
        ("镜头固定，演员向左移动", False, True, 3, None),
    ],
)
def test_tracking_repair_uses_a_directed_depth_guide_only_when_supported(
    instruction, image, enabled, length, expected
):
    from videostudio.production import tracking_repair

    assert (
        tracking_repair(
            instruction,
            instruction,
            has_image=image,
            enabled=enabled,
            duration_us=length * 1_000_000,
        )
        == expected
    )


def test_tracking_check_rejects_a_verified_static_or_reversed_shot_only():
    from camcat.services.visual_edit_review import tracking_fault

    def windows(dx, coverage):
        return [
            {"image_dx_pct_s": dx, "upper_dx_pct_s": dx, "lower_dx_pct_s": dx, "coverage": coverage}
            for _ in range(3)
        ]

    assert tracking_fault(windows(0, 1), "slide_right")
    assert tracking_fault(windows(9, 1), "slide_right")
    assert not tracking_fault(windows(-4, 1), "slide_right")
    assert not tracking_fault(windows(0, 0.3), "slide_right")
    assert not tracking_fault([{"coverage": 1}] * 3, "slide_right")
    assert not tracking_fault([], "slide_right")


def test_failed_regeneration_keeps_the_last_screened_draft_without_hiding_input_errors():
    from videostudio.director import failed_retake
    from videostudio.quality import Finding

    issue = Finding(
        kind="visual_mismatch", shot=1, segment_id="s", start_s=0, end_s=2, evidence="方向相反"
    )
    exc = AgentInputError("生成任务没有产出可用视频。", code="generation_provider")
    trial = failed_retake("generate_video", issue, [issue], exc)
    assert trial and not trial.accepted and trial.remaining == [issue]
    assert "生成" in trial.reason
    assert failed_retake("replace_clip", issue, [issue], exc) is None
    invalid = AgentInputError("原片已过期。", code="expired")
    assert failed_retake("generate_video", issue, [issue], invalid) is None


@pytest.mark.parametrize(
    ("brief", "expected"),
    [
        ("先展示锦鲤，再展示桌上的白杯，只用上传素材。", ["锦鲤", "桌上的白杯"]),
        ("改成先拍海边，然后拍远山，最后拍落日。", ["海边", "远山", "落日"]),
        ("先看城市夜景，接着切到清晨的海边。", ["城市夜景", "清晨的海边"]),
        ("给第一个镜头加上标题「先拍花，再拍鸟」", []),
        ("先提亮10%，再导出。", []),
        ("不要先拍叶子，再拍花。", []),
        ("先剪短第一个镜头，然后加字幕。", []),
    ],
)
def test_story_goals_for_an_existing_cut_follow_the_new_brief(brief, expected):
    from videostudio.production import requested_pictures

    assert requested_pictures(brief) == expected


def test_sound_cuts_use_waveform_overlap_in_either_upload_order_and_ignore_silence():
    import numpy as np
    from scipy.signal import chirp
    from videostudio.sound_cuts import audio_chains, edge

    t = np.arange(28000) / 16000.0
    recording = 0.18 * (chirp(t, 280, 1.6, 5400) + chirp(t, 3000, 1.7, 150, "quadratic"))
    clips = [recording[17200:], recording[:9800], recording[9400:17900], np.zeros(9000)]
    edges = {i: (edge(x), edge(x[::-1])) for i, x in enumerate(clips, 1)}
    assert audio_chains(edges, full=False) == [[2, 3, 1]]
    assert audio_chains({1: edges[4], 2: edges[4]}, full=True) == []
    assert not audio_chains({i: edges[2] for i in range(1, 5)}, full=True)


def test_audio_links_handle_uncertain_matches_and_do_not_close_a_cycle():
    import numpy as np
    from videostudio.sound_cuts import chains

    # An ambiguous pair of successors should contribute no order evidence.
    ambiguous = np.array([[0, 0.74, 0.75], [0, 0, 0], [0, 0, 0]])
    assert chains(ambiguous, full=False) == []
    loop = np.array([[0, 0.73, 0], [0, 0, 0.81], [0.7, 0, 0]])
    assert chains(loop, full=True) == []
    loop[2, 0] = 0.01
    assert chains(loop, full=False) == [[1, 2, 3]]
    loop[1, 2] = 0.33
    assert chains(loop, full=False) == [[1, 2]]
    assert chains(loop, full=True) == [[1, 2, 3]]


def test_storyboard_audio_must_have_visual_support_and_only_one_complete_chain():
    from videostudio.code_sequence import corroborated_order

    options = [[2, 4, 1], [3, 7, 6], [4, 1, 5], [5, 8, 2]]
    assert corroborated_order([[4, 7, 9, 8]], options) == [4, 7, 9, 8]
    assert corroborated_order([[4, 7, 9, 1]], options) == []
    assert corroborated_order([[4, 7, 9, 8], [1, 6, 5, 2]], options) == []
    assert corroborated_order([[1, 7], [5, 8]], options) == []


def test_audio_never_breaks_a_subtitle_that_spans_a_cut():
    from videostudio.code_sequence import add_sound_evidence

    captions = (("4", "3"), ("2",), ("1",))
    assert set(add_sound_evidence(captions, [[2, 4, 3]])) == {("2", "4", "3"), ("1",)}
    assert set(add_sound_evidence(captions, [[3, 4]])) == set(captions)
    assert set(add_sound_evidence(captions, [[1, 3]])) == set(captions)


def test_review_attributes_motion_only_to_windows_inside_one_shot():
    from videostudio.code_run import storyboard_motion

    windows = [
        {"seconds": [0, 1], "coverage": 1, "image_dx_pct_s": 2, "image_dy_pct_s": -4},
        {"seconds": [1, 2], "coverage": 1, "image_dx_pct_s": 73, "image_dy_pct_s": 50},
        {"seconds": [2, 3], "coverage": 0.92, "expansion_pct_s": 1},
        {"seconds": [3, 4], "coverage": 0.35, "expansion_pct_s": 8},
        {"seconds": [4, 5], "coverage": 1, "expansion_pct_s": 3},
    ]
    assert storyboard_motion(windows, [(0.0, 1.5), (1.5, 5.0), (5.0, 5.1)]) == [
        {"shot": 1, "image_dx_pct_s": 2, "image_dy_pct_s": -4},
        {"shot": 2, "expansion_pct_s": 2},
    ]


def test_soundtrack_order_assembles_an_open_story_instead_of_disjoint_loops():
    import numpy as np
    from videostudio.sound_cuts import continuous_order

    # The locally cheapest choices form two cycles. A film needs one beginning and one end.
    cost = np.array([[0, 1, 8, 8], [2, 0, 8, 2], [9, 9, 0, 2], [9, 7, 1, 0]], dtype=float)
    assert continuous_order(cost) == [0, 1, 3, 2]
    assert continuous_order(np.zeros((4, 4))) == []


def test_soundtrack_reconstruction_requires_substantial_links_and_usable_audio():
    import numpy as np
    from videostudio.sound_cuts import edge, reconstruct_sound

    silence = edge(np.zeros(8400))
    clips = {i: (silence, silence) for i in range(1, 7)}
    assert reconstruct_sound([("1", "2"), ("3", "4"), ("5", "6")], clips) == []
    assert reconstruct_sound([("1", "2"), ("3",), ("4", "5")], {}) == []
    assert reconstruct_sound([(str(i),) for i in range(1, 7)], clips) == []


def test_submission_retry_reuses_job_identity_and_extends_only_the_read_timeout():
    from camcat.services.video_generation import submission_attempts

    attempts = submission_attempts("identity")
    assert len(attempts) == 3
    assert all(opts["headers"] == {"Idempotency-Key": "identity"} for opts in attempts)
    assert [opts["timeout"].read for opts in attempts] == [20, 40, 80]
    assert all(opts["timeout"].connect <= 10 for opts in attempts)


def test_full_take_chinese_storyboard_routes_selection_and_checks_slot_count():
    from videostudio.code_run import check_intent, is_sequence
    from videostudio.program import execute

    request = (
        "按分镜选片，每段完整保留，不加配乐。\n"
        "### 镜头 1\n- 描述：船驶向小岛。\n### 镜头 2\n- 描述：海鸥飞过。"
    )
    assert is_sequence(request)
    assert not is_sequence("完整保留画面，提亮10%")
    assert not is_sequence("加上标题「每段完整保留」")
    assert not is_sequence(request.replace("每段完整保留", "不要完整保留，每段裁剪一秒"))
    assert not is_sequence(request.replace("不加配乐", "把第一个镜头提亮10%"))
    check_intent(session().state, execute("arrange([2,1])", [{}, {}]), request, False)
    with pytest.raises(AgentInputError):
        check_intent(session().state, execute("arrange([1])", [{}, {}]), request, False)


def test_storyboard_does_not_divert_to_production_when_music_is_excluded():
    from videostudio.code_run import needs_film

    current = session().state
    empty = current.model_copy(
        update={"timeline": current.timeline.model_copy(update={"tracks": []})}
    )
    assert not needs_film(empty, "按分镜挑选片段，不加配乐。", False)
    assert needs_film(empty, "按分镜挑选片段，加上配乐。", False)
    assert needs_film(empty, "片头补拍一段海面，不加配乐。", False)
    assert not needs_film(empty, "保留原声，不要添加配乐。", False)


def test_storyboard_repair_requires_the_rendered_shot_to_contradict_the_brief():
    from camcat.agent.direction import Note, Observation, Screening
    from camcat.agent.visual_edit import VisualVerdict
    from videostudio.code_run import storyboard_critique

    board = Screening(
        shots=[
            Observation(shot=1, verdict="matches", evidence="日出"),
            Observation(shot=2, verdict="mismatch", evidence="疑似咖啡杯"),
        ],
        story="从日出切到桌上的杯子。",
        notes=[Note(shot=2, kind="pacing", evidence="建议加一段手拿起杯子的动作")],
    )
    replay = VisualVerdict(verdict="matches", evidence="白色杯子上有热气。")
    assert not storyboard_critique(board, {2: replay}).correction
    different = VisualVerdict(verdict="mismatch", evidence="街道上下着雨，没有杯子。")
    repair = storyboard_critique(board, {2: different}).correction
    assert "2" in repair and "街道" in repair and "拿起" not in repair
    with pytest.raises(AgentInputError):
        storyboard_critique(board, {})


def test_frame_program_keeps_distinct_windows_and_rebinds_the_layer():
    from camcat.domain.reducer import reduce_commands
    from videostudio.code_edit import apply_program, remember
    from videostudio.program import execute

    base = session()
    text = (
        "for frame in [3,10]:\n    edit('mono',shot=1,first_frame=frame)\n"
        "edit('pip',shot=1,source_shot=3,w=0.2,h=0.2)"
    )
    a = apply_program(base, execute(text, [{}] * 3))
    assert [v.first_frame for v in a.effects.actions] == [3, 10, None]
    cmd = remember(a, text, "shotcut", ["checked"], 1)
    saved = base.model_copy(update={"state": reduce_commands(base.state, [cmd]).project})
    b = apply_program(saved, execute("arrange([3,1,2])", [{}] * 3))
    assert [v.shot for v in b.effects.actions] == [2, 2, 2]
    assert b.effects.actions[-1].source_shot == 1
    with pytest.raises(AgentInputError):
        apply_program(saved, execute("edit('cut_clip',shot=1,start_s=1,end_s=2)", [{}] * 3))


@pytest.mark.parametrize(
    "text,bad,good",
    [
        (
            "只把第 12 帧调暗 30%",
            "edit('brightness',shot=1,level=0.7)",
            "edit('grade',shot=1,gain=0.7,first_frame=12)",
        ),
        (
            "第 13 至 35 帧变成黑白",
            "edit('mono',shot=1,first_frame=12,last_frame=35)",
            "edit('mono',shot=1,first_frame=13,last_frame=35)",
        ),
        ("加局部马赛克", "edit('mosaic',shot=1)", "edit('mosaic',shot=1,w=0.3,h=0.4)"),
        ("把背景虚化", "edit('blur',shot=1)", "edit('background_blur',shot=1)"),
        ("以 1.5 倍速播放", "edit('speed',shot=1,rate=2)", "edit('speed',shot=1,rate=1.5)"),
    ],
)
def test_explicit_frame_intent_survives_routing_and_repair(text, bad, good):
    from videostudio.code_run import check_intent, is_sequence, only_publish
    from videostudio.program import execute

    assert not only_publish(text) and not is_sequence("完整原片范围，" + text)
    with pytest.raises(AgentInputError):
        check_intent(session().state, execute(bad, [{}] * 3), text, False)
    check_intent(session().state, execute(good, [{}] * 3), text, False)


@pytest.mark.parametrize(
    "brief,tool,params",
    [
        ("只将镜头的第 1 秒到第 2 秒变为黑白，起始秒为 0，其余保持彩色。", "mono", ""),
        ("把第 1 秒到第 2 秒画面定格，保留其他画面", "freeze", ""),
        ("第1秒到第2秒以2倍速播放", "speed", ",rate=2"),
        ("仅把1到2秒的音量降低12分贝", "audio_gain", ",db=-12"),
    ],
)
def test_repair_criteria_reject_shifted_time_boundaries(brief, tool, params):
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    state = session().state
    for timing in ["", ",start_s=0,end_s=1", ",first_frame=1,last_frame=30"]:
        proposal = execute(f"edit('{tool}',shot=1{params}{timing})", [{}] * 3)
        with pytest.raises(AgentInputError, match="start_s"):
            check_intent(state, proposal, brief, False)
    for timing in [",start_s=1,end_s=2", ",first_frame=31,last_frame=60"]:
        proposal = execute(f"edit('{tool}',shot=1{params}{timing})", [{}] * 3)
        check_intent(state, proposal, brief, False)


def test_centered_box_and_named_position_use_top_left_coordinates():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    state = session().state
    for label, x, y in [("正中间", 0.25, 0.25), ("左上角", 0, 0), ("右下角", 0.5, 0.5)]:
        prompt = f"仅模糊画面{label}的区域，宽高各占一半。"
        for left, top in ((x, y), (0.5 - x, 0.5 - y), (0.5, 0.5)):
            code = f"edit('blur',shot=1,x={left},y={top},w=0.5,h=0.5)"
            request = execute(code, [{}] * 3)
            if (left, top) == (x, y):
                check_intent(state, request, prompt, False)
            else:
                with pytest.raises(AgentInputError, match="左上角"):
                    check_intent(state, request, prompt, False)


def test_strict_scope_cannot_be_satisfied_by_an_unrelated_effect():
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    state = session().state
    request = execute("edit('mono',shot=1)\nedit('mirror',shot=1,first_frame=13)", [{}] * 3)
    with pytest.raises(AgentInputError):
        check_intent(state, request, "只把第 13 帧变为黑白", False)


@pytest.mark.parametrize("axis,endpoint", [("左", "to_x"), ("上", "to_y")])
def test_a_stationary_mask_does_not_pass_a_requested_pan(axis, endpoint):
    from videostudio.code_run import check_intent
    from videostudio.program import execute

    state = session().state
    brief = f"让马赛克匀速移动，{axis}边距从 10% 到 55%。"
    code = "edit('mosaic',shot=1,x=0.1,y=0.1,w=0.3,h=0.3"
    for suffix in ["", f",{endpoint}=0.4"]:
        with pytest.raises(AgentInputError, match=endpoint):
            check_intent(state, execute(code + suffix + ")", [{}] * 3), brief, False)
    check_intent(state, execute(code + f",{endpoint}=0.55)", [{}] * 3), brief, False)
