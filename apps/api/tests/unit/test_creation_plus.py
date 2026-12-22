import pytest
from camcat.agent.direction import Board, FilmPlan, FrameSpec, Policy, direct_request
from camcat.agent.errors import AgentInputError
from videostudio.creation import (
    Grade,
    choose_grade,
    plus_requested,
    route_frame,
    shot_budget,
)
from videostudio.keyframes import frame_graph, normalize_frame


def test_only_explicit_creation_enables_plus():
    assert direct_request("自动创作 Plus，生成一条四秒短片")
    assert plus_requested("请自动创作 Plus，拍一只猫")
    assert not plus_requested("自动创作一个标题是「Plus」的片头")
    assert not plus_requested("自动创作一个 Plus 版宣传片")
    assert not Policy.read("自动创作 Plus，只用上传的素材").generate
    assert "design" not in FilmPlan.model_json_schema()["properties"]


def test_continuity_resolves_only_prev_or_existing_anchor():
    a = FrameSpec(opening="a brown bear", link="new", reference=0)
    b = FrameSpec(opening="bear closer", link="identity", reference=1)
    c = FrameSpec(opening="steps forward", link="continue", reference=2)
    Board(style="film", frames=[a, b, c]).validate_shots(3)
    with pytest.raises(AgentInputError):
        Board(style="film", frames=[a, b, c]).validate_shots(2)
    for specs in [
        [b],
        [a, b, c.model_copy(update={"reference": 1})],
        [a, b.model_copy(update={"reference": 2})],
    ]:
        with pytest.raises(AgentInputError):
            Board(style="film", frames=specs).validate_shots(len(specs))
    assert route_frame(a, uploaded=True, motion=True) == "upload"
    assert route_frame(a, uploaded=False, motion=True) == "motion"
    assert route_frame(a, uploaded=False, motion=False) == "keyframe"
    assert route_frame(c, uploaded=False, motion=True) == "continue"
    assert route_frame(b, uploaded=False, motion=False) == "identity"


def test_rejection_cannot_be_outvoted_by_appearance_or_motion():
    bad = Grade(verdict="mismatch", evidence="wrong direction", quality=5)
    ok = Grade(verdict="matches", evidence="moving", quality=3)
    assert choose_grade([bad, ok]) == 1
    assert choose_grade([ok, ok]) == 0
    assert choose_grade([ok, ok.model_copy(update={"quality": 4})]) == 1
    assert shot_budget("identity", attempt=1, maximum=2) == 2
    assert shot_budget("identity", attempt=1, maximum=1) == 1
    assert shot_budget("identity", attempt=2, maximum=2) == 1
    assert shot_budget("keyframe", attempt=1, maximum=2) == 1


def test_comfy_graph_preserves_pairing_and_rejects_non_images():
    args = dict(checkpoint="sd.safetensors", prompt="a cat", portrait=False, seed=7)
    plain = frame_graph(**args)
    edit = frame_graph(**args, reference="a.png")
    assert plain["latent"]["class_type"] == "EmptyLatentImage"
    assert edit["latent"]["class_type"] == "VAEEncode"
    assert edit["image"]["inputs"]["image"] == "a.png [temp]"
    assert 0 < edit["sample"]["inputs"]["denoise"] < 1
    assert plain["save"]["class_type"] == "PreviewImage"
    assert plain["sample"]["inputs"]["seed"] == 7
    with pytest.raises(AgentInputError):
        normalize_frame(b"bad", portrait=False)


def test_failed_still_feedback_changes_the_still_prompt_only():
    from videostudio.creation import frame_prompt

    spec = FrameSpec(opening="an orange fish", link="identity", reference=1)
    assert frame_prompt(spec, "cinema", correction="") == "an orange fish. cinema"
    value = frame_prompt(spec, "cinema", correction="a single bright orange koi, side view")
    assert value.startswith("a single bright orange koi")
    assert "cinema" in value and "an orange fish" in value


def test_candidate_lifetime_is_scoped_to_a_generated_source():
    from videostudio.creation import winner_key

    assert winner_key("temporary/localization/session/generated-video/asset.mp4") == (
        "generated/localization/session/generated-video/asset.mp4"
    )
    for key in ("temporary/user.mp4", "library/path", "temporary/localization/a/../secret.mp4"):
        with pytest.raises(AgentInputError):
            winner_key(key)


def test_explicit_continuation_or_new_view_beats_a_bad_board_link():
    from videostudio.creation import apply_links

    still = FrameSpec(opening="tea", link="new", reference=0)
    board = Board(style="film", frames=[still, still, still])
    request = "自动创作 Plus，第二镜从上一镜尾帧接着拍。第三个镜头沿用第一镜的主体换机位。"
    chosen = apply_links(board, request)
    assert [(s.link, s.reference) for s in chosen.frames] == [
        ("new", 0),
        ("continue", 1),
        ("identity", 1),
    ]
    assert apply_links(board, "第二镜不要续拍，字幕「第三镜从上一镜尾帧接着拍」") == board
    with pytest.raises(AgentInputError):
        apply_links(board, "第二镜沿用第三镜的主体")


def test_closeup_composition_uses_subject_extent_and_film_aspect():
    from videostudio.creation import Focus, closeup_requested

    assert closeup_requested("同一款产品的特写")
    assert closeup_requested("cut to a close-up")
    assert not closeup_requested("保持中景，不要特写")
    left, top, right, bottom = Focus(left=180, top=520, right=545, bottom=865).crop(1024, 576)
    assert 0 <= left < 184 and 558 <= right <= 1024
    assert 0 <= top < 300 and 499 <= bottom <= 576
    assert abs((right - left) / (bottom - top) - 16 / 9) < 0.01
    assert 1.25 < 1024 / (right - left) < 2.1
    assert Focus(left=0, top=0, right=999, bottom=999).crop(1024, 576) == (0, 0, 1024, 576)
    with pytest.raises(AgentInputError):
        Focus(left=400, top=100, right=100, bottom=500).crop(1024, 576)


def test_uploaded_still_is_not_a_required_original_video():
    rules = Policy.read("自动创作 Plus，第一个镜头用上传的参考图，第二个镜头用原片")
    assert rules.sources.get(1) == "generate"
    assert rules.sources.get(2) == "project"
    assert Policy.read("自动创作 Plus，第一镜头使用上传的视频").sources[1] == "project"


def test_candidate_assessment_does_not_promote_invented_camera_details_to_requirements():
    from videostudio.creation import assessment_prompt

    brief = "第二镜切换为茶壶的近景"
    prompt = assessment_prompt(brief, "红茶壶的近景，背景浅景深，微距镜头", frozen=False)
    assert brief in prompt
    assert "optional" in prompt


def test_studio_subject_stays_inside_closeup_even_if_vlm_misplaces_it():
    import numpy as np
    from PIL import Image
    from videostudio.creation import Focus, refine_focus

    estimate = Focus(left=200, top=250, right=540, bottom=600)
    pixels = np.full((288, 512, 3), 166, dtype=np.uint8)
    assert refine_focus(Image.fromarray(pixels), estimate) == estimate
    pixels[150:251, 96:278] = (10, 132, 245)
    box = refine_focus(Image.fromarray(pixels), estimate)
    assert box.top >= 500 and box.bottom > 840
    x, y, right, bottom = box.crop(512, 288)
    assert x < 96 and y < 150 and right > 278 and bottom > 251
    pixels[:20] = (0, 255, 0)
    assert refine_focus(Image.fromarray(pixels), estimate) == estimate


def test_still_check_uses_original_request_and_not_just_the_designed_details():
    from videostudio.creation import still_question

    spec = FrameSpec(opening="extreme macro, handle texture", link="identity", reference=1)
    goal = "第二镜切换为同一把壶的近景"
    prompt = still_question(spec, goal, 2, compare=True)
    assert goal in prompt and "optional" in prompt
    assert "larger" in prompt and "RIGHT" in prompt


def test_each_review_reads_the_same_numbered_request_without_planner_embellishments():
    from videostudio.creation import assessment_prompt, request_for_shot, still_question

    brief = "自动创作 Plus。第一镜用参考图，展示茶壶。第二镜切换角度，沿用第一镜的壶，拍近景。"
    invented = "微距拍摄壶嘴纹理"
    assert request_for_shot(brief, 1, invented) == "第一镜用参考图，展示茶壶"
    assert request_for_shot(brief, 2, invented) == "第二镜切换角度，沿用第一镜的壶，拍近景"
    assert request_for_shot("字幕「第二镜：微距」", 2, "show the cup") == "show the cup"
    assert request_for_shot("第一镜红色，第二镜蓝色。", 2, "yellow") == "第二镜蓝色"
    frame = FrameSpec(opening=invented, link="identity", reference=1)
    assert invented not in still_question(frame, brief, 2, compare=True)
    assert invented not in assessment_prompt(brief, invented, frozen=False, shot=2)


def test_link_in_second_clause_belongs_to_the_named_shot():
    from videostudio.creation import apply_links

    still = FrameSpec(opening="cup", link="new", reference=0)
    board = Board(style="film", frames=[still, still, still])
    brief = "第二镜切换角度，沿用第一镜的同一只杯子，拍近景。第三镜换场景，不要沿用第二镜的杯子。"
    result = apply_links(board, brief)
    assert (result.frames[1].link, result.frames[1].reference) == ("identity", 1)
    assert result.frames[2].link == "new"


def test_replacing_the_subject_breaks_unrequested_image_links_but_preserves_continuity():
    from videostudio.creation import apply_links

    board = Board(
        style="a wooden table, natural light",
        frames=[
            FrameSpec(opening="white cup", link="new", reference=0),
            FrameSpec(opening="green apple", link="identity", reference=1),
        ],
    )
    goal = "只把第二个镜头改为青苹果。第一个镜头保留白杯。第二个镜头重新生成一颗青苹果。"
    second = apply_links(board, goal).frames[1]
    assert (second.link, second.reference) == ("new", 0)
    for brief in [
        "只把第二个镜头改为第一镜的特写。",
        "只把第二个镜头改成同一只杯子的侧面。",
        "第二镜不要换成苹果。",
    ]:
        assert apply_links(board, brief).frames[1].link == "identity"
    assert apply_links(board, "第二镜换成上一镜尾帧续拍。").frames[1].link == "continue"


def test_candidate_review_compares_only_linked_shots_to_the_reference():
    from videostudio.creation import assessment_prompt

    args = dict(
        brief="第二镜沿用第一镜的主体，切换角度", description="new angle", shot=2, frozen=False
    )
    pair = assessment_prompt(**args, compare=True)
    assert "LEFT" in pair and "RIGHT" in pair
    assert "structure" in pair and "angle" in pair
    assert "LEFT" not in assessment_prompt(**args)
