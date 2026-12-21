"""Local tools only handle affirmative, scoped timeline requests."""

import pytest

pytest.importorskip("mcp")


@pytest.mark.parametrize(
    "request_text",
    [
        "不要裁剪第一个镜头。",
        "字幕写着「裁剪第一个镜头」，这句话是什么意思？",
        "把这些素材自动剪辑成15秒视频，加上字幕。",
        "生成一段3秒的视频，再添加字幕。",
        "帮我找一个素材替换开头，然后截取第1到第3秒。",
    ],
)
def test_other_workflows_stay_with_general_planner(request_text):
    from videostudio.live import eligible

    assert not eligible(request_text)


@pytest.mark.parametrize(
    "request_text",
    [
        "把第1个镜头裁剪到0.4秒至3.4秒。",
        "在第0秒到0.3秒添加字幕「春天」，然后导出视频。",
        "把第1个镜头替换成第2个镜头的素材。",
        "先在第一个镜头后面插入0.2秒的叠化。",
        "Trim shot 1 from 0.2s to 1.5s.",
    ],
)
def test_exact_shot_and_caption_edits_are_candidates(request_text):
    from videostudio.live import eligible

    assert eligible(request_text)


def test_exact_caption_and_optional_export_never_require_another_search():
    from videostudio.live import _literal_caption

    assert _literal_caption("在第0秒到0.3秒添加字幕「春天」，然后导出视频。") == {
        "tool": "add_subtitle",
        "text": "春天",
        "start_s": 0.0,
        "end_s": 0.3,
    }
    assert _literal_caption("在第0秒到0.3秒添加字幕「春天」，然后调色。") is None
    assert _literal_caption("在第0秒到0.3秒添加字幕「春天」，再添加字幕「花开」。") is None
    assert _literal_caption("不要在第0秒到0.3秒添加字幕「春天」。") is None
