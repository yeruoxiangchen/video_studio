"""A real Monty child, real Shotcut MCP, a licensed CC0 video and a decoded export."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from camcat.agent.errors import AgentInputError
from camcat.agent.trace import capture_tools
from camcat.rendering.fingerprint import probe_json
from videostudio.shotcut import Cut, render

pytestmark = [
    pytest.mark.integration,
    pytest.mark.external,
    pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_MELT_BIN"), reason="needs melt and Shotcut MCP"),
]


def run(tmp_path, source):
    from videostudio.direct import execute_direct

    path = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    clips = [Cut(path, 0, 1.5), Cut(path, 2, 3.5)]
    return execute_direct(source, [{}, {}], tmp_path / "project", clips, 320, 180, 24)


def test_monty_reads_the_changed_external_project_and_reuses_its_ids(tmp_path):
    proposal = run(
        tmp_path,
        """
a,b = shotcut('get_timeline')['clips']
if 'clip_path' in a or 'project_path' in shotcut('project_info'):
    raise ValueError('leaking paths')
shotcut('move_clip',producer_id=b['producer_id'],to_position=1)
first = shotcut('get_timeline')['clips'][0]
if first['producer_id'] == b['producer_id']:
    shotcut('apply_filter', producer_id=first['producer_id'],
            filter_name='brightness',params={'level':1.12})
if 'brightness' in shotcut('get_timeline')['clips'][0]['filters']:
    shotcut('set_transition',from_producer_id=b['producer_id'],
            to_producer_id=a['producer_id'],duration_s=0.25)
""",
    )
    assert proposal.order == [2, 1]
    assert [(a.tool, a.shot) for a in proposal.effects.actions] == [
        ("brightness", 1),
        ("set_transition", 1),
    ]
    assert proposal.shotcut_calls == [
        "get_timeline",
        "project_info",
        "move_clip",
        "get_timeline",
        "apply_filter",
        "get_timeline",
        "set_transition",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "shotcut('render',output_path='other.mp4')",
        "shotcut('get_timeline',project_name='other')",
        "shotcut('remove_clip',producer_id='unknown')",
        "shotcut('apply_filter',producer_id=pid,filter_name='brightness',params={'level':9})",
        "shotcut('apply_filter',producer_id=pid,filter_name='brightness',params={'level':1},extra=1)",
    ],
)
def test_native_rejection_cannot_be_caught_and_committed(tmp_path, bad):
    with pytest.raises(AgentInputError):
        run(
            tmp_path,
            "pid=shotcut('get_timeline')['clips'][0]['producer_id']\ntry:\n    "
            + bad
            + "\nexcept Exception:\n    pass\nedit('mono',shot=1)",
        )


def test_external_mutations_emit_trace_and_clip_local_time(tmp_path):
    with capture_tools() as trace:
        result = run(
            tmp_path,
            """
a,b = shotcut('get_timeline')['clips']
shotcut('remove_clip',producer_id=a['producer_id'])
shotcut('trim_clip',producer_id=b['producer_id'],in_s=2.25,out_s=3.25)
duration = shotcut('project_info')['duration_s']
shotcut('append_text_overlay', text="Hello",start_s=0,end_s=duration)
""",
        )
    assert [r["tool"] for r in trace if r["status"] == "completed"] == result.shotcut_calls
    assert result.order == [2]
    assert result.edits == [{"tool": "cut_clip", "shot": 1, "start_s": 0.25, "end_s": 1.25}]
    assert result.effects.actions[0].end_s == 1


@pytest.mark.parametrize("expr", ["frame[:,:,0]", "frame", "frame.astype(np.float32)/0"])
def test_no_invalid_or_empty_pixel_change_reaches_delivery(tmp_path, expr):
    from videostudio.program import execute

    code = "def effect(frame,t):\n    return " + expr + "\nedit('python_fx',shot=1)"
    plan = execute(code, [{}]).effects
    path = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    with pytest.raises(ValueError, match="effect"):
        render(tmp_path / "failed", [Cut(path, 0, 0.5)], plan, width=320, height=180, fps=24)
    assert not (tmp_path / "failed/shotcut.zip").exists()


def test_unlisted_python_effect_runs_alongside_mcp_and_preserves_audio(tmp_path):
    source = """def effect(frame, t):
    h,w = frame.shape[:2]
    m = np.arange(w) < (0.2 + t * 0.4) * w
    return np.where(m[None,:,None], cv2.bitwise_not(frame), frame)
pid = shotcut('get_timeline')['clips'][0]['producer_id']
shotcut('apply_filter',producer_id=pid,filter_name='volume',params={'level':-3})
edit('python_fx', shot=1,start_s=0.25,end_s=1.25)"""
    proposal = run(tmp_path, source)
    path = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    result = render(
        tmp_path / "take", [Cut(path, 0, 1.5)], proposal.effects, width=320, height=180, fps=24
    )
    assert result.frames == 36
    assert result.timeline["pixels"][0]["x"] < 0.35
    from videostudio.frame_review import check_placement

    assert result.timeline["pixels"][0]["width_rate"] == pytest.approx(0.4, abs=0.01)
    check_placement("宽度每秒增加画宽的40%", result.timeline["pixels"])
    with pytest.raises(AgentInputError, match="宽度"):
        check_placement("宽度每秒增加画宽的20%", result.timeline["pixels"])
    assert "apply_filter" in result.tools
    assert any(s["codec_type"] == "audio" for s in probe_json(result.movie)["streams"])
    cap = cv2.VideoCapture(str(result.movie))
    original = cv2.VideoCapture(str(path))
    try:
        for i in [1, 12, 24, 33]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            original.set(cv2.CAP_PROP_POS_MSEC, 1000 * i / 24)
            actual, ref = cap.read()[1], cv2.resize(original.read()[1], (320, 180))
            expected = ref.copy()
            if 6 <= i < 30:
                expected[:, : round(320 * (0.2 + i / 24 * 0.4))] = (
                    255 - ref[:, : round(320 * (0.2 + i / 24 * 0.4))]
                )
            assert np.abs(actual.astype(float) - expected).mean() < 12
    finally:
        cap.release()
        original.release()


def test_measured_bottom_overlay_rejects_a_top_request_before_visual_review(tmp_path):
    from videostudio.frame_review import check_placement
    from videostudio.program import execute

    code = """def effect(frame,t):
    frame[-20:,:] = (0,0,255)
    return frame
edit('python_fx',shot=1)"""
    plan = execute(code, [{}]).effects
    path = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    result = render(tmp_path / "take", [Cut(path, 0, 0.5)], plan, width=320, height=180, fps=24)
    samples = result.timeline["pixels"]
    assert samples[0]["y"] > 0.9
    with pytest.raises(AgentInputError, match="顶部"):
        check_placement("在画面顶部加条纹", samples)
    with pytest.raises(AgentInputError, match="宽度"):
        check_placement("底部条纹的宽度每秒增加画宽的20%", samples)
    check_placement("在底部加条纹", samples)
    check_placement("从顶部移动到底部", samples)


def test_channel_measurements_distinguish_bgr_and_shift_direction_on_a_real_frame():
    from videostudio.frame_review import check_pixels, pixel_metrics

    path = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    capture = cv2.VideoCapture(str(path))
    try:
        frame = capture.read()[1]
    finally:
        capture.release()
    shifted = frame.copy()
    wrong = frame.copy()
    h, w = wrong.shape[:2]
    cv2.circle(wrong, (w // 2, h // 2), 80, (0, 255, 255), -1)
    request = "画面正中心叠加一圈亮黄色圆环，圆内保留原画。"
    with pytest.raises(AgentInputError, match="中心"):
        check_pixels(request, [pixel_metrics(frame, wrong, request)])
    shifted[:, :, 0] = np.roll(frame[:, :, 0], 24, axis=1)
    shifted[:, :, 2] = np.roll(frame[:, :, 2], -24, axis=1)
    colors = "红色通道向左平移，蓝色通道向右移动"
    samples = [pixel_metrics(frame, shifted, colors)]
    check_pixels(colors, samples)
    with pytest.raises(AgentInputError, match="通道"):
        check_pixels("红色通道向右平移", samples)
    for channel in [0, 2]:
        painted = frame.copy()
        painted[:100, :] = 0
        painted[:100, :, channel] = 255
        prompt = "在顶部画纯红色长条"
        data = [pixel_metrics(frame, painted, prompt)]
        if channel == 0:
            with pytest.raises(AgentInputError, match="红色"):
                check_pixels(prompt, data)
        else:
            check_pixels(prompt, data)


def test_bounded_iteration_modifies_alternating_rows(tmp_path):
    from videostudio.program import execute

    code = """def effect(frame,t):
    h,w = frame.shape[:2]
    for i in range(4):
        frame[i*h//4:(i+1)*h//4,:,1] = 255*(i%2)
    return frame
edit('python_fx',shot=1)"""
    path = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    plan = execute(code, [{}]).effects
    result = render(
        tmp_path / "iteration", [Cut(path, 0, 0.5)], plan, width=320, height=180, fps=24
    )
    capture = cv2.VideoCapture(str(result.movie))
    try:
        signal = capture.read()[1][22::45, :, 1].mean(axis=1)
        assert signal.tolist() == pytest.approx([0, 255, 0, 255], abs=12)
    finally:
        capture.release()


def test_native_program_reduces_to_domain_commands_without_an_internal_mcp_roundtrip(tmp_path):
    from camcat.agent.visual_edit import primary_segments
    from videostudio.code_edit import apply_program
    from videostudio.direct import execute_direct
    from videostudio.draft import local_session

    root = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"])
    name = "mdn-cc0-flower.mp4"
    base = local_session(root, [name, name])
    cuts = [Cut(root / name, 0, s.source_duration_us / 1e6) for s in primary_segments(base.state)]
    program = """clips=shotcut("get_timeline")["clips"]
pid=clips[1]["producer_id"]
shotcut("move_clip",producer_id=pid,to_position=1)
shotcut("trim_clip",producer_id=pid,in_s=0.5,out_s=2.5)"""
    with capture_tools() as trace:
        proposal = execute_direct(program, [{}, {}], tmp_path / "project", cuts, 320, 180, 30)
        draft = apply_program(base, proposal)
    assert [r["tool"] for r in trace] == ["get_timeline", "move_clip", "trim_clip"]
    first = primary_segments(draft.state)[0]
    assert (first.source_id, first.source_start_us, first.source_duration_us) == (
        "video-2",
        500000,
        2000000,
    )
