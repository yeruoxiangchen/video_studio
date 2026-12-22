"""Hold the request and the check fixed, let the real Code Agent choose the edits."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx

from scripts.frame_fx_corpus import run
from scripts.score_frame_fx import frames, verify

# These cases never submit a reference action, parameter plan, or model answer.
REQUESTS = [
    ("flower", "mono", "只将镜头的第 1 秒到第 2 秒变为黑白，起始秒为 0，其余保持彩色。"),
    ("flower", "single", "仅把第 31 帧的亮度降低 70%，其他帧保持原样。"),
    ("flower", "blur", "从第 0.5 秒到第 2.5 秒仅模糊正中间的区域，宽高各占画面一半，强度 18。"),
    ("fruit", "reverse", "这个镜头从最后一帧倒放到第一帧。"),
    (
        "fruit",
        "moving_mosaic",
        "全程做移动马赛克，宽度占 37.5%，高度占 50%，上边距 25%，"
        "左边距从 0 匀速移到 62.5%，强度 24。",
    ),
    ("aisle", "mirror", "保留竖屏，只把第 31 至 60 帧做左右镜像。"),
    ("aisle", "zoom", "全程以中心点从原始大小匀速推近到 1.6 倍。"),
    ("clock", "speed", "镜头第 1 秒到第 2 秒以 2 倍速播放，前后各 1 秒维持原速，声音同步。"),
    ("clock", "attenuate", "只将第 1 秒到第 2 秒的音量降低 12 分贝，其余音量保持不变。"),
    ("clock", "freeze", "第 1 秒到第 2 秒画面定格在第 1 秒，声音继续播放，前后正常。"),
    ("portrait_a", "background_gray", "只把人物后面的背景变成黑白，人物保持原色。"),
    (
        "portrait_a",
        "background_replace",
        "将镜头 1 的人物背景替换为镜头 2 的画面，保留人物和原声。镜头 2 只作背景。",
    ),
    (
        "flower",
        "pip",
        "用镜头 1 做主画面，让镜头 2 仅作画中画，从第 0.5 秒到 2.5 秒显示。"
        "宽高各占一半，上边距 25%，左边距从 12.5% 匀速移动到 50%。只要镜头 1 原声。",
    ),
]


def wait(client: httpx.Client, job: str) -> dict[str, Any]:
    until = time.monotonic() + 850
    while time.monotonic() < until:
        state = client.get(f"/api/v1/jobs/{job}").raise_for_status().json()
        if state["status"] == "succeeded":
            return dict(state["result"])
        if state["status"] in {"failed", "dead_letter", "cancelled"}:
            raise RuntimeError(f"{state['status']} {state.get('error', {}).get('code')}")
        time.sleep(1.5)
    raise TimeoutError("job")


def upload(client: httpx.Client, sources: list[Path]) -> str:
    with ExitStack() as stack:
        files = [
            ("files", (p.name, stack.enter_context(p.open("rb")), "video/mp4")) for p in sources
        ]
        request = client.post(
            "/api/v1/source-media", files=files, data={"analysis_mode": "keyframes"}
        )
        key = str(request.raise_for_status().json()["job_id"])
    wait(client, key)
    return key


def edit(client: httpx.Client, job: str, brief: str, dest: Path) -> dict[str, Any]:
    project = client.post(
        "/api/v1/projects", json={"name": "VideoStudio " + dest.name}
    ).raise_for_status()
    state = (
        client.post(
            "/api/v1/editing/sessions",
            json={
                "project_id": project.json()["project_id"],
                "source_job_id": job,
                "current_goal": brief,
            },
        )
        .raise_for_status()
        .json()
    )
    endpoint = f"/api/v1/editing/sessions/{state['editing_session_id']}/agent/stream"
    body = {
        "base_version": state["state_version"],
        "code_mode": True,
        "instruction": brief + " 导出视频。",
    }
    event = ""
    result = None
    with client.stream("POST", endpoint, json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            if line.startswith("data:") and event in {"failed", "completed"}:
                result = json.loads(line[5:])
                if event == "failed":
                    raise ValueError(str(result.get("message", "edit failed"))[:350])
    if not result or not result.get("render_job_id"):
        raise RuntimeError("missing automatic render")
    revision = result["session"]["state"]["metadata"]["code_revision"]
    dest.mkdir()
    (dest / "revision.json").write_text(json.dumps(revision, ensure_ascii=False, indent=2))
    rendered = wait(client, result["render_job_id"])
    if not rendered["full_decode_succeeds"] or "render" not in rendered["shotcut_tools"]:
        raise ValueError("incomplete export")
    for field, filename in (
        ("download_url", "output.mp4"),
        ("shotcut_download_url", "project.zip"),
    ):
        with client.stream("GET", rendered[field]) as download:
            download.raise_for_status()
            with (dest / filename).open("xb") as out:
                for chunk in download.iter_bytes():
                    out.write(chunk)
    return dict(
        source=revision["source"],
        attempts=revision["attempts"],
        frames=rendered["actual_frames"],
        tools=rendered["shotcut_tools"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    media = json.loads((args.sources / "sources.json").read_text())
    uploads = {}
    for clip in {c[0] for c in REQUESTS} | {"chart"}:
        run(
            args.out / (clip + ".mp4"), ["-i", str(args.sources / (clip + ".mp4")), "-vf", "fps=30"]
        )
    with httpx.Client(base_url=args.api, timeout=1200, trust_env=False) as client:
        for clip, kind, brief in REQUESTS:
            name = clip + "-" + kind
            if args.only and name not in args.only:
                continue
            row: dict[str, Any] = dict(
                name=name,
                clip=clip,
                brief=brief,
                check=kind,
                fps=30,
                group="time" if kind in {"reverse", "freeze", "speed"} else "agent",
            )
            start = time.monotonic()
            try:
                base = args.out / (clip + ".mp4")
                donor = {"pip": "chart", "background_replace": "fruit"}.get(kind)
                second = args.out / (donor + ".mp4") if donor else None
                key = (clip, donor)
                print("start", name, flush=True)
                if key not in uploads:
                    uploads[key] = upload(client, [base, second] if second else [base])
                row.update(edit(client, uploads[key], brief, args.out / name))
                row.update(
                    verify(
                        row,
                        base,
                        args.out / name / "output.mp4",
                        second,
                        media[clip]["audio"] != "silent",
                        frames(base),
                    )
                )
            except httpx.HTTPError as error:
                row.update(passed=False, error=type(error).__name__)
            except Exception as error:
                row.update(passed=False, error=str(error)[:400])
            row["elapsed"] = round(time.monotonic() - start, 2)
            with (args.out / "scores.jsonl").open("a") as output:
                print(json.dumps(row, ensure_ascii=False), file=output)
            print(name, row["passed"], row.get("error", row.get("source", ""))[:200], flush=True)


if __name__ == "__main__":
    main()
