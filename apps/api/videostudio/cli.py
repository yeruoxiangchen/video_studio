"""videostudio local editor and optional workstation commands."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from camcat.resolve.agent import revise
from camcat.resolve.assembly import AssemblyReceipt, RenderJob
from camcat.resolve.client import ResolveClient, ResolveSettings
from camcat.resolve.context import ResolveError, ResolveTimeline, prepare_edit
from camcat.resolve.headless import launch_headless
from camcat.resolve.overlay import OverlayPlan
from camcat.resolve.stage import stage_overlay
from camcat.schemas import EditingSessionResponse
from pydantic import BaseModel, ValidationError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="videostudio", description="videostudio 本地剪辑、MCP 服务和可选的达芬奇联动"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("review", "分层审片并更新本地记忆"),
        ("review-serve", "只读审片 MCP 服务"),
    ):
        film = commands.add_parser(name, help=description)
        film.add_argument("--video", required=True, type=Path)
        film.add_argument("--memory", required=True, type=Path)
        if name == "review":
            film.add_argument("--brief", required=True)
            film.add_argument("--srt", type=Path)
    init = commands.add_parser("init", help="按输入顺序从本地视频建立草稿")
    init.add_argument("--session", required=True, type=Path, help="新建的草稿 JSON 路径")
    init.add_argument("--media-root", required=True, type=Path, help="素材根目录")
    init.add_argument("--video", required=True, action="append", help="相对路径，可重复")
    narrated = commands.add_parser("narrate", help="根据旁白和多素材自动分镜、合成和审片")
    narrated.add_argument("--reel", required=True, type=Path)
    narrated.add_argument("--media-root", required=True, type=Path)
    narrated.add_argument("--output-dir", required=True, type=Path)
    retime = commands.add_parser("retime", help="用自然语言调整单层文字出现时机，另存时间线")
    retime.add_argument("--timeline", type=Path, required=True)
    retime.add_argument("--instruction", required=True)
    retime.add_argument("--output", type=Path, required=True)
    compose = commands.add_parser("compose", help="按分层时间线合成音视频、图片和动效文字")
    compose.add_argument("--timeline", type=Path, required=True)
    compose.add_argument("--media-root", type=Path, required=True)
    compose.add_argument("--output-dir", type=Path, required=True)
    shotcut = commands.add_parser("shotcut", help="通过外部 Shotcut MCP 直接处理本地视频")
    shotcut.add_argument("--media-root", required=True, type=Path, help="本地素材目录")
    shotcut.add_argument(
        "--video", required=True, action="append", help="按顺序加入的相对路径，可重复"
    )
    shotcut.add_argument("--plan", type=Path, help="操作清单 JSON，省略时按原顺序拼接")
    shotcut.add_argument("--output-dir", required=True, type=Path, help="存放 MP4 和 ZIP 的新目录")
    commands.add_parser("status", help="检查原生 MCP 工具和 Resolve 状态")
    commands.add_parser("headless", help="在 Linux 前台启动已安装的 Resolve Studio（-nogui）")
    probe = commands.add_parser("probe", help="通过只读脚本检查应用版本与工程，无需时间线")
    probe.add_argument("--wait", type=int, default=0, help="最多等待应用启动的秒数（0 到 300）")
    project = commands.add_parser("open-project", help="打开工程库当前文件夹中的已有工程")
    project.add_argument("--project", required=True, help="完整的目标工程名称")
    project.add_argument("--from-id", help="显式允许从指定工程切换，传入 probe 返回的工程 ID")
    commands.add_parser("inspect", help="读取当前项目、时间线和播放头下的视频片段")
    export = commands.add_parser("export", help="在本地导出预览、镜头、音频分轨和字幕")
    export.add_argument("--session", required=True, type=Path, help="剪辑会话 JSON 或 -")
    export.add_argument("--media-root", required=True, type=Path, help="本地素材根目录")
    export.add_argument("--output-dir", required=True, type=Path, help="新建交付目录")
    bundle = argparse.ArgumentParser(add_help=False)
    bundle.add_argument("--session", required=True, type=Path, help="最新剪辑会话 JSON 或 -")
    bundle.add_argument("--bundle", required=True, type=Path, help="export 创建的交付目录")
    package = commands.add_parser("package", parents=[bundle], help="打包为可导入的 OTIOZ 时间线")
    package.add_argument("--output-dir", type=Path, required=True, help="新建时间线交付目录")
    tools = argparse.ArgumentParser(add_help=False)
    tools.add_argument("--session", required=True, type=Path, help="本地草稿 JSON")
    mode = tools.add_mutually_exclusive_group(required=True)
    mode.add_argument("--media-root", type=Path, help="直接使用本地素材剪辑")
    mode.add_argument("--bundle", type=Path, help="读取已有的离线交付包")
    tools.add_argument("--workspace", type=Path, help="启用本地编辑并保存版本记录")
    tools.add_argument("--visual-search", action="store_true", help="用本机 Qwen3-VL 检索当前镜头")
    tools.add_argument("--output-dir", type=Path, help="允许按版本渲染成片，交付包模式下打包 OTIOZ")
    tools.add_argument("--allow-assemble", metavar="PROJECT", help="允许写入指定的达芬奇测试工程")
    commands.add_parser("serve", parents=[tools], help="启动本地 MCP 服务")
    call = commands.add_parser("call", parents=[tools], help="用 JSON 参数调用一次 MCP 工具")
    call.add_argument("tool", help="如 get_timeline 或 render_video")
    call.add_argument("--args", default="{}", help="工具参数 JSON 对象")
    ask = commands.add_parser("ask", parents=[tools], help="用本地多模态模型调用 videostudio MCP")
    ask.add_argument("--instruction", required=True, help="描述剪辑或交付需求")
    assemble = commands.add_parser(
        "assemble", parents=[bundle], help="将交付包组装到达芬奇新时间线"
    )
    assemble.add_argument("--project", required=True, help="当前达芬奇工程的完整名称")
    render = commands.add_parser("render", help="为已组装时间线创建并启动单个本地渲染任务")
    render.add_argument("--receipt", required=True, type=Path, help="assemble 输出的回执 JSON")
    render.add_argument("--preset", required=True, help="达芬奇本地渲染预设名称")
    render.add_argument("--output-dir", required=True, type=Path, help="渲染时新建的目录")
    status = commands.add_parser("render-status", help="读取指定渲染任务的状态")
    status.add_argument("--job", required=True, type=Path, help="render 输出的任务 JSON")
    source = argparse.ArgumentParser(add_help=False)
    source.add_argument(
        "--session", required=True, type=Path, help="剪辑会话响应 JSON，用 - 读取管道"
    )
    source.add_argument("--snapshot", type=Path, help="离线使用 inspect 已保存的时间线 JSON")
    prepare = commands.add_parser(
        "prepare", parents=[source], help="生成 videostudio 改稿请求 JSON"
    )
    prepare.add_argument("--instruction", required=True, help="含「当前镜头」的改稿指令")
    output = argparse.ArgumentParser(add_help=False)
    output.add_argument("--output-dir", type=Path, required=True, help="达芬奇可长期访问的素材目录")
    inputs = output.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--media-root", type=Path, help="按 storage_key 放置原始素材的根目录")
    inputs.add_argument("--download", action="store_true", help="使用会话返回的公网 HTTPS 播放地址")
    commands.add_parser("plan", parents=[source, output], help="准备本地纯视频片段和 V2 覆盖计划")
    agent = commands.add_parser(
        "revise",
        parents=[source, output],
        help="向 videostudio 提交一次改稿并生成计划，会创建新版本",
    )
    agent.add_argument("--api-url", required=True, help="可访问的 videostudio API 根地址")
    agent.add_argument("--instruction", required=True, help="含「当前镜头」的画面替换指令")
    apply = commands.add_parser("apply", help="将已审阅的计划写入新建的达芬奇时间线副本")
    apply.add_argument("--plan", type=Path, required=True, help="plan 输出的计划 JSON")
    apply.add_argument("--session", type=Path, required=True, help="最新剪辑会话 JSON，- 表示管道")
    return parser


def _run(args: argparse.Namespace) -> BaseModel | None:
    if args.command in {"review", "review-serve"}:
        from camcat.config import get_settings
        from camcat.services.providers import ProviderError, QwenVisualAnalysisClient

        from videostudio.critic import review
        from videostudio.critic_scan import parse_srt
        from videostudio.critic_tools import Receipt
        from videostudio.critic_tools import server as review_server

        try:
            if args.command == "review-serve":
                review_server(args.video, args.memory).run(transport="stdio")
                return None
            captions = parse_srt(args.srt.read_text(encoding="utf-8-sig")) if args.srt else None
            result = review(
                QwenVisualAnalysisClient(get_settings()),
                args.video,
                args.memory,
                args.brief,
                captions,
            )
            return Receipt(
                memory=args.memory / "memory.json",
                duration=result.duration,
                overview=result.overview,
                scenes=len(result.scenes),
                replays=len(result.findings),
                pending=len(result.flags) + len(result.pending),
                stats=result.stats,
            )
        except ProviderError as exc:
            raise ResolveError("review_provider", "请检查视觉模型服务。") from exc
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise ResolveError("review_failed", "请检查审片视频、字幕和记忆目录。") from exc
    if args.command == "narrate":
        from camcat.config import get_settings
        from camcat.services.providers import ProviderError

        from videostudio.narrated import Reel
        from videostudio.reel import narrate

        try:
            return narrate(
                Reel.model_validate_json(args.reel.read_bytes()),
                args.media_root,
                args.output_dir,
                get_settings(),
            )
        except FileExistsError as exc:
            raise ResolveError("output_exists", "请指定新的输出目录。") from exc
        except ProviderError as exc:
            raise ResolveError(
                "narration_provider", "请检查旁白转录、视觉分析与剪辑模型。"
            ) from exc
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise ResolveError("narration_failed", str(exc)) from exc
    if args.command == "retime":
        from camcat.config import get_settings
        from camcat.services.providers import ProviderError, QwenChatClient

        from videostudio.composition_edit import retime

        try:
            return retime(
                args.timeline, args.instruction, args.output, QwenChatClient(get_settings())
            )
        except FileExistsError as exc:
            raise ResolveError("output_exists", "请指定新的输出文件。") from exc
        except ProviderError as exc:
            raise ResolveError("retime_failed", "请检查剪辑模型的配置和可用性。") from exc
        except (ValueError, OSError) as exc:
            raise ResolveError("retime_failed", str(exc)) from exc
    if args.command == "compose":
        from videostudio.compose import compose

        try:
            return compose(args.timeline, args.media_root, args.output_dir)
        except FileExistsError as exc:
            raise ResolveError("output_exists", "请指定新的输出目录。") from exc
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            raise ResolveError("compose_failed", str(exc)) from exc
    if args.command == "shotcut":
        try:
            from videostudio.shotcut import edit_files

            return edit_files(args.media_root, args.video, args.plan, args.output_dir)
        except ImportError as exc:
            raise ResolveError("sdk_missing", "请安装项目的 videostudio 可选依赖。") from exc
        except FileExistsError as exc:
            raise ResolveError("output_exists", "请指定新的输出目录。") from exc
        except ValidationError as exc:
            raise ResolveError("invalid_plan", "请检查镜头编号、时间和工具参数。") from exc
        except (ValueError, RuntimeError) as exc:
            raise ResolveError("shotcut_failed", str(exc)) from exc
        except (OSError, subprocess.SubprocessError, ExceptionGroup) as exc:
            raise ResolveError(
                "shotcut_failed", "请检查路径、媒体文件和 Shotcut 运行环境。"
            ) from exc
    if args.command == "init":
        from videostudio.draft import initialize

        try:
            return initialize(args.session, args.media_root, args.video)
        except (
            OSError,
            ValueError,
            OverflowError,
            KeyError,
            ZeroDivisionError,
            subprocess.SubprocessError,
        ) as exc:
            raise ResolveError("invalid_media", "请检查素材范围、视频编码和 FFprobe。") from exc
    if args.command in {"serve", "ask", "call"}:
        if ((args.workspace or args.visual_search) and args.bundle) or (
            args.media_root and args.allow_assemble
        ):
            raise ResolveError("invalid_input", "工作区用于本地素材，达芬奇组装用于已有交付包。")
        if args.session == Path("-"):
            raise ResolveError("invalid_session", "MCP 使用标准输入，请用文件指定会话。")
        try:
            if args.command == "call":
                from videostudio.planner import call, server_config

                config = server_config(
                    args.session,
                    args.bundle,
                    args.output_dir,
                    args.allow_assemble,
                    media_root=args.media_root,
                    workspace=args.workspace,
                    visual_search=args.visual_search,
                )
                return asyncio.run(call(config, args.tool, args.args))
            if args.command == "ask":
                from videostudio.planner import ask

                return asyncio.run(
                    ask(
                        args.session,
                        args.bundle,
                        args.instruction,
                        args.output_dir,
                        args.allow_assemble,
                        media_root=args.media_root,
                        workspace=args.workspace,
                        visual_search=args.visual_search,
                    )
                )
            if args.media_root:
                from videostudio.server import build_server

                server = build_server(
                    args.session,
                    args.media_root,
                    args.workspace,
                    args.output_dir,
                    visual=args.visual_search,
                )
            else:
                from camcat.resolve.server import build_server as bundle_server

                server = bundle_server(
                    args.session, args.bundle, args.output_dir, args.allow_assemble
                )
        except ImportError as exc:
            raise ResolveError("sdk_missing", "请安装项目的 videostudio 可选依赖。") from exc
        server.run(transport="stdio")
        return None
    if args.command == "headless":
        launch_headless(ResolveSettings().executable())
    if args.command == "probe":
        return asyncio.run(ResolveClient().probe(wait=args.wait))
    if args.command == "open-project":
        return asyncio.run(ResolveClient().open_project(args.project, from_id=args.from_id))
    if args.command == "status":
        return asyncio.run(ResolveClient().status())
    if args.command == "inspect":
        return asyncio.run(ResolveClient().inspect())
    if args.command in {"render", "render-status"}:
        try:
            if args.command == "render":
                receipt = AssemblyReceipt.model_validate_json(args.receipt.read_bytes())
                return asyncio.run(ResolveClient().render(receipt, args.output_dir, args.preset))
            job = RenderJob.model_validate_json(args.job.read_bytes())
            return asyncio.run(ResolveClient().render_status(job))
        except (OSError, ValidationError) as exc:
            raise ResolveError("invalid_receipt", "请检查达芬奇组装或渲染任务回执。") from exc
    try:
        raw = sys.stdin.buffer.read() if args.session == Path("-") else args.session.read_bytes()
        session = EditingSessionResponse.model_validate_json(raw)
    except (OSError, ValidationError) as exc:
        raise ResolveError(
            "invalid_session", "请提供 videostudio 剪辑会话的完整响应 JSON。"
        ) from exc
    if args.command == "export":
        from camcat.resolve.bundle import export_bundle

        return export_bundle(session, media_root=args.media_root, output_dir=args.output_dir)
    if args.command == "package":
        from camcat.resolve.interchange import package_timeline

        return package_timeline(args.bundle, session, args.output_dir)
    if args.command == "assemble":
        return asyncio.run(ResolveClient().assemble(args.bundle, session, args.project))
    if args.command == "apply":
        try:
            plan = OverlayPlan.model_validate_json(args.plan.read_bytes())
        except (OSError, ValidationError) as exc:
            raise ResolveError("invalid_plan", "请提供完整的 plan 输出。") from exc
        return asyncio.run(ResolveClient().apply(plan, session))
    if args.snapshot:
        try:
            timeline = ResolveTimeline.model_validate_json(args.snapshot.read_bytes())
        except (OSError, ValidationError) as exc:
            raise ResolveError("invalid_snapshot", "无法读取指定的 inspect 快照。") from exc
    else:
        timeline = asyncio.run(ResolveClient().inspect())
    if args.command == "prepare":
        return prepare_edit(session, timeline, args.instruction)
    if args.command == "revise":
        session = revise(args.api_url, session, timeline, args.instruction)
    try:
        return stage_overlay(
            session, timeline, output_dir=args.output_dir, media_root=args.media_root
        )
    except ResolveError as exc:
        if args.command == "revise":
            raise ResolveError(
                exc.code,
                f"videostudio 已更新至版本 {session.state_version}。{exc} 请用 plan 重新准备。",
            ) from exc
        raise


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        output = _run(args)
    except (ResolveError, ValidationError) as exc:
        error = (
            exc
            if isinstance(exc, ResolveError)
            else ResolveError("invalid_input", "请检查连接配置和改稿指令长度。")
        )
        print(
            json.dumps(
                {
                    "code": error.code,
                    "message": str(error),
                    "details": {"command": args.command},
                    "request_id": str(uuid4()),
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    if output is not None:
        print(output.model_dump_json(exclude_defaults=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
