"""Compile validated operations into standard FFmpeg filters. No free-form expressions."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from camcat.domain.frame_effect import (
    AudioGain,
    FrameAction,
    Grade,
    Layer,
    Region,
    Rotate,
    Speed,
    Tracked,
    Zoom,
)

LOOKS = {
    "mono": "hue=s=0",
    "invert": "negate",
    "sepia": "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131",
    "mirror": "hflip",
    "flip": "vflip",
    "vintage": "curves=preset=vintage",
    "sharpen": "unsharp=5:5:1.25:5:5:0",
    "denoise": "hqdn3d=6:4:6:4",
    "vignette": "vignette=PI/4",
}


def even(value: float) -> int:
    return max(2, round(value / 2) * 2)


def progress(name: str, i: int, j: int) -> str:
    return f"clip(({name}-{i})/{max(1, j - i - 1)},0,1)"


def ramp(a: float, b: float | None, unit: str) -> str:
    if b is None or a == b:
        return str(a)
    return f"({a}+({b - a})*{unit})"


def tempo(rate: float) -> str:
    # atempo skips samples above 2x. Cascade in its high-quality range.
    if rate < 0.5 or rate > 2:
        return f"atempo={rate**0.5},atempo={rate**0.5}"
    return f"atempo={rate}"


@dataclass
class Graph:
    width: int
    height: int
    fps: float
    count: int
    audio: bool
    parts: list[str] = field(default_factory=list)
    v: str = "v"
    a: str = "a"

    @property
    def canvas(self) -> str:
        size = f"{self.width}:{self.height}"
        return (
            f"scale={size}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={size}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p"
        )

    @property
    def grid(self) -> str:
        return (
            f"setpts=PTS-STARTPTS,fps={self.fps},tpad=stop_mode=clone:stop=2,"
            f"trim=end_frame={self.count},setpts=N/({self.fps}*TB)"
        )

    def add(self, sources: str, filters: str, copies: int = 1) -> list[str]:
        targets = [f"[f{len(self.parts)}_{k}]" for k in range(copies)]
        self.parts.append(sources + filters + "".join(targets))
        return targets

    def pipe(self, sources: str, filters: str) -> str:
        return self.add(sources, filters)[0]

    def visual(self, op: FrameAction, i: int, j: int, layer: int, matte: int) -> None:
        enable = f":enable='between(n,{i},{j - 1})'"
        clock = progress(f"t*{self.fps}", i, j)
        if isinstance(op, Grade):
            # Scale neutral-centred chroma with luma. Reducing only Y clips the
            # reconstructed RGB channels and leaves saturated colours too bright.
            uv = f"'clip((val-128)*{op.gain}+128,16,240)'"
            self.v = self.pipe(
                self.v,
                f"lutyuv=y='clip((val-16)*{op.gain}+16,16,235)':u={uv}:v={uv}{enable},"
                f"eq=contrast={op.contrast}:gamma={op.gamma}:saturation={op.saturation}{enable}",
            )
        elif isinstance(op, Zoom):
            # Perspective samples a fractional source rectangle. Integer crops
            # make a slow push-in wobble, particularly on detailed portrait shots.
            amount = ramp(op.start_zoom, op.end_zoom, progress("in-1", i, j))
            corners = ":".join(
                f"{axis}{k}='{size}*({pivot}+({edge - pivot})/({amount}))'"
                for k in range(4)
                for axis, size, pivot, edge in (("x", "W", op.x, k % 2), ("y", "H", op.y, k // 2))
            )
            self.v = self.pipe(
                self.v, f"perspective={corners}:eval=frame:interpolation=cubic{enable}"
            )
        elif isinstance(op, Rotate):
            angle = ramp(op.degrees, op.end_degrees, progress("n", i, j))
            self.v = self.pipe(self.v, f"rotate=angle='({angle})*PI/180'{enable}")
        elif isinstance(op, Tracked):
            # The provider returns only [i,j), on our input grid. FFV1's Matroska
            # time base can round timestamps, so rebuild them from frame numbers.
            alpha = self.pipe(
                f"[{matte}:v]",
                f"settb=1/{self.fps},setpts=N,scale={self.width}:{self.height},"
                f"format=gray,tpad=start={i}:stop={self.count - j}:color=black,"
                f"settb=1/{self.fps},setpts=N",
            )
            if op.tool == "track_matte":
                self.v = self.pipe(self.v + alpha, "overlay=eof_action=repeat" + enable)
                return
            raw, copy = self.add(self.v, "split", 2)
            strength = op.strength or 16
            effect = {
                "track_mosaic": f"pixelize=w={strength}:h={strength}",
                "track_pop": "hue=s=0",
            }.get(op.tool, f"gblur=sigma={strength}:steps=3")
            changed = self.pipe(copy, effect)
            bg, fg = (changed, raw) if op.tool in {"track_pop", "track_focus"} else (raw, changed)
            cutout = self.pipe(fg + alpha, "alphamerge=eof_action=repeat")
            if op.tool in {"track_pop", "track_focus"}:
                self.v = self.pipe(bg + cutout, "overlay=eof_action=repeat")
            else:
                self.v = self.pipe(bg + cutout, "overlay=eof_action=repeat" + enable)
        elif op.tool.startswith("background_"):
            alpha = self.pipe(
                f"[{matte}:v]", f"scale={self.width}:{self.height},format=gray,gblur=sigma=1.2"
            )
            if isinstance(op, Layer):
                fg = self.v
                bg = self.layer(layer, op, i)
            else:
                fg, raw = self.add(self.v, "split", 2)
                bg = self.pipe(
                    raw,
                    "hue=s=0"
                    if op.tool == "background_gray"
                    else f"gblur=sigma={max(5, self.width / 80)}:steps=3",
                )
            person = self.pipe(fg + alpha, "alphamerge")
            # Always use the original frame as the main clock, even with a short background.
            self.v = self.pipe(bg + person, "overlay=shortest=1")
        elif isinstance(op, (Region, Layer)):
            w, h = even(op.w * self.width), even(op.h * self.height)
            x = ramp(op.x, op.to_x, clock)
            y = ramp(op.y, op.to_y, clock)
            xy = (
                f"x='min({self.width - w},2*round(({x})*{self.width / 2}))':"
                f"y='min({self.height - h},2*round(({y})*{self.height / 2}))'"
            )
            if isinstance(op, Region):
                base, copy = self.add(self.v, "split", 2)
                effect = (
                    f"gblur=sigma={op.strength}:steps=3"
                    if op.tool == "blur"
                    else f"pixelize=w={op.strength}:h={op.strength}"
                )
                overlay = self.pipe(copy, f"{effect},crop=w={w}:h={h}:{xy}")
            else:
                base = self.v
                overlay = self.layer(layer, op, i)
            self.v = self.pipe(base + overlay, f"overlay={xy}:eof_action=repeat{enable}")
        else:
            effect = LOOKS[op.tool]
            separator = ":" if "=" in effect else "="
            self.v = self.pipe(self.v, effect + separator + enable[1:] + ",format=yuv420p")

    def layer(self, index: int, op: Layer, i: int) -> str:
        size = f"{even(self.width * op.w)}:{even(self.height * op.h)}"
        filters = (
            f"setpts=PTS-STARTPTS,fps={self.fps},"
            f"scale={size}:force_original_aspect_ratio=increase,"
            f"crop={size},setsar=1,format=yuva420p"
        )
        if op.tool == "chroma_key":
            filters += f",chromakey=0x{op.key[1:]}:{op.similarity}:0.06"
        if op.opacity != 1:
            filters += f",colorchannelmixer=aa={op.opacity},format=yuva420p"
        # Start the insert at its own first frame. Hold the final frame for short
        # inserts and keep both overlay inputs on exactly the base clip's clock.
        filters += (
            f",tpad=start_mode=clone:start={i}:stop_mode=clone:stop={self.count},"
            f"trim=end_frame={self.count},setpts=N/({self.fps}*TB)"
        )
        return self.pipe(f"[{index}:v]", filters)

    def segments(self, i: int, j: int, rate: float, reverse: bool, db: float | None = None) -> None:
        # Video and audio share integer output frame boundaries, including a partial speed edit.
        middle = max(1, round((j - i) / rate))
        ranges = [
            (start, end, n)
            for start, end, n in ((0, i, i), (i, j, middle), (j, self.count, self.count - j))
            if end > start
        ]
        if reverse and (j - i) * self.width * self.height > 190_000_000:
            raise ValueError("倒放区间超过内存上限，请缩短区间或降低分辨率。")
        n = len(ranges)
        if db is None:
            copies = self.add(self.v, f"split={n}", n) if n > 1 else [self.v]
            pieces = []
            for source, (start, end, length) in zip(copies, ranges, strict=True):
                effect = f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS"
                if start == i:
                    if reverse:
                        effect += ",reverse"
                    elif rate != 1:
                        effect += (
                            f",settb=AVTB,setpts=PTS/{rate},fps={self.fps}:round=up,"
                            f"tpad=stop_mode=clone:stop=5,trim=end_frame={length}"
                        )
                pieces.append(self.pipe(source, effect))
            self.v = self.pipe(
                "".join(pieces), f"concat=n={n}:v=1:a=0,settb=AVTB,setpts=N/({self.fps}*TB)"
            )
        if self.audio:
            tracks = self.add(self.a, f"asplit={n}", n) if n > 1 else [self.a]
            parts = []
            cursor = 0

            def sample(frame: int) -> int:
                return round(frame * 48000 / self.fps)

            for source, (start, end, length) in zip(tracks, ranges, strict=True):
                action = f"atrim=start_sample={sample(start)}:end_sample={sample(end)},"
                action += "asetpts=PTS-STARTPTS"
                if start == i:
                    if db is not None:
                        action += f",volume={db}dB"
                    elif reverse:
                        action += ",areverse"
                    else:
                        action += "," + tempo(rate)
                action += f",apad,atrim=end_sample={sample(cursor + length) - sample(cursor)}"
                parts.append(self.pipe(source, action))
                cursor += length
            self.a = self.pipe("".join(parts), f"concat=n={n}:v=0:a=1,asetpts=N/SR/TB")
        elif db is not None:
            raise ValueError("指定的镜头没有音频，无法调整音量。")
        self.count += middle - (j - i)

    def build(self, actions: Sequence[FrameAction], matte: int, pixels: int = 0) -> list[str]:
        self.v = self.pipe(
            f"[{pixels}:v:0]", "format=yuv420p" if pixels else self.grid + "," + self.canvas
        )
        if self.audio:
            self.a = self.pipe(
                "[0:a:0]",
                f"aresample=48000:async=1:first_pts=0,apad,"
                f"atrim=end_sample={round(self.count * 48000 / self.fps)},asetpts=N/SR/TB",
            )
        layer = 0
        for op in sorted(actions, key=lambda op: op.tool in ("speed", "freeze", "reverse")):
            i, j = op.bounds(self.count, self.fps)
            if isinstance(op, Layer):
                layer += 1
            if isinstance(op, AudioGain):
                self.segments(i, j, 1, False, op.db)
            elif isinstance(op, Speed) or op.tool == "reverse":
                self.segments(i, j, op.rate if isinstance(op, Speed) else 1, op.tool == "reverse")
            elif op.tool == "freeze":
                refs = self.add(self.v, "split", 2)
                self.v = self.pipe(
                    "".join(refs), f"freezeframes=first={i}:last={j - 1}:replace={i}"
                )
            elif op.tool.startswith("background_") or op.tool in {"track_pop", "track_focus"}:
                original, self.v = self.add(self.v, "split", 2)
                self.visual(op, i, j, layer, matte)
                self.v = self.pipe(original + self.v, f"overlay=enable='between(n,{i},{j - 1})'")
            else:
                self.visual(op, i, j, layer, matte)
        return ["-filter_complex", ";".join(self.parts), "-map", self.v] + (
            ["-map", self.a, "-c:a", "aac", "-b:a", "192k"] if self.audio else ["-an"]
        )
