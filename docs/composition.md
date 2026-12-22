# 用代码剪一条有旁白的短片

本机 Code Agent 可以把镜头、图片、字体、预渲染的 3D 图层和多轨音频编排到同一份 JSON。执行 `videostudio compose` 会生成成片、剪辑决策表和可再编辑的时间线。它使用项目已有的 Remotion 运行时和 FFmpeg。Web 的「编程剪辑」继续处理视频工程和 Shotcut 操作，有现成录音时，可从首页或命令行使用[旁白成片](narrated.md)自动编排混合素材时间线。

## 运行一个三秒示例

按[编程剪辑的运行环境说明](code-agent.md)准备依赖和 Remotion。将下方的 `root` 指向同一素材目录，其中有一张产品图 `product.jpg` 和时长至少三秒的旁白 `voice.wav`。临时文件、素材及成片放在数据盘。命令会拒绝已存在的输出目录。

```bash
export VIDEOSTUDIO_REMOTION_TEMPLATE="$VIDEOSTUDIO_REMOTION_DIR/remotion"
export VIDEOSTUDIO_REMOTION_NODE="$VIDEOSTUDIO_REMOTION_DIR/node"
export VIDEOSTUDIO_REMOTION_BROWSER="$VIDEOSTUDIO_REMOTION_DIR/browser/chrome-headless-shell"
root=/data/zjr/videostudio/example
cat > "$root/scene.json" <<'JSON'
{
  "width": 1080, "height": 1920, "fps": 60, "frames": 180,
  "layers": [
    {"kind":"fill","id":"paper","start":0,"end":180,"color":"#f5efdf"},
    {"kind":"picture","id":"product","start":0,"end":180,"source":"product.jpg",
     "rect":[0.1,0.08,0.8,0.60],"to_rect":[0.06,0.045,0.88,0.66]},
    {"kind":"text","id":"price","start":48,"end":165,"text":"$4,000",
     "size":170,"rect":[0,0.72,1,0.18],"counter_from":0,"count_frames":32}
  ],
  "audio": [
    {"id":"read","role":"voice","source":"voice.wav","start":0,"end":180}
  ]
}
JSON
videostudio compose --timeline "$root/scene.json" --media-root "$root" --output-dir "$root/v1"
```

| 文件 | 用途 |
| --- | --- |
| `final.mp4` | H.264 与双声道 AAC，按时间线帧数、尺寸和音频时长验收 |
| `edl.json` | avbp-edl/1.0，记录图层、字体、文字、音频增益和源片段位置，便于第三方检查 |
| `project/timeline.json` | 再次导出或修改的输入，复用同一素材根目录 |
| `project/composition.jsx` | 可查阅的画面合成逻辑。CLI 固定执行随软件安装的模板 |

## 时间线约定

- `layers` 从底到顶叠放。每一层以及每段声音要有唯一的 `id`。在这份文件中 `start` 从 0 开始，`end` 不包含在内。Web 用户输入的「第 1 帧」对应这里的第 0 帧。
- `rect` 是归一化的左、上、宽、高。指定 `to_rect` 会在第一帧到最后一帧间线性移动和缩放。用 `angle` 与 `to_angle` 控制旋转角度。可设置 `fit` 为 `cover` 或 `contain`，也可设置 `opacity`、`blur` 和 `invert`。
- `picture` 引用图片或无声画面。视频的 `offset` 用秒表示，应落在画面帧边界上。需要使用原声时先将声音导出为单独音轨。图片和视频路径相对素材根目录，越界路径会被拒绝。
- `graphic` 引用外部工具预渲染的图片或视频。用 `models` 记录原始 GLB 相对路径，并在 `description` 中说明制作方式。再次导出需要保留这些输入。图片自带的可读文字用 `text` 记录。
- `text` 支持多行文字、字号 `size`、十六进制颜色 `color` 和字体文件 `font`。示例计数器经过 32 帧到达目标金额。用旁白逐词时间编排字幕时，先换算成输出帧，再用同一组帧号切换镜头、文字和音效。
- `audio` 至少一项。角色可用 `voice`、`music`、`sfx` 和 `ambience`。`offset` 是音源内起点，`speed` 为 0.5 到 2 的倍数，`fade_in`、`fade_out` 用秒，`gain_db` 用分贝。混音使用 48 kHz，响度目标为 −17 LUFS，真峰值目标为 −2.5 dBTP。实际值要在最终 AAC 解码后测量。
- CLI 根据明确给出的图层执行。源文件和模型保存在相同相对路径，渲染临时文件随任务结束清理。导出的 EDL 描述当前支持的效果，无法替代原始工程和素材。

## 让模型只改文字起点

`retime` 通过应用的 LLM 配置发送文字层 ID、内容与指令。模型仅返回目标 ID 和秒数增量。宿主将增量四舍五入到帧，只改该层起点，重新校验时长和计数器，并将时间线另存为新文件。通过返回的 `before` 和 `after` 检查定位。保留旧版便于撤销。

```bash
videostudio retime --timeline "$root/v1/project/timeline.json" \
  --instruction '只让金额 $4,000 晚 0.2 秒出现' --output "$root/revised.json"
videostudio compose --timeline "$root/revised.json" --media-root "$root" --output-dir "$root/v2"
```

按 60 fps 计算，此例从第 48 帧改为第 60 帧。其它时间线字段保持原值。H.264 会对相邻帧联合编码，判断局部修改是否影响其它镜头时，比较解码后的画面误差和音轨。
