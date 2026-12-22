import React from "react";
import {
  AbsoluteFill, Composition, Img, OffthreadVideo, Sequence, cancelRender,
  continueRender, delayRender, registerRoot, staticFile, useCurrentFrame,
} from "remotion";
import score from "./timeline.json";

const {fps, width, height, frames, layers} = score;
const fonts = new Map();
for (const path of new Set(layers.map(l => l.font).filter(Boolean))) {
  const handle = delayRender("Load typeface");
  const family = "Face" + fonts.size;
  fonts.set(path, family);
  const face = new FontFace(family, "url(" + JSON.stringify(staticFile(path)) + ")");
  face.load().then(() => {
    document.fonts.add(face);
    continueRender(handle);
  }).catch(cancelRender);
}

function title(l, f) {
  if (l.counter_from == null || f >= l.count_frames) return l.text;
  const end = Number(l.text.replace(/[$,]/g, ""));
  const amount = Math.round(l.counter_from + (end - l.counter_from) * (1 - (1 - f/l.count_frames)**2));
  return (l.text.startsWith("$") ? "$" : "") + amount.toLocaleString("en-US", {
    useGrouping: l.text.includes(","),
  });
}

function Layer({layer: l}) {
  const f = useCurrentFrame();
  const progress = f / Math.max(1, l.end-l.start-1);
  const blend = (a, b) => a + (b-a)*progress;
  const [x,y,w,h] = l.rect.map((v,i) => blend(v, l.to_rect?.[i] ?? v));
  const style = {
    position: "absolute", top: y*height, left: x*width, width: w*width, height: h*height,
    opacity: l.opacity, transform: "rotate(" + blend(l.angle, l.to_angle ?? l.angle) + "deg)",
    filter: "invert(" + (l.invert ? 1 : 0) + ") blur(" + l.blur + "px)",
  };
  if (l.kind === "fill") return <div style={{...style, background: l.color}} />;
  if (l.kind === "text") return (
    <div style={{...style, color:l.color, fontFamily: fonts.get(l.font) ?? "sans-serif",
      fontSize:l.size, lineHeight:1.02, display:"flex", justifyContent:"center",
      alignItems:"center", textAlign:"center", whiteSpace:"pre", fontVariantNumeric:"tabular-nums"}}>
      {title(l, f)}
    </div>
  );
  const props = {style: {...style,objectFit:l.fit}, src:staticFile(l.source)};
  if (/\.(mp4|mov|webm)$/i.test(l.source)) {
    return <OffthreadVideo {...props} playbackRate={l.playback_rate ?? 1} muted trimBefore={Math.round(l.offset*fps)} />;
  }
  return <Img {...props} />;
}

const Film = () => <AbsoluteFill style={{backgroundColor:"black"}}>
  {layers.map(l => <Sequence key={l.id} from={l.start} durationInFrames={l.end-l.start} layout="none">
    <Layer layer={l} />
  </Sequence>)}
</AbsoluteFill>;
registerRoot(() => <Composition id="VideoStudio" component={Film}
  width={width} height={height} fps={fps} durationInFrames={frames} />);
