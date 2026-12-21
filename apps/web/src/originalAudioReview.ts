import {useCallback, useEffect, useRef, useState} from "react";

export type OriginalClip = {start: number; end: number; sourceStart: number; speed: number; url?: string; hasAudio?: boolean};
type Range = {url: string; start: number; end: number; speed: number};

// Cue times refer to the edit. A cut, reorder or speed change alters which
// samples of the original recording correspond to that interval.
export function originalRanges(clips: OriginalClip[], start: number, end: number): Range[] {
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) return [];
  const ranges: Range[] = [];
  let cursor = start;
  for (const clip of [...clips].sort((a,b) => a.start - b.start)) {
    if (clip.end <= cursor) continue;
    if (clip.start > cursor + 0.000001 || !clip.url || clip.hasAudio === false) return [];
    const until = Math.min(clip.end, end);
    ranges.push({url: clip.url, start: clip.sourceStart + (cursor - clip.start) * clip.speed,
      end: clip.sourceStart + (until - clip.start) * clip.speed, speed: clip.speed});
    cursor = until;
    if (cursor >= end) return ranges;
  }
  return [];
}

export function useOriginalAudioReview(scope: string) {
  const host = useRef<HTMLDivElement>(null);
  const current = useRef<HTMLAudioElement>();
  const [active, setActive] = useState("");
  const [error, setError] = useState("");
  const stop = useCallback(() => {
    const audio = current.current;
    current.current = undefined;
    if (audio) {
      audio.onpause = audio.onended = audio.ontimeupdate = audio.onerror = null;
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      audio.remove();
    }
    setActive("");
  }, []);
  useEffect(() => { setError(""); return stop; }, [scope, stop]);

  function toggle(id: string, ranges: Range[]) {
    stop();
    setError("");
    if (id === active || !ranges.length) return;
    function playPart(index: number) {
      const range = ranges[index];
      const audio = new Audio();
      current.current = audio;
      host.current?.append(audio);
      audio.dataset.testid = "source-cue-player";
      const url = new URL(range.url, document.baseURI);
      url.hash = `t=${range.start.toFixed(6)},${range.end.toFixed(6)}`;
      audio.src = url.href;
      audio.defaultPlaybackRate = audio.playbackRate = range.speed;
      const fail = () => {
        if (current.current !== audio) return;
        stop();
        setError("原声音频加载失败，请刷新项目后再试。");
      };
      const finish = () => {
        if (current.current !== audio) return;
        stop();
        if (index + 1 < ranges.length) playPart(index + 1);
      };
      audio.ontimeupdate = () => { if (audio.currentTime >= range.end) finish(); };
      audio.onended = finish;
      audio.onpause = () => {
        if (current.current !== audio) return;
        const players = host.current?.closest("#editor-workspace")?.querySelectorAll<HTMLMediaElement>("audio,video");
        const switched = Array.from(players ?? []).some(player => player !== audio && !player.paused);
        if (audio.currentTime >= range.end - .01 && !switched) finish();
        else stop();
      };
      audio.onerror = fail;
      setActive(id);
      void audio.play().catch(fail);
    }
    playPart(0);
  }
  return {host, active, error, toggle};
}
