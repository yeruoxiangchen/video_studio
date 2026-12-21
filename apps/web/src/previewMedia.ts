import type {EditingSessionResponse, SourceUploadResponse} from "./camcatApi";
import type {VideoTrack} from "./generated/api";

export function selectSourceMedia(session?: EditingSessionResponse): SourceUploadResponse["media"] {
  return (session?.state.metadata?.source_media ?? []) as SourceUploadResponse["media"];
}

export function selectPrimaryVideoSegments(session?: EditingSessionResponse) {
  const track = session?.state.timeline?.tracks?.find((item): item is VideoTrack => item.type === "video");
  return track?.segments ?? [];
}

export function sessionSourceUrl(session: EditingSessionResponse | undefined, id: string) {
  const upload = selectSourceMedia(session).find(item => item.media_id === id);
  if (upload?.playback_url) return upload.playback_url;
  const src = session?.state.sources?.find(item => item.source_id === id)?.metadata?.playback_url;
  return typeof src === "string" ? src : undefined;
}

// The production web proxy can reach the private store even when the browser
// has only the workspace port forwarded. Keep the signed path and query intact.
export function previewMedia(src?: string): string | undefined {
  if (!src || (import.meta as ImportMeta & { env: { DEV: boolean } }).env.DEV) return src;
  const match = /^http:\/\/((?:localhost|127\.0\.0\.1):\d+)(\/[^?#]+\?[^#]+)$/.exec(src);
  if (!match || !new URL(src).searchParams.has("X-Amz-Signature")) return src;
  return "/preview-media/" + match[1] + match[2];
}
