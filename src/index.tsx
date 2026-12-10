// Vision feature plugin frontend: the Vision settings tab (permission
// cards, screen/camera/audio stream controls with live previews) plus
// auto-start of previously-enabled streams on activation so the avatar's
// capture_screen / capture_camera / listen tools answer instantly.
//
// The backend is process-wide and guards re-entry, so both windows may run
// this code concurrently — starts are idempotent, toggles persist through
// plugin storage and the last writer wins.

import { definePlugin, type PluginContext } from "@companion-lab/plugin";
import { useCallback, useEffect, useRef, useState } from "react";

type ScreenConfig = { display_id: number; fps: number; max_width: number };
type CameraConfig = { device_id: string; fps: number; max_width: number };

type VisionStatus = {
  screen: {
    granted: boolean;
    streaming: boolean;
    config: ScreenConfig;
    has_frame: boolean;
  };
  camera: {
    status: "granted" | "notDetermined" | "denied";
    streaming: boolean;
    config: CameraConfig;
    has_frame: boolean;
  };
  mic: { status: "granted" | "notDetermined" | "denied"; streaming: boolean; error?: string };
  system_audio: {
    available: boolean;
    granted: boolean;
    streaming: boolean;
    config: { display_id: number };
  };
};

type Prefs = {
  screen: { enabled: boolean; display_id: number; fps: number; max_width: number };
  camera: { enabled: boolean; device_id: string; fps: number; max_width: number };
  audio: { mic: boolean; system: boolean };
};

const DEFAULT_PREFS: Prefs = {
  screen: { enabled: false, display_id: 0, fps: 2, max_width: 1280 },
  camera: { enabled: false, device_id: "", fps: 10, max_width: 640 },
  audio: { mic: false, system: false },
};

type Frame = {
  empty?: boolean;
  mime?: string;
  data_base64?: string;
  width?: number;
  height?: number;
  captured_at_ms?: number;
};

function frameSrc(frame: Frame | null | undefined): string | null {
  if (!frame || frame.empty || !frame.data_base64) return null;
  return `data:${frame.mime ?? "image/jpeg"};base64,${frame.data_base64}`;
}

// ---------------------------------------------------------------------------
// Settings section
// ---------------------------------------------------------------------------

function VisionSection({ ctx }: { ctx: PluginContext }) {
  const ui = ctx.ui as Record<string, any>;
  const { SectionCard, Button, Select, FormField } = ui;

  const [status, setStatus] = useState<VisionStatus | null>(null);
  const [displays, setDisplays] = useState<Array<{ id: number; width: number; height: number }>>([]);
  const [cameras, setCameras] = useState<Array<{ id: string; name: string }>>([]);
  const [prefs, setPrefs] = useState<Prefs>(DEFAULT_PREFS);
  const [screenPreview, setScreenPreview] = useState<string | null>(null);
  const [cameraPreview, setCameraPreview] = useState<string | null>(null);
  const [levels, setLevels] = useState<{ mic: number; system: number } | null>(null);
  const [testResult, setTestResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const call = useCallback(
    async (method: string, payload?: unknown) => ctx.backend.call(method, payload ?? {}),
    [ctx],
  );

  const refreshStatus = useCallback(async () => {
    try {
      const s = (await call("vision.status")) as VisionStatus;
      if (mounted.current) setStatus(s);
    } catch (e) {
      if (mounted.current) setError(String(e));
    }
  }, [call]);

  // Initial load: prefs, status, device lists.
  useEffect(() => {
    (async () => {
      try {
        const stored = (await ctx.storage.get("prefs")) as Prefs | null;
        if (stored) setPrefs({ ...DEFAULT_PREFS, ...stored });
        await refreshStatus();
        try {
          const d = (await call("vision.list_displays")) as { displays: typeof displays };
          if (mounted.current) setDisplays(d.displays ?? []);
        } catch {
          // Screen permission missing — display list stays empty until granted.
        }
        try {
          const c = (await call("vision.list_cameras")) as { cameras: typeof cameras };
          if (mounted.current) setCameras(c.cameras ?? []);
        } catch {
          // Camera permission missing.
        }
      } catch (e) {
        if (mounted.current) setError(String(e));
      }
    })();
  }, [call, ctx, refreshStatus]);

  // Poll status while mounted.
  useEffect(() => {
    const t = setInterval(refreshStatus, 2000);
    return () => clearInterval(t);
  }, [refreshStatus]);

  // Live previews: only poll while streaming, at ~1 fps.
  useEffect(() => {
    if (!status?.screen.streaming) {
      setScreenPreview(null);
      return;
    }
    let alive = true;
    const tick = async () => {
      try {
        const f = (await call("vision.get_screen_frame")) as Frame;
        const src = frameSrc(f);
        if (alive && src) setScreenPreview(src);
      } catch {
        // transient; next tick retries
      }
    };
    tick();
    const t = setInterval(tick, 1000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [status?.screen.streaming, call]);

  useEffect(() => {
    if (!status?.camera.streaming) {
      setCameraPreview(null);
      return;
    }
    let alive = true;
    const tick = async () => {
      try {
        const f = (await call("vision.get_camera_frame")) as Frame;
        const src = frameSrc(f);
        if (alive && src) setCameraPreview(src);
      } catch {
        // transient
      }
    };
    tick();
    const t = setInterval(tick, 1000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [status?.camera.streaming, call]);

  // Audio level meter: only poll while any audio stream runs.
  useEffect(() => {
    if (!status?.mic.streaming && !status?.system_audio.streaming) {
      setLevels(null);
      return;
    }
    let alive = true;
    const tick = async () => {
      try {
        const l = (await call("vision.audio_level")) as { mic: number; system: number };
        if (alive) setLevels(l);
      } catch {
        // transient
      }
    };
    tick();
    const t = setInterval(tick, 500);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [status?.mic.streaming, status?.system_audio.streaming, call]);

  const savePrefs = useCallback(
    async (next: Prefs) => {
      setPrefs(next);
      await ctx.storage.set("prefs", JSON.parse(JSON.stringify(next)));
    },
    [ctx],
  );

  const withBusy = useCallback(
    async (key: string, fn: () => Promise<void>) => {
      setBusy(key);
      setError(null);
      try {
        await fn();
      } catch (e) {
        if (mounted.current) setError(String(e));
      } finally {
        if (mounted.current) setBusy(null);
        refreshStatus();
      }
    },
    [refreshStatus],
  );

  const applyScreen = (enabled: boolean, p: Prefs) => {
    savePrefs(p);
    withBusy("screen", async () => {
      if (enabled) {
        await call("vision.start_screen", {
          display_id: p.screen.display_id,
          fps: p.screen.fps,
          max_width: p.screen.max_width,
        });
        const d = (await call("vision.list_displays")) as { displays: typeof displays };
        if (mounted.current) setDisplays(d.displays ?? []);
      } else {
        await call("vision.stop_screen");
      }
    });
  };

  const applyCamera = (enabled: boolean, p: Prefs) => {
    savePrefs(p);
    withBusy("camera", async () => {
      if (enabled) {
        await call("vision.start_camera", {
          device_id: p.camera.device_id,
          fps: p.camera.fps,
          max_width: p.camera.max_width,
        });
        const c = (await call("vision.list_cameras")) as { cameras: typeof cameras };
        if (mounted.current) setCameras(c.cameras ?? []);
      } else {
        await call("vision.stop_camera");
      }
    });
  };

  const applyAudio = (p: Prefs) => {
    savePrefs(p);
    withBusy("audio", async () => {
      if (p.audio.mic || p.audio.system) {
        await call("vision.start_audio", { mic: p.audio.mic, system: p.audio.system });
      } else {
        await call("vision.stop_audio", { mic: true, system: true });
      }
    });
  };

  const runTool = (name: string, args: Record<string, unknown>) => {
    setTestResult(null);
    withBusy(`tool:${name}`, async () => {
      const result = (await ctx.backend.call("tool", { name, args })) as {
        companion_media?: { text?: string; image?: { data_base64?: string } };
      };
      const media = result?.companion_media;
      if (media?.image?.data_base64) {
        if (mounted.current) {
          setTestResult(
            `${media.text ?? "Captured."}`,
          );
          setScreenPreview(`data:image/jpeg;base64,${media.image.data_base64}`);
        }
      } else {
        if (mounted.current) setTestResult(media?.text ?? JSON.stringify(result).slice(0, 200));
      }
    });
  };

  const permLabel = (p: "granted" | "notDetermined" | "denied") =>
    p === "granted" ? "granted" : p === "notDetermined" ? "not asked yet" : "denied";

  const levelBar = (label: string, value: number | undefined, active: boolean) => (
    <div style={{ display: "flex", alignItems: "center", gap: 8, margin: "4px 0" }}>
      <span style={{ width: 90, fontSize: 12, opacity: 0.8 }}>{label}</span>
      <div
        style={{
          flex: 1,
          height: 8,
          borderRadius: 4,
          background: "rgba(128,128,128,0.25)",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            width: `${Math.min(100, Math.round((value ?? 0) * 250))}%`,
            height: "100%",
            background: active ? "#5c9dff" : "rgba(128,128,128,0.5)",
            transition: "width 120ms linear",
          }}
        />
      </div>
    </div>
  );

  const previewBox = (src: string | null, placeholder: string) => (
    <div
      style={{
        marginTop: 8,
        aspectRatio: "16 / 9",
        borderRadius: 8,
        background: "rgba(0,0,0,0.25)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        overflow: "hidden",
        fontSize: 12,
        opacity: src ? 1 : 0.6,
      }}
    >
      {src ? (
        <img src={src} alt="" style={{ width: "100%", height: "100%", objectFit: "contain" }} />
      ) : (
        placeholder
      )}
    </div>
  );

  const toggleStyle = (on: boolean) => ({
    padding: "4px 12px",
    borderRadius: 999,
    fontSize: 12,
    border: "1px solid rgba(128,128,128,0.4)",
    background: on ? "#5c9dff" : "transparent",
    color: on ? "#fff" : "inherit",
  });

  return (
    <div>
      {error && (
        <SectionCard title="Vision error">
          <div style={{ fontSize: 12, color: "#ff6b6b", whiteSpace: "pre-wrap" }}>{error}</div>
        </SectionCard>
      )}

      {/* Permissions */}
      <SectionCard title="Permissions" badge={status ? undefined : "…"}>
        <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 4 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ flex: 1, fontSize: 13 }}>
              Screen recording —{" "}
              {status?.screen.granted ? "granted" : "not granted"}
            </span>
            {!status?.screen.granted && (
              <Button
                disabled={busy !== null}
                onClick={() =>
                  withBusy("grant-screen", async () => {
                    // Starting a capture triggers the TCC prompt.
                    await call("vision.start_screen", { fps: 1, max_width: 640 });
                    const d = (await call("vision.list_displays")) as { displays: typeof displays };
                    if (mounted.current) setDisplays(d.displays ?? []);
                    await call("vision.stop_screen");
                  })
                }
              >
                Grant
              </Button>
            )}
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ flex: 1, fontSize: 13 }}>
              Camera — {status ? permLabel(status.camera.status) : "…"}
            </span>
            {status?.camera.status !== "granted" && (
              <Button
                disabled={busy !== null}
                onClick={() =>
                  withBusy("grant-camera", async () => {
                    await call("vision.start_camera", { fps: 5, max_width: 320 });
                    await call("vision.stop_camera");
                  })
                }
              >
                Grant
              </Button>
            )}
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ flex: 1, fontSize: 13 }}>
              Microphone — {status ? permLabel(status.mic.status) : "…"}
            </span>
            {status?.mic.status !== "granted" && (
              <Button
                disabled={busy !== null}
                onClick={() =>
                  withBusy("grant-mic", async () => {
                    await call("vision.start_audio", { mic: true, system: false });
                    await call("vision.stop_audio", { mic: true, system: false });
                  })
                }
              >
                Grant
              </Button>
            )}
          </div>
        </div>
      </SectionCard>

      {/* Screen stream */}
      <SectionCard
        title="Screen stream"
        badge={status?.screen.streaming ? "live" : undefined}
        action={
          <button
            style={toggleStyle(!!prefs.screen.enabled)}
            disabled={busy !== null}
            onClick={() => applyScreen(!prefs.screen.enabled, {
              ...prefs,
              screen: { ...prefs.screen, enabled: !prefs.screen.enabled },
            })}
          >
            {prefs.screen.enabled ? "On" : "Off"}
          </button>
        }
      >
        <div style={{ display: "flex", gap: 12, marginTop: 6, flexWrap: "wrap" }}>
          <FormField label="Display">
            <Select
              value={prefs.screen.display_id}
              disabled={busy !== null}
              onChange={(e: any) =>
                applyScreen(prefs.screen.enabled, {
                  ...prefs,
                  screen: { ...prefs.screen, display_id: Number(e.target.value) },
                })
              }
            >
              <option value={0}>Main display</option>
              {displays.map((d) => (
                <option key={d.id} value={d.id}>
                  Display {d.id} ({d.width}×{d.height})
                </option>
              ))}
            </Select>
          </FormField>
          <FormField label="FPS">
            <Select
              value={prefs.screen.fps}
              disabled={busy !== null}
              onChange={(e: any) =>
                applyScreen(prefs.screen.enabled, {
                  ...prefs,
                  screen: { ...prefs.screen, fps: Number(e.target.value) },
                })
              }
            >
              {[1, 2, 3, 5].map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </Select>
          </FormField>
          <FormField label="Max width">
            <Select
              value={prefs.screen.max_width}
              disabled={busy !== null}
              onChange={(e: any) =>
                applyScreen(prefs.screen.enabled, {
                  ...prefs,
                  screen: { ...prefs.screen, max_width: Number(e.target.value) },
                })
              }
            >
              {[960, 1280, 1600, 1920].map((w) => (
                <option key={w} value={w}>
                  {w}px
                </option>
              ))}
            </Select>
          </FormField>
        </div>
        {previewBox(screenPreview, status?.screen.streaming ? "Capturing…" : "Stream off")}
      </SectionCard>

      {/* Camera stream */}
      <SectionCard
        title="Camera stream"
        badge={status?.camera.streaming ? "live" : undefined}
        action={
          <button
            style={toggleStyle(!!prefs.camera.enabled)}
            disabled={busy !== null}
            onClick={() => applyCamera(!prefs.camera.enabled, {
              ...prefs,
              camera: { ...prefs.camera, enabled: !prefs.camera.enabled },
            })}
          >
            {prefs.camera.enabled ? "On" : "Off"}
          </button>
        }
      >
        <div style={{ display: "flex", gap: 12, marginTop: 6, flexWrap: "wrap" }}>
          <FormField label="Camera">
            <Select
              value={prefs.camera.device_id}
              disabled={busy !== null}
              onChange={(e: any) =>
                applyCamera(prefs.camera.enabled, {
                  ...prefs,
                  camera: { ...prefs.camera, device_id: e.target.value },
                })
              }
            >
              <option value="">Default camera</option>
              {cameras.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </Select>
          </FormField>
          <FormField label="Max width">
            <Select
              value={prefs.camera.max_width}
              disabled={busy !== null}
              onChange={(e: any) =>
                applyCamera(prefs.camera.enabled, {
                  ...prefs,
                  camera: { ...prefs.camera, max_width: Number(e.target.value) },
                })
              }
            >
              {[480, 640, 960, 1280].map((w) => (
                <option key={w} value={w}>
                  {w}px
                </option>
              ))}
            </Select>
          </FormField>
        </div>
        {previewBox(cameraPreview, status?.camera.streaming ? "Capturing…" : "Stream off")}
      </SectionCard>

      {/* Audio */}
      <SectionCard
        title="Ambient audio"
        badge={status?.mic.streaming || status?.system_audio.streaming ? "live" : undefined}
        action={
          <button
            style={toggleStyle(!!prefs.audio.mic || !!prefs.audio.system)}
            disabled={busy !== null}
            onClick={() => {
              const anyOn = prefs.audio.mic || prefs.audio.system;
              applyAudio({ ...prefs, audio: { mic: !anyOn, system: false } });
            }}
          >
            {prefs.audio.mic || prefs.audio.system ? "On" : "Off"}
          </button>
        }
      >
        <div style={{ display: "flex", gap: 16, marginTop: 6, flexWrap: "wrap" }}>
          <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 13 }}>
            <input
              type="checkbox"
              checked={prefs.audio.mic}
              disabled={busy !== null}
              onChange={(e) =>
                applyAudio({ ...prefs, audio: { ...prefs.audio, mic: e.target.checked } })
              }
            />
            Microphone
          </label>
          <label
            style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              fontSize: 13,
              opacity: status?.system_audio.available ? 1 : 0.5,
            }}
            title={status?.system_audio.available ? undefined : "Requires macOS 13+"}
          >
            <input
              type="checkbox"
              checked={prefs.audio.system}
              disabled={busy !== null || !status?.system_audio.available}
              onChange={(e) =>
                applyAudio({ ...prefs, audio: { ...prefs.audio, system: e.target.checked } })
              }
            />
            System audio{!status?.system_audio.available ? " (macOS 13+)" : ""}
          </label>
        </div>
        <div style={{ marginTop: 10 }}>
          {levelBar("Microphone", levels?.mic, !!status?.mic.streaming)}
          {levelBar("System", levels?.system, !!status?.system_audio.streaming)}
        </div>
        {status?.mic.error && (
          <div style={{ fontSize: 12, color: "#ff6b6b", marginTop: 6 }}>{status.mic.error}</div>
        )}
      </SectionCard>

      {/* Tools */}
      <SectionCard title="Avatar tools" badge="capture_screen · capture_camera · listen">
        <div style={{ fontSize: 12, opacity: 0.8, marginTop: 4 }}>
          The companion can call these anytime it needs to look or listen.
          Streams above are optional — tools start what they need on demand.
        </div>
        <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
          <Button
            disabled={busy !== null}
            onClick={() => runTool("capture_screen", {})}
          >
            {busy === "tool:capture_screen" ? "Capturing…" : "Test screen"}
          </Button>
          <Button
            disabled={busy !== null}
            onClick={() => runTool("capture_camera", {})}
          >
            {busy === "tool:capture_camera" ? "Capturing…" : "Test camera"}
          </Button>
          <Button
            disabled={busy !== null}
            onClick={() => runTool("listen", { seconds: 5 })}
          >
            {busy === "tool:listen" ? "Listening…" : "Test listen"}
          </Button>
        </div>
        {testResult && (
          <div style={{ fontSize: 12, marginTop: 8, opacity: 0.85 }}>{testResult}</div>
        )}
      </SectionCard>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Activation
// ---------------------------------------------------------------------------

export default definePlugin((ctx: PluginContext) => {
  ctx.log.info("activating vision plugin");

  // Publish the capture capability for other plugins (e.g. computer-use's
  // screenshot tool). Thin proxy over the backend's on-demand tool methods;
  // results are the shared companion_media envelopes, so consumers parse
  // them like any tool result. The capability prefix rule ("vision.") makes
  // this name un-spoofable.
  ctx.capabilities?.provide("vision.capture", {
    description: "Screen, camera and ambient audio capture (companion_media envelopes).",
    methods: {
      // ctx.backend.call routes by method NAME; capture is a backend TOOL, so
      // it lives under the "tool" convention ({name, args}) — same shape the
      // settings' runTool uses. Calling "capture_screen" directly reached the
      // backend's unknown-method arm and always failed.
      screen: (payload?: unknown) =>
        ctx.backend.call("tool", { name: "capture_screen", args: payload ?? {} }),
      camera: (payload?: unknown) =>
        ctx.backend.call("tool", { name: "capture_camera", args: payload ?? {} }),
      listen: (payload?: unknown) =>
        ctx.backend.call("tool", { name: "listen", args: payload ?? {} }),
      // Latest buffered screen frame, immediate (no 2 s fresh-frame wait):
      // consumers streaming video into a Live session poll this at ~1 fps.
      // Returns the frame JSON directly, or { empty: true } while the
      // screen stream is not running.
      latest: () => ctx.backend.call("vision.get_screen_frame"),
      // Screen stream configuration (fps / max_width / display) as set in
      // this plugin's settings tab, so streaming consumers follow the same
      // settings instead of keeping their own copy.
      screenConfig: () => ctx.backend.call("vision.status"),
      // Release the screen stream a streaming consumer started (the
      // backend keeps running streams alive between tool calls otherwise).
      stopScreen: () => ctx.backend.call("vision.stop_screen"),
    },
  });

  ctx.settings.registerTab({
    id: "vision",
    label: "Vision",
    group: "Companion",
    order: 14,
    desc: "Screen, camera and ambient audio streams the avatar can see and hear.",
    icon: ({ className }: { className?: string }) => (
      <svg
        className={className}
        width="16"
        height="16"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
        <circle cx="12" cy="12" r="3" />
      </svg>
    ),
  });
  ctx.settings.registerSection({
    id: "vision.settings",
    tabId: "vision",
    slot: "top",
    order: 100,
    component: function VisionSectionViaCtx() {
      return <VisionSection ctx={ctx} />;
    },
  });

  // Auto-start previously-enabled streams so tool captures are instant.
  // Both windows run this; the backend guards re-entry by config match.
  (async () => {
    try {
      const stored = (await ctx.storage.get("prefs")) as Prefs | null;
      if (!stored) return;
      const prefs: Prefs = { ...DEFAULT_PREFS, ...stored };
      if (prefs.screen.enabled) {
        await ctx.backend.call("vision.start_screen", {
          display_id: prefs.screen.display_id,
          fps: prefs.screen.fps,
          max_width: prefs.screen.max_width,
        });
      }
      if (prefs.camera.enabled) {
        await ctx.backend.call("vision.start_camera", {
          device_id: prefs.camera.device_id,
          fps: prefs.camera.fps,
          max_width: prefs.camera.max_width,
        });
      }
      if (prefs.audio.mic || prefs.audio.system) {
        await ctx.backend.call("vision.start_audio", {
          mic: prefs.audio.mic,
          system: prefs.audio.system,
        });
      }
      ctx.log.info("vision streams restored");
    } catch (e) {
      // Permission denials and device absence surface in the Vision tab.
      ctx.log.warn(`vision auto-start: ${String(e)}`);
    }
  })();
});
