# Vision plugin

Screen, camera and ambient audio capture for companion. The avatar gains
three tools — `vision__capture_screen`, `vision__capture_camera`,
`vision__listen` — and a Vision settings tab with live previews and stream
controls.

## How it works

- **Screen** — one ScreenCaptureKit stream per display (own windows excluded,
  so the avatar overlay never captures itself), delivering BGRA frames that
  are downscaled and JPEG-encoded into a single-slot "latest frame" buffer.
- **System audio** — a second SCK stream (tiny video + `capturesAudio`,
  `excludesCurrentProcessAudio`) downmixes desktop audio into a rolling 30 s
  mono ring. Requires macOS 13+.
- **Camera** — AVFoundation `AVCaptureSession` (32BGRA) with the same
  latest-frame slot shape.
- **Microphone** — cpal input stream, mono ring (same pattern as the stt
  plugin; both may run concurrently).
- **Audio clips** — mic/system rings are resampled to 16 kHz mono (the rate
  omni models like `lfm3-omni` expect), mixed, and returned as 16-bit WAV.

Streams are optional: tools lazy-start what they need (triggering the TCC
prompt on first use), or pre-enable them in Settings → Vision for instant
captures. Tool answers use the `companion_media` envelope, which the chat
plugin converts into `image_url` / `input_audio` content parts for
OpenAI-compatible omni endpoints (e.g. Ollama serving `lfm3-omni`).

## Plugin capability

Vision owns screen access for other plugins. Its frontend publishes
`vision.capture` in the webview registry and its backend publishes the same
name in the host registry, so other backends (e.g. DeskDive's screen
observation) can reach it through
`host_call("capabilities", "call", …)`. A publishing backend answers
`handle("capability_call", {capability, method, payload})`:

| Method | What it does |
|---|---|
| `status` | Read-only screen state: running, TCC grant, display geometry (points), current frame size |
| `screenConfig` | The full `vision.status` object (same shape as the frontend provider's `screenConfig`) |
| `latest` | Latest buffered frame, or `{empty: true}`; never starts the stream |
| `screen` | Starts the stream if needed and returns a fresh frame plus display geometry |
| `stopScreen` | Stops the screen stream |

Because the capability only exists while the Vision plugin is loaded and
enabled, consumers cannot open the screen when Vision is not there.

## Permissions

- **Screen recording** — granted via System Settings → Privacy & Security →
  Screen & System Audio Recording (the app triggers the prompt).
- **Camera / microphone** — AVCaptureDevice TCC gates before any session
  starts (`NSCameraUsageDescription` lives in the app's Info.plist).
- In dev (`pnpm tauri dev`) TCC blames the app that launched the terminal;
  the denial messages name it and offer the matching `tccutil` reset.

## Layout

```
manifest.json
src/index.tsx            Vision settings tab, previews, stream auto-start
backend/
  src/lib.rs             VisionBackend: method routing, tools, media envelope
  src/permission.rs      TCC gates (screen via CoreGraphics, camera/mic via
                         AVCaptureDevice) with dev denial recovery
  src/encode.rs          BGRA→JPEG, PCM→16 kHz WAV, base64
  src/capture/screen.rs  ScreenCaptureKit video + system audio streams
  src/capture/camera.rs  AVFoundation camera session
  src/capture/audio.rs   AudioRing + cpal microphone capture
  tests/abi_smoke.rs     dlopen + vtable round-trip (like the host loads it)
  tests/capture_live.rs  real capture, self-skipping without TCC grants
```

## Build

The `companion-cli` CLI ([npm](https://www.npmjs.com/package/companion-cli),
install with `npm install -g companion-cli`) bundles the frontend
(and builds the Rust backend when present) into a zip importable via the app's
**Settings → Plugins → Import plugin…**:

```bash
cd companion-plugin-vision
companion-cli build .   # -> dist/vision-<version>.zip
cargo test --release   # in backend/: unit + ABI smoke + live capture
```
