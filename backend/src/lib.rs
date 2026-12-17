//! Vision plugin backend: screen, camera and ambient audio capture exposed
//! to the chat model as on-demand tools.
//!
//! Data flow: ScreenCaptureKit / AVFoundation / cpal callbacks write the
//! latest JPEG frame (single slot) and rolling mono PCM rings (30 s cap);
//! `handle` routes JSON methods and `tool` calls over that state. Tool
//! results come back as the `companion_media` envelope the chat plugin
//! converts into image_url / input_audio content parts for OpenAI-compatible
//! omni models (e.g. Ollama's lfm3-omni).

mod capture;
mod encode;
mod permission;

use companion_plugin_sdk::{export_plugin, Plugin, PluginCtx, ToolDef};
use serde_json::{json, Value};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use capture::audio::MicCapture;
use capture::camera::{CameraConfig, CameraStreams};
use capture::screen::{ScreenConfig, ScreenStreams, SystemAudioConfig};
use capture::Frame;

/// Capability name this backend publishes for other plugins' backends. The
/// frontend registry uses the same name for its proxy provider, so consumers
/// see one `vision.capture` surface whichever side they can reach.
const CAPABILITY: &str = "vision.capture";

/// Defaults for tool-triggered captures (streams started explicitly from the
/// settings tab carry their own config).
const TOOL_SCREEN_CONFIG: ScreenConfig = ScreenConfig { display_id: 0, fps: 2, max_width: 1280 };

/// One screen frame plus the display it came from.
struct GrabbedScreen {
    frame: Frame,
    display: capture::screen::DisplayGeometry,
}

/// Output width for screen frames. With `points` the display's point width is
/// used so one image pixel is one screen point (the space mouse tools use);
/// otherwise the caller's `max_width` applies.
fn resolve_screen_width(points_w: f64, max_width: Option<u32>, points: bool) -> u32 {
    if points && points_w >= 320.0 {
        (points_w.round() as u32).clamp(320, 2560)
    } else {
        max_width
            .map(|v| v.clamp(320, 2560))
            .unwrap_or(TOOL_SCREEN_CONFIG.max_width)
    }
}
const TOOL_CAMERA_CONFIG: CameraConfig = CameraConfig { device_id: String::new(), fps: 10, max_width: 640 };
const TOOL_LISTEN_SECONDS: u32 = 10;
/// A frame counts as "fresh" when younger than this.
const FRESH_FRAME_MS: u64 = 2_000;

struct Streams {
    screen: ScreenStreams,
    camera: CameraStreams,
    mic: MicCapture,
}

// SAFETY: the capture objects (SCStream, AVCaptureSession, cpal::Stream) are
// documented thread-safe; they are created on blocking-plugin-call threads
// and only touched from those threads (the host serializes plugin calls).
unsafe impl Send for Streams {}
unsafe impl Sync for Streams {}

pub struct VisionBackend {
    ctx: Mutex<Option<PluginCtx>>,
    streams: Mutex<Streams>,
}

impl VisionBackend {
    fn new() -> Self {
        VisionBackend {
            ctx: Mutex::new(None),
            streams: Mutex::new(Streams {
                screen: ScreenStreams::new(),
                camera: CameraStreams::new(),
                mic: MicCapture::new(),
            }),
        }
    }

    fn log(&self, msg: &str) {
        if let Ok(guard) = self.ctx.lock() {
            if let Some(ctx) = guard.as_ref() {
                ctx.info(msg);
                return;
            }
        }
        eprintln!("[vision] {msg}");
    }

    // ------------------------------------------------------------------
    // Methods
    // ------------------------------------------------------------------

    fn status(&self) -> Result<Value, String> {
        let s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let mic_status = permission::mic_status();
        let cam_status = permission::camera_status();
        let perm_str = |p: permission::AvPermission| match p {
            permission::AvPermission::Granted => "granted",
            permission::AvPermission::NotDetermined => "notDetermined",
            _ => "denied",
        };
        Ok(json!({
            "screen": {
                "granted": permission::screen_granted(),
                "streaming": s.screen.screen_running(),
                "config": {
                    "display_id": s.screen.screen_config().display_id,
                    "fps": s.screen.screen_config().fps,
                    "max_width": s.screen.screen_config().max_width,
                },
                "has_frame": s.screen.screen_frame().is_some(),
            },
            "camera": {
                "status": perm_str(cam_status),
                "streaming": s.camera.running(),
                "config": {
                    "device_id": s.camera.config().device_id,
                    "fps": s.camera.config().fps,
                    "max_width": s.camera.config().max_width,
                },
                "has_frame": s.camera.frame().is_some(),
            },
            "mic": {
                "status": perm_str(mic_status),
                "streaming": s.mic.running(),
                "error": s.mic.error(),
            },
            "system_audio": {
                "available": objc2::available!(macos = 13.0),
                "granted": permission::screen_granted(),
                "streaming": s.screen.system_running(),
                "config": {
                    "display_id": s.screen.system_config().display_id,
                },
            },
        }))
    }

    fn list_displays(&self) -> Result<Value, String> {
        let s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        Ok(json!({ "displays": s.screen.list_displays()? }))
    }

    fn list_cameras(&self) -> Result<Value, String> {
        let s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        Ok(json!({ "cameras": s.camera.list_cameras() }))
    }

    fn parse_screen_config(payload: &Value) -> ScreenConfig {
        let fallback = ScreenConfig::default();
        ScreenConfig {
            display_id: payload["display_id"].as_u64().map(|v| v as u32).unwrap_or(fallback.display_id),
            fps: payload["fps"].as_u64().map(|v| (v as u32).clamp(1, 10)).unwrap_or(fallback.fps),
            max_width: payload["max_width"].as_u64().map(|v| (v as u32).clamp(320, 2560)).unwrap_or(fallback.max_width),
        }
    }

    fn parse_camera_config(payload: &Value) -> CameraConfig {
        let fallback = CameraConfig::default();
        CameraConfig {
            device_id: payload["device_id"].as_str().unwrap_or("").to_string(),
            fps: payload["fps"].as_u64().map(|v| (v as u32).clamp(1, 60)).unwrap_or(fallback.fps),
            max_width: payload["max_width"].as_u64().map(|v| (v as u32).clamp(320, 1280)).unwrap_or(fallback.max_width),
        }
    }

    fn frame_json(frame: &Frame) -> Value {
        json!({
            "mime": "image/jpeg",
            "data_base64": encode::b64(&frame.jpeg),
            "width": frame.width,
            "height": frame.height,
            "source_id": frame.source_id,
            "captured_at_ms": frame.captured_at_ms,
        })
    }

    /// Poll the capture slot until a fresh frame appears (or the timeout
    /// passes, returning whatever is there — possibly stale or None).
    fn wait_for_frame(
        getter: impl Fn() -> Option<Frame>,
        timeout_ms: u64,
    ) -> Option<Frame> {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            if let Some(frame) = getter() {
                if now_ms().saturating_sub(frame.captured_at_ms) < FRESH_FRAME_MS {
                    return Some(frame);
                }
            }
            if Instant::now() >= deadline {
                return getter();
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Mix/resample the requested sources into a 16 kHz mono WAV (base64).
    ///
    /// Returns the WAV bytes, the total duration in ms and which sources
    /// contributed.
    fn build_audio_clip(
        mic_ring: &capture::audio::AudioRing,
        system_ring: &capture::audio::AudioRing,
        seconds: u32,
        source: &str,
    ) -> Result<(Vec<u8>, u64, Vec<&'static str>), String> {
        let mut used = Vec::new();
        let mic = if source != "system" {
            let (samples, rate) = mic_ring.take_last(seconds);
            if !samples.is_empty() {
                used.push("mic");
            }
            encode::resample_to_rate(&samples, rate, encode::TARGET_SAMPLE_RATE)
        } else {
            Vec::new()
        };
        let system = if source != "mic" {
            let (samples, rate) = system_ring.take_last(seconds);
            if !samples.is_empty() {
                used.push("system");
            }
            encode::resample_to_rate(&samples, rate, encode::TARGET_SAMPLE_RATE)
        } else {
            Vec::new()
        };
        let mixed = match source {
            "mic" => mic,
            "system" => system,
            _ => encode::mix_streams(&mic, &system),
        };
        if mixed.is_empty() {
            return Ok((Vec::new(), 0, used));
        }
        let duration_ms = (mixed.len() as f64 / encode::TARGET_SAMPLE_RATE as f64 * 1000.0) as u64;
        let wav = encode::wav16_from_mono(&mixed)?;
        Ok((wav, duration_ms, used))
    }

    fn get_audio(&self, payload: &Value) -> Result<Value, String> {
        let s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let seconds = payload["seconds"]
            .as_u64()
            .map(|v| (v as u32).clamp(1, capture::audio::MAX_BUFFER_SECONDS))
            .unwrap_or(TOOL_LISTEN_SECONDS);
        let source = payload["source"].as_str().unwrap_or("mix");
        if !matches!(source, "mic" | "system" | "mix") {
            return Err("source must be mic, system or mix".into());
        }
        let (wav, duration_ms, used) =
            Self::build_audio_clip(&s.mic.ring(), &s.screen.system_ring(), seconds, source)?;
        if wav.is_empty() {
            return Ok(json!({ "empty": true, "duration_ms": 0, "sources": used }));
        }
        Ok(json!({
            "mime": "audio/wav",
            "data_base64": encode::b64(&wav),
            "sample_rate": encode::TARGET_SAMPLE_RATE,
            "duration_ms": duration_ms,
            "sources": used,
        }))
    }

    fn audio_level(&self) -> Result<Value, String> {
        let s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        Ok(json!({
            "mic": s.mic.ring().level(),
            "system": s.screen.system_ring().level(),
            "mic_streaming": s.mic.running(),
            "system_streaming": s.screen.system_running(),
        }))
    }

    // ------------------------------------------------------------------
    // Tools
    // ------------------------------------------------------------------

    /// `{"companion_media": {text, image?, audio?}}` — the envelope the chat
    /// plugin's media-parts parser turns into provider content parts.
    fn media_envelope(text: String, image: Option<Value>, audio: Option<Value>) -> Value {
        let mut media = json!({ "text": text });
        if let Some(i) = image {
            media["image"] = i;
        }
        if let Some(a) = audio {
            media["audio"] = a;
        }
        json!({ "companion_media": media })
    }

    /// Grab a screen frame. `start` allows starting the stream; `reuse`
    /// keeps an already-running stream's fps instead of restarting it for a
    /// caller that only wants a frame (capability consumers).
    fn grab_screen(&self, args: &Value, start: bool, reuse: bool) -> Result<GrabbedScreen, String> {
        let display_id = args["display_id"].as_u64().map(|v| v as u32).unwrap_or(0);
        // `points: true` asks for frames in the display's point space, so a
        // coordinate read off a frame maps 1:1 to the screen points the mouse
        // tools use (no scale arithmetic for the model to get wrong).
        let (points_w, _) = capture::screen::display_point_size(display_id);
        let max_width = resolve_screen_width(
            points_w,
            args["max_width"].as_u64().map(|v| v as u32),
            args["points"].as_bool().unwrap_or(false),
        );
        // Callers streaming frames (e.g. the chat panel feeding a Live
        // session) ask for their own rate; the stream fps is fixed at start.
        let fps = args["fps"]
            .as_u64()
            .map(|v| (v as u32).clamp(1, 10))
            .unwrap_or(TOOL_SCREEN_CONFIG.fps);
        let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        // Restart when the running stream would answer from another display
        // or (unless reusing) at another rate: the caller must not get frames
        // that do not match the request. Same display + fps keeps the stream
        // as-is (the settings tab's stream keeps running).
        let running = s.screen.screen_running();
        let running_cfg = s.screen.screen_config();
        let mismatch = !running
            || (display_id != 0 && display_id != running_cfg.display_id)
            || (!reuse && fps != running_cfg.fps);
        if mismatch {
            if !start {
                return Err("screen stream is not running".into());
            }
            s.screen
                .start_screen(ScreenConfig { display_id, max_width, fps })
                .map_err(|e| format!("screen capture failed to start: {e}"))?;
        }
        let frame = Self::wait_for_frame(|| s.screen.screen_frame(), 2_000)
            .ok_or("No screen frame captured yet (stream may still be starting)")?;
        let source_display = frame
            .source_id
            .strip_prefix("display:")
            .and_then(|id| id.parse::<u32>().ok())
            .unwrap_or(display_id);
        Ok(GrabbedScreen {
            frame,
            display: capture::screen::display_geometry(source_display),
        })
    }

    fn tool_capture_screen(&self, args: &Value) -> Result<Value, String> {
        let grabbed = self.grab_screen(args, true, false)?;
        let frame = &grabbed.frame;
        let (points_w, points_h) = (grabbed.display.width, grabbed.display.height);
        let scale = if frame.width > 0 { points_w / frame.width as f64 } else { 1.0 };
        let text = if args["coords_hint"].as_bool().unwrap_or(false) {
            format!(
                "Screenshot captured: {}x{} px image of a {:.0}x{:.0} point display. \
Coordinates for the click/scroll tools are in SCREEN POINTS (top-left origin): \
multiply image pixel coordinates by {:.2} to convert.",
                frame.width, frame.height, points_w, points_h, scale
            )
        } else {
            format!("Screen captured ({}x{}).", frame.width, frame.height)
        };
        Ok(Self::media_envelope(text, Some(Self::frame_json(frame)), None))
    }

    fn tool_capture_camera(&self, args: &Value) -> Result<Value, String> {
        let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        if !s.camera.running() {
            let cfg = CameraConfig {
                max_width: args["max_width"]
                    .as_u64()
                    .map(|v| (v as u32).clamp(320, 1280))
                    .unwrap_or(TOOL_CAMERA_CONFIG.max_width),
                ..TOOL_CAMERA_CONFIG
            };
            s.camera
                .start(cfg)
                .map_err(|e| format!("camera capture failed to start: {e}"))?;
        }
        let frame = Self::wait_for_frame(|| s.camera.frame(), 2_000)
            .ok_or("No camera frame captured yet (stream may still be starting)")?;
        let text = format!(
            "Camera image captured ({}x{}).",
            frame.width, frame.height
        );
        Ok(Self::media_envelope(text, Some(Self::frame_json(&frame)), None))
    }

    fn tool_listen(&self, args: &Value) -> Result<Value, String> {
        let seconds = args["seconds"]
            .as_u64()
            .map(|v| (v as u32).clamp(1, capture::audio::MAX_BUFFER_SECONDS))
            .unwrap_or(TOOL_LISTEN_SECONDS);
        let source = args["source"].as_str().unwrap_or("mix").to_string();
        if !matches!(source.as_str(), "mic" | "system" | "mix") {
            return Err("source must be mic, system or mix".into());
        }

        let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let mut notes: Vec<String> = Vec::new();

        let mic_was_off = !s.mic.running();
        if mic_was_off || matches!(source.as_str(), "mic" | "mix") {
            if mic_was_off {
                s.mic
                    .start()
                    .map_err(|e| format!("microphone failed to start: {e}"))?;
                notes.push("microphone just started".into());
            }
        }
        let system_was_off = !s.screen.system_running();
        if matches!(source.as_str(), "system" | "mix") && system_was_off {
            match s.screen.start_system_audio(SystemAudioConfig::default()) {
                Ok(()) => notes.push("system audio just started".into()),
                Err(e) => notes.push(format!("system audio unavailable: {e}")),
            }
        }
        // Fresh starts have empty rings; give them a moment to fill so the
        // clip is never zero-length.
        if mic_was_off || system_was_off {
            let fill = seconds.min(2) as u64;
            std::thread::sleep(Duration::from_millis(fill * 1000));
        }

        let (wav, duration_ms, used) = Self::build_audio_clip(
            &s.mic.ring(),
            &s.screen.system_ring(),
            seconds,
            &source,
        )?;
        if wav.is_empty() {
            return Ok(Self::media_envelope(
                format!(
                    "No audio captured. Sources tried: {}. {}",
                    if used.is_empty() { source } else { used.join(", ") },
                    notes.join("; ")
                ),
                None,
                None,
            ));
        }
        let mut text = format!(
            "Audio captured: {:.1}s from {}. {}",
            duration_ms as f64 / 1000.0,
            used.join(" + "),
            notes.join("; ")
        );
        // lfm3-omni-class models transcribe the clip themselves; a nudge
        // helps smaller ones use it.
        text.push_str(" Listen to it and report what you heard.");
        Ok(Self::media_envelope(
            text,
            None,
            Some(json!({
                "format": "wav",
                "data_base64": encode::b64(&wav),
                "sample_rate": encode::TARGET_SAMPLE_RATE,
                "duration_ms": duration_ms,
                "sources": used,
            })),
        ))
    }

    fn handle_tool(&self, payload: &Value) -> Result<Value, String> {
        let name = payload["name"].as_str().unwrap_or_default();
        let args = &payload["args"];
        match name {
            "capture_screen" => self.tool_capture_screen(args),
            "capture_camera" => self.tool_capture_camera(args),
            "listen" => self.tool_listen(args),
            other => Err(format!("unknown tool: {other}")),
        }
    }

    // ------------------------------------------------------------------
    // Backend capability (`vision.capture`)
    // ------------------------------------------------------------------

    /// Read-only screen stream state: never starts capture.
    fn screen_status(&self) -> Value {
        let s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let cfg = s.screen.screen_config();
        let display = capture::screen::display_geometry(cfg.display_id);
        json!({
            "running": s.screen.screen_running(),
            "granted": permission::screen_granted(),
            "display": {
                "id": display.id,
                "x": display.x,
                "y": display.y,
                "width": display.width,
                "height": display.height,
            },
            "config": {
                "display_id": cfg.display_id,
                "fps": cfg.fps,
                "max_width": cfg.max_width,
            },
            "frame": s.screen.screen_frame().map(|f| json!({
                "width": f.width,
                "height": f.height,
                "source_id": f.source_id,
                "captured_at_ms": f.captured_at_ms,
            })),
        })
    }

    /// Answer a capability call routed by the host:
    /// `{"capability", "method", "payload"}`. The vision frontend publishes
    /// the same name in the webview registry; this is the backend half other
    /// plugins' backends reach through `host_call("capabilities", "call")`.
    fn capability_call(&self, payload: &Value) -> Result<Value, String> {
        let capability = payload["capability"].as_str().unwrap_or_default();
        if capability != CAPABILITY {
            return Err(format!("unknown capability: {capability}"));
        }
        let method = payload["method"].as_str().unwrap_or_default();
        let args = payload.get("payload").cloned().unwrap_or(Value::Null);
        match method {
            "status" => Ok(self.screen_status()),
            // Same shape as the frontend provider's screenConfig: the full
            // vision.status object (the screen part is what consumers read).
            "screenConfig" => self.status(),
            "latest" => {
                let s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
                match s.screen.screen_frame() {
                    Some(frame) => Ok(Self::frame_json(&frame)),
                    None => Ok(json!({ "empty": true, "running": s.screen.screen_running() })),
                }
            }
            "screen" => {
                let grabbed = self.grab_screen(&args, true, true)?;
                let mut out = Self::frame_json(&grabbed.frame);
                out["display"] = json!({
                    "id": grabbed.display.id,
                    "x": grabbed.display.x,
                    "y": grabbed.display.y,
                    "width": grabbed.display.width,
                    "height": grabbed.display.height,
                });
                Ok(out)
            }
            "stopScreen" => {
                let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
                s.screen.stop_screen();
                Ok(json!({ "streaming": false }))
            }
            other => Err(format!("unknown {CAPABILITY} method: {other}")),
        }
    }

    fn start_audio(&self, payload: &Value) -> Result<Value, String> {
        let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = json!({});
        if payload.get("mic").and_then(Value::as_bool).unwrap_or(true) {
            s.mic
                .start()
                .map_err(|e| format!("microphone failed to start: {e}"))?;
            out["mic"] = json!(true);
        }
        if payload.get("system").and_then(Value::as_bool).unwrap_or(false) {
            match s.screen.start_system_audio(SystemAudioConfig::default()) {
                Ok(()) => out["system"] = json!(true),
                Err(e) => out["system"] = json!({ "error": e }),
            }
        }
        Ok(out)
    }

    fn stop_audio(&self, payload: &Value) -> Result<Value, String> {
        let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = json!({});
        if payload.get("mic").and_then(Value::as_bool).unwrap_or(true) {
            s.mic.stop();
            out["mic"] = json!(false);
        }
        if payload.get("system").and_then(Value::as_bool).unwrap_or(true) {
            s.screen.stop_system_audio();
            out["system"] = json!(false);
        }
        Ok(out)
    }
}

fn now_ms() -> u64 {
    capture::now_ms()
}

impl Plugin for VisionBackend {
    fn init(&mut self, ctx: PluginCtx) -> Result<(), String> {
        // Publish the backend half of `vision.capture` so other plugins'
        // backends (DeskDive's screen observation) can get frames through
        // this plugin instead of opening the screen themselves.
        let published = ctx.host_call(
            "capabilities",
            "provide",
            &json!({ "name": CAPABILITY }),
        );
        *self.ctx.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctx);
        match published {
            Ok(_) => self.log(&format!("published capability {CAPABILITY}")),
            Err(e) => self.log(&format!("could not publish {CAPABILITY}: {e}")),
        }
        self.log("vision backend ready (screen/camera/audio capture)");
        Ok(())
    }

    fn handle(&mut self, method: &str, payload: Value) -> Result<Value, String> {
        match method {
            "capability_call" => self.capability_call(&payload),
            "vision.status" => self.status(),
            "vision.list_displays" => self.list_displays(),
            "vision.list_cameras" => self.list_cameras(),
            "vision.start_screen" => {
                let cfg = Self::parse_screen_config(&payload);
                let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
                s.screen.start_screen(cfg)?;
                Ok(json!({ "streaming": true, "config": {
                    "display_id": cfg.display_id, "fps": cfg.fps, "max_width": cfg.max_width } }))
            }
            "vision.stop_screen" => {
                let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
                s.screen.stop_screen();
                Ok(json!({ "streaming": false }))
            }
            "vision.get_screen_frame" => {
                let s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
                match s.screen.screen_frame() {
                    Some(frame) => Ok(Self::frame_json(&frame)),
                    None => Ok(json!({ "empty": true })),
                }
            }
            "vision.start_camera" => {
                let cfg = Self::parse_camera_config(&payload);
                let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
                s.camera.start(cfg.clone())?;
                Ok(json!({ "streaming": true, "config": {
                    "device_id": cfg.device_id, "fps": cfg.fps, "max_width": cfg.max_width } }))
            }
            "vision.stop_camera" => {
                let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
                s.camera.stop();
                Ok(json!({ "streaming": false }))
            }
            "vision.get_camera_frame" => {
                let s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
                match s.camera.frame() {
                    Some(frame) => Ok(Self::frame_json(&frame)),
                    None => Ok(json!({ "empty": true })),
                }
            }
            "vision.start_audio" => self.start_audio(&payload),
            "vision.stop_audio" => self.stop_audio(&payload),
            "vision.get_audio" => self.get_audio(&payload),
            "vision.audio_level" => self.audio_level(),
            "tool" => self.handle_tool(&payload),
            _ => Err(format!("unknown method: {method}")),
        }
    }

    fn tools(&mut self) -> Vec<ToolDef> {
        vec![
            ToolDef {
                name: "capture_screen".into(),
                description: "Look at the user's screen right now: returns a screenshot \
image you can analyze. Use when the user asks what's on their screen, what a page/app shows, \
or any task that needs to know what is currently visible on the display."
                    .into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "display_id": {
                            "type": "number",
                            "description": "Optional display id (0 = main display)"
                        },
                        "max_width": {
                            "type": "number",
                            "description": "Optional screenshot max width in pixels (320-2560)"
                        },
                        "fps": {
                            "type": "number",
                            "description": "Optional screen stream frame rate, 1-10 (default 2)"
                        }
                    }
                }),
            },
            ToolDef {
                name: "capture_camera".into(),
                description: "Look at the user through their webcam right now: returns a \
camera image you can analyze. Use when the user asks what you see or what they look like."
                    .into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "max_width": {
                            "type": "number",
                            "description": "Optional image max width in pixels (320-1280)"
                        }
                    }
                }),
            },
            ToolDef {
                name: "listen".into(),
                description: "Listen to recent ambient audio: the user's microphone and \
desktop/system sounds. Returns an audio clip you can hear and transcribe. Use when the user \
asks what is being said around them or what sound is playing."
                    .into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "seconds": {
                            "type": "number",
                            "description": "How much recent audio to return, 1-30 seconds (default 10)"
                        },
                        "source": {
                            "type": "string",
                            "description": "mic, system or mix (default mix)"
                        }
                    }
                }),
            },
        ]
    }

    fn shutdown(&mut self) {
        let mut s = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        s.screen.stop_screen();
        s.screen.stop_system_audio();
        s.camera.stop();
        s.mic.stop();
    }
}

export_plugin!(VisionBackend::new());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode;

    #[test]
    fn screen_width_follows_points_when_requested() {
        assert_eq!(resolve_screen_width(1710.0, Some(1280), true), 1710);
        assert_eq!(resolve_screen_width(1710.0, None, true), 1710);
        // Without the flag the caller's width wins.
        assert_eq!(resolve_screen_width(1710.0, Some(1280), false), 1280);
        assert_eq!(resolve_screen_width(1710.0, None, false), 1280);
        // Unknown/absurd geometry falls back to the requested width.
        assert_eq!(resolve_screen_width(0.0, Some(960), true), 960);
    }

    /// The media envelope keeps its shape whether or not media is present —
    /// the chat plugin's parser keys off the top-level `companion_media`.
    #[test]
    fn envelope_shape() {
        let v = VisionBackend::media_envelope(
            "Screen captured (1280x800).".into(),
            Some(json!({ "mime": "image/jpeg", "data_base64": "AAEC" })),
            None,
        );
        assert_eq!(v["companion_media"]["text"], "Screen captured (1280x800).");
        assert_eq!(v["companion_media"]["image"]["mime"], "image/jpeg");
        assert!(v["companion_media"].get("audio").is_none());

        let plain = VisionBackend::media_envelope("No audio captured.".into(), None, None);
        assert_eq!(plain["companion_media"]["text"], "No audio captured.");
        assert!(plain["companion_media"].get("image").is_none());
    }

    #[test]
    fn mix_aligns_tails() {
        let a = vec![0.1, 0.2, 0.3];
        let b = vec![0.5];
        // Tails align "now": b's sample lands at a's last slot.
        assert_eq!(encode::mix_streams(&a, &b), vec![0.1, 0.2, 0.8]);
    }

    #[test]
    fn audio_clip_mixes_and_measures() {
        // 1 s of "speech" at 48k on mic, nothing on system.
        let mic = capture::audio::AudioRing::new();
        let sys = capture::audio::AudioRing::new();
        mic.push(&vec![0.1f32; 48_000], 48_000);
        let (wav, duration_ms, used) =
            VisionBackend::build_audio_clip(&mic, &sys, 10, "mix").unwrap();
        assert_eq!(used, vec!["mic"]);
        assert_eq!(duration_ms, 1000);
        assert_eq!(&wav[0..4], b"RIFF");
    }

    #[test]
    fn resample_and_wav_helpers_wired() {
        let down = encode::resample_to_rate(&[0.0, 1.0], 48_000, 16_000);
        assert!(!down.is_empty());
    }

    /// The backend capability is the surface other plugins' backends use:
    /// status must answer without starting capture, and wrong names/methods
    /// must fail loudly instead of silently returning nothing.
    #[test]
    fn capability_status_is_read_only_and_validates_names() {
        let backend = VisionBackend::new();
        let status = backend
            .capability_call(&json!({
                "capability": "vision.capture",
                "method": "status",
                "payload": null
            }))
            .unwrap();
        assert!(status.get("running").is_some());
        assert!(status["display"]["width"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(status["config"].is_object());

        let latest = backend
            .capability_call(&json!({ "capability": "vision.capture", "method": "latest" }))
            .unwrap();
        assert_eq!(latest["empty"], true);

        assert!(backend
            .capability_call(&json!({ "capability": "other.capture", "method": "status" }))
            .is_err());
        assert!(backend
            .capability_call(&json!({ "capability": "vision.capture", "method": "nope" }))
            .is_err());
    }
}
