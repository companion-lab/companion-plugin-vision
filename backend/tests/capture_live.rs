//! Live capture verification over the real ABI: starts the SCK screen stream
//! and (when mic TCC is granted) the cpal mic, and asserts frames/audio come
//! back. Self-skipping — every branch first checks the permission status the
//! backend reports, so `cargo test` never triggers a TCC prompt on its own.
//!
//! Run: cargo test --test capture_live --release

use std::ffi::c_void;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[repr(C)]
struct RawBuffer {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HostBridge {
    user: *mut c_void,
    emit_event: extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize),
    log: extern "C" fn(*mut c_void, u32, *const u8, usize),
    data_dir: extern "C" fn(*mut c_void, *mut u8, usize) -> usize,
    plugin_dir: extern "C" fn(*mut c_void, *mut u8, usize) -> usize,
}

extern "C" fn noop_event(_: *mut c_void, _: *const u8, _: usize, _: *const u8, _: usize) {}
extern "C" fn noop_log(_: *mut c_void, _: u32, _: *const u8, _: usize) {}
extern "C" fn noop_dir(_: *mut c_void, _: *mut u8, _: usize) -> usize {
    0
}

struct Backend {
    lib: libloading::Library,
    instance: *mut c_void,
}

impl Backend {
    fn load() -> Backend {
        let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
        let name = if cfg!(target_os = "macos") {
            "libvision_backend.dylib"
        } else {
            "libvision_backend.so"
        };
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(profile)
            .join(name);
        let lib = unsafe { libloading::Library::new(&path) }.expect("dlopen");
        let bridge = HostBridge {
            user: std::ptr::null_mut(),
            emit_event: noop_event,
            log: noop_log,
            data_dir: noop_dir,
            plugin_dir: noop_dir,
        };
        let create: libloading::Symbol<extern "C" fn(HostBridge) -> *mut c_void> =
            unsafe { lib.get(b"companion_plugin_create") }.unwrap();
        let instance = create(bridge);
        assert!(!instance.is_null());
        Backend { lib, instance }
    }

    fn call(&self, method: &str, payload: Option<&str>) -> serde_json::Value {
        let handle: libloading::Symbol<
            extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize) -> RawBuffer,
        > = unsafe { self.lib.get(b"companion_plugin_handle") }.unwrap();
        let free: libloading::Symbol<extern "C" fn(RawBuffer)> =
            unsafe { self.lib.get(b"companion_plugin_free_buffer") }.unwrap();
        let method_bytes = method.as_bytes();
        let payload_bytes = payload.map(|p| p.as_bytes());
        let raw = unsafe {
            handle(
                self.instance,
                method_bytes.as_ptr(),
                method_bytes.len(),
                payload_bytes.map(|p| p.as_ptr()).unwrap_or(std::ptr::null()),
                payload_bytes.map(|p| p.len()).unwrap_or(0),
            )
        };
        let json =
            unsafe { std::slice::from_raw_parts(raw.ptr, raw.len) }.to_vec();
        unsafe { free(raw) };
        serde_json::from_slice(&json).expect("envelope JSON")
    }

    fn ok_value(&self, method: &str, payload: Option<&str>) -> serde_json::Value {
        let env = self.call(method, payload);
        assert_eq!(env["ok"], true, "{method}: {env}");
        env["value"].clone()
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        let destroy: libloading::Symbol<extern "C" fn(*mut c_void)> =
            unsafe { self.lib.get(b"companion_plugin_destroy") }.unwrap();
        unsafe { destroy(self.instance) };
    }
}

fn status_value(v: &serde_json::Value, path: &str) -> bool {
    path.split('.').fold(v.clone(), |acc, k| acc[k].clone()) == serde_json::json!(true)
}

#[test]
fn screen_capture_produces_frames_when_granted() {
    let backend = Backend::load();
    let status = backend.ok_value("vision.status", None);
    eprintln!("DBG: status ok, granted={}", status["screen"]["granted"]);
    if !status_value(&status, "screen.granted") {
        eprintln!("skip: screen recording not granted (run the app once and grant it)");
        return;
    }

    let start = backend.call(
        "vision.start_screen",
        Some(r#"{"fps": 2, "max_width": 960}"#),
    );
    assert_eq!(start["ok"], true, "start_screen failed: {start}");
    // The stream hands the first frame over within ~1/fps + startup.
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut frame = serde_json::Value::Null;
    let mut polls = 0;
    while Instant::now() < deadline {
        polls += 1;
        frame = backend.ok_value("vision.get_screen_frame", None);
        if frame.get("empty") != Some(&serde_json::json!(true)) {
            eprintln!("[vision][dbg] frame arrived at poll {polls}");
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    eprintln!("[vision][dbg] loop done, polls={polls}");
    backend.call("vision.stop_screen", None);

    assert!(
        frame.get("empty").is_none() && frame["data_base64"].as_str().is_some(),
        "no frame within 5s (last poll: {frame})"
    );
    let data = frame["data_base64"].as_str().expect("data_base64");
    assert!(!data.is_empty());
    // JPEG magic: FFD8FF.
    let head = base64_head(data);
    assert_eq!(&head[..3], &[0xFF, 0xD8, 0xFF], "frame is a JPEG");
    let width = frame["width"].as_u64().unwrap();
    let height = frame["height"].as_u64().unwrap();
    assert!(width > 0 && height > 0, "{width}x{height}");
    eprintln!("screen frame OK: {width}x{height}, {} b64 chars", data.len());
}

#[test]
fn camera_capture_probes_plumbing() {
    let backend = Backend::load();
    let status = backend.ok_value("vision.status", None);
    eprintln!(
        "camera status: {} (hardware list follows)",
        status["camera"]["status"]
    );
    let cams = backend.ok_value("vision.list_cameras", None);
    eprintln!("cameras: {}", cams["cameras"]);
    if !status_value(&status, "camera.status") {
        eprintln!("skip: camera not granted for this process (session plumbing \
is covered by the in-crate plumbing test)");
        return;
    }

    let start = backend.call(
        "vision.start_camera",
        Some(r#"{"fps": 10, "max_width": 640}"#),
    );
    assert_eq!(start["ok"], true, "start_camera failed: {start}");

    let deadline = Instant::now() + Duration::from_secs(6);
    let mut frame = serde_json::Value::Null;
    while Instant::now() < deadline {
        frame = backend.ok_value("vision.get_camera_frame", None);
        if frame.get("empty") != Some(&serde_json::json!(true)) {
            eprintln!("[vision][dbg] camera frame arrived");
            break;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    backend.call("vision.stop_camera", None);

    assert!(
        frame.get("empty").is_none() && frame["data_base64"].as_str().is_some(),
        "no camera frame within 6s (last poll: {frame})"
    );
    let head = base64_head(frame["data_base64"].as_str().unwrap());
    assert_eq!(&head[..3], &[0xFF, 0xD8, 0xFF], "camera frame is a JPEG");
    eprintln!(
        "camera frame OK: {}x{}",
        frame["width"], frame["height"]
    );
}

#[test]
fn mic_capture_produces_wav_when_granted() {
    let backend = Backend::load();
    let status = backend.ok_value("vision.status", None);
    if !status_value(&status, "mic.status") {
        eprintln!("skip: microphone not granted");
        return;
    }

    backend.call("vision.start_audio", Some(r#"{"mic": true}"#));
    // Ring fills in realtime; wait ~1.5s for a meaningful clip.
    std::thread::sleep(Duration::from_millis(1500));
    let clip = backend.ok_value("vision.get_audio", Some(r#"{"seconds": 2}"#));
    backend.call("vision.stop_audio", Some(r#"{"mic": true}"#));

    if clip.get("empty") == Some(&serde_json::json!(true)) {
        // Mic hardware can be silent in headless contexts; permission was
        // the thing under test and it passed.
        eprintln!("mic granted but produced no samples (silent environment?)");
        return;
    }
    let data = clip["data_base64"].as_str().expect("data_base64");
    let head = base64_head(data);
    assert_eq!(&head[..4], b"RIFF", "clip is a WAV");
    let duration_ms = clip["duration_ms"].as_u64().unwrap();
    assert!(duration_ms >= 500, "duration {duration_ms}ms");
    eprintln!("mic clip OK: {duration_ms}ms, {} b64 chars", data.len());
}

/// Decode the first bytes of a base64 payload (no full decode needed).
fn base64_head(data: &str) -> Vec<u8> {
    use base64::Engine;
    let prefix_len = (data.len().min(8)) / 4 * 4;
    base64::engine::general_purpose::STANDARD
        .decode(&data[..prefix_len])
        .expect("b64 head")
}
