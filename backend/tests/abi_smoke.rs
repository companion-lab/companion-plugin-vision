//! ABI smoke test: load the built cdylib exactly the way the host does
//! (dlopen + vtable) and exercise the request surface that needs no TCC
//! prompt — status reads, tool listing, camera/display enumeration failures.
//!
//! Run: cargo test --test abi_smoke --release
//! (debug builds work too; the test builds the dylib path from CARGO_ vars)

use std::ffi::c_void;
use std::path::PathBuf;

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

// Null callbacks: the SDK guards every bridge call on `user == null`, so a
// null user with null fn pointers is a safe standalone configuration.
extern "C" fn noop_event(_: *mut c_void, _: *const u8, _: usize, _: *const u8, _: usize) {}
extern "C" fn noop_log(_: *mut c_void, _: u32, _: *const u8, _: usize) {}
extern "C" fn noop_dir(_: *mut c_void, _: *mut u8, _: usize) -> usize {
    0
}

fn dylib_path() -> PathBuf {
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let name = if cfg!(target_os = "macos") {
        "libvision_backend.dylib"
    } else {
        "libvision_backend.so"
    };
    manifest.join("target").join(profile).join(name)
}

fn buffer_string(lib: &libloading::Library, buf: RawBuffer) -> String {
    unsafe {
        let free: libloading::Symbol<extern "C" fn(RawBuffer)> =
            lib.get(b"companion_plugin_free_buffer").unwrap();
        let s = std::slice::from_raw_parts(buf.ptr, buf.len).to_vec();
        free(buf);
        String::from_utf8(s).expect("envelope is UTF-8")
    }
}

#[test]
fn dylib_loads_and_answers_status_and_tools() {
    let path = dylib_path();
    assert!(path.exists(), "build the cdylib first: {}", path.display());
    let lib = unsafe { libloading::Library::new(&path) }.expect("dlopen");

    unsafe {
        let abi: libloading::Symbol<extern "C" fn() -> u32> =
            lib.get(b"companion_plugin_abi_version").unwrap();
        assert_eq!(abi(), 2, "ABI must match the SDK's");

        let bridge = HostBridge {
            user: std::ptr::null_mut(),
            emit_event: noop_event,
            log: noop_log,
            data_dir: noop_dir,
            plugin_dir: noop_dir,
        };
        let create: libloading::Symbol<extern "C" fn(HostBridge) -> *mut c_void> =
            lib.get(b"companion_plugin_create").unwrap();
        let instance = create(bridge);
        assert!(!instance.is_null());

        let handle: libloading::Symbol<
            extern "C" fn(*mut c_void, *const u8, usize, *const u8, usize) -> RawBuffer,
        > = lib.get(b"companion_plugin_handle").unwrap();
        let tools_fn: libloading::Symbol<extern "C" fn(*mut c_void) -> RawBuffer> =
            lib.get(b"companion_plugin_tools").unwrap();
        let destroy: libloading::Symbol<extern "C" fn(*mut c_void)> =
            lib.get(b"companion_plugin_destroy").unwrap();

        // tools(): the three perception tools, names unqualified.
        let raw = tools_fn(instance);
        let tools_json = buffer_string(&lib, raw);
        let tools: Vec<serde_json::Value> = serde_json::from_str(&tools_json).unwrap();
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|t| t.get("name").and_then(|n| n.as_str()))
            .collect();
        assert_eq!(names, vec!["capture_screen", "capture_camera", "listen"]);

        // vision.status: must answer ok with the four sections.
        let method = b"vision.status";
        let raw = handle(instance, method.as_ptr(), method.len(), std::ptr::null(), 0);
        let envelope: serde_json::Value = serde_json::from_str(&buffer_string(&lib, raw)).unwrap();
        assert_eq!(envelope["ok"], true, "status: {envelope}");
        let v = &envelope["value"];
        assert!(v["screen"]["granted"].is_boolean());
        assert!(v["camera"]["status"].is_string());
        assert!(v["mic"]["status"].is_string());
        assert!(v["system_audio"]["available"].is_boolean());

        // vision.get_screen_frame with no stream: empty, ok.
        let method = b"vision.get_screen_frame";
        let raw = handle(instance, method.as_ptr(), method.len(), std::ptr::null(), 0);
        let envelope: serde_json::Value = serde_json::from_str(&buffer_string(&lib, raw)).unwrap();
        assert_eq!(envelope["ok"], true, "get_screen_frame: {envelope}");
        assert_eq!(envelope["value"]["empty"], true);

        // Unknown method: error envelope, no panic.
        let method = b"vision.nope";
        let raw = handle(instance, method.as_ptr(), method.len(), std::ptr::null(), 0);
        let envelope: serde_json::Value = serde_json::from_str(&buffer_string(&lib, raw)).unwrap();
        assert_eq!(envelope["ok"], false);

        // Tool dispatch for an unknown tool: error envelope.
        let payload = br#"{"name":"nope","args":{}}"#;
        let method = b"tool";
        let raw = handle(
            instance,
            method.as_ptr(),
            method.len(),
            payload.as_ptr(),
            payload.len(),
        );
        let envelope: serde_json::Value = serde_json::from_str(&buffer_string(&lib, raw)).unwrap();
        assert_eq!(envelope["ok"], false);

        destroy(instance);
    }
}
