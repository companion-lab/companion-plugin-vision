//! Capture backends: ScreenCaptureKit (screen frames + system audio),
//! AVFoundation (camera) and cpal (microphone).
//!
//! All modules keep shared state behind `Arc`-ed slots/rings written from
//! ObjC/cpal callback threads and read from plugin calls.

pub mod audio;
pub mod camera;
pub mod screen;

/// A captured, JPEG-encoded still frame.
#[derive(Clone)]
pub struct Frame {
    pub jpeg: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// CGDirectDisplayID (screen) or device uniqueID (camera).
    pub source_id: String,
    pub captured_at_ms: u64,
}

pub type FrameSlot = std::sync::Arc<std::sync::Mutex<Option<Frame>>>;

pub fn new_frame_slot() -> FrameSlot {
    std::sync::Arc::new(std::sync::Mutex::new(None))
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
