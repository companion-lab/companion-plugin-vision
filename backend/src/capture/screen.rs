//! ScreenCaptureKit capture: screen video frames and system/desktop audio.
//!
//! Two independent SCStreams per configuration, both over the same display
//! filter (our own windows excluded, so the avatar overlay never captures
//! itself):
//!
//! - `ScreenCapture` delivers scaled JPEG frames into a single-slot buffer —
//!   perception needs "the latest frame", not a queue.
//! - `SystemAudioCapture` runs a stream with tiny video + `capturesAudio`,
//!   downmixes the delivered AudioBufferList to mono and feeds a rolling
//!   30 s ring ([`AudioRing`]). Requires macOS 13+ (`excludesCurrentProcessAudio`).
//!
//! SCK requires screen-recording TCC; `permission::ensure_screen` gates both.

use std::ffi::c_void;
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;

use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchRetained};
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{AnyThread, DefinedClass};
use objc2_core_media::{CMTime, CMAudioFormatDescriptionGetStreamBasicDescription};
use objc2_foundation::{NSArray, NSError, NSBundle, NSObject, NSObjectProtocol};
use objc2_screen_capture_kit::{
    SCContentFilter, SCDisplay, SCRunningApplication, SCShareableContent, SCStream,
    SCStreamConfiguration, SCStreamOutput, SCStreamOutputType,
};

use super::audio::AudioRing;
use super::{Frame, FrameSlot, now_ms};
use crate::encode;
use crate::permission;

// --- CoreVideo pixel-buffer C helpers (raw pointers: video CMSampleBuffers
// always carry a CVPixelBuffer, which is what these functions expect) ---
pub(crate) mod cv {
    use std::ffi::c_void;

    extern "C-unwind" {
        pub fn CVPixelBufferLockBaseAddress(buffer: *mut c_void, lock_flags: u32) -> i32;
        pub fn CVPixelBufferUnlockBaseAddress(buffer: *mut c_void, lock_flags: u32) -> i32;
        pub fn CVPixelBufferGetBaseAddress(buffer: *mut c_void) -> *mut c_void;
        pub fn CVPixelBufferGetWidth(buffer: *mut c_void) -> usize;
        pub fn CVPixelBufferGetHeight(buffer: *mut c_void) -> usize;
        pub fn CVPixelBufferGetBytesPerRow(buffer: *mut c_void) -> usize;
        pub fn CVPixelBufferGetPixelFormatType(buffer: *mut c_void) -> u32;
        pub fn CVPixelBufferGetPlaneCount(buffer: *mut c_void) -> usize;
        pub fn CVPixelBufferGetBaseAddressOfPlane(buffer: *mut c_void, plane: usize) -> *mut c_void;
        pub fn CVPixelBufferGetBytesPerRowOfPlane(buffer: *mut c_void, plane: usize) -> usize;
    }

    pub const LOCK_READ_ONLY: u32 = 0x0000_0001; // kCVPixelBufferLock_ReadOnly
}

// --- Display geometry (global point space, for the coordinate hint) ---
//
// The point size (not pixel size) is the coordinate space AX frames and
// CGEvents use; consumers of captured frames (e.g. the computer-use plugin)
// need it to map image pixel coordinates onto screen coordinates.

#[repr(C)]
#[derive(Clone, Copy)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C-unwind" {
    fn CGMainDisplayID() -> u32;
    fn CGDisplayBounds(display: u32) -> CGRect;
}

/// Size of a display in points. `0` resolves to the main display, matching
/// `pick_display`'s handling of `display_id: 0`.
pub fn display_point_size(display_id: u32) -> (f64, f64) {
    // SAFETY: plain CoreGraphics geometry reads.
    unsafe {
        let id = if display_id == 0 { CGMainDisplayID() } else { display_id };
        let bounds = CGDisplayBounds(id);
        (bounds.size.width, bounds.size.height)
    }
}

/// Where a display sits in the global display coordinate space (points,
/// top-left origin). `0` resolves to the main display, so `id` is always the
/// concrete CGDirectDisplayID the geometry belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayGeometry {
    pub id: u32,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

pub fn display_geometry(display_id: u32) -> DisplayGeometry {
    // SAFETY: plain CoreGraphics geometry reads.
    unsafe {
        let id = if display_id == 0 { CGMainDisplayID() } else { display_id };
        let bounds = CGDisplayBounds(id);
        DisplayGeometry {
            id,
            x: bounds.origin.x,
            y: bounds.origin.y,
            width: bounds.size.width,
            height: bounds.size.height,
        }
    }
}

// --- Audio sample-buffer extraction (own repr(C) list: matches the
// CoreAudio layout, allows up to stereo non-interleaved buffers) ---
#[repr(C)]
struct RawAudioBuffer {
    m_number_channels: u32,
    m_data_byte_size: u32,
    m_data: *mut u8,
}

#[repr(C)]
struct RawAudioBufferList {
    m_number_buffers: u32,
    m_buffers: [RawAudioBuffer; 3],
}

const LPCM_FOURCC: u32 = 0x6C70636D; // 'lpcm'
const AUDIO_FLAG_IS_FLOAT: u32 = 1 << 0;
const AUDIO_FLAG_IS_NON_INTERLEAVED: u32 = 1 << 5;

/// Parse one SCK audio CMSampleBuffer into mono samples. Handles interleaved
/// and non-interleaved layouts, f32 and s16 payloads.
unsafe fn audio_samples_from_buffer(
    sample_buffer: &objc2_core_media::CMSampleBuffer,
) -> Option<(Vec<f32>, u32)> {
    // SAFETY: property reads over the callback-owned sample buffer.
    let (ready, fd) = unsafe {
        (sample_buffer.data_is_ready(), sample_buffer.format_description())
    };
    if !ready {
        return None;
    }
    let fd = fd?;
    // SAFETY: the format description is valid for the callback duration; the
    // returned pointer is owned by it and never null for audio buffers.
    let asbd_ptr = unsafe { CMAudioFormatDescriptionGetStreamBasicDescription(fd.as_ref()) };
    if asbd_ptr.is_null() {
        return None;
    }
    let asbd: objc2_core_audio_types::AudioStreamBasicDescription = unsafe { *asbd_ptr };
    if asbd.mFormatID != LPCM_FOURCC {
        return None;
    }
    let rate = asbd.mSampleRate as u32;
    let channels = asbd.mChannelsPerFrame.max(1) as usize;
    let is_float = asbd.mFormatFlags & AUDIO_FLAG_IS_FLOAT != 0;
    let non_interleaved = asbd.mFormatFlags & AUDIO_FLAG_IS_NON_INTERLEAVED != 0;

    // Two-call AudioBufferList extraction: size probe, then fill.
    let mut needed = 0usize;
    unsafe {
        sample_buffer.audio_buffer_list_with_retained_block_buffer(
            &mut needed,
            std::ptr::null_mut(),
            0,
            None,
            None,
            1, // kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment
            std::ptr::null_mut(),
        );
    }
    if needed == 0 {
        return None;
    }
    let mut storage = vec![0u8; needed];
    // SAFETY: `storage` is sized by the probe above and the buffer list
    // written into it is parsed below within the callback's lifetime.
    let status = unsafe {
        sample_buffer.audio_buffer_list_with_retained_block_buffer(
            std::ptr::null_mut(),
            storage.as_mut_ptr() as *mut objc2_core_audio_types::AudioBufferList,
            storage.len(),
            None,
            None,
            1,
            std::ptr::null_mut(),
        )
    };
    if status != 0 {
        return None;
    }
    let list = storage.as_ptr() as *const RawAudioBufferList;
    let count = unsafe { (*list).m_number_buffers as usize };
    if count == 0 || count > 3 {
        return None;
    }
    let buffers = unsafe { &*std::ptr::slice_from_raw_parts((*list).m_buffers.as_ptr(), count) };

    let mono: Vec<f32> = if non_interleaved {
        // One buffer per channel; average across channels per sample index.
        let planes: Vec<&[f32]> = buffers
            .iter()
            .filter_map(|b| {
                let len = b.m_data_byte_size / 4;
                if is_float && len > 0 && !b.m_data.is_null() {
                    // SAFETY: CoreAudio plane of `len` f32 samples.
                    Some(unsafe { std::slice::from_raw_parts(b.m_data as *const f32, len as usize) })
                } else {
                    None
                }
            })
            .collect();
        if planes.is_empty() {
            return None;
        }
        let len = planes.iter().map(|p| p.len()).min()?;
        (0..len)
            .map(|i| planes.iter().map(|p| p[i]).sum::<f32>() / planes.len() as f32)
            .collect()
    } else if is_float {
        let b = &buffers[0];
        let len = b.m_data_byte_size / 4;
        if len == 0 || b.m_data.is_null() {
            return None;
        }
        // SAFETY: interleaved f32 payload of `len` samples.
        let data = unsafe { std::slice::from_raw_parts(b.m_data as *const f32, len as usize) };
        let frames = data.len() / channels;
        (0..frames)
            .map(|f| {
                let mut acc = 0f32;
                for c in 0..channels {
                    acc += data[f * channels + c];
                }
                acc / channels as f32
            })
            .collect()
    } else {
        // 16-bit signed interleaved (the SCK fallback format).
        let b = &buffers[0];
        let len = b.m_data_byte_size / 2;
        if len == 0 || b.m_data.is_null() {
            return None;
        }
        // SAFETY: interleaved s16 payload of `len` samples.
        let data = unsafe { std::slice::from_raw_parts(b.m_data as *const i16, len as usize) };
        let frames = data.len() / channels;
        (0..frames)
            .map(|f| {
                let mut acc = 0f32;
                for c in 0..channels {
                    acc += data[f * channels + c] as f32 / 32768.0;
                }
                acc / channels as f32
            })
            .collect()
    };

    Some((mono, rate))
}

/// kCVPixelFormatType_32BGRA ('BGRA' four-char code). SCK's default output
/// format is NOT guaranteed — without this the stream may deliver planar
/// (e.g. NV12) buffers whose base address + stride the BGRA encoder would
/// misread straight out of bounds.
const PIXEL_FORMAT_BGRA: u32 = 0x4247_5241;

// --- Shared helpers ---

fn nserror_message(err: *mut NSError) -> String {
    if err.is_null() {
        return "unknown error".into();
    }
    // SAFETY: completion handlers hand over autoreleased (+0) objects, so
    // retain before wrapping (from_raw would assume +1 and release an object
    // we never owned once the caller's pool drains).
    unsafe { Retained::retain(err) }
        .map(|e| e.localizedDescription().to_string())
        .unwrap_or_else(|| "unknown error".into())
}

/// ScreenCaptureKit content enumeration. Errors with permission guidance when
/// screen-recording TCC is missing (SCK refuses to enumerate in that case).
fn shareable_content() -> Result<Retained<SCShareableContent>, String> {
    let (tx, rx) = mpsc::channel::<Result<Retained<SCShareableContent>, String>>();
    let block = RcBlock::new(move |content: *mut SCShareableContent, err: *mut NSError| {
        if content.is_null() {
            let msg = nserror_message(err);
            let hint = if !permission::screen_granted() {
                permission::ensure_screen().unwrap_err()
            } else {
                msg
            };
            let _ = tx.send(Err(hint));
        } else {
            // SAFETY: the completion handler passes an autoreleased (+0)
            // object; retain it so the object outlives the handler's pool
            // drain (from_raw's +1 assumption freed it under us).
            let _ = tx.send(Ok(unsafe { Retained::retain(content) }
                .expect("non-null SCShareableContent")));
        }
    });
    // SAFETY: the RcBlock outlives the (exactly once) completion call.
    unsafe {
        SCShareableContent::getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler(
            true,
            false,
            &block,
        );
    }
    rx.recv_timeout(Duration::from_secs(10))
        .map_err(|_| String::from("ScreenCaptureKit content enumeration timed out"))?
}

/// `shareable_content` with an empty-displays retry: macOS occasionally
/// returns an empty shareable-content snapshot on rapid re-enumeration
/// (right after stream teardown), which would otherwise surface as
/// "No displays available" for a perfectly healthy setup.
fn shareable_content_retry(max_attempts: u32) -> Result<Retained<SCShareableContent>, String> {
    let mut last: Result<Retained<SCShareableContent>, String> =
        Err(String::from("ScreenCaptureKit content unavailable"));
    for attempt in 0..max_attempts {
        let content = shareable_content()?;
        // SAFETY: property read over a valid framework object.
        let has_displays = unsafe { !content.displays().is_empty() };
        if has_displays {
            return Ok(content);
        }
        last = Err(format!(
            "ScreenCaptureKit returned no displays (attempt {}/{})",
            attempt + 1,
            max_attempts
        ));
        std::thread::sleep(Duration::from_millis(200));
    }
    Err(last.unwrap_err())
}

/// CFBundleIdentifier of the running process, for excluding our own windows
/// from captures (the avatar overlay must not end up in the AI's view).
fn our_bundle_id() -> Option<String> {
    NSBundle::mainBundle().bundleIdentifier().map(|s| s.to_string())
}

fn display_filter(
    content: &SCShareableContent,
    display: &SCDisplay,
) -> Retained<SCContentFilter> {
    let empty_windows = NSArray::from_slice(&[]);
    if let Some(ours) = our_bundle_id() {
        // SAFETY: property reads and enumeration over framework objects; the
        // retained apps live through the filter construction below.
        unsafe {
            let apps = content.applications();
            let matched_retained: Vec<Retained<SCRunningApplication>> = apps
                .iter()
                .filter(|a| a.bundleIdentifier().to_string() == ours)
                .collect();
            let matched: Vec<&SCRunningApplication> =
                matched_retained.iter().map(|a| a.as_ref()).collect();
            if !matched.is_empty() {
                return SCContentFilter::initWithDisplay_excludingApplications_exceptingWindows(
                    SCContentFilter::alloc(),
                    display,
                    &NSArray::from_slice(&matched),
                    &empty_windows,
                );
            }
        }
    }
    // SAFETY: init-pattern constructor over valid framework objects.
    unsafe {
        SCContentFilter::initWithDisplay_excludingWindows(
            SCContentFilter::alloc(),
            display,
            &empty_windows,
        )
    }
}

fn pick_display(
    content: &SCShareableContent,
    display_id: Option<u32>,
) -> Result<Retained<SCDisplay>, String> {
    // SAFETY: property reads and enumeration over framework objects.
    unsafe {
        let displays = content.displays();
        let mut iter = displays.iter();
        match display_id {
            Some(id) => iter
                .find(|d| d.displayID() == id)
                .ok_or_else(|| format!("Display {id} not found (query vision.list_displays for valid ids)")),
            None => iter.next().ok_or_else(|| "No displays available for capture".into()),
        }
    }
}

fn wait_capture(stream: &SCStream, start: bool) -> Result<(), String> {
    let (tx, rx) = mpsc::channel::<Result<(), String>>();
    let block = RcBlock::new(move |err: *mut NSError| {
        let _ = tx.send(if err.is_null() {
            Ok(())
        } else {
            Err(nserror_message(err))
        });
    });
    // SAFETY: completion block retained by the framework for this call.
    unsafe {
        if start {
            stream.startCaptureWithCompletionHandler(Some(&*block));
        } else {
            stream.stopCaptureWithCompletionHandler(Some(&*block));
        }
    }
    rx.recv_timeout(Duration::from_secs(10))
        .map_err(|_| String::from("SCStream capture toggle timed out"))?
}

// ---------------------------------------------------------------------------
// Screen video
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenConfig {
    pub display_id: u32,
    pub fps: u32,
    pub max_width: u32,
}

impl Default for ScreenConfig {
    fn default() -> Self {
        ScreenConfig { display_id: 0, fps: 2, max_width: 1280 }
    }
}

struct VideoIvars {
    slot: FrameSlot,
    max_width: u32,
    source_id: String,
}

objc2::define_class!(
    // SAFETY: NSObject superclass, no subclassing requirements, no Drop.
    #[unsafe(super(NSObject))]
    #[ivars = VideoIvars]
    struct SckVideoOutput;

    unsafe impl NSObjectProtocol for SckVideoOutput {}

    unsafe impl SCStreamOutput for SckVideoOutput {
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        unsafe fn stream_did_output(
            &self,
            _stream: &SCStream,
            sample_buffer: &objc2_core_media::CMSampleBuffer,
            of_type: SCStreamOutputType,
        ) {
            if of_type != SCStreamOutputType::Screen {
                return;
            }
            // SAFETY: sample buffers handed to SCStreamOutput callbacks are
            // valid for the duration of the callback.
            let Some(image_buf) = (unsafe { sample_buffer.image_buffer() }) else {
                return;
            };
            let pixel = std::ptr::from_ref(&*image_buf) as *mut c_void;
            // SAFETY: the pixel buffer is locked only for this callback and
            // unlocked before returning.
            unsafe {
                if cv::CVPixelBufferLockBaseAddress(pixel, cv::LOCK_READ_ONLY) != 0 {
                    return;
                }
                let width = cv::CVPixelBufferGetWidth(pixel);
                let height = cv::CVPixelBufferGetHeight(pixel);
                let stride = cv::CVPixelBufferGetBytesPerRow(pixel);
                let base = cv::CVPixelBufferGetBaseAddress(pixel);
                if !base.is_null() && width > 0 && height > 0 && stride >= width * 4 {
                    let ivars = self.ivars();
                    if let Ok(frame) = encode::bgra_to_jpeg(
                        base as *const u8,
                        width,
                        height,
                        stride,
                        ivars.max_width,
                        now_ms(),
                    ) {
                        let mut slot = ivars.slot.lock().unwrap_or_else(|e| e.into_inner());
                        *slot = Some(Frame {
                            jpeg: frame.bytes,
                            width: frame.width,
                            height: frame.height,
                            source_id: ivars.source_id.clone(),
                            captured_at_ms: frame.captured_at_ms,
                        });
                    }
                }
                cv::CVPixelBufferUnlockBaseAddress(pixel, cv::LOCK_READ_ONLY);
            }
        }
    }
);

impl SckVideoOutput {
    fn new(ivars: VideoIvars) -> Retained<Self> {
        let this = Self::alloc().set_ivars(ivars);
        // SAFETY: plain NSObject init.
        unsafe { msg_send![super(this), init] }
    }
}

struct ScreenCapture {
    stream: Option<Retained<SCStream>>,
    output: Option<Retained<SckVideoOutput>>,
    queue: Option<DispatchRetained<DispatchQueue>>,
    frame: FrameSlot,
    config: ScreenConfig,
    source_id: String,
}

impl ScreenCapture {
    fn new() -> Self {
        ScreenCapture {
            stream: None,
            output: None,
            queue: None,
            frame: super::new_frame_slot(),
            config: ScreenConfig::default(),
            source_id: String::new(),
        }
    }

    fn running(&self) -> bool {
        self.stream.is_some()
    }

    fn start(&mut self, config: ScreenConfig) -> Result<(), String> {
        if self.running() && self.config == config {
            return Ok(());
        }
        self.stop();
        permission::ensure_screen()?;

        let content = shareable_content_retry(3)?;
        let display = pick_display(&content, Some(config.display_id).filter(|id| *id != 0))?;
        // SAFETY: property reads over a framework object.
        let (display_id, dw, dh) =
            unsafe { (display.displayID(), display.width(), display.height()) };
        let filter = display_filter(&content, &display);

        // Destination size: scale the display to max_width, keep aspect.
        let aspect = dh as f64 / dw.max(1) as f64;
        let dest_w = config.max_width.max(320) as usize;
        let dest_h = ((dest_w as f64 * aspect).round() as usize).max(1);

        // SAFETY: setters on a fresh configuration object.
        let cfg = unsafe {
            let c = SCStreamConfiguration::new();
            c.setWidth(dest_w);
            c.setHeight(dest_h);
            c.setPixelFormat(PIXEL_FORMAT_BGRA);
            c.setMinimumFrameInterval(CMTime::new(1, config.fps.clamp(1, 10) as i32));
            c.setQueueDepth(2);
            c.setShowsCursor(true);
            c
        };

        let slot = Arc::clone(&self.frame);
        slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        let output = SckVideoOutput::new(VideoIvars {
            slot,
            max_width: config.max_width.max(320),
            source_id: format!("display:{display_id}"),
        });
        let queue = DispatchQueue::new("companion.vision.screen", None);

        // SAFETY: init-pattern constructor over valid framework objects.
        let stream = unsafe {
            SCStream::initWithFilter_configuration_delegate(SCStream::alloc(), &filter, &cfg, None)
        };
        let proto: &ProtocolObject<dyn SCStreamOutput> = ProtocolObject::from_ref(&*output);
        // SAFETY: stream/output/queue are valid; the framework fills the
        // error out-param on failure.
        unsafe {
            stream
                .addStreamOutput_type_sampleHandlerQueue_error(
                    proto,
                    SCStreamOutputType::Screen,
                    Some(&queue),
                )
                .map_err(|e| format!("SCK addStreamOutput failed: {}", e.localizedDescription()))?;
        }
        wait_capture(&stream, true)?;

        self.stream = Some(stream);
        self.output = Some(output);
        self.queue = Some(queue);
        self.config = config;
        self.source_id = format!("display:{display_id}");
        Ok(())
    }
    fn stop(&mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = wait_capture(&stream, false);
        }
        self.output.take();
        self.queue.take();
        self.frame.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    fn latest(&self) -> Option<Frame> {
        self.frame.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

// ---------------------------------------------------------------------------
// System audio
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SystemAudioConfig {
    pub display_id: u32,
}

impl Default for SystemAudioConfig {
    fn default() -> Self {
        SystemAudioConfig { display_id: 0 }
    }
}

struct SystemAudioCapture {
    stream: Option<Retained<SCStream>>,
    output: Option<Retained<SckAudioOutput>>,
    queue: Option<DispatchRetained<DispatchQueue>>,
    ring: Arc<AudioRing>,
    config: SystemAudioConfig,
}

impl SystemAudioCapture {
    fn new() -> Self {
        SystemAudioCapture {
            stream: None,
            output: None,
            queue: None,
            ring: Arc::new(AudioRing::new()),
            config: SystemAudioConfig::default(),
        }
    }

    fn running(&self) -> bool {
        self.stream.is_some()
    }

    fn start(&mut self, config: SystemAudioConfig) -> Result<(), String> {
        if self.running() && self.config == config {
            return Ok(());
        }
        self.stop();
        permission::ensure_screen()?;
        // capturesAudio / excludesCurrentProcessAudio require macOS 13+.
        if !objc2::available!(macos = 13.0) {
            return Err("System audio capture requires macOS 13 or newer".into());
        }

        let content = shareable_content_retry(3)?;
        let display = pick_display(&content, Some(config.display_id).filter(|id| *id != 0))?;
        let filter = display_filter(&content, &display);

        // Tiny video + audio: this stream exists for its Audio sample
        // buffers; the video output is discarded by the delegate.
        // SAFETY: setters on a fresh configuration object.
        let cfg = unsafe {
            let c = SCStreamConfiguration::new();
            c.setWidth(320);
            c.setHeight(180);
            c.setPixelFormat(PIXEL_FORMAT_BGRA);
            c.setMinimumFrameInterval(CMTime::new(1, 1));
            c.setQueueDepth(1);
            c.setShowsCursor(false);
            c.setCapturesAudio(true);
            c.setExcludesCurrentProcessAudio(true);
            c
        };

        let output = SckAudioOutput::new(Arc::clone(&self.ring));
        let queue = DispatchQueue::new("companion.vision.system-audio", None);

        // SAFETY: init-pattern constructor over valid framework objects.
        let stream = unsafe {
            SCStream::initWithFilter_configuration_delegate(SCStream::alloc(), &filter, &cfg, None)
        };
        let proto: &ProtocolObject<dyn SCStreamOutput> = ProtocolObject::from_ref(&*output);
        // SAFETY: stream/output/queue are valid.
        unsafe {
            stream
                .addStreamOutput_type_sampleHandlerQueue_error(
                    proto,
                    SCStreamOutputType::Audio,
                    Some(&queue),
                )
                .map_err(|e| format!("SCK addStreamOutput failed: {}", e.localizedDescription()))?;
        }
        wait_capture(&stream, true)?;

        self.stream = Some(stream);
        self.output = Some(output);
        self.queue = Some(queue);
        self.config = config;
        Ok(())
    }

    fn stop(&mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = wait_capture(&stream, false);
        }
        self.output.take();
        self.queue.take();
        self.ring.clear();
    }
}

objc2::define_class!(
    // SAFETY: NSObject superclass, no subclassing requirements, no Drop.
    #[unsafe(super(NSObject))]
    #[ivars = Arc<AudioRing>]
    struct SckAudioOutput;

    unsafe impl NSObjectProtocol for SckAudioOutput {}

    unsafe impl SCStreamOutput for SckAudioOutput {
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        unsafe fn stream_did_output(
            &self,
            _stream: &SCStream,
            sample_buffer: &objc2_core_media::CMSampleBuffer,
            of_type: SCStreamOutputType,
        ) {
            if of_type != SCStreamOutputType::Audio {
                return;
            }
            // SAFETY: sample buffer valid for the callback duration; parsing
            // only reads from it.
            if let Some((mono, rate)) = unsafe { audio_samples_from_buffer(sample_buffer) } {
                self.ivars().push(&mono, rate);
            }
        }
    }
);

impl SckAudioOutput {
    fn new(ivars: Arc<AudioRing>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(ivars);
        // SAFETY: plain NSObject init.
        unsafe { msg_send![super(this), init] }
    }
}

/// Manager owning both screen streams, shared with `lib.rs`.
pub struct ScreenStreams {
    video: ScreenCapture,
    system_audio: SystemAudioCapture,
}

impl ScreenStreams {
    pub fn new() -> Self {
        ScreenStreams {
            video: ScreenCapture::new(),
            system_audio: SystemAudioCapture::new(),
        }
    }

    pub fn screen_running(&self) -> bool {
        self.video.running()
    }

    pub fn screen_config(&self) -> ScreenConfig {
        self.video.config
    }

    pub fn start_screen(&mut self, config: ScreenConfig) -> Result<(), String> {
        self.video.start(config)
    }

    pub fn stop_screen(&mut self) {
        self.video.stop();
    }

    pub fn screen_frame(&self) -> Option<Frame> {
        self.video.latest()
    }

    pub fn system_running(&self) -> bool {
        self.system_audio.running()
    }

    pub fn system_config(&self) -> SystemAudioConfig {
        self.system_audio.config
    }

    pub fn start_system_audio(&mut self, config: SystemAudioConfig) -> Result<(), String> {
        self.system_audio.start(config)
    }

    pub fn stop_system_audio(&mut self) {
        self.system_audio.stop();
    }

    pub fn system_ring(&self) -> Arc<AudioRing> {
        Arc::clone(&self.system_audio.ring)
    }

    /// Displays currently available for capture.
    pub fn list_displays(&self) -> Result<Vec<serde_json::Value>, String> {
        let content = shareable_content()?;
        // SAFETY: property reads and enumeration over framework objects.
        let out = unsafe {
            let displays = content.displays();
            displays
                .iter()
                .map(|d| {
                    serde_json::json!({
                        "id": d.displayID(),
                        "width": d.width(),
                        "height": d.height(),
                    })
                })
                .collect::<Vec<_>>()
        };
        Ok(out)
    }
}
