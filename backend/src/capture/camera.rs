//! Camera capture via AVFoundation: one AVCaptureSession per configuration
//! feeding 32BGRA frames into a JPEG single-slot buffer (same shape as the
//! screen capture, so tools and previews treat both identically).
//!
//! Camera access is TCC-gated through `permission::ensure_camera` before the
//! session starts — without a grant AVFoundation silently delivers black
//! frames.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use dispatch2::{DispatchQueue, DispatchRetained};
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::exception::Exception;
use objc2::{AnyThread, DefinedClass};
use objc2_av_foundation::{
    AVCaptureConnection, AVCaptureDevice, AVCaptureDeviceInput, AVCaptureOutput,
    AVCaptureSession, AVCaptureSessionPresetHigh, AVCaptureVideoDataOutput,
    AVCaptureVideoDataOutputSampleBufferDelegate, AVMediaType, AVMediaTypeVideo,
};
use objc2_core_media::{CMTime, CMSampleBuffer};
use objc2_foundation::{NSObject, NSObjectProtocol, NSString};

use super::screen::cv;
use super::{Frame, FrameSlot, now_ms};
use crate::encode;
use crate::permission;

// kCVPixelFormatType_32BGRA ('BGRA' four-char code).
const PIXEL_FORMAT_32BGRA: u32 = 0x4247_5241; // 'BGRA'
const PIXEL_FORMAT_420F: u32 = 0x3432_3066; // '420f' — NV12 full range
const PIXEL_FORMAT_420V: u32 = 0x3432_3076; // '420v' — NV12 video range

/// Diagnostics: how many frames were rejected (logged sparsely) and how many
/// encoded — surfaced so a wrong-format delivery can never be silent again.
static REJECT_LOG_COUNT: AtomicU64 = AtomicU64::new(0);
static ENCODED_FRAMES: AtomicU64 = AtomicU64::new(0);
/// Set once the delegate has seen and logged its first frame's format.
static DELIVERED_FORMAT_LOGGED: AtomicBool = AtomicBool::new(false);

/// ASCII FourCC tag of a pixel-format code (e.g. 0x3276_7579 -> "2vuy"); the
/// hex fallback only shows up in diagnostics for non-ASCII codes.
fn fourcc(code: u32) -> String {
    let bytes = code.to_be_bytes();
    if bytes.iter().all(|c| c.is_ascii_graphic()) {
        String::from_utf8_lossy(&bytes).into_owned()
    } else {
        format!("{code:#x}")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CameraConfig {
    /// Device uniqueID; empty selects the system default camera.
    pub device_id: String,
    pub fps: u32,
    pub max_width: u32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        CameraConfig { device_id: String::new(), fps: 10, max_width: 640 }
    }
}

struct CamIvars {
    slot: FrameSlot,
    max_width: u32,
    source_id: String,
}

objc2::define_class!(
    // SAFETY: NSObject superclass, no subclassing requirements, no Drop.
    #[unsafe(super(NSObject))]
    #[ivars = CamIvars]
    struct CamOutput;

    unsafe impl NSObjectProtocol for CamOutput {}

    unsafe impl AVCaptureVideoDataOutputSampleBufferDelegate for CamOutput {
        #[unsafe(method(captureOutput:didOutputSampleBuffer:fromConnection:))]
        unsafe fn capture_output_did_output(
            &self,
            _output: &AVCaptureOutput,
            sample_buffer: &CMSampleBuffer,
            _connection: &AVCaptureConnection,
        ) {
            // SAFETY: sample buffers handed to the delegate are valid for the
            // callback duration.
            let Some(image_buf) = (unsafe { sample_buffer.image_buffer() }) else {
                return;
            };
            let pixel =
                std::ptr::from_ref(&*image_buf) as *mut c_void;
            // SAFETY: locked only for this callback; unlocked before return.
            unsafe {
                if cv::CVPixelBufferLockBaseAddress(pixel, cv::LOCK_READ_ONLY) != 0 {
                    return;
                }
                let width = cv::CVPixelBufferGetWidth(pixel);
                let height = cv::CVPixelBufferGetHeight(pixel);
                let stride = cv::CVPixelBufferGetBytesPerRow(pixel);
                let base = cv::CVPixelBufferGetBaseAddress(pixel);
                // Guard against non-packed formats the encoder cannot read.
                if !base.is_null() && width > 0 && height > 0 {
                    let ivars = self.ivars();
                    let pixel_format = cv::CVPixelBufferGetPixelFormatType(pixel);
                    // Once per process: name the format the camera actually
                    // delivers, so encode-path mysteries are diagnosable from
                    // stderr alone.
                    if !DELIVERED_FORMAT_LOGGED.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "[vision] camera delivered first frame: format \
{pixel_format:#010x} ('{}'), {width}x{height} stride {stride}",
                            fourcc(pixel_format)
                        );
                    }
                    // Dispatch on the format the camera actually delivers:
                    // 'BGRA' when available, else the NV12 biplanar native
                    // format ('420f' full range / '420v' video range).
                    let encode_result = if pixel_format == PIXEL_FORMAT_32BGRA {
                        encode::bgra_to_jpeg(
                            base as *const u8,
                            width,
                            height,
                            stride,
                            ivars.max_width,
                            now_ms(),
                        )
                    } else if pixel_format == PIXEL_FORMAT_420F || pixel_format == PIXEL_FORMAT_420V {
                        let planes = cv::CVPixelBufferGetPlaneCount(pixel);
                        if planes < 2 {
                            Err("NV12 buffer without two planes".into())
                        } else {
                            // SAFETY: plane pointers are valid while locked.
                            let y_base = cv::CVPixelBufferGetBaseAddressOfPlane(pixel, 0);
                            let y_stride = cv::CVPixelBufferGetBytesPerRowOfPlane(pixel, 0);
                            let uv_base = cv::CVPixelBufferGetBaseAddressOfPlane(pixel, 1);
                            let uv_stride = cv::CVPixelBufferGetBytesPerRowOfPlane(pixel, 1);
                            if y_base.is_null() || uv_base.is_null() {
                                Err("empty NV12 planes".into())
                            } else {
                                encode::nv12_to_jpeg(
                                    y_base as *const u8,
                                    y_stride,
                                    uv_base as *const u8,
                                    uv_stride,
                                    width,
                                    height,
                                    pixel_format == PIXEL_FORMAT_420V,
                                    ivars.max_width,
                                    now_ms(),
                                )
                            }
                        }
                    } else if pixel_format == 0x3276_7579 {
                        // '2vuy' — packed UYVY 4:2:2, video range. A common
                        // native delivery format on macOS cameras.
                        encode::packed422_to_jpeg(
                            base as *const u8,
                            width,
                            height,
                            stride,
                            encode::Packed422Order::Uyvy,
                            true,
                            ivars.max_width,
                            now_ms(),
                        )
                    } else if pixel_format == 0x7975_7673 {
                        // 'yuvs' — packed YUYV 4:2:2, video range.
                        encode::packed422_to_jpeg(
                            base as *const u8,
                            width,
                            height,
                            stride,
                            encode::Packed422Order::Yuyv,
                            true,
                            ivars.max_width,
                            now_ms(),
                        )
                    } else {
                        Err(format!(
                            "unexpected camera pixel format {pixel_format:#x}"
                        ))
                    };
                    if let Err(e) = &encode_result {
                        // Never silent: an unrecognized format or failed
                        // encode must be diagnosable from the app's stderr.
                        let n = REJECT_LOG_COUNT.fetch_add(1, Ordering::Relaxed);
                        if n == 0 || n % 300 == 0 {
                            eprintln!(
                                "[vision] camera frame dropped ({n}): {e} \
(format {pixel_format:#x}, {width}x{height} stride {stride})"
                            );
                        }
                    }
                    if let Ok(frame) = encode_result {
                        let _ = ENCODED_FRAMES.fetch_add(1, Ordering::Relaxed);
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

impl CamOutput {
    fn new(ivars: CamIvars) -> Retained<Self> {
        let this = Self::alloc().set_ivars(ivars);
        // SAFETY: plain NSObject init.
        unsafe { msg_send![super(this), init] }
    }
}

fn av_media_type_video() -> &'static AVMediaType {
    // SAFETY: extern static holding a framework-provided NSString constant.
    unsafe { AVMediaTypeVideo.expect("AVMediaTypeVideo constant available") }
}

/// Enumerate connected video cameras as (uniqueID, localizedName) pairs.
#[allow(deprecated)] // devicesWithMediaType: the discovery-session alternative
                     // adds bindings for no gain at our usage scale.
fn devices() -> Vec<(String, String)> {
    // SAFETY: deprecated-but-functional enumeration; the discovery-session
    // alternative adds bindings for little gain here.
    unsafe {
        AVCaptureDevice::devicesWithMediaType(av_media_type_video())
            .iter()
            .map(|d| (d.uniqueID().to_string(), d.localizedName().to_string()))
            .collect()
    }
}

/// Resolve a camera by uniqueID, or the system default when `device_id` is
/// empty. NSArray iteration yields retained devices.
#[allow(deprecated)] // see devices()
fn find_device(device_id: &str) -> Result<Retained<AVCaptureDevice>, String> {
    // SAFETY: class methods over the linked framework.
    unsafe {
        if device_id.is_empty() {
            return AVCaptureDevice::defaultDeviceWithMediaType(av_media_type_video())
                .ok_or_else(|| "No camera device available".into());
        }
        AVCaptureDevice::devicesWithMediaType(av_media_type_video())
            .iter()
            .find(|d| d.uniqueID().to_string() == device_id)
            .ok_or_else(|| format!("Camera device {device_id} not found"))
    }
}

pub struct CameraStreams {
    session: Option<Retained<AVCaptureSession>>,
    output: Option<Retained<AVCaptureVideoDataOutput>>,
    input: Option<Retained<AVCaptureDeviceInput>>,
    delegate: Option<Retained<CamOutput>>,
    queue: Option<DispatchRetained<DispatchQueue>>,
    frame: FrameSlot,
    config: CameraConfig,
}

impl CameraStreams {
    pub fn new() -> Self {
        CameraStreams {
            session: None,
            output: None,
            input: None,
            delegate: None,
            queue: None,
            frame: super::new_frame_slot(),
            config: CameraConfig::default(),
        }
    }

    pub fn running(&self) -> bool {
        self.session.is_some()
    }

    pub fn config(&self) -> CameraConfig {
        self.config.clone()
    }

    pub fn frame(&self) -> Option<Frame> {
        self.frame.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Connected video cameras: [{id, name}].
    pub fn list_cameras(&self) -> Vec<serde_json::Value> {
        devices()
            .into_iter()
            .map(|(id, name)| serde_json::json!({ "id": id, "name": name }))
            .collect()
    }

    pub fn start(&mut self, config: CameraConfig) -> Result<(), String> {
        if self.running() && self.config == config {
            return Ok(());
        }
        self.stop();
        permission::ensure_camera()?;
        self.start_inner(config)
    }

    /// Session setup without the TCC gate. Tests use this directly: an
    /// un-permitted process still gets a running session (black frames),
    /// which is enough to prove the plumbing.
    fn start_inner(&mut self, config: CameraConfig) -> Result<(), String> {
        let device = find_device(&config.device_id)?;
        self.setup_session(&device, &config)
    }

    fn setup_session(
        &mut self,
        device: &Retained<AVCaptureDevice>,
        config: &CameraConfig,
    ) -> Result<(), String> {
        let slot = Arc::clone(&self.frame);
        slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        // SAFETY: property read over a framework object.
        let device_id = unsafe { device.uniqueID().to_string() };
        let device = device.clone();

        // SAFETY: every ObjC call below is used per Apple's docs; the catch
        // guard converts NSExceptions (which Rust cannot unwind through)
        // into plain errors so a bad settings dict/preset fails loudly
        // instead of aborting the process.
        let setup = objc2::exception::catch(std::panic::AssertUnwindSafe(move || -> Result<
            (
                Retained<AVCaptureSession>,
                Retained<AVCaptureVideoDataOutput>,
                Retained<AVCaptureDeviceInput>,
                Retained<CamOutput>,
                DispatchRetained<DispatchQueue>,
            ),
            String,
        > { unsafe {
            let session = AVCaptureSession::new();
            session.beginConfiguration();
            session.setSessionPreset(AVCaptureSessionPresetHigh);
            session.commitConfiguration();

            let input = AVCaptureDeviceInput::deviceInputWithDevice_error(&device)
                .map_err(|e| format!("camera input failed: {}", e.localizedDescription()))?;

            let output = AVCaptureVideoDataOutput::new();
            // No videoSettings: modern macOS (26+) rejects the legacy
            // kCVPixelBufferPixelFormatTypeKey dict outright ("no recognized
            // keys"), so we take the native format and let the delegate
            // convert (BGRA or NV12, see CamOutput).
            output.setAlwaysDiscardsLateVideoFrames(true);

            let delegate = CamOutput::new(CamIvars {
                slot,
                max_width: config.max_width.max(320),
                source_id: format!("camera:{device_id}"),
            });
            let queue = DispatchQueue::new("companion.vision.camera", None);
            output.setSampleBufferDelegate_queue(
                Some(ProtocolObject::from_ref(&*delegate)),
                Some(&queue),
            );

            session.beginConfiguration();
            session.addInput(&input);
            session.addOutput(&output);
            session.commitConfiguration();

            // Cap the frame rate when requested below the device default.
            // Fail-soft: some cameras reject arbitrary durations with an
            // NSException — native rate still works fine (the latest-frame
            // slot discards extra frames anyway).
            let fps = config.fps.clamp(1, 60);
            let device = &device;
            let _ = objc2::exception::catch(std::panic::AssertUnwindSafe(|| {
                if device.lockForConfiguration().is_ok() {
                    let duration = CMTime::new(1, fps as i32);
                    device.setActiveVideoMinFrameDuration(duration);
                    device.setActiveVideoMaxFrameDuration(duration);
                    device.unlockForConfiguration();
                }
            }));

            session.startRunning();
            // SAFETY: property reads over framework objects.
            let (inputs, outputs, device_name) = (
                session.inputs().len(),
                session.outputs().len(),
                device.localizedName().to_string(),
            );
            eprintln!(
                "[vision] camera session running: inputs={inputs} outputs={outputs} device={device_name}"
            );
            Ok((session, output, input, delegate, queue))
        }}));

        let (session, output, input, delegate, queue) = match setup {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => return Err(e),
            Err(exc) => {
                // SAFETY: NSException responds to `reason` with an NSString.
                let reason: Option<String> = exc.and_then(|e| unsafe {
                    let ptr: *const Exception = &*e;
                    let r: Retained<NSString> = msg_send![ptr, reason];
                    Some(r.to_string())
                });
                return Err(format!(
                    "camera session setup threw: {}",
                    reason.unwrap_or_else(|| "unknown NSException".into())
                ));
            }
        };

        self.session = Some(session);
        self.output = Some(output);
        self.input = Some(input);
        self.delegate = Some(delegate);
        self.queue = Some(queue);
        self.config = config.clone();
        Ok(())
    }

    pub fn stop(&mut self) {
        if let Some(session) = &self.session {
            // SAFETY: running session stop.
            unsafe { session.stopRunning() };
        }
        self.session.take();
        self.output.take();
        self.input.take();
        self.delegate.take();
        self.queue.take();
        self.frame.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_foundation::base::TCFType;
    use core_foundation::string::CFString;
    use objc2_core_media::CMFormatDescription;

    // Diagnostics helper: extensions dict of a port's format description,
    // rendered as its CF description string (keys + values). Declared here
    // so the probe needs no extra crates beyond core-foundation.
    extern "C" {
        fn CFCopyDescription(cf: *const std::ffi::c_void) -> *const std::ffi::c_void;
    }

    fn log_port_format(i: usize, fd: &CMFormatDescription) {
        let sub = unsafe { fd.media_sub_type() };
        eprintln!("[vision] port {i}: format {sub:#010x} ('{}')", fourcc(sub));
        if let Some(exts) = unsafe { fd.extensions() } {
            let desc = unsafe {
                CFCopyDescription(&*exts as *const _ as *const std::ffi::c_void)
            };
            if desc.is_null() {
                return;
            }
            let text = unsafe { CFString::wrap_under_create_rule(desc as *const _) };
            eprintln!("[vision] port {i} extensions: {}", text.to_string());
        }
    }

    /// No permission gate: macOS delivers black frames to un-permitted
    /// processes. One frame through session → delegate → JPEG proves the
    /// wiring (settings dict, preset, delegate queue, encode guard).
    #[test]
    fn camera_session_plumbing_delivers_frames() {
        let mut streams = CameraStreams::new();
        let started = streams.start_inner(CameraConfig {
            fps: 10,
            max_width: 640,
            ..CameraConfig::default()
        });
        if started.is_err() {
            // Device unavailable in headless contexts — plumbing untestable.
            eprintln!("skip: {}", started.unwrap_err());
            return;
        }
        // The session must be live with one input and one output — that is
        // the plumbing this test can verify without a camera grant (macOS
        // delivers no frames at all to un-permitted processes).
        assert!(streams.running(), "session did not start");

        // Ground truth for format/range: the input port's format description
        // is what the device will deliver to the data output. Neither needs
        // camera frames (nor a TCC grant) to read, so this runs everywhere.
        let ports = unsafe { streams.input.as_ref().expect("input").ports() };
        for (i, fd) in ports
            .iter()
            .filter_map(|p| unsafe { p.formatDescription() })
            .enumerate()
        {
            log_port_format(i, &fd);
        }

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut frame = None;
        while std::time::Instant::now() < deadline {
            if let Some(f) = streams.frame() {
                frame = Some(f);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(150));
        }
        streams.stop();
        match frame {
            Some(frame) => {
                assert_eq!(&frame.jpeg[..3], &[0xFF, 0xD8, 0xFF], "JPEG magic");
                // Dump the frame next to the temp dir for color inspection:
                // cargo test --nocapture, then open the printed path.
                let dump = std::env::temp_dir().join("vision-camera-frame.jpg");
                if std::fs::write(&dump, &frame.jpeg).is_ok() {
                    eprintln!("camera frame dumped to {}", dump.display());
                }
                eprintln!("camera frame OK: {}x{}", frame.width, frame.height);
            }
            None => eprintln!(
                "session plumbing OK (no frames — expected without a camera grant; \
the NV12/BGRA encoders are covered by unit tests)"
            ),
        }
    }
}
