//! macOS permission gates (TCC) for capture.
//!
//! Camera and microphone go through AVCaptureDevice's TCC status. The gate is
//! a port of the stt plugin's `mic_permission.rs`, generalized over the media
//! type: CoreAudio silently zero-fills mic buffers and AVFoundation silently
//! delivers black camera frames without a TCC grant, so capture must be gated
//! on the authorization status before a session starts.
//!
//! Screen recording has no AVCaptureDevice gate — it is plain CoreGraphics
//! TCC via `CGPreflightScreenCaptureAccess`. ScreenCaptureKit's
//! `getShareableContent` simply fails while access is missing, so we preflight
//! (and request) before ever touching SCK.
//!
//! In dev the app runs as a bare binary, so TCC attributes these permissions
//! to the *responsible process* — the app that launched `pnpm tauri dev`
//! (Terminal, iTerm, an editor's built-in terminal, …), never to Companion
//! itself. Denial messages name that app, found by walking the parent process
//! chain to the first .app bundle, and offer the matching `tccutil` reset.

use std::sync::mpsc;
use std::time::Duration;

use block2::RcBlock;
use core_foundation::base::TCFType;
use core_foundation::string::CFString;
use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject, Bool};

// How long to wait for the system prompt to be answered before giving up.
// The prompt renders out-of-process, so this only bounds the wait; a later
// answer is still recorded by TCC and picked up on the next attempt.
const PROMPT_TIMEOUT: Duration = Duration::from_secs(90);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AvPermission {
    NotDetermined,
    Granted,
    Denied,
    /// Completion fired false (or never fired) while TCC still has no
    /// decision recorded — the prompt was never actually shown.
    NoDecision,
}

// AVMediaType constants are CFStringRef constants; read them through
// AVCaptureDevice's raw selector (mirrors the stt plugin's gate).
const MEDIA_TYPE_AUDIO: &str = "soun";
const MEDIA_TYPE_VIDEO: &str = "vide";

fn av_class() -> &'static AnyClass {
    AnyClass::get(c"AVCaptureDevice")
        .expect("AVCaptureDevice class available (AVFoundation linked)")
}

fn media_type(media: &str) -> *const AnyObject {
    CFString::new(media).as_concrete_TypeRef() as *const AnyObject
}

/// Raw AVAuthorizationStatus: 0=notDetermined 1=authorized 2=denied
/// 3=restricted. Kept for diagnostics logging.
fn status_raw(media: &str) -> i64 {
    unsafe { msg_send![av_class(), authorizationStatusForMediaType: media_type(media)] }
}

pub fn av_status(media: &str) -> AvPermission {
    match status_raw(media) {
        1 => AvPermission::Granted, // AVAuthorizationStatusAuthorized
        0 => AvPermission::NotDetermined,
        _ => AvPermission::Denied, // Denied / Restricted
    }
}

pub fn mic_status() -> AvPermission {
    av_status(MEDIA_TYPE_AUDIO)
}

pub fn camera_status() -> AvPermission {
    av_status(MEDIA_TYPE_VIDEO)
}

/// Shows the system prompt when NotDetermined and blocks until answered.
/// Safe to call from a worker thread: the completion handler fires on a
/// private system queue, never on the calling thread.
fn av_request(media: &str) -> AvPermission {
    let (tx, rx) = mpsc::channel();
    let block = RcBlock::new(move |granted: Bool| {
        let _ = tx.send(granted == Bool::YES);
    });
    unsafe {
        let _: () = msg_send![av_class(),
            requestAccessForMediaType: media_type(media),
            completionHandler: &*block];
    }
    match rx.recv_timeout(PROMPT_TIMEOUT) {
        Ok(true) => AvPermission::Granted,
        Ok(false) => {
            // A real "Don't Allow" click is recorded in TCC; a false that
            // leaves the status at NotDetermined means no prompt was shown.
            if av_status(media) == AvPermission::NotDetermined {
                AvPermission::NoDecision
            } else {
                AvPermission::Denied
            }
        }
        // Handler released without ever being invoked, or the user ignored
        // the prompt past the timeout: no decision is recorded either way.
        Err(_) => AvPermission::NoDecision,
    }
}

// --- Responsible-process identification (shared with the stt plugin's gate) ---

fn proc_path(pid: libc::pid_t) -> Option<String> {
    let mut buf = [0i8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    let n = unsafe { libc::proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if n <= 0 {
        return None;
    }
    String::from_utf8(buf[..n as usize].iter().map(|&c| c as u8).collect()).ok()
}

fn proc_parent_pid(pid: libc::pid_t) -> Option<libc::pid_t> {
    let out = std::process::Command::new("ps")
        .args(["-o", "ppid=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok().filter(|&p| p > 1)
}

/// "/Applications/iTerm.app/Contents/MacOS/iTerm2" -> ("iTerm", "/Applications/iTerm.app")
fn app_display_name_and_bundle(path: &str) -> Option<(String, String)> {
    let idx = path.find(".app/Contents/MacOS/")?;
    let bundle_root = path[..idx + ".app".len()].to_string();
    let name = path[..idx].rsplit('/').next()?;
    Some((name.trim_end_matches(".app").to_string(), bundle_root))
}

/// CFBundleIdentifier of the .app bundle at `bundle_root`, read from its
/// Info.plist via NSBundle. System Settings' permission lists often omit
/// helper bundles entirely, but `tccutil reset <service> <id>` works
/// regardless — which is why the id matters more than the display name.
fn bundle_id_for_app(bundle_root: &str) -> Option<String> {
    let c_path = std::ffi::CString::new(bundle_root).ok()?;
    unsafe {
        let ns_string: *const AnyObject =
            msg_send![AnyClass::get(c"NSString").unwrap(), stringWithUTF8String: c_path.as_ptr()];
        if ns_string.is_null() {
            return None;
        }
        let bundle: *mut AnyObject =
            msg_send![AnyClass::get(c"NSBundle").unwrap(), bundleWithPath: ns_string];
        if bundle.is_null() {
            return None;
        }
        let info: *mut AnyObject = msg_send![bundle, infoDictionary];
        if info.is_null() {
            return None;
        }
        let key = CFString::new("CFBundleIdentifier");
        let value: *const AnyObject =
            msg_send![info, objectForKey: key.as_concrete_TypeRef() as *const AnyObject];
        if value.is_null() {
            return None;
        }
        let cstr: *const std::os::raw::c_char = msg_send![value, UTF8String];
        if cstr.is_null() {
            return None;
        }
        Some(std::ffi::CStr::from_ptr(cstr).to_string_lossy().into_owned())
    }
}

pub struct ResponsibleApp {
    pub name: String,
    /// CFBundleIdentifier, when the ancestor bundle declares one.
    pub bundle_id: Option<String>,
}

/// The GUI app TCC will blame for this process's permission requests. tccd's
/// subject is the OUTERMOST .app-bundled ancestor, so walk the whole parent
/// chain and keep the last .app found.
pub fn responsible_app() -> Option<ResponsibleApp> {
    let mut pid = unsafe { libc::getppid() };
    let mut outermost: Option<ResponsibleApp> = None;
    for _ in 0..10 {
        if let Some(path) = proc_path(pid) {
            if let Some((name, bundle_root)) = app_display_name_and_bundle(&path) {
                outermost = Some(ResponsibleApp {
                    name,
                    bundle_id: bundle_id_for_app(&bundle_root),
                });
            }
        }
        // The walk ends at launchd (no parent) — keep whatever ancestor we
        // already found instead of aborting the whole lookup here.
        match proc_parent_pid(pid) {
            Some(parent) => pid = parent,
            None => break,
        }
    }
    outermost
}

/// True when the app runs from inside a real .app bundle (bundled release
/// builds); false for the bare dev binary under `pnpm tauri dev`.
fn is_bundled() -> bool {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.to_str().map(|s| s.contains(".app/Contents/MacOS/")))
        .unwrap_or(false)
}

// --- AVCaptureDevice (camera / microphone) gates ---

/// Once a media type has been verified in this process, trust it: AVFoundation's
/// status readback in a bare dev binary is not reliably stable across capture
/// session teardown. TCC revocations still apply from the next app launch.
fn verified_key(media: &str) -> &'static std::sync::atomic::AtomicBool {
    use std::sync::atomic::AtomicBool;
    static MIC: AtomicBool = AtomicBool::new(false);
    static VIDEO: AtomicBool = AtomicBool::new(false);
    match media {
        MEDIA_TYPE_VIDEO => &VIDEO,
        _ => &MIC,
    }
}

fn reset_attempted_key(media: &str) -> &'static std::sync::atomic::AtomicBool {
    use std::sync::atomic::AtomicBool;
    static MIC: AtomicBool = AtomicBool::new(false);
    static VIDEO: AtomicBool = AtomicBool::new(false);
    match media {
        MEDIA_TYPE_VIDEO => &VIDEO,
        _ => &MIC,
    }
}

/// Human-facing names for diagnostics and tccutil.
fn service_name(media: &str) -> &'static str {
    match media {
        MEDIA_TYPE_VIDEO => "Camera",
        _ => "Microphone",
    }
}

fn tcc_service(media: &str) -> &'static str {
    // `tccutil reset <service>` service identifiers.
    match media {
        MEDIA_TYPE_VIDEO => "Camera",
        _ => "Microphone",
    }
}

fn no_prompt_message(media: &str) -> String {
    format!(
        "macOS could not show the {} permission prompt from this context. Editors and other \
hardened-runtime apps without {} access cannot be prompted at all; run `pnpm tauri dev` from a \
regular terminal (Terminal or iTerm) and retry — allowing once makes it stick for that terminal.",
        service_name(media),
        service_name(media)
    )
}

fn denied_message(media: &str) -> String {
    if is_bundled() {
        return format!(
            "{} access is denied for Companion. Allow it in System Settings \u{2192} Privacy & \
Security \u{2192} {}, then relaunch the app. If the toggle is already on and it still fails: \
`tccutil reset {} dev.fl.companion`, then re-allow.",
            service_name(media),
            service_name(media),
            tcc_service(media)
        );
    }
    match responsible_app() {
        Some(app) => {
            let reset = match &app.bundle_id {
                Some(id) => format!("`tccutil reset {} {id}`", tcc_service(media)),
                None => format!("`tccutil reset {}` (resets every app)", tcc_service(media)),
            };
            format!(
                "{} access is denied for \u{201c}{}\u{201d} \u{2014} in dev, macOS attributes the \
permission to the app that launched `pnpm tauri dev`, not to Companion itself. macOS never \
re-prompts after a denial, and helper apps may not appear in System Settings, so clear the stale \
entry with {} and retry. If it still fails, that app cannot request this permission at all \
(macOS hardened-runtime policy) \u{2014} run `pnpm tauri dev` from Terminal or iTerm instead.",
                service_name(media),
                app.name,
                reset
            )
        }
        None => format!(
            "{} access is denied by macOS and the app that launched `pnpm tauri dev` could not \
be identified. Run `pnpm tauri dev` from a regular terminal (Terminal or iTerm) and retry, \
allowing access when macOS asks.",
            service_name(media)
        ),
    }
}

/// Dev-only recovery from a stale TCC denial (mirrors the stt plugin's gate).
fn clear_stale_dev_denial_and_rerequest(
    media: &str,
) -> Option<Result<(), String>> {
    use std::sync::atomic::Ordering;

    if is_bundled() {
        return None;
    }
    if reset_attempted_key(media).swap(true, Ordering::Relaxed) {
        return None;
    }
    let bundle_id = responsible_app()?.bundle_id?;
    let output = std::process::Command::new("tccutil")
        .args(["reset", tcc_service(media), &bundle_id])
        .output();
    eprintln!(
        "[vision] cleared stale TCC denial for {bundle_id}: {}",
        match &output {
            Ok(o) => format!("status={}", o.status),
            Err(e) => format!("failed ({e})"),
        }
    );
    match av_status(media) {
        AvPermission::Granted => Some(Ok(())),
        AvPermission::NotDetermined => match av_request(media) {
            AvPermission::Granted => Some(Ok(())),
            AvPermission::Denied => Some(Err(denied_message(media))),
            _ => Some(Err(no_prompt_message(media))),
        },
        // Reset didn't lift the denial (unexpected) — standard message.
        _ => None,
    }
}

/// Gate for camera/mic capture: prompts on first use, errors with user
/// guidance on denial.
pub fn ensure_av(media: &str) -> Result<(), String> {
    use std::sync::atomic::Ordering;

    if verified_key(media).load(Ordering::Relaxed) {
        return Ok(());
    }
    match av_status(media) {
        AvPermission::Granted => {
            verified_key(media).store(true, Ordering::Relaxed);
            Ok(())
        }
        AvPermission::NotDetermined => match av_request(media) {
            AvPermission::Granted => {
                verified_key(media).store(true, Ordering::Relaxed);
                Ok(())
            }
            AvPermission::Denied => Err(denied_message(media)),
            _ => Err(no_prompt_message(media)),
        },
        AvPermission::Denied => {
            clear_stale_dev_denial_and_rerequest(media).unwrap_or_else(|| Err(denied_message(media)))
        }
        AvPermission::NoDecision => Err(no_prompt_message(media)),
    }
}

pub fn ensure_mic() -> Result<(), String> {
    ensure_av(MEDIA_TYPE_AUDIO)
}

pub fn ensure_camera() -> Result<(), String> {
    ensure_av(MEDIA_TYPE_VIDEO)
}

// --- Screen recording gate (CoreGraphics TCC) ---

extern "C" {
    // macOS 10.15+: non-prompting preflight and prompting request for
    // screen-recording TCC.
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGRequestScreenCaptureAccess() -> bool;
}

/// True when screen recording is already granted (no prompt).
pub fn screen_granted() -> bool {
    unsafe { CGPreflightScreenCaptureAccess() }
}

fn screen_denied_message() -> String {
    if is_bundled() {
        return "Screen recording is denied for Companion. Allow it in System Settings \
\u{2192} Privacy & Security \u{2192} Screen & System Audio Recording, then relaunch the app. \
If the toggle is already on and it still fails: `tccutil reset ScreenCapture dev.fl.companion`, \
then re-allow."
            .into();
    }
    match responsible_app() {
        Some(app) => {
            let reset = match &app.bundle_id {
                Some(id) => format!("`tccutil reset ScreenCapture {id}`"),
                None => "`tccutil reset ScreenCapture` (resets every app)".to_string(),
            };
            format!(
                "Screen recording is denied for \u{201c}{}\u{201d} \u{2014} in dev, macOS \
attributes the permission to the app that launched `pnpm tauri dev`. Clear the stale entry \
with {} and retry, or run `pnpm tauri dev` from Terminal or iTerm.",
                app.name, reset
            )
        }
        None => "Screen recording is denied by macOS. Allow it in System Settings \u{2192} \
Privacy & Security \u{2192} Screen & System Audio Recording and retry."
            .into(),
    }
}

/// Gate for screen capture: prompts on first use via CGRequestScreenCaptureAccess.
///
/// The request call does not block for the prompt answer; a false return can
/// mean "denied" or "prompt pending", so a short re-check is included. Even
/// after a grant, ScreenCaptureKit content enumeration is the real arbiter —
/// errors from there carry guidance through `screen_denied_message`.
pub fn ensure_screen() -> Result<(), String> {
    if screen_granted() {
        return Ok(());
    }
    let granted = unsafe { CGRequestScreenCaptureAccess() };
    if granted {
        return Ok(());
    }
    // Give an in-flight prompt a moment to land in TCC.
    for _ in 0..20 {
        std::thread::sleep(Duration::from_millis(250));
        if screen_granted() {
            return Ok(());
        }
    }
    Err(screen_denied_message())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Non-blocking sanity checks of the TCC plumbing; do not prompt.
    #[test]
    fn statuses_read_tcc_state() {
        let _ = mic_status();
        let _ = camera_status();
        let _ = screen_granted();
    }

    #[test]
    fn app_name_extracted_from_bundle_path() {
        assert_eq!(
            app_display_name_and_bundle("/Applications/iTerm.app/Contents/MacOS/iTerm2"),
            Some(("iTerm".into(), "/Applications/iTerm.app".into()))
        );
        assert_eq!(
            app_display_name_and_bundle(
                "/System/Applications/Utilities/Terminal.app/Contents/MacOS/Terminal"
            ),
            Some((
                "Terminal".into(),
                "/System/Applications/Utilities/Terminal.app".into()
            ))
        );
        assert_eq!(app_display_name_and_bundle("/opt/homebrew/bin/zsh"), None);
    }

    #[test]
    fn bundle_id_read_from_real_bundle() {
        let id = bundle_id_for_app("/System/Applications/Utilities/Terminal.app");
        assert_eq!(id.as_deref(), Some("com.apple.Terminal"));
    }

    /// Regression: the parent walk must survive reaching launchd (pid 1 has
    /// no parent) — an earlier version aborted the whole lookup there with
    /// `?`, discarding the .app ancestor it had already found, which made
    /// every dev denial message claim the app "could not be identified".
    #[test]
    fn responsible_app_walks_past_launchd() {
        let app = responsible_app();
        assert!(
            app.is_some(),
            "no .app ancestor found — the walk aborted before reaching it"
        );
        let app = app.unwrap();
        eprintln!("responsible app: {} ({:?})", app.name, app.bundle_id);
        assert!(!app.name.is_empty());
    }
}
