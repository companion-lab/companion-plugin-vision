//! Build script for the vision plugin backend.
//!
//! Links the frameworks the capture modules message via objc2:
//! CoreGraphics (screen-recording TCC preflight), CoreVideo/CoreMedia
//! (pixel buffer + sample buffer C helpers called through `extern "C"`),
//! AVFoundation (camera capture), ScreenCaptureKit (screen + system audio)
//! and CoreAudio types for the SCK audio sample buffers. Linking them here
//! also means the classes exist even outside the host app process (e.g.
//! `cargo test` harnesses), so `AnyClass::get` / the generated bindings
//! resolve.

fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreGraphics");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
        println!("cargo:rustc-link-lib=framework=CoreAudio");
        println!("cargo:rustc-link-lib=framework=ScreenCaptureKit");
    }
}
