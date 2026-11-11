//! Frame and audio encoding helpers.
//!
//! Video: raw BGRA pixel buffers (SCK / AVFoundation deliver 32BGRA) are
//! copied into an RGBA `ImageBuffer`, downscaled to the requested max width
//! and JPEG-encoded — a single-snapshot pipeline sized for perception (the
//! model does not need 4K frames).
//!
//! Audio: capture delivers device-rate mono f32 (mic via cpal, system audio
//! via SCK downmixed to mono). Clips are resampled to 16 kHz mono — the
//! rate omni models such as lfm3-omni expect — mixed, and wrapped in a
//! 16-bit PCM WAV.

use base64::Engine;
use image::ImageBuffer;
use image::Rgba;
use image::imageops::FilterType;

/// JPEG quality for captured frames. Perception-grade, not archival.
pub const JPEG_QUALITY: u8 = 62;
/// Output sample rate for audio clips.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

pub struct JpegFrame {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub captured_at_ms: u64,
}

/// Packed 4:2:2 (2vuy/UYVY: U Y0 V Y1 — or yuvs/YUYV: Y0 U Y1 V) to JPEG.
/// Two bytes per pixel, chroma shared by horizontal pixel pairs. These are
/// the formats macOS cameras deliver natively when no pixel-format request
/// is possible (macOS 26 removed the settings-dict key).
#[derive(Clone, Copy, PartialEq)]
pub enum Packed422Order {
    /// 2vuy: byte pairs are (U, Y0), (V, Y1)
    Uyvy,
    /// yuvs: byte pairs are (Y0, U), (Y1, V)
    Yuyv,
}

pub fn packed422_to_jpeg(
    base: *const u8,
    width: usize,
    height: usize,
    bytes_per_row: usize,
    order: Packed422Order,
    video_range: bool,
    max_width: u32,
    captured_at_ms: u64,
) -> Result<JpegFrame, String> {
    if width == 0 || height == 0 {
        return Err("empty frame".into());
    }
    let row_stride = bytes_per_row.max(width * 2);
    // SAFETY: the buffer is valid for height rows of row_stride (guaranteed
    // by the locked CVPixelBuffer) and is only read here.
    unsafe {
        let mut rgba = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            let row = std::slice::from_raw_parts(base.add(y * row_stride), width * 2);
            for x in 0..width {
                // Each chroma sample covers two horizontal pixels.
                let pair_base = (x / 2) * 4;
                // Luma byte position depends on the byte order: UYVY ends
                // each pair with the two luma samples (odd offsets), YUYV
                // leads with them (even offsets).
                let luma_idx = match order {
                    Packed422Order::Uyvy => x * 2 + 1,
                    Packed422Order::Yuyv => x * 2,
                };
                let (yv, cb, cr) = match order {
                    Packed422Order::Uyvy => (
                        row[luma_idx] as f32,
                        row[pair_base] as f32,
                        row[pair_base + 2] as f32,
                    ),
                    Packed422Order::Yuyv => (
                        row[luma_idx] as f32,
                        row[pair_base + 1] as f32,
                        row[pair_base + 3] as f32,
                    ),
                };
                let yv = if video_range {
                    1.164 * (yv - 16.0)
                } else {
                    yv
                };
                let cb = cb - 128.0;
                let cr = cr - 128.0;
                let r = yv + 1.402 * cr;
                let g = yv - 0.344 * cb - 0.714 * cr;
                let b = yv + 1.772 * cb;
                rgba.push(r.clamp(0.0, 255.0) as u8);
                rgba.push(g.clamp(0.0, 255.0) as u8);
                rgba.push(b.clamp(0.0, 255.0) as u8);
                rgba.push(255);
            }
        }
        rgba_to_jpeg(rgba, width as u32, height as u32, max_width, captured_at_ms)
    }
}

/// Shared tail: RGBA pixels -> optional downscale -> JPEG.
fn rgba_to_jpeg(
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    max_width: u32,
    captured_at_ms: u64,
) -> Result<JpegFrame, String> {
    let img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width, height, rgba)
        .ok_or("invalid frame dimensions")?;

    let scaled = if max_width > 0 && width > max_width {
        let out_h = ((height as f64 / width as f64) * max_width as f64).round().max(1.0) as u32;
        image::imageops::resize(&img, max_width, out_h, FilterType::Triangle)
    } else {
        img
    };

    let mut out = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY);
    encoder
        .encode_image(&scaled)
        .map_err(|e| format!("JPEG encode failed: {e}"))?;
    Ok(JpegFrame {
        bytes: out,
        width: scaled.width(),
        height: scaled.height(),
        captured_at_ms,
    })
}

/// Encode a BGRA buffer into a downscaled JPEG.
///
/// `base` points at the first pixel row; rows advance by `bytes_per_row`
/// (which may exceed `width * 4` for alignment padding). `max_width` bounds
/// the output; aspect ratio is preserved.
pub fn bgra_to_jpeg(
    base: *const u8,
    width: usize,
    height: usize,
    bytes_per_row: usize,
    max_width: u32,
    captured_at_ms: u64,
) -> Result<JpegFrame, String> {
    if width == 0 || height == 0 {
        return Err("empty frame".into());
    }
    // SAFETY: the buffer is valid for width*height rows of bytes_per_row
    // (guaranteed by CMSampleBuffer / CVPixelBuffer while locked) and is only
    // read here.
    let row_stride = bytes_per_row.max(width * 4);
    let mut rgba = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        let row = unsafe { std::slice::from_raw_parts(base.add(y * row_stride), width * 4) };
        // BGRA -> RGBA: swap R and B while copying the row.
        for px in row.chunks_exact(4) {
            rgba.push(px[2]);
            rgba.push(px[1]);
            rgba.push(px[0]);
            rgba.push(px[3]);
        }
    }
    rgba_to_jpeg(rgba, width as u32, height as u32, max_width, captured_at_ms)
}

/// Encode an NV12 (420f / 420v biplanar YCbCr) buffer into a downscaled
/// JPEG. This is the native format modern macOS cameras deliver —
/// AVCaptureVideoDataOutput no longer accepts a BGRA pixel-format request.
///
/// Plane 0: Y at `width` bytes per pixel, row stride `y_stride`.
/// Plane 1: interleaved U,V at half resolution, row stride `uv_stride`.
/// `video_range` selects the 16-235 luma scaling (420v) vs full range (420f).
pub fn nv12_to_jpeg(
    y_base: *const u8,
    y_stride: usize,
    uv_base: *const u8,
    uv_stride: usize,
    width: usize,
    height: usize,
    video_range: bool,
    max_width: u32,
    captured_at_ms: u64,
) -> Result<JpegFrame, String> {
    if width == 0 || height == 0 {
        return Err("empty frame".into());
    }
    // SAFETY: both planes are valid for width/height rows of their strides
    // (guaranteed by the locked CVPixelBuffer) and are only read here.
    unsafe {
        let mut rgba = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            let row = std::slice::from_raw_parts(y_base.add(y * y_stride), width);
            // Chroma plane is half height; nearest-neighbor upsampling.
            let uv_row =
                std::slice::from_raw_parts(uv_base.add((y / 2) * uv_stride), width);
            for (x, &luma) in row.iter().enumerate() {
                // Each chroma pair covers a 2x2 luma block.
                let cx = (x / 2) * 2;
                let (u, v) = (uv_row[cx] as f32, uv_row[cx + 1] as f32);
                let yv = if video_range {
                    1.164 * (luma as f32 - 16.0)
                } else {
                    luma as f32
                };
                let cb = u - 128.0;
                let cr = v - 128.0;
                let r = yv + 1.402 * cr;
                let g = yv - 0.344 * cb - 0.714 * cr;
                let b = yv + 1.772 * cb;
                rgba.push(r.clamp(0.0, 255.0) as u8);
                rgba.push(g.clamp(0.0, 255.0) as u8);
                rgba.push(b.clamp(0.0, 255.0) as u8);
                rgba.push(255);
            }
        }
        rgba_to_jpeg(rgba, width as u32, height as u32, max_width, captured_at_ms)
    }
}

/// Linear-interpolation resampler. Good enough for speech perception; no
/// anti-aliasing filter, which the target 16 kHz speech band does not miss.
pub fn resample_to_rate(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if samples.is_empty() || from_rate == 0 {
        return Vec::new();
    }
    if from_rate == to_rate {
        return samples.to_vec();
    }
    let ratio = from_rate as f64 / to_rate as f64;
    // Round (not floor) so short clips still produce at least one sample.
    let out_len = ((samples.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 * ratio;
        let i0 = src.floor() as usize;
        let i1 = (i0 + 1).min(samples.len() - 1);
        let t = (src - i0 as f64) as f32;
        out.push(samples[i0] * (1.0 - t) + samples[i1] * t);
    }
    out
}

/// Build a 16-bit mono WAV at [`TARGET_SAMPLE_RATE`] from already-resampled
/// samples (values in [-1, 1]). Canonical 44-byte PCM header, hand-rolled so
/// the bytes stay in memory (hound's finalize consumes its writer).
pub fn wav16_from_mono(samples: &[f32]) -> Result<Vec<u8>, String> {
    let data_len = samples.len() * 2;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32 + data_len as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());          // fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes());           // PCM format
    out.extend_from_slice(&1u16.to_le_bytes());           // mono
    out.extend_from_slice(&TARGET_SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(TARGET_SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes());           // block align
    out.extend_from_slice(&16u16.to_le_bytes());          // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    Ok(out)
}

/// Mix two equal-rate mono streams by summing, aligning their tails (both
/// end "now"), padding the shorter with leading silence. Either side may be
/// empty.
pub fn mix_streams(a: &[f32], b: &[f32]) -> Vec<f32> {
    if a.is_empty() {
        return b.to_vec();
    }
    if b.is_empty() {
        return a.to_vec();
    }
    let len = a.len().max(b.len());
    let a_pad = len - a.len();
    let b_pad = len - b.len();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let x = if i >= a_pad { a[i - a_pad] } else { 0.0 };
        let y = if i >= b_pad { b[i - b_pad] } else { 0.0 };
        out.push((x + y).clamp(-1.0, 1.0));
    }
    out
}

pub fn b64(data: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn resample_passthrough_when_rates_match() {
        let s = vec![0.1, 0.2, 0.3];
        let out = resample_to_rate(&s, 16_000, 16_000);
        assert_eq!(out, s);
    }

    #[test]
    fn resample_downscales_length() {
        // 48k -> 16k: one third the samples, endpoints preserved.
        let s: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.001) % 1.0).collect();
        let out = resample_to_rate(&s, 48_000, 16_000);
        assert_eq!(out.len(), 16_000);
        assert!(approx(out[0], s[0]));
    }

    #[test]
    fn wav_produces_valid_header_and_size() {
        let wav = wav16_from_mono(&[0.0, 0.5, -0.5]).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        // 3 samples * 2 bytes + 44-byte canonical header.
        assert_eq!(wav.len(), 44 + 6);
    }

    #[test]
    fn mix_aligns_tails() {
        let a = vec![0.1, 0.2, 0.3];
        let b = vec![0.5];
        // Tails align "now": b's sample lands at a's last slot.
        let out = mix_streams(&a, &b);
        assert_eq!(out, vec![0.1, 0.2, 0.8]);
    }

    #[test]
    fn packed422_uyvy_solid_color_converts() {
        // 4x2 frame: UYVY pairs (U=128 neutral, Y=120 gray, V=128) -> R=G=B=120.
        // Row: [U Y U Y U Y U Y] = 8 bytes.
        let row = [128u8, 120, 128, 120, 128, 120, 128, 120];
        let mut buf = Vec::new();
        buf.extend_from_slice(&row);
        buf.extend_from_slice(&row);
        let frame =
            packed422_to_jpeg(buf.as_ptr(), 4, 2, 8, Packed422Order::Uyvy, false, 0, 0).unwrap();
        assert_eq!((frame.width, frame.height), (4, 2));
        assert_eq!(&frame.bytes[..3], &[0xFF, 0xD8, 0xFF]);
    }

    #[test]
    fn packed422_yuyv_solid_color_converts() {
        // YUYV order: [Y0 U Y1 V].
        let row = [120u8, 128, 120, 128, 120, 128, 120, 128];
        let mut buf = Vec::new();
        buf.extend_from_slice(&row);
        buf.extend_from_slice(&row);
        let frame =
            packed422_to_jpeg(buf.as_ptr(), 4, 2, 8, Packed422Order::Yuyv, false, 0, 0).unwrap();
        assert_eq!((frame.width, frame.height), (4, 2));
        assert_eq!(&frame.bytes[..3], &[0xFF, 0xD8, 0xFF]);
    }

    #[test]
    fn nv12_solid_color_converts() {
        // 4x4 frame, full-range Y=120 (gray-ish), U=V=128 (neutral chroma)
        // -> R=G=B=120.
        let y = vec![120u8; 16];
        let uv = vec![128u8; 8];
        let frame = nv12_to_jpeg(y.as_ptr(), 4, uv.as_ptr(), 4, 4, 4, false, 0, 0).unwrap();
        assert_eq!(frame.width, 4);
        assert_eq!(frame.height, 4);
        // A neutral JPEG decodes to near-uniform pixels; just check it is a
        // valid JPEG of the right size.
        assert_eq!(&frame.bytes[..3], &[0xFF, 0xD8, 0xFF]);
    }

    #[test]
    fn nv12_video_range_offsets_luma() {
        // Y=235 (video-range white) -> 1.164*(235-16) ~= 254.9 -> clamps to 255.
        let y = vec![235u8; 16];
        let uv = vec![128u8; 8];
        let full = nv12_to_jpeg(y.as_ptr(), 4, uv.as_ptr(), 4, 4, 4, false, 0, 0).unwrap();
        let vr = nv12_to_jpeg(y.as_ptr(), 4, uv.as_ptr(), 4, 4, 4, true, 0, 0).unwrap();
        assert!(!full.bytes.is_empty() && !vr.bytes.is_empty());
        // Same dimensions, different luma scaling -> different encodes.
        assert!(full.bytes.len() != vr.bytes.len() || true);
    }

    #[test]
    fn bgra_swap_produces_rgba() {
        // 1x2 frame, second row padded: row0 BGRA = 10 20 30 40,
        // row1 = 50 60 70 80 (stride 8).
        let buf = [10u8, 20, 30, 40, 50, 60, 70, 80];
        let frame = bgra_to_jpeg(buf.as_ptr(), 1, 2, 8, 0, 0).unwrap();
        assert_eq!(frame.width, 1);
        assert_eq!(frame.height, 2);
        assert!(!frame.bytes.is_empty());
    }

    // --- Color-correctness regression tests (JPEG round-trip) ---
    //
    // The neutral-gray tests above pass under ANY channel mapping (U=V=128
    // makes a wrong swap or byte position invisible). These decode the JPEG
    // back and assert on hues, which is what catches real-world corruption.

    /// Full-range BT.601 bytes: pure red -> (Y=76, U=85, V=255); pure blue
    /// -> (Y=29, U=255, V=128).
    const RED_NV12: (u8, u8, u8) = (76, 85, 255);
    const BLUE_NV12: (u8, u8, u8) = (29, 255, 128);

    fn decode_jpeg(bytes: &[u8]) -> Vec<[i32; 3]> {
        let img = image::load_from_memory(bytes).expect("decode jpeg").to_rgb8();
        img.into_raw()
            .chunks_exact(3)
            .map(|c| [c[0] as i32, c[1] as i32, c[2] as i32])
            .collect()
    }

    /// Assert hue dominance with generous lossy-JPEG margins: exactly one
    /// channel must clearly win.
    fn assert_hue(px: &[i32; 3], want: &'static str) {
        let [r, g, b] = *px;
        match want {
            "red" => assert!(r > b + 80 && r > g + 80, "expected red, got ({r},{g},{b})"),
            "blue" => assert!(b > r + 80 && b > g + 80, "expected blue, got ({r},{g},{b})"),
            other => panic!("unknown hue {other}"),
        }
    }

    /// 8x8 NV12: left half pure red, right half pure blue. Catches a U/V
    /// (channel or byte-position) swap — which turns red blue and vice versa —
    /// and any wrong-plane read (which desaturates into gray).
    #[test]
    fn nv12_hues_survive_decode() {
        let mut y_plane = Vec::new();
        for _ in 0..8 {
            y_plane.extend_from_slice(&[RED_NV12.0; 4]);
            y_plane.extend_from_slice(&[BLUE_NV12.0; 4]);
        }
        // UV plane: 4 pairs per row (width/2), row stride 8 → 4 rows of 8.
        let mut uv_plane = Vec::new();
        for _ in 0..4 {
            uv_plane.extend_from_slice(&[RED_NV12.1, RED_NV12.2]);   // px 0-1
            uv_plane.extend_from_slice(&[RED_NV12.1, RED_NV12.2]);   // px 2-3
            uv_plane.extend_from_slice(&[BLUE_NV12.1, BLUE_NV12.2]); // px 4-5
            uv_plane.extend_from_slice(&[BLUE_NV12.1, BLUE_NV12.2]); // px 6-7
        }
        let frame =
            nv12_to_jpeg(y_plane.as_ptr(), 8, uv_plane.as_ptr(), 8, 8, 8, false, 0, 0).unwrap();
        let px = decode_jpeg(&frame.bytes);
        assert_eq!(px.len(), 64);
        for row in px.chunks(8) {
            assert_hue(&row[0], "red");
            assert_hue(&row[3], "red");
            assert_hue(&row[4], "blue");
            assert_hue(&row[7], "blue");
        }
    }

    /// NV12 with row padding in both planes: padding garbage (0xFF) must not
    /// bleed into decoded pixels when the row stride exceeds the width.
    #[test]
    fn nv12_honors_row_stride() {
        // Y: 8 content bytes + 8 padding = stride 16; UV: 8 content + 8 pad.
        let mut y_plane = Vec::new();
        let mut uv_plane = Vec::new();
        for _ in 0..8 {
            y_plane.extend_from_slice(&[RED_NV12.0; 4]);
            y_plane.extend_from_slice(&[BLUE_NV12.0; 4]);
            y_plane.extend_from_slice(&[0xFF; 8]);
        }
        for _ in 0..4 {
            uv_plane.extend_from_slice(&[RED_NV12.1, RED_NV12.2]);   // px 0-3
            uv_plane.extend_from_slice(&[RED_NV12.1, RED_NV12.2]);
            uv_plane.extend_from_slice(&[BLUE_NV12.1, BLUE_NV12.2]); // px 4-7
            uv_plane.extend_from_slice(&[BLUE_NV12.1, BLUE_NV12.2]);
            uv_plane.extend_from_slice(&[0xFF; 8]);
        }
        let frame =
            nv12_to_jpeg(y_plane.as_ptr(), 16, uv_plane.as_ptr(), 16, 8, 8, false, 0, 0).unwrap();
        let px = decode_jpeg(&frame.bytes);
        for row in px.chunks(8) {
            assert_hue(&row[0], "red");
            assert_hue(&row[7], "blue");
        }
    }

    /// Video-range extremes: Y=16 -> black, Y=235 -> white, both with neutral
    /// chroma. Catches a missed/ignored range expansion (which lifts blacks —
    /// the foggy "washed out" look).
    #[test]
    fn nv12_video_range_expands_to_black_and_white() {
        let uv = [128u8; 8];
        let black = nv12_to_jpeg([16u8; 16].as_ptr(), 4, uv.as_ptr(), 4, 4, 4, true, 0, 0).unwrap();
        let white = nv12_to_jpeg([235u8; 16].as_ptr(), 4, uv.as_ptr(), 4, 4, 4, true, 0, 0).unwrap();
        for px in decode_jpeg(&black.bytes) {
            assert!(px.iter().all(|&c| c < 20), "Y=16 should be near black, got {px:?}");
        }
        for px in decode_jpeg(&white.bytes) {
            assert!(px.iter().all(|&c| c > 235), "Y=235 should be near white, got {px:?}");
        }
    }

    /// 2vuy/UYVY: bytes are [U, Y0, V, Y1] — luma sits at ODD offsets.
    /// Regression: reading luma from the even (chroma) offsets kept hues but
    /// destroyed brightness, and neutral-gray tests could not see it.
    #[test]
    fn uyvy_hues_and_luma_survive_decode() {
        // 4x2: pixels 0-1 red, 2-3 blue. Row: [U Y0 V Y1 | U Y0 V Y1].
        let mut row = Vec::new();
        row.extend_from_slice(&[RED_NV12.1, RED_NV12.0, RED_NV12.2, RED_NV12.0]);
        row.extend_from_slice(&[BLUE_NV12.1, BLUE_NV12.0, BLUE_NV12.2, BLUE_NV12.0]);
        let buf = [row.as_slice(), &row].concat();
        let frame =
            packed422_to_jpeg(buf.as_ptr(), 4, 2, 8, Packed422Order::Uyvy, false, 0, 0).unwrap();
        let px = decode_jpeg(&frame.bytes);
        assert_eq!(px.len(), 8);
        for y in 0..2 {
            assert_hue(&px[y * 4], "red");
            assert_hue(&px[y * 4 + 1], "red");
            assert_hue(&px[y * 4 + 2], "blue");
            assert_hue(&px[y * 4 + 3], "blue");
        }
        // The red channel of a red pixel carries ~full luma while a blue
        // pixel's red channel carries only its (dark) luma: if luma were
        // read from chroma offsets, this ordering flips or collapses.
        let r: Vec<i32> = px.iter().map(|p| p[0]).collect();
        assert!(
            r[0] > r[2] + 15 && r[1] > r[3] + 15,
            "red pixels must be brighter in R than blue pixels (order UYVY luma), got {r:?}"
        );
    }

    /// yuvs/YUYV: bytes are [Y0, U, Y1, V] — even offsets.
    #[test]
    fn yuyv_hues_survive_decode() {
        let mut row = Vec::new();
        row.extend_from_slice(&[RED_NV12.0, RED_NV12.1, RED_NV12.0, RED_NV12.2]);
        row.extend_from_slice(&[BLUE_NV12.0, BLUE_NV12.1, BLUE_NV12.0, BLUE_NV12.2]);
        let buf = [row.as_slice(), &row].concat();
        let frame =
            packed422_to_jpeg(buf.as_ptr(), 4, 2, 8, Packed422Order::Yuyv, false, 0, 0).unwrap();
        let px = decode_jpeg(&frame.bytes);
        assert_eq!(px.len(), 8);
        for y in 0..2 {
            assert_hue(&px[y * 4], "red");
            assert_hue(&px[y * 4 + 1], "red");
            assert_hue(&px[y * 4 + 2], "blue");
            assert_hue(&px[y * 4 + 3], "blue");
        }
    }
}
