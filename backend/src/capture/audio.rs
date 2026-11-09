//! Audio capture: a rolling mono ring buffer fed by two independent sources —
//! the microphone (cpal input stream, mirroring the stt plugin's capture) and
//! system/desktop audio (ScreenCaptureKit stream, see `capture/screen.rs`).
//!
//! Both sources write device-rate mono f32; readers take the last N seconds
//! and resample/encode in `encode.rs`. Device-rate buffers are capped at
//! ~30 s so a forgotten "listening" session never grows unbounded.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};

use crate::permission;

/// Maximum buffered audio per source, in seconds.
pub const MAX_BUFFER_SECONDS: u32 = 30;

/// Rolling mono audio, written by realtime callbacks, read by pollers.
pub struct AudioRing {
    buf: Mutex<VecDeque<f32>>,
    /// Sample rate of the samples in `buf`. Guarded by `buf` for consistency;
    /// also exposed atomically for cheap level polling.
    rate: Mutex<u32>,
    /// Total mono samples pushed since creation (diagnostics).
    #[allow(dead_code)]
    total: AtomicU64,
    /// Decaying peak RMS (f32 bits) for the level meter.
    energy: AtomicU32,
}

impl AudioRing {
    pub fn new() -> Self {
        AudioRing {
            buf: Mutex::new(VecDeque::new()),
            rate: Mutex::new(0),
            total: AtomicU64::new(0),
            energy: AtomicU32::new(0f32.to_bits()),
        }
    }

    fn max_samples(rate: u32) -> usize {
        (MAX_BUFFER_SECONDS as usize) * (rate.max(1) as usize)
    }

    /// Append one callback buffer's mono samples at `rate`. A rate change
    /// (device reconfiguration) resets the buffer.
    pub fn push(&self, samples: &[f32], rate: u32) {
        if samples.is_empty() || rate == 0 {
            return;
        }
        let mut sum_sq = 0f32;
        for &s in samples {
            sum_sq += s * s;
        }
        let n = samples.len();
        let rms = (sum_sq / n as f32).sqrt();
        let prev = f32::from_bits(self.energy.load(Ordering::Relaxed));
        self.energy
            .store((prev * 0.9 + rms * 0.1).to_bits(), Ordering::Relaxed);
        self.total.fetch_add(n as u64, Ordering::Relaxed);

        let mut buf = self.buf.lock().unwrap_or_else(|e| e.into_inner());
        let prev_rate = *self.rate.lock().unwrap_or_else(|e| e.into_inner());
        if prev_rate != rate {
            buf.clear();
            *self.rate.lock().unwrap_or_else(|e| e.into_inner()) = rate;
        }
        let max = Self::max_samples(rate);
        for &s in samples {
            if buf.len() >= max {
                buf.pop_front();
            }
            buf.push_back(s);
        }
    }

    /// The last `seconds` of audio. Returns (samples, rate).
    pub fn take_last(&self, seconds: u32) -> (Vec<f32>, u32) {
        let buf = self.buf.lock().unwrap_or_else(|e| e.into_inner());
        let rate = *self.rate.lock().unwrap_or_else(|e| e.into_inner());
        let n = (seconds as usize) * (rate.max(1) as usize);
        let skip = buf.len().saturating_sub(n);
        (buf.iter().skip(skip).copied().collect(), rate)
    }

    /// Decaying RMS level in [0, 1], for the UI meter.
    pub fn level(&self) -> f32 {
        f32::from_bits(self.energy.load(Ordering::Relaxed))
    }

    pub fn clear(&self) {
        self.buf.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

impl Default for AudioRing {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Microphone (cpal)
// ---------------------------------------------------------------------------

/// Microphone capture feeding an [`AudioRing`]. Like the stt plugin's
/// `NativeMicCapture`, wraps a `cpal::Stream` (which is not `Send` but is
/// safe to hold across threads once constructed) — the plugin host routes
/// calls from blocking threads.
pub struct MicCapture {
    stream: Option<cpal::Stream>,
    ring: Arc<AudioRing>,
    /// Stream the callback can flip if the device errors out.
    error: Arc<Mutex<Option<String>>>,
}

// SAFETY: cpal::Stream is !Send only for its raw platform internals; the stt
// plugin ships the same wrapper. The stream is created and dropped from
// blocking-plugin-call threads, and its callback only touches the Arc ring.
unsafe impl Send for MicCapture {}

impl MicCapture {
    pub fn new() -> Self {
        MicCapture {
            stream: None,
            ring: Arc::new(AudioRing::new()),
            error: Arc::new(Mutex::new(None)),
        }
    }

    pub fn running(&self) -> bool {
        self.stream.is_some()
    }

    pub fn ring(&self) -> Arc<AudioRing> {
        Arc::clone(&self.ring)
    }

    /// Last recorded stream error, surfaced in status so the UI can show
        /// device failures without a start attempt failing silently.
    pub fn error(&self) -> Option<String> {
        self.error.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn start(&mut self) -> Result<(), String> {
        if self.stream.is_some() {
            return Ok(());
        }
        permission::ensure_mic()?;

        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or("No microphone input device available")?;
        let supported = device
            .default_input_config()
            .map_err(|e| format!("mic config failed: {e}"))?;

        let sample_rate = supported.sample_rate().0;
        let channels = supported.channels() as usize;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();

        let ring = Arc::clone(&self.ring);
        let err_slot = Arc::clone(&self.error);
        *err_slot.lock().unwrap_or_else(|e| e.into_inner()) = None;

        let err_fn = move |e: cpal::StreamError| {
            eprintln!("[vision] mic stream error: {e}");
            *err_slot.lock().unwrap_or_else(|le| le.into_inner()) = Some(e.to_string());
        };

        let stream = match sample_format {
            SampleFormat::F32 => device.build_input_stream(
                &config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    ring.push(&downmix(data, channels), sample_rate);
                },
                err_fn,
                None,
            ),
            SampleFormat::I16 => device.build_input_stream(
                &config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    let f: Vec<f32> = data.iter().map(|&s| s as f32 / 32768.0).collect();
                    ring.push(&downmix(&f, channels), sample_rate);
                },
                err_fn,
                None,
            ),
            SampleFormat::U16 => device.build_input_stream(
                &config,
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    let f: Vec<f32> = data
                        .iter()
                        .map(|&s| (s as f32 - 32768.0) / 32768.0)
                        .collect();
                    ring.push(&downmix(&f, channels), sample_rate);
                },
                err_fn,
                None,
            ),
            other => return Err(format!("unsupported mic sample format: {other:?}")),
        }
        .map_err(|e| format!("mic stream failed: {e}"))?;

        stream.play().map_err(|e| format!("mic start failed: {e}"))?;
        self.stream = Some(stream);
        Ok(())
    }

    pub fn stop(&mut self) {
        self.stream.take();
    }
}

impl Default for MicCapture {
    fn default() -> Self {
        Self::new()
    }
}

/// Average any channel layout down to mono in one pass.
fn downmix(data: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data.to_vec();
    }
    data.chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}
