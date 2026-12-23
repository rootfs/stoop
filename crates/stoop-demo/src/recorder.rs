//! Window-only recording: ScreenCaptureKit frames of the demo windows piped
//! to ffmpeg as H.264, audio rebuilt from the taps (persona voice as
//! delivered to the microphone, assistant voice as played), and a caption
//! track. The desktop, menu bar, Dock and other apps are never captured.
//!
//! Must run inside Stoop.app, which holds the Screen Recording grant.


use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc as std_mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tokio::sync::mpsc;
use stoop_speech::resample::StreamResampler;

use crate::DemoError;
use crate::captions::{CaptionEvent, CaptionTrack};
use crate::sck::{StreamGeometry, VideoFrame, WindowStream};
use crate::tap::{Speaker, TapEvent, TapHub};

pub const FFMPEG: &str = "/opt/homebrew/bin/ffmpeg";
pub const FFPROBE: &str = "/opt/homebrew/bin/ffprobe";
/// Sample rate of the recorded audio tracks.
pub const AUDIO_RATE: u32 = 48_000;

#[derive(Debug, Clone)]
pub struct RecorderConfig {
    /// Folder for the take; created if missing. See [`default_out_dir`].
    pub out_dir: PathBuf,
    pub fps: u32,
    /// Longer side of the video in pixels at most.
    pub max_side: u32,
    pub ffmpeg: PathBuf,
    /// Also draw the captions into the picture (they are always included as
    /// a selectable subtitle track and a sidecar .srt).
    pub burn_captions: bool,
    /// What the assistant is called in captions and track names.
    pub assistant: String,
    /// Frame the whole display the windows are on (only the chosen windows
    /// are drawn, on black), so windows opened later can be added with
    /// [`Recorder::set_windows`].
    pub whole_display: bool,
}

impl Default for RecorderConfig {
    fn default() -> Self {
        Self { out_dir: default_out_dir("Stoop"), fps: 30, max_side: 1920, ffmpeg: FFMPEG.into(), burn_captions: false, assistant: "Stoop".into(), whole_display: false }
    }
}

/// `~/Movies/<assistant> Demo/take-<unix time>`: a neutral name, no user or
/// machine names in it.
pub fn default_out_dir(assistant: &str) -> PathBuf {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let movies = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), |h| PathBuf::from(h).join("Movies"));
    movies.join(format!("{assistant} Demo")).join(format!("take-{secs}"))
}

/// A finished take.
#[derive(Debug, Clone)]
pub struct Recording {
    pub video: PathBuf,
    pub captions: PathBuf,
    pub duration: Duration,
    pub geometry: StreamGeometry,
    pub frames: u64,
}

/// Places tapped audio on one timeline per speaker, relative to `origin`.
#[derive(Debug)]
pub(crate) struct Timeline {
    rate: u32,
    origin: Instant,
    samples: Vec<f32>,
    resampler: Option<StreamResampler>,
}

/// Chunks that start within this of the end of the previous one are
/// treated as contiguous (tap timestamps jitter by a few ms).
const CONTIGUOUS: Duration = Duration::from_millis(60);

impl Timeline {
    pub(crate) fn new(rate: u32, origin: Instant) -> Self {
        Self { rate, origin, samples: Vec::new(), resampler: None }
    }

    fn index(&self, d: Duration) -> usize {
        usize::try_from(d.as_nanos() * u128::from(self.rate) / 1_000_000_000).unwrap_or(usize::MAX)
    }

    pub(crate) fn add(&mut self, at: Instant, rate: u32, samples: &[f32]) {
        let mut pcm = Vec::new();
        if rate == self.rate {
            pcm.extend_from_slice(samples);
        } else {
            if self.resampler.as_ref().is_none_or(|r| r.from_rate() != rate) {
                self.resampler = StreamResampler::new(rate, self.rate).ok();
            }
            if let Some(r) = self.resampler.as_mut() {
                r.push(samples, &mut pcm);
            }
        }
        // Audio from before the recording started is cut.
        let (start, pcm) = match at.checked_duration_since(self.origin) {
            Some(d) => (self.index(d), &pcm[..]),
            None => {
                let skip = self.index(self.origin.duration_since(at)).min(pcm.len());
                (0, &pcm[skip..])
            }
        };
        let end = self.samples.len();
        let start = if start.abs_diff(end) <= self.index(CONTIGUOUS) || start < end { end } else { start };
        self.samples.resize(start, 0.0);
        self.samples.extend_from_slice(pcm);
    }

    pub(crate) fn into_samples(self, len: usize) -> Vec<f32> {
        let mut s = self.samples;
        s.resize(len, 0.0);
        s
    }
}

fn audio_file(path: &Path, samples: &[f32]) -> Result<(), DemoError> {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

fn ffmpeg_video(ffmpeg: &Path, g: &StreamGeometry, fps: u32, out: &Path) -> Result<Child, DemoError> {
    Command::new(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s"])
        .arg(format!("{}x{}", g.width, g.height))
        .args(["-framerate", &fps.to_string(), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18"])
        .args(["-pix_fmt", "yuv420p", "-map_metadata", "-1"])
        .arg(out)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| DemoError::Record(format!("starting ffmpeg: {e}")))
}

/// Writes a constant-rate stream: the newest frame is repeated until the
/// frame count matches wall time.
fn write_video(
    mut child: Child,
    frames: std_mpsc::Receiver<VideoFrame>,
    g: StreamGeometry,
    fps: u32,
    origin: Instant,
    stop: Arc<AtomicBool>,
) -> Result<u64, DemoError> {
    let frame_bytes = g.width as usize * g.height as usize * 4;
    let mut latest = vec![0u8; frame_bytes];
    let mut written: u64 = 0;
    let period = Duration::from_secs_f64(1.0 / f64::from(fps.max(1)));
    let mut stdin = child.stdin.take().ok_or_else(|| DemoError::Record("ffmpeg stdin".into()))?;
    let result = (|| {
        while !stop.load(Ordering::SeqCst) {
            match frames.recv_timeout(period) {
                Ok(f) if f.data.len() == frame_bytes => latest = f.data,
                Ok(_) | Err(std_mpsc::RecvTimeoutError::Timeout) => {}
                Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            }
            let due = (origin.elapsed().as_secs_f64() * f64::from(fps)) as u64;
            while written < due {
                stdin.write_all(&latest).map_err(|e| DemoError::Record(format!("writing video: {e}")))?;
                written += 1;
            }
        }
        Ok::<_, DemoError>(())
    })();
    drop(stdin);
    let out = child.wait_with_output().map_err(|e| DemoError::Record(format!("ffmpeg: {e}")))?;
    result?;
    if !out.status.success() {
        return Err(DemoError::Record(format!("ffmpeg video: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    Ok(written)
}

/// A recording in progress.
pub struct Recorder {
    cfg: RecorderConfig,
    origin: Instant,
    stream: Option<WindowStream>,
    geometry: StreamGeometry,
    stop: Arc<AtomicBool>,
    video: Option<std::thread::JoinHandle<Result<u64, DemoError>>>,
    audio: Option<tokio::task::JoinHandle<(Timeline, Timeline)>>,
    audio_stop: tokio_util::sync::CancellationToken,
    captions_tx: mpsc::UnboundedSender<CaptionEvent>,
    captions_rx: Arc<Mutex<mpsc::UnboundedReceiver<CaptionEvent>>>,
}

impl std::fmt::Debug for Recorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder").field("cfg", &self.cfg).field("geometry", &self.geometry).finish_non_exhaustive()
    }
}

const VIDEO_FILE: &str = "video-only.mp4";
const PERSONA_FILE: &str = "persona.f32";
const ASSISTANT_FILE: &str = "assistant.f32";
const SRT_FILE: &str = "captions.srt";
const OUT_FILE: &str = "stoop-demo.mp4";

impl Recorder {
    /// Starts recording the windows `window_ids` (the area they cover now)
    /// and the audio published on `taps`. Needs a Tokio runtime.
    pub fn start(window_ids: &[u32], taps: &TapHub, cfg: RecorderConfig) -> Result<Self, DemoError> {
        std::fs::create_dir_all(&cfg.out_dir)?;
        let (stream, frames) = WindowStream::start_in(window_ids, cfg.whole_display, cfg.fps, cfg.max_side)?;
        let geometry = stream.geometry;
        let child = ffmpeg_video(&cfg.ffmpeg, &geometry, cfg.fps, &cfg.out_dir.join(VIDEO_FILE))?;
        let mut rx = taps.subscribe();
        let origin = Instant::now();
        let stop = Arc::new(AtomicBool::new(false));
        let video = {
            let stop = Arc::clone(&stop);
            let fps = cfg.fps;
            std::thread::Builder::new()
                .name("demo-video-writer".into())
                .spawn(move || write_video(child, frames, geometry, fps, origin, stop))
                .map_err(|e| DemoError::Record(format!("writer thread: {e}")))?
        };
        let audio_stop = tokio_util::sync::CancellationToken::new();
        let audio = {
            let cancel = audio_stop.clone();
            tokio::spawn(async move {
                let mut persona = Timeline::new(AUDIO_RATE, origin);
                let mut assistant = Timeline::new(AUDIO_RATE, origin);
                loop {
                    let e = tokio::select! {
                        biased;
                        e = rx.recv() => e,
                        () = cancel.cancelled() => {
                            // Take what is already queued, then stop.
                            rx.try_recv().ok()
                        }
                    };
                    let Some(e) = e else { break };
                    if let TapEvent::Audio { speaker, at, rate, samples } = e {
                        let t = if speaker == Speaker::Persona { &mut persona } else { &mut assistant };
                        t.add(at, rate, &samples);
                    }
                }
                (persona, assistant)
            })
        };
        let (captions_tx, captions_rx) = mpsc::unbounded_channel();
        Ok(Self {
            cfg,
            origin,
            stream: Some(stream),
            geometry,
            stop,
            video: Some(video),
            audio: Some(audio),
            audio_stop,
            captions_tx,
            captions_rx: Arc::new(Mutex::new(captions_rx)),
        })
    }

    /// Time zero of the video, for caption and evidence timestamps.
    pub fn origin(&self) -> Instant {
        self.origin
    }

    pub fn geometry(&self) -> StreamGeometry {
        self.geometry
    }

    /// Replaces the recorded windows, e.g. when a new one opens.
    pub fn set_windows(&self, ids: &[u32]) -> Result<(), DemoError> {
        self.stream.as_ref().ok_or_else(|| DemoError::Record("stopped".into()))?.set_windows(ids)
    }

    /// Where caption events go; times are relative to [`Recorder::origin`].
    pub fn captions(&self) -> mpsc::UnboundedSender<CaptionEvent> {
        self.captions_tx.clone()
    }

    /// Stops and writes the final file: H.264 video, AAC tracks
    /// "Mix" (default), "Creator" and "Stoop", and a caption track.
    pub async fn stop(mut self) -> Result<Recording, DemoError> {
        let duration = self.origin.elapsed();
        if let Some(mut s) = self.stream.take() {
            tokio::task::spawn_blocking(move || s.stop()).await.map_err(|e| DemoError::Record(e.to_string()))?;
        }
        self.stop.store(true, Ordering::SeqCst);
        let frames = match self.video.take() {
            Some(h) => tokio::task::spawn_blocking(move || h.join())
                .await
                .map_err(|e| DemoError::Record(e.to_string()))?
                .map_err(|_| DemoError::Record("video writer panicked".into()))??,
            None => 0,
        };
        self.audio_stop.cancel();
        let (persona, assistant) = match self.audio.take() {
            Some(h) => h.await.map_err(|e| DemoError::Record(e.to_string()))?,
            None => return Err(DemoError::Record("audio already stopped".into())),
        };
        let fps = f64::from(self.cfg.fps.max(1));
        let len = (frames as f64 / fps * f64::from(AUDIO_RATE)) as usize;
        let dir = self.cfg.out_dir.clone();
        audio_file(&dir.join(PERSONA_FILE), &persona.into_samples(len))?;
        audio_file(&dir.join(ASSISTANT_FILE), &assistant.into_samples(len))?;

        let mut track = CaptionTrack::default();
        track.assistant_label.clone_from(&self.cfg.assistant);
        {
            let mut rx = self.captions_rx.lock().unwrap_or_else(PoisonError::into_inner);
            while let Ok(e) = rx.try_recv() {
                track.add(&e);
            }
        }
        std::fs::write(dir.join(SRT_FILE), track.to_srt())?;
        let has_captions = !track.cues().is_empty();
        mux(&self.cfg.ffmpeg, &self.cfg.assistant, &dir, has_captions, self.cfg.burn_captions && has_captions).await?;
        for f in [VIDEO_FILE, PERSONA_FILE, ASSISTANT_FILE] {
            let _ = std::fs::remove_file(dir.join(f));
        }
        Ok(Recording { video: dir.join(OUT_FILE), captions: dir.join(SRT_FILE), duration, geometry: self.geometry, frames })
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.audio_stop.cancel();
    }
}

pub(crate) fn mux_args(assistant: &str, captions: bool, burn: bool) -> Vec<String> {
    let rate = AUDIO_RATE.to_string();
    let mut a: Vec<String> = ["-hide_banner", "-loglevel", "error", "-y", "-i", VIDEO_FILE].map(String::from).to_vec();
    for f in [PERSONA_FILE, ASSISTANT_FILE] {
        a.extend(["-f", "f32le", "-ar", &rate, "-ac", "1", "-i", f].map(String::from));
    }
    if captions {
        a.extend(["-i", SRT_FILE].map(String::from));
    }
    let mut filter = "[1:a][2:a]amix=inputs=2:normalize=0,alimiter=limit=0.95[mix]".to_owned();
    if burn {
        filter.push_str(&format!(";[0:v]subtitles={SRT_FILE}:force_style='FontSize=20,MarginV=24'[v]"));
    }
    a.extend(["-filter_complex".to_owned(), filter]);
    a.extend(["-map", if burn { "[v]" } else { "0:v" }, "-map", "[mix]", "-map", "1:a", "-map", "2:a"].map(String::from));
    if captions {
        a.extend(["-map", "3:s", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng"].map(String::from));
    }
    if burn {
        a.extend(["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"].map(String::from));
    } else {
        a.extend(["-c:v", "copy"].map(String::from));
    }
    a.extend(
        [
            "-c:a", "aac", "-b:a", "160k",
            "-metadata:s:a:0", "title=Mix", "-metadata:s:a:1", "title=Creator", "-metadata:s:a:2", &format!("title={assistant}"),
            "-disposition:a:0", "default", "-disposition:a:1", "0", "-disposition:a:2", "0",
            "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart", "-shortest", OUT_FILE,
        ]
        .map(String::from),
    );
    a
}

async fn mux(ffmpeg: &Path, assistant: &str, dir: &Path, captions: bool, burn: bool) -> Result<(), DemoError> {
    let out = tokio::process::Command::new(ffmpeg)
        .args(mux_args(assistant, captions, burn))
        .current_dir(dir)
        .output()
        .await
        .map_err(|e| DemoError::Record(format!("ffmpeg mux: {e}")))?;
    if !out.status.success() {
        return Err(DemoError::Record(format!("ffmpeg mux: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeline_places_chunks_by_time_and_absorbs_jitter() {
        let origin = Instant::now();
        let ms = Duration::from_millis;
        let mut t = Timeline::new(1000, origin);
        t.add(origin + ms(100), 1000, &[1.0; 50]);
        // 10 ms early relative to the previous end: contiguous, not overlapped.
        t.add(origin + ms(140), 1000, &[2.0; 50]);
        // A real gap is kept as silence.
        t.add(origin + ms(500), 1000, &[3.0; 10]);
        let s = t.into_samples(600);
        assert_eq!(s.len(), 600);
        assert!(s[..100].iter().all(|v| *v == 0.0));
        assert!(s[100..150].iter().all(|v| *v == 1.0));
        assert!(s[150..200].iter().all(|v| *v == 2.0));
        assert!(s[200..500].iter().all(|v| *v == 0.0));
        assert!(s[500..510].iter().all(|v| *v == 3.0));
    }

    #[test]
    fn timeline_cuts_audio_from_before_the_start() {
        let origin = Instant::now() + Duration::from_millis(20);
        let mut t = Timeline::new(1000, origin);
        t.add(origin - Duration::from_millis(20), 1000, &[1.0; 30]);
        assert_eq!(t.into_samples(12), [vec![1.0; 10], vec![0.0; 2]].concat());
    }

    #[test]
    fn mux_maps_mix_and_both_voices_and_strips_metadata() {
        let a = mux_args("Stoop", true, false).join(" ");
        assert!(a.contains("-map 0:v -map [mix] -map 1:a -map 2:a -map 3:s"));
        assert!(a.contains("-c:v copy"));
        assert!(a.contains("-map_metadata -1"));
        let b = mux_args("Stoop", true, true).join(" ");
        assert!(b.contains("subtitles=captions.srt"));
        assert!(b.contains("-map [v]"));
        assert!(!mux_args("Stoop", false, false).join(" ").contains("3:s"));
    }
}
