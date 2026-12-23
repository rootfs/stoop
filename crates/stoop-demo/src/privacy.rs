//! Nothing personal may appear in the demo video. Before recording,
//! [`preflight`] reads every demo window (title + on-screen text via OCR)
//! and fails on any personal data found by the on-device detectors or on
//! this Mac's own identifiers (login, full name, home path, computer name).
//! After recording, [`postflight`] does the same on frames sampled from the
//! final video and on its captions.
//!
//! Read-only: windows are captured, never changed. The only setup action is
//! opening a Chrome Guest window ([`ensure_chrome_guest`]); no Keynote
//! document is ever created or opened.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use stoop_core::safety::gate::{PiiDetector, PiiKind};

use crate::DemoError;

#[derive(Debug, Clone)]
pub struct PrivacyConfig {
    /// Kinds that fail the check. Dates and public URLs are expected in a
    /// research demo and are not personal by themselves.
    pub fail_kinds: Vec<PiiKind>,
    /// Public names and phrases that may appear (e.g. a scientist cited on
    /// the source page). Case-insensitive, whole match of the finding.
    pub allow: Vec<String>,
    /// Strings that must never appear; defaults to [`local_identifiers`].
    pub forbidden: Vec<String>,
}

impl Default for PrivacyConfig {
    fn default() -> Self {
        Self {
            fail_kinds: vec![
                PiiKind::Person,
                PiiKind::Email,
                PiiKind::Phone,
                PiiKind::Address,
                PiiKind::AccountNumber,
                PiiKind::Secret,
                PiiKind::Other,
            ],
            allow: vec!["Karl von Frisch".into(), "von Frisch".into(), "Frisch".into(), "Stoop".into()],
            forbidden: local_identifiers(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Finding {
    /// Where: a window label or "frame at 12.0s" or "captions".
    pub source: String,
    /// Detector kind, or "local identifier".
    pub kind: String,
    pub text: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PrivacyReport {
    pub scanned: Vec<String>,
    pub findings: Vec<Finding>,
    pub warnings: Vec<String>,
}

impl PrivacyReport {
    pub fn ok(&self) -> bool {
        self.findings.is_empty()
    }

    /// Fails with every finding listed.
    pub fn require_clean(&self) -> Result<(), DemoError> {
        if self.ok() {
            return Ok(());
        }
        let list: Vec<String> = self.findings.iter().map(|f| format!("{} on {}: {:?}", f.kind, f.source, f.text)).collect();
        Err(DemoError::Privacy(list.join("; ")))
    }
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(cmd).args(args).output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (out.status.success() && !s.is_empty()).then_some(s)
}

/// This Mac's identifiers: login name, full name and its parts, home
/// folder, computer and host names.
pub fn local_identifiers() -> Vec<String> {
    let mut ids = Vec::new();
    if let Ok(u) = std::env::var("USER") {
        ids.push(u);
    }
    if let Some(full) = run("/usr/bin/id", &["-F"]) {
        ids.extend(full.split_whitespace().map(str::to_owned));
        ids.push(full);
    }
    if let Ok(h) = std::env::var("HOME") {
        ids.push(h);
    }
    for key in ["ComputerName", "LocalHostName"] {
        if let Some(n) = run("/usr/sbin/scutil", &["--get", key]) {
            ids.push(n);
        }
    }
    normalize_ids(ids)
}

/// Drops short or generic entries that would match ordinary words.
pub(crate) fn normalize_ids(ids: Vec<String>) -> Vec<String> {
    const GENERIC: &[&str] = &["admin", "user", "mac", "macbook", "imac", "home", "users", "root", "guest", "apple"];
    let mut out: Vec<String> = ids
        .into_iter()
        .map(|s| s.trim().to_owned())
        .filter(|s| s.chars().count() >= 3 && !GENERIC.contains(&s.to_lowercase().as_str()))
        .collect();
    out.sort();
    out.dedup();
    out
}

fn words(s: &str) -> String {
    let w: Vec<String> = s
        .split(|c: char| !c.is_alphanumeric() && c != '/' && c != '@' && c != '.')
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    format!(" {} ", w.join(" "))
}

/// Scans `text` (from `source`) and returns what must not be filmed.
pub async fn scan_text(
    source: &str,
    text: &str,
    detector: &dyn PiiDetector,
    cfg: &PrivacyConfig,
) -> Result<Vec<Finding>, DemoError> {
    let mut out = Vec::new();
    let hay = words(text);
    let lower = text.to_lowercase();
    for id in &cfg.forbidden {
        let needle = id.to_lowercase();
        // Paths match as substrings; names as whole words.
        let hit = if needle.contains('/') { lower.contains(&needle) } else { hay.contains(&words(id)) };
        if hit {
            out.push(Finding { source: source.into(), kind: "local identifier".into(), text: id.clone() });
        }
    }
    if text.trim().is_empty() {
        return Ok(out);
    }
    let spans = detector.detect(text).await.map_err(|e| DemoError::Privacy(format!("detector failed: {}", e.0)))?;
    for s in spans {
        if !cfg.fail_kinds.contains(&s.kind) {
            continue;
        }
        let t = s.text.trim();
        if cfg.allow.iter().any(|a| a.eq_ignore_ascii_case(t)) || t.is_empty() {
            continue;
        }
        out.push(Finding { source: source.into(), kind: format!("{:?}", s.kind).to_lowercase(), text: t.to_owned() });
    }
    Ok(out)
}

/// The on-device detectors Stoop's action gate uses: OpenAI Privacy
/// Filter + checksum/credential patterns. Models come from `cache`.
pub async fn load_detector(cache: &Path) -> Result<Arc<dyn PiiDetector>, DemoError> {
    use stoop_guard::{ModelSpec, PatternPiiDetector, PrivacyFilter, PrivacyFilterConfig, UnionPiiDetector};
    let e = |what: &str, e: stoop_core::safety::GuardError| DemoError::Privacy(format!("{what}: {}", e.0));
    let dir = stoop_guard::fetch::fetch(&ModelSpec::privacy_filter(), cache).await.map_err(|x| e("privacy filter", x))?;
    let filter = PrivacyFilter::load(&dir, PrivacyFilterConfig::default()).await.map_err(|x| e("privacy filter", x))?;
    let patterns = PatternPiiDetector::new().map_err(|x| e("patterns", x))?;
    Ok(Arc::new(UnionPiiDetector::new(vec![Arc::new(filter), Arc::new(patterns)])))
}

/// What to do before recording that software here cannot verify.
pub fn suggestions() -> Vec<String> {
    vec![
        "Turn on a Focus (Do Not Disturb) so no notification banners appear over the demo windows.".into(),
        "Use a Chrome Guest window (no bookmarks, profile picture or history) for research.".into(),
        "Start Keynote on a new, untitled presentation by hand; the rig never creates documents.".into(),
    ]
}

#[cfg(target_os = "macos")]
pub use mac::*;

#[cfg(target_os = "macos")]
mod mac {
    use super::*;
    use crate::eyes::{CHROME, WindowTarget, snap};
    use crate::sck::{WindowInfo, list_windows};

    fn chrome_windows() -> Result<Vec<WindowInfo>, DemoError> {
        Ok(list_windows()?.into_iter().filter(|w| w.bundle_id == CHROME).collect())
    }

    /// Whether a window's on-screen text shows Chrome's Guest marker.
    pub(crate) fn shows_guest(lines: &[String]) -> bool {
        lines.iter().any(|l| l.split_whitespace().any(|w| w.trim_matches(|c: char| !c.is_alphanumeric()) == "Guest"))
    }

    /// Returns a Chrome window in the Guest profile, opening one on `url` if
    /// none is open. The window is identified by Chrome's "Guest" marker in
    /// its toolbar (read by OCR).
    pub async fn ensure_chrome_guest(url: &str) -> Result<WindowInfo, DemoError> {
        let blocking = |f: fn() -> Result<Vec<WindowInfo>, DemoError>| async move {
            tokio::task::spawn_blocking(f).await.map_err(|e| DemoError::Capture(e.to_string()))?
        };
        for w in blocking(chrome_windows).await? {
            if is_guest(&w).await? {
                return Ok(w);
            }
        }
        let before: Vec<u32> = blocking(chrome_windows).await?.iter().map(|w| w.id).collect();
        let status = tokio::process::Command::new("/usr/bin/open")
            .args(["-na", "Google Chrome", "--args", "--guest", "--new-window", url])
            .status()
            .await?;
        if !status.success() {
            return Err(DemoError::Privacy("could not open a Chrome Guest window".into()));
        }
        for _ in 0..40 {
            tokio::time::sleep(Duration::from_millis(500)).await;
            for w in blocking(chrome_windows).await? {
                if !before.contains(&w.id) && is_guest(&w).await? {
                    return Ok(w);
                }
            }
        }
        Err(DemoError::Privacy("no Chrome window shows the Guest profile".into()))
    }

    /// Port of the demo browser's DevTools endpoint, for the browser MCP
    /// server (`chrome-devtools-mcp --browserUrl http://127.0.0.1:<port>`).
    pub const DEMO_BROWSER_PORT: u16 = 9333;

    /// The demo's own browser: a separate Chrome on a fresh, temporary
    /// profile, in a Guest window, with DevTools on localhost so the browser
    /// MCP server drives exactly the window being recorded. Reuses the one
    /// already listening on `port`: the port is the MCP server's contract,
    /// so a second browser could not take it.
    pub async fn ensure_demo_browser(url: &str, port: u16) -> Result<WindowInfo, DemoError> {
        match demo_browser(port).await? {
            Some((_, Some(w))) => return Ok(w),
            // Chrome on macOS keeps running with no window open, and a Guest
            // browser cannot open another. One of the demo's own, windowless,
            // holds nothing of the user's: quit it and start afresh.
            Some((pid, None)) => {
                let cmd = tokio::process::Command::new("/bin/ps").args(["-o", "command=", "-p"]).arg(pid.to_string()).output().await?;
                if !runs_demo_profile(&String::from_utf8_lossy(&cmd.stdout)) {
                    return Err(DemoError::Privacy(format!(
                        "port {port} is held by pid {pid}, which is not the demo browser; quit it and retry"
                    )));
                }
                tracing::info!(pid, "quitting the windowless demo browser left from an earlier run");
                tokio::process::Command::new("/bin/kill").arg(pid.to_string()).status().await?;
                for _ in 0..20 {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    if demo_browser(port).await?.is_none() {
                        break;
                    }
                }
            }
            None => {}
        }
        let profile = std::env::temp_dir().join(format!("{DEMO_PROFILE}-{}", std::process::id()));
        std::fs::create_dir_all(&profile)?;
        let status = tokio::process::Command::new("/usr/bin/open")
            .args(["-na", "Google Chrome", "--args"])
            .arg(format!("--user-data-dir={}", profile.display()))
            .arg(format!("--remote-debugging-port={port}"))
            .args(["--remote-debugging-address=127.0.0.1", "--no-first-run", "--no-default-browser-check"])
            .args(["--guest", "--new-window", url])
            .status()
            .await?;
        if !status.success() {
            return Err(DemoError::Privacy("could not open the demo browser".into()));
        }
        wait_for_demo_window(port).await
    }

    /// Whether a browser's command line runs on a demo profile (see
    /// [`ensure_demo_browser`]), which holds nothing of the user's.
    pub(crate) fn runs_demo_profile(command: &str) -> bool {
        command.split(" --").filter_map(|a| a.strip_prefix("user-data-dir=")).any(|dir| {
            std::path::Path::new(dir.trim())
                .file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(DEMO_PROFILE))
        })
    }

    const DEMO_PROFILE: &str = "stoop-demo-browser";

    async fn wait_for_demo_window(port: u16) -> Result<WindowInfo, DemoError> {
        for _ in 0..40 {
            tokio::time::sleep(Duration::from_millis(500)).await;
            if let Some((_, Some(w))) = demo_browser(port).await? {
                return Ok(w);
            }
        }
        Err(DemoError::Privacy(format!("no Guest window from the demo browser on port {port}")))
    }

    /// The pid of the Chrome listening on `port`, if any, and its on-screen
    /// Guest window, if it has one. A window that is not a Guest window is
    /// an error rather than something to record.
    async fn demo_browser(port: u16) -> Result<Option<(i32, Option<WindowInfo>)>, DemoError> {
        let out = tokio::process::Command::new("/usr/sbin/lsof")
            .args(["-nP", "-t", "-sTCP:LISTEN"])
            .arg(format!("-iTCP@127.0.0.1:{port}"))
            .output()
            .await?;
        let Some(pid) = String::from_utf8_lossy(&out.stdout).lines().find_map(|l| l.trim().parse::<i32>().ok()) else {
            return Ok(None);
        };
        let windows = tokio::task::spawn_blocking(chrome_windows).await.map_err(|e| DemoError::Capture(e.to_string()))??;
        let mine: Vec<WindowInfo> = windows.into_iter().filter(|w| w.pid == pid && w.layer == 0 && w.on_screen).collect();
        if mine.is_empty() {
            return Ok(Some((pid, None)));
        }
        for w in mine {
            if is_guest(&w).await? {
                return Ok(Some((pid, Some(w))));
            }
        }
        Err(DemoError::Privacy(format!("the Chrome on port {port} shows no Guest window; quit it and retry")))
    }

    async fn is_guest(w: &WindowInfo) -> Result<bool, DemoError> {
        let id = w.id;
        let lines = tokio::task::spawn_blocking(move || -> Result<Vec<String>, DemoError> {
            let px = crate::sck::capture_window(id, 1600)?;
            let jpeg = crate::eyes::jpeg(px.width, px.height, px.data, 90)?;
            crate::ocr::recognize(&jpeg)
        })
        .await
        .map_err(|e| DemoError::Capture(e.to_string()))??;
        Ok(shows_guest(&lines))
    }

    /// Reads every target window (title + OCR text) and scans it. A missing
    /// window is a warning, not a finding.
    pub async fn preflight(
        targets: &[WindowTarget],
        detector: &dyn PiiDetector,
        cfg: &PrivacyConfig,
    ) -> Result<PrivacyReport, DemoError> {
        let mut report = PrivacyReport::default();
        for t in targets {
            let target = t.clone();
            let snap = tokio::task::spawn_blocking(move || snap(&target, 2400))
                .await
                .map_err(|e| DemoError::Capture(e.to_string()))??;
            let Some(s) = snap else {
                report.warnings.push(format!("{} window is not open", t.label));
                continue;
            };
            if t.bundle_id == CHROME && !shows_guest(&s.lines) {
                report.findings.push(Finding {
                    source: t.label.clone(),
                    kind: "profile".into(),
                    text: "Chrome window is not a Guest window".into(),
                });
            }
            let text = format!("{}\n{}", s.window.title, s.lines.join("\n"));
            report.findings.extend(scan_text(&t.label, &text, detector, cfg).await?);
            report.scanned.push(format!("{} ({}x{} pt, {} text lines)", t.label, s.window.frame.w, s.window.frame.h, s.lines.len()));
        }
        Ok(report)
    }

    /// Samples one frame every `every` from `video`, OCRs it and scans it,
    /// plus the caption file next to it if any.
    pub async fn postflight(
        video: &Path,
        captions: Option<&Path>,
        every: Duration,
        detector: &dyn PiiDetector,
        cfg: &PrivacyConfig,
    ) -> Result<PrivacyReport, DemoError> {
        let mut report = PrivacyReport::default();
        let (w, h) = probe_size(video).await?;
        let rate = format!("fps=1/{:.3}", every.as_secs_f64().max(0.1));
        let out = tokio::process::Command::new(crate::recorder::FFMPEG)
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(video)
            .args(["-vf", &rate, "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .output()
            .await?;
        if !out.status.success() {
            return Err(DemoError::Privacy(format!("sampling frames: {}", String::from_utf8_lossy(&out.stderr).trim())));
        }
        let size = w as usize * h as usize * 4;
        for (i, frame) in out.stdout.chunks_exact(size).enumerate() {
            let at = every.as_secs_f64() * (i as f64 + 0.5);
            let rgba = frame.to_vec();
            let lines = tokio::task::spawn_blocking(move || -> Result<Vec<String>, DemoError> {
                crate::ocr::recognize(&crate::eyes::jpeg(w, h, rgba, 92)?)
            })
            .await
            .map_err(|e| DemoError::Capture(e.to_string()))??;
            let source = format!("frame at {at:.1}s");
            report.findings.extend(scan_text(&source, &lines.join("\n"), detector, cfg).await?);
            report.scanned.push(source);
        }
        if let Some(c) = captions {
            let srt = tokio::fs::read_to_string(c).await?;
            let text: String = srt
                .lines()
                .filter(|l| !l.contains("-->") && l.parse::<u32>().is_err())
                .collect::<Vec<_>>()
                .join("\n");
            report.findings.extend(scan_text("captions", &text, detector, cfg).await?);
            report.scanned.push("captions".into());
        }
        Ok(report)
    }

    pub(crate) async fn probe_size(video: &Path) -> Result<(u32, u32), DemoError> {
        let out = tokio::process::Command::new(crate::recorder::FFPROBE)
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0"])
            .arg(video)
            .output()
            .await?;
        let s = String::from_utf8_lossy(&out.stdout);
        let mut it = s.trim().split(',').map(|v| v.trim().parse::<u32>());
        match (it.next(), it.next()) {
            (Some(Ok(w)), Some(Ok(h))) if w > 0 && h > 0 => Ok((w, h)),
            _ => Err(DemoError::Privacy(format!("cannot read video size of {}", video.display()))),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use async_trait::async_trait;
    use stoop_core::safety::gate::{GuardResult, PiiSpan};

    use super::*;

    struct Fixed(Vec<PiiSpan>);

    #[async_trait]
    impl PiiDetector for Fixed {
        async fn detect(&self, _: &str) -> GuardResult<Vec<PiiSpan>> {
            Ok(self.0.clone())
        }
    }

    fn span(kind: PiiKind, text: &str) -> PiiSpan {
        PiiSpan { kind, text: text.into(), score: 0.9 }
    }

    fn cfg() -> PrivacyConfig {
        PrivacyConfig { forbidden: normalize_ids(vec!["jdoe".into(), "Jane Q Doe".into(), "Jane".into(), "/Users/jdoe".into(), "Q".into(), "admin".into()]), ..PrivacyConfig::default() }
    }

    #[tokio::test]
    async fn local_identifiers_fail_by_word_and_path() {
        let d = Fixed(vec![]);
        let f = scan_text("Chrome", "Saved to /Users/jdoe/Desktop by Janet", &d, &cfg()).await.unwrap();
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].text, "/Users/jdoe");
        let f = scan_text("Keynote", "Presenter: jane", &d, &cfg()).await.unwrap();
        assert_eq!(f[0].text, "Jane");
        // Short and generic entries are dropped so ordinary text passes.
        assert!(scan_text("Keynote", "Q: which admin?", &d, &cfg()).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn detector_findings_respect_kinds_and_allowlist() {
        let d = Fixed(vec![
            span(PiiKind::Person, "Karl von Frisch"),
            span(PiiKind::Date, "1973"),
            span(PiiKind::Url, "en.wikipedia.org"),
            span(PiiKind::Email, "someone@example.com"),
            span(PiiKind::Person, "Alex Smith"),
        ]);
        let f = scan_text("frame at 2.0s", "…", &d, &cfg()).await.unwrap();
        let texts: Vec<&str> = f.iter().map(|f| f.text.as_str()).collect();
        assert_eq!(texts, vec!["someone@example.com", "Alex Smith"]);
        assert_eq!(f[0].kind, "email");
        let r = PrivacyReport { findings: f, ..PrivacyReport::default() };
        assert!(!r.ok());
        assert!(r.require_clean().unwrap_err().to_string().contains("Alex Smith"));
    }

    #[test]
    fn guest_marker_is_a_whole_word() {
        #[cfg(target_os = "macos")]
        {
            assert!(mac::shows_guest(&["Waggle dance - Wikipedia".into(), "Guest".into()]));
            assert!(!mac::shows_guest(&["Guestbook".into()]));
        }
    }

    #[test]
    fn only_the_demos_own_browser_may_be_quit() {
        #[cfg(target_os = "macos")]
        {
            let chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
            assert!(mac::runs_demo_profile(&format!(
                "{chrome} --user-data-dir=/var/folders/x/T/stoop-demo-browser-89544 --remote-debugging-port=9333 --guest"
            )));
            assert!(mac::runs_demo_profile(&format!("{chrome} --user-data-dir=/tmp/stoop-demo-browser.sAAn --guest")));
            assert!(!mac::runs_demo_profile(chrome), "the user's own Chrome");
            assert!(!mac::runs_demo_profile(&format!("{chrome} --user-data-dir=/Users/me/chrome --remote-debugging-port=9333")));
            assert!(!mac::runs_demo_profile(&format!(
                "{chrome} --user-data-dir=/Users/me/stoop-demo-browser-notes/../chrome"
            )));
        }
    }
}
