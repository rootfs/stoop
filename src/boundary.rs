//! What may leave this computer.
//!
//! A remote model does better work, and to do it has to be told what the
//! screen shows. So the line is drawn here, in one place, before anything is
//! sent:
//!
//! - Apps and sites the user calls private are not shown at all.
//! - Elsewhere, personal data is replaced by stand-ins such as `[email-1]`.
//!   The remote model works with those; the real words are put back here,
//!   where they are typed or spoken.
//! - If the check that finds personal data fails, nothing is sent.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use stoop_core::agent::{Observation, WholeScreen};
use stoop_core::safety::{PiiDetector, PiiKind, PiiSpan};
use stoop_platform::{AppInfo, Frame, Rect};

/// How sure the detector has to be.
const THRESHOLD: f32 = 0.6;
/// The detector reads this much at a time.
const PIECE: usize = 1500;
/// Pieces whose result is kept.
const CHECKED: usize = 2000;
/// Shorter "secrets" and "numbers" are ids and counts.
const MIN_CHARS: usize = 5;

fn stand_in(kind: PiiKind) -> Option<&'static str> {
    match kind {
        PiiKind::Secret => Some("secret"),
        PiiKind::AccountNumber => Some("account"),
        PiiKind::Email => Some("email"),
        PiiKind::Phone => Some("phone"),
        PiiKind::Address => Some("address"),
        // Names, dates and links are what most requests are about.
        PiiKind::Person | PiiKind::Date | PiiKind::Url | PiiKind::Other => None,
    }
}

pub struct Boundary {
    pii: Arc<dyn PiiDetector>,
    private: Vec<String>,
    /// Stand-ins and what they stand for, in this conversation.
    vault: Mutex<Vec<(String, String)>>,
    /// What was found in pieces of text checked before. From one step to the
    /// next most of a screen is the same.
    checked: Mutex<HashMap<String, Vec<PiiSpan>>>,
}

impl std::fmt::Debug for Boundary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Boundary").field("private", &self.private.len()).finish_non_exhaustive()
    }
}

impl Boundary {
    /// `private` holds app names, app ids and site names.
    pub fn new(pii: Arc<dyn PiiDetector>, private: &[String]) -> Self {
        Self { pii, private: private.iter().map(|p| p.trim().to_lowercase()).filter(|p| !p.is_empty()).collect(), vault: Mutex::default(), checked: Mutex::default() }
    }

    /// Whether the app or site in front is one that is not shown.
    pub fn is_private(&self, obs: &Observation) -> bool {
        let app = obs.app().map(|a| (a.name.to_lowercase(), a.id.to_lowercase()));
        // A browser that hides its address could be anywhere.
        let host = obs.document_url().and_then(host);
        self.private.iter().any(|p| {
            app.as_ref().is_some_and(|(name, id)| name == p || id == p)
                || host.as_ref().is_some_and(|h| h == p || h.ends_with(&format!(".{p}")))
        })
    }

    /// Whether an app is one that is not shown, wherever it is.
    pub fn is_private_app(&self, app: &AppInfo) -> bool {
        let (name, id) = (app.name.to_lowercase(), app.id.to_lowercase());
        self.private.iter().any(|p| name == *p || id == *p)
    }

    async fn find(&self, text: &str) -> Result<Vec<PiiSpan>, String> {
        let mut found = Vec::new();
        for piece in pieces(&without_ids(text), PIECE) {
            let key = piece.trim().to_owned();
            if key.is_empty() {
                continue;
            }
            let known = self.checked.lock().unwrap_or_else(PoisonError::into_inner).get(&key).cloned();
            let spans = match known {
                Some(s) => s,
                None => {
                    let s = self.pii.detect(&key).await.map_err(|e| e.0)?;
                    let mut checked = self.checked.lock().unwrap_or_else(PoisonError::into_inner);
                    if checked.len() >= CHECKED {
                        checked.clear();
                    }
                    checked.insert(key, s.clone());
                    s
                }
            };
            found.extend(spans);
        }
        found.retain(|s| {
            s.score >= THRESHOLD
                && stand_in(s.kind).is_some()
                && s.text.chars().filter(|c| c.is_alphanumeric()).count() >= MIN_CHARS
                // A stand-in from before is no news.
                && !s.text.contains("[email-") && !s.text.contains("[account-")
        });
        // The longest first, so that no part of one is left behind.
        found.sort_by_key(|s| std::cmp::Reverse(s.text.len()));
        Ok(found)
    }

    /// `text` as it may be sent.
    pub async fn conceal(&self, text: &str) -> Result<String, String> {
        if text.trim().is_empty() {
            return Ok(text.to_owned());
        }
        let found = self.find(text).await?;
        let mut vault = self.vault.lock().unwrap_or_else(PoisonError::into_inner);
        for s in &found {
            let real = s.text.trim();
            if vault.iter().any(|(_, r)| r == real) {
                continue;
            }
            let Some(kind) = stand_in(s.kind) else { continue };
            let n = vault.iter().filter(|(name, _)| name.starts_with(&format!("[{kind}-"))).count() + 1;
            vault.push((format!("[{kind}-{n}]"), real.to_owned()));
        }
        // Also what was found elsewhere before: a detector can miss the
        // second time what it saw the first.
        let mut known: Vec<&(String, String)> = vault.iter().collect();
        known.sort_by_key(|(_, r)| std::cmp::Reverse(r.len()));
        Ok(known.into_iter().fold(text.to_owned(), |t, (name, real)| t.replace(real.as_str(), name)))
    }

    /// `text` with the real words back, for this computer only.
    pub fn reveal(&self, text: &str) -> String {
        if !text.contains('[') {
            return text.to_owned();
        }
        let vault = self.vault.lock().unwrap_or_else(PoisonError::into_inner);
        vault.iter().fold(text.to_owned(), |t, (name, real)| t.replace(name.as_str(), real))
    }

    /// The picture of the screen as it may be sent: what holds personal data
    /// is painted over. Without an outline of the screen nobody knows where
    /// that is, so there is no picture.
    pub async fn picture(&self, obs: &Observation) -> Result<(Vec<u8>, &'static str), String> {
        let frame = obs.frame.as_ref().ok_or("there is no picture of the screen")?;
        let tree = obs.tree.as_ref().ok_or("this app does not say what it shows, so its picture cannot be checked for personal data")?;
        let said: Vec<String> =
            tree.elements.iter().map(|e| format!("{} {}", e.label, e.value.as_deref().unwrap_or_default())).collect();
        let found = self.find(&said.join("\n")).await?;
        let known: Vec<String> = {
            let vault = self.vault.lock().unwrap_or_else(PoisonError::into_inner);
            found.iter().map(|s| s.text.trim().to_owned()).chain(vault.iter().map(|(_, r)| r.clone())).collect()
        };
        let hide = tree.elements.iter().zip(&said).filter(|(e, s)| e.secure || known.iter().any(|k| s.contains(k.as_str())));
        let boxes: Vec<_> = hide.map(|(e, _)| e.frame).collect();
        if boxes.is_empty() {
            return Ok((frame.encoded.to_vec(), frame.mime));
        }
        paint_over(frame, &boxes, None).map(|p| (p, "image/jpeg"))
    }

    /// The same for all there is on the screen, whose text was read off the
    /// picture. It is sent as large as the one of `obs`, so that places in
    /// both are the same.
    pub async fn whole(&self, all: &WholeScreen, obs: &Observation) -> Result<(Vec<u8>, &'static str), String> {
        let written = all.lines.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join("\n");
        let elements = obs.tree.as_ref().map(|t| t.elements.as_slice()).unwrap_or_default();
        let said: Vec<String> = elements.iter().map(|e| format!("{} {}", e.label, e.value.as_deref().unwrap_or_default())).collect();
        let mut found = self.find(&written).await?;
        found.extend(self.find(&said.join("\n")).await?);
        let known: Vec<String> = {
            let vault = self.vault.lock().unwrap_or_else(PoisonError::into_inner);
            found.iter().map(|s| s.text.trim().to_owned()).chain(vault.iter().map(|(_, r)| r.clone())).collect()
        };
        let mut boxes = Vec::new();
        for real in &known {
            for (from, _) in written.match_indices(real.as_str()) {
                boxes.extend(lines_at(&all.lines, from, from + real.len()));
            }
        }
        // What is in front is known better from what it says than by reading.
        boxes.extend(elements.iter().zip(&said).filter(|(e, s)| e.secure || known.iter().any(|k| s.contains(k.as_str()))).map(|(e, _)| e.frame));
        let size = obs.frame.as_ref().map(|f| (f.width, f.height));
        paint_over(&all.frame, &boxes, size).map(|p| (p, "image/jpeg"))
    }
}

/// Where the lines are that hold the bytes `from..to` of all of them, joined.
fn lines_at(lines: &[(String, Rect)], from: usize, to: usize) -> Vec<Rect> {
    let mut start = 0;
    let mut out = Vec::new();
    for (text, at) in lines {
        let end = start + text.len();
        if start < to && end > from {
            out.push(*at);
        }
        start = end + 1;
    }
    out
}

/// The picture with `boxes` black, made `size` if one is given.
fn paint_over(frame: &Frame, boxes: &[Rect], size: Option<(u32, u32)>) -> Result<Vec<u8>, String> {
    let mut img = image::load_from_memory(&frame.encoded).map_err(|e| format!("the picture is damaged: {e}"))?.to_rgb8();
    let (w, h) = img.dimensions();
    let clamp = |v: f64, max: u32| v.clamp(0.0, f64::from(max)) as u32;
    for b in boxes {
        let (x, y) = frame.to_pixel(stoop_platform::Point { x: b.x, y: b.y });
        let (x1, y1) = (clamp(x + b.w * frame.scale + 1.0, w), clamp(y + b.h * frame.scale + 1.0, h));
        for py in clamp(y - 1.0, h)..y1 {
            for px in clamp(x - 1.0, w)..x1 {
                img.put_pixel(px, py, image::Rgb([40, 40, 40]));
            }
        }
    }
    if let Some((w, h)) = size.filter(|s| *s != (w, h)) {
        img = image::imageops::resize(&img, w, h, image::imageops::FilterType::Triangle);
    }
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Jpeg).map_err(|e| e.to_string())?;
    Ok(out.into_inner())
}

/// The site of a web address, without `www.`.
fn host(url: &str) -> Option<String> {
    let rest = url.split_once("://")?.1;
    let host = rest.split(['/', '?', '#']).next()?.rsplit('@').next()?.split(':').next()?.to_lowercase();
    Some(host.strip_prefix("www.").unwrap_or(&host).to_owned()).filter(|h| !h.is_empty())
}

/// An outline without the ids of its elements, which are new at every look and
/// say nothing.
fn without_ids(text: &str) -> String {
    let id = |w: &str| w.len() > 1 && w.starts_with('e') && w[1..].bytes().all(|b| b.is_ascii_digit());
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let start = line.len() - line.trim_start().len();
        let (first, rest) = line[start..].split_once(' ').unwrap_or((&line[start..], ""));
        out.push_str(&line[..start]);
        out.push_str(if id(first) { rest } else { &line[start..] });
    }
    out
}

/// `text` in parts of at most about `size` bytes, cut at line ends where
/// possible. Where depends on the lines themselves, so that a change in one
/// place leaves the parts elsewhere as they were.
fn pieces(text: &str, size: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut from, mut at) = (0, 0);
    for line in text.split_inclusive('\n') {
        if at > from && at - from + line.len() > size {
            out.push(&text[from..at]);
            from = at;
        }
        at += line.len();
        // One line in eight ends a part, if there is enough of it.
        let hash = line.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        if at - from >= size / 4 && (hash >> 32) % 8 == 0 {
            out.push(&text[from..at]);
            from = at;
        }
        // A line longer than a part.
        while at - from > size {
            let mut end = from + size;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            out.push(&text[from..end]);
            from = end;
        }
    }
    if from < text.len() {
        out.push(&text[from..]);
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use async_trait::async_trait;
    use stoop_core::safety::{GuardError, GuardResult};
    use stoop_platform::{AppInfo, Element, ElementId, ElementTree, FocusContext, Point, Rect};

    use super::*;

    /// Finds e-mail addresses and card numbers by their looks.
    pub struct Looks {
        pub fails: bool,
    }

    #[async_trait]
    impl PiiDetector for Looks {
        async fn detect(&self, text: &str) -> GuardResult<Vec<PiiSpan>> {
            if self.fails {
                return Err(GuardError("down".into()));
            }
            Ok(text
                .split(|c: char| c.is_whitespace() || matches!(c, '"' | ','))
                .filter_map(|w| {
                    let kind = if w.contains('@') {
                        PiiKind::Email
                    } else if w.len() == 16 && w.chars().all(|c| c.is_ascii_digit()) {
                        PiiKind::AccountNumber
                    } else {
                        return None;
                    };
                    Some(PiiSpan { kind, text: w.into(), score: 0.9 })
                })
                .collect())
        }
    }

    pub fn boundary(fails: bool) -> Boundary {
        Boundary::new(Arc::new(Looks { fails }), &["Mail".into(), "bank.example".into()])
    }

    pub fn screen(app: &str, url: Option<&str>, elements: Vec<Element>) -> Observation {
        let app = AppInfo { name: app.into(), id: format!("test.{app}"), pid: 1 };
        Observation {
            frame: None,
            tree: Some(ElementTree { app: app.clone(), window_title: None, document_url: url.map(Into::into), elements, truncated: false }),
            focus: FocusContext { app: Some(app), document_url: url.map(Into::into), ..Default::default() },
            ..Default::default()
        }
    }

    pub fn text(id: u32, label: &str, at: Rect) -> Element {
        Element {
            id: ElementId(id),
            role: "text".into(),
            native_role: String::new(),
            label: label.into(),
            value: None,
            frame: at,
            enabled: true,
            focused: false,
            secure: false,
            actions: vec![],
        }
    }

    #[tokio::test]
    async fn personal_data_goes_out_as_stand_ins_and_comes_back_whole() {
        let b = boundary(false);
        let sent = b.conceal("Write to kim@example.com, not kim@example.com.au. Card 4111111111111111").await.expect("checked");
        assert!(!sent.contains("kim@") && !sent.contains("4111"), "{sent}");
        assert_eq!(b.reveal(&sent), "Write to kim@example.com, not kim@example.com.au. Card 4111111111111111");
        assert_eq!(b.conceal("Again: kim@example.com").await.expect("checked"), "Again: [email-2]", "the same one keeps its stand-in");
        assert_eq!(b.reveal("Nothing [here]"), "Nothing [here]");
    }

    #[tokio::test]
    async fn when_the_check_fails_nothing_is_sent() {
        assert!(boundary(true).conceal("anything").await.is_err());
        let mut obs = screen("Safari", None, vec![]);
        obs.frame = Some(picture());
        assert!(boundary(true).picture(&obs).await.is_ok(), "nothing to check on an empty screen");
        obs.tree.as_mut().expect("tree").elements.push(text(1, "hello", Rect { x: 0.0, y: 0.0, w: 5.0, h: 5.0 }));
        assert!(boundary(true).picture(&obs).await.is_err());
        obs.tree = None;
        assert!(boundary(false).picture(&obs).await.is_err(), "nobody knows what is on it");
    }

    #[test]
    fn private_apps_and_sites_are_known_by_name_id_and_address() {
        let b = boundary(false);
        for (app, url, private) in [
            ("Mail", None, true),
            ("Safari", Some("https://www.bank.example/accounts"), true),
            ("Safari", Some("https://login.bank.example:443/x"), true),
            ("Safari", Some("https://notbank.example/"), false),
            ("Safari", Some("https://news.example/?next=bank.example"), false),
            ("Safari", Some("https://bank.example@evil.example/"), false),
            ("Mailchimp", None, false),
        ] {
            assert_eq!(b.is_private(&screen(app, url, vec![])), private, "{app} {url:?}");
        }
    }

    fn picture() -> Frame {
        let img = image::RgbImage::from_pixel(100, 50, image::Rgb([250, 250, 250]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).expect("a png");
        Frame { encoded: out.into_inner().into(), mime: "image/png", width: 100, height: 50, origin: Point { x: 10.0, y: 20.0 }, scale: 2.0 }
    }

    #[tokio::test]
    async fn a_picture_leaves_with_personal_data_painted_over() {
        let mut obs = screen("Safari", None, vec![
            text(1, "Contact kim@example.com", Rect { x: 15.0, y: 25.0, w: 10.0, h: 5.0 }),
            text(2, "Weather", Rect { x: 40.0, y: 25.0, w: 10.0, h: 5.0 }),
        ]);
        obs.frame = Some(picture());
        let (sent, mime) = boundary(false).picture(&obs).await.expect("a picture");
        let img = image::load_from_memory_with_format(&sent, image::ImageFormat::Jpeg).expect("a jpeg").to_rgb8();
        assert_eq!(mime, "image/jpeg");
        assert!(img.get_pixel(20, 15).0[0] < 90, "over the address");
        assert!(img.get_pixel(70, 15).0[0] > 200, "not over the weather");
    }

    #[tokio::test]
    async fn the_whole_screen_leaves_with_what_was_read_in_it_painted_over() {
        let mut obs = screen("Safari", None, vec![]);
        obs.frame = Some(Frame { width: 50, height: 25, scale: 1.0, ..picture() });
        let at = |x: f64, y: f64| Rect { x, y, w: 10.0, h: 5.0 };
        let lines = vec![("Weather".into(), at(40.0, 25.0)), ("write to kim@example.com".into(), at(15.0, 35.0)), ("News".into(), at(40.0, 35.0))];
        let all = WholeScreen { frame: picture(), lines };
        let (sent, _) = boundary(false).whole(&all, &obs).await.expect("a picture");
        let img = image::load_from_memory_with_format(&sent, image::ImageFormat::Jpeg).expect("a jpeg").to_rgb8();
        assert_eq!(img.dimensions(), (50, 25), "places in it are those of the picture before");
        assert!(img.get_pixel(10, 17).0[0] < 90, "over the address");
        assert!(img.get_pixel(35, 7).0[0] > 200 && img.get_pixel(35, 17).0[0] > 200, "not over the rest");
        assert!(boundary(true).whole(&all, &obs).await.is_err(), "nothing is sent unchecked");
    }

    #[test]
    fn personal_data_over_two_lines_is_found_in_both() {
        let at = |y: f64| Rect { x: 0.0, y, w: 1.0, h: 1.0 };
        let lines = [("Ship to 12 Elm".to_owned(), at(1.0)), ("Street, Reno".into(), at(2.0)), ("Total".into(), at(3.0))];
        assert_eq!(lines_at(&lines, 8, 21), [at(1.0), at(2.0)]);
        assert_eq!(lines_at(&lines, 15, 21), [at(2.0)]);
    }

    #[test]
    fn long_text_is_read_in_parts_that_lose_nothing() {
        let t: String = (0..400).map(|i| format!("é line {i} of many\n")).collect();
        let p = pieces(&t, 1500);
        assert!(p.len() > 4 && p.iter().all(|x| x.len() <= 1500 && x.ends_with('\n')));
        assert_eq!(p.concat(), t);
        assert_eq!(pieces(&"é".repeat(2000), 1500).concat().chars().count(), 2000);
    }

    /// Counts what it is asked to read.
    struct Counts(Looks, std::sync::atomic::AtomicUsize);
    #[async_trait]
    impl PiiDetector for Counts {
        async fn detect(&self, text: &str) -> GuardResult<Vec<PiiSpan>> {
            self.1.fetch_add(text.len(), std::sync::atomic::Ordering::Relaxed);
            self.0.detect(text).await
        }
    }

    #[tokio::test]
    async fn what_was_checked_before_is_not_checked_again_and_is_still_concealed() {
        let c = Arc::new(Counts(Looks { fails: false }, Default::default()));
        let b = Boundary::new(c.clone(), &[]);
        let screen = |ids: usize, new: &str| -> String {
            (0..300).map(|i| if i == 150 { format!("e{} text \"{new}\"\n", i + ids) } else { format!("e{} link \"Story number {i}, kim{i}@example.com\"\n", i + ids) }).collect()
        };
        let first = b.conceal(&screen(0, "one")).await.expect("checked");
        let all = c.1.swap(0, std::sync::atomic::Ordering::Relaxed);
        // Everything has a new id and one line is new.
        let second = b.conceal(&screen(7, "two, for ann@example.com")).await.expect("checked");
        let again = c.1.load(std::sync::atomic::Ordering::Relaxed);
        assert!(again * 5 < all, "{again} of {all}");
        assert!(!first.contains("@example.com") && !second.contains("@example.com"), "{second}");
        assert!(second.contains("e7 link") && second.contains("e157 text"), "ids are kept in what is sent");
    }
}
