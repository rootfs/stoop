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
use stoop_core::safety::{Picture, PiiDetector, PiiKind, PiiSpan};
use stoop_platform::{AppInfo, Element, Frame, Point, Rect};

/// How sure the detector has to be.
const THRESHOLD: f32 = 0.6;
/// The detector reads this much at a time, in bytes. The more it is given, the
/// more it misses: of what was planted in full screens 41 % with 1500, and
/// 16 % with this, for a quarter more time.
const PIECE: usize = 180;
/// A line is read whole up to this length.
const LINE: usize = 1500;
/// Lines whose result is kept.
const CHECKED: usize = 20_000;
/// Lines before and after a new one that are read with it: what a number is
/// may be written beside it.
const BESIDE: usize = 2;
/// Shorter "secrets" and "numbers" are ids and counts.
const MIN_CHARS: usize = 5;
/// A line this close to the edge of a part of the screen, in points, may go on
/// beyond it.
const EDGE: f64 = 3.0;
/// How much of such a line may be a part of something longer.
const CUT_OFF: f64 = 120.0;
/// Around the place an action lands on, in points.
const RING: f64 = 22.0;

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
    /// What was found in lines checked before. From one step to the next most
    /// of a screen is the same.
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
        let written = written(text);
        let lines: Vec<&str> = written.split_inclusive('\n').collect();
        let mut found = Vec::new();
        let new: Vec<bool> = {
            let checked = self.checked.lock().unwrap_or_else(PoisonError::into_inner);
            let mut is_new = |line: &str| match checked.get(line) {
                Some(spans) => {
                    found.extend(spans.iter().cloned());
                    false
                }
                None => !line.is_empty(),
            };
            lines.iter().map(|l| is_new(l.trim())).collect()
        };
        for part in around(&new, BESIDE) {
            let mut spans = Vec::new();
            for piece in pieces(&lines[part.clone()].concat(), PIECE, LINE) {
                spans.extend(self.pii.detect(piece.trim()).await.map_err(|e| e.0)?);
            }
            let mut checked = self.checked.lock().unwrap_or_else(PoisonError::into_inner);
            if checked.len() >= CHECKED {
                checked.clear();
            }
            for line in lines[part].iter().map(|l| l.trim()).filter(|l| !l.is_empty()) {
                let known = checked.entry(line.to_owned()).or_default();
                // One that goes over several lines is on each of them.
                let here = spans.iter().filter(|s| s.text.lines().any(|t| !t.trim().is_empty() && line.contains(t.trim())));
                for s in here {
                    if !known.contains(s) {
                        known.push(s.clone());
                    }
                }
            }
            found.extend(spans);
        }
        found.retain(|s| {
            s.score >= THRESHOLD
                && stand_in(s.kind).is_some()
                && s.text.chars().filter(|c| c.is_alphanumeric()).count() >= MIN_CHARS
                // A stand-in from before is no news.
                && !s.text.contains("[email-") && !s.text.contains("[account-")
                && !(matches!(s.kind, PiiKind::AccountNumber | PiiKind::Phone | PiiKind::Address) && is_amount(text, &s.text))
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
        let start = std::time::Instant::now();
        let found = self.find(text).await?;
        tracing::debug!(ms = start.elapsed().as_millis(), bytes = text.len(), "checked for personal data");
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
        let found = self.find(&tree.elements.iter().map(as_outlined).collect::<Vec<_>>().join("\n")).await?;
        let known: Vec<String> = {
            let vault = self.vault.lock().unwrap_or_else(PoisonError::into_inner);
            found.iter().map(|s| s.text.trim().to_owned()).chain(vault.iter().map(|(_, r)| r.clone())).collect()
        };
        let hide = tree.elements.iter().zip(&said).filter(|(e, s)| e.secure || known.iter().any(|k| s.contains(k.as_str())));
        let boxes: Vec<_> = hide.map(|(e, _)| e.frame).collect();
        if boxes.is_empty() {
            return Ok((frame.encoded.to_vec(), frame.mime));
        }
        paint(frame, &boxes, None, None).map(|p| (p, "image/jpeg"))
    }

    /// The same for all there is on the screen, whose text was read off the
    /// picture. It is sent as large as the one of `obs`, so that places in
    /// both are the same.
    pub async fn whole(&self, all: &WholeScreen, obs: &Observation) -> Result<(Vec<u8>, &'static str), String> {
        let elements = obs.tree.as_ref().map(|t| t.elements.as_slice()).unwrap_or_default();
        self.painted(all, elements, obs.frame.as_ref().map(|f| (f.width, f.height))).await
    }

    /// A picture the user gave as it may be sent, `size` large, and what is
    /// written in it with stand-ins. It is always made anew, so that nothing
    /// goes with it that cannot be seen.
    pub async fn given(&self, all: &WholeScreen, size: (u32, u32)) -> Result<(Vec<u8>, String), String> {
        let written = all.lines.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join("\n");
        let written = self.conceal(&written).await?;
        Ok((self.painted(all, &[], Some(size)).await?.0, written))
    }

    /// The part of the screen around `at` as it may be sent, with a ring there.
    pub async fn spot(&self, p: &Picture, at: Point) -> Result<Vec<u8>, String> {
        let mut boxes = self.personal(&p.lines, &p.elements).await?;
        // What is cut off cannot be told for what it is.
        let all = p.frame.bounds();
        let (right, bottom) = (all.x + all.w, all.y + all.h);
        for (_, r) in &p.lines {
            if r.y <= all.y + EDGE || r.y + r.h >= bottom - EDGE {
                boxes.push(*r);
            }
            if r.x <= all.x + EDGE {
                boxes.push(Rect { w: r.w.min(CUT_OFF), ..*r });
            }
            if r.x + r.w >= right - EDGE {
                let w = r.w.min(CUT_OFF);
                boxes.push(Rect { x: r.x + r.w - w, w, ..*r });
            }
        }
        paint(&p.frame, &boxes, None, Some(at))
    }

    async fn painted(&self, all: &WholeScreen, elements: &[Element], size: Option<(u32, u32)>) -> Result<(Vec<u8>, &'static str), String> {
        let boxes = self.personal(&all.lines, elements).await?;
        paint(&all.frame, &boxes, size, None).map(|p| (p, "image/jpeg"))
    }

    /// Where personal data is, among `lines` read off a picture and `elements`
    /// that the app described.
    async fn personal(&self, lines: &[(String, Rect)], elements: &[Element]) -> Result<Vec<Rect>, String> {
        let written = lines.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join("\n");
        let said: Vec<String> = elements.iter().map(|e| format!("{} {}", e.label, e.value.as_deref().unwrap_or_default())).collect();
        let mut found = self.find(&written).await?;
        found.extend(self.find(&elements.iter().map(as_outlined).collect::<Vec<_>>().join("\n")).await?);
        let known: Vec<String> = {
            let vault = self.vault.lock().unwrap_or_else(PoisonError::into_inner);
            found.iter().map(|s| s.text.trim().to_owned()).chain(vault.iter().map(|(_, r)| r.clone())).collect()
        };
        let mut boxes = Vec::new();
        for real in &known {
            for (from, _) in written.match_indices(real.as_str()) {
                boxes.extend(lines_at(lines, from, from + real.len()));
            }
        }
        // What is in front is known better from what it says than by reading.
        boxes.extend(elements.iter().zip(&said).filter(|(e, s)| e.secure || known.iter().any(|k| s.contains(k.as_str()))).map(|(e, _)| e.frame));
        Ok(boxes)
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

/// The picture with `boxes` black, made `size` if one is given, and a ring
/// around `mark`, wide enough not to cover what is there.
fn paint(frame: &Frame, boxes: &[Rect], size: Option<(u32, u32)>, mark: Option<Point>) -> Result<Vec<u8>, String> {
    let mut img = image::load_from_memory(&frame.encoded).map_err(|e| format!("the picture is damaged: {e}"))?.to_rgb8();
    let (w, h) = img.dimensions();
    let clamp = |v: f64, max: u32| v.clamp(0.0, f64::from(max)) as u32;
    for b in boxes {
        let (x, y) = frame.to_pixel(Point { x: b.x, y: b.y });
        let (x1, y1) = (clamp(x + b.w * frame.scale + 1.0, w), clamp(y + b.h * frame.scale + 1.0, h));
        for py in clamp(y - 1.0, h)..y1 {
            for px in clamp(x - 1.0, w)..x1 {
                img.put_pixel(px, py, image::Rgb([40, 40, 40]));
            }
        }
    }
    if let Some(at) = mark {
        let (cx, cy) = frame.to_pixel(at);
        let (r, line) = (RING * frame.scale, 1.5 * frame.scale.max(1.0));
        for y in clamp(cy - r - line, h)..clamp(cy + r + line + 1.0, h) {
            for x in clamp(cx - r - line, w)..clamp(cx + r + line + 1.0, w) {
                if ((f64::from(x) - cx).hypot(f64::from(y) - cy) - r).abs() <= line {
                    img.put_pixel(x, y, image::Rgb([230, 0, 0]));
                }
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

/// What is written in an outline: of its elements the words, and not their
/// ids, kinds and places. Those are most of it, and no one's data. What only
/// begins like an element is kept.
fn written(text: &str) -> String {
    let id = |w: &str| w.len() > 1 && w.starts_with('e') && w[1..].bytes().all(|b| b.is_ascii_digit());
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        match line.trim_start().split_once(' ') {
            Some((first, rest)) if id(first) => {
                out.push_str(words_of_element(rest).unwrap_or(rest));
                if !out.ends_with('\n') {
                    out.push('\n');
                }
            }
            _ => out.push_str(line),
        }
    }
    out
}

/// Of `role "label" = "value" [state] @ x,y,w,h` what is in quotes. None if it
/// is anything else.
fn words_of_element(rest: &str) -> Option<&str> {
    let (role, more) = rest.trim_end().split_once(' ')?;
    if role.is_empty() || !role.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') {
        return None;
    }
    let (words, state) = match (more.starts_with('"') || more.starts_with("= \""), more.rfind('"')) {
        (true, Some(to)) => more.split_at(to + 1),
        _ => ("", more),
    };
    let (marks, place) = state.split_once('@').map_or((state, None), |(m, p)| (m, Some(p)));
    let marks = ["[password field]", "[disabled]", "[focused]"].iter().fold(marks.to_owned(), |m, known| m.replacen(known, "", 1));
    let number = |n: &str| !n.is_empty() && n.trim_start_matches('-').bytes().all(|b| b.is_ascii_digit());
    let plain = marks.trim().is_empty() && place.is_none_or(|p| p.trim().split(',').count() == 4 && p.trim().split(',').all(number));
    plain.then_some(words)
}

/// Whether `found` is, wherever it is in `text`, an amount or a part of one: a
/// number with one decimal point. No account, phone or address is such a number.
fn is_amount(text: &str, found: &str) -> bool {
    // A sign, a quote or a bracket may have been taken for a part of it.
    let found = found.trim_matches(|c: char| !c.is_ascii_digit());
    if found.is_empty() {
        return false;
    }
    let of_number = |c: char| c.is_ascii_digit() || matches!(c, '.' | ',');
    let mut any = false;
    for (at, _) in text.match_indices(found) {
        any = true;
        let from = text[..at].rfind(|c| !of_number(c)).map_or(0, |i| i + text[i..].chars().next().map_or(1, char::len_utf8));
        let end = at + found.len();
        let to = text[end..].find(|c| !of_number(c)).map_or(text.len(), |i| end + i);
        let number = text[from..to].trim_matches(|c| matches!(c, '.' | ','));
        let Some((whole, part)) = number.split_once('.') else { return false };
        let digits = |t: &str| t.bytes().all(|b| b.is_ascii_digit());
        if part.is_empty() || !digits(part) || !whole.split(',').all(digits) || whole.contains(',') && whole.split(',').skip(1).any(|g| g.len() != 3) {
            return false;
        }
    }
    any
}

/// The stretches of lines that hold the new ones, each with those `beside` it.
fn around(new: &[bool], beside: usize) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    for (i, _) in new.iter().enumerate().filter(|(_, n)| **n) {
        let (from, to) = (i.saturating_sub(beside), (i + beside + 1).min(new.len()));
        match out.last_mut() {
            Some(last) if from <= last.end => last.end = to,
            _ => out.push(from..to),
        }
    }
    out
}

/// `text` in parts of at most `size` bytes, or of one line if that is longer.
/// Only a line longer than `longest` is cut.
fn pieces(text: &str, size: usize, longest: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut from, mut at) = (0, 0);
    for line in text.split_inclusive('\n') {
        if at > from && at - from + line.len() > size {
            out.push(&text[from..at]);
            from = at;
        }
        at += line.len();
        // A line longer than a part.
        while at - from > longest {
            let mut end = from + longest;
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

/// What an outline says of an element, to be checked as it is there: what was
/// checked once is not checked again for the picture.
fn as_outlined(e: &stoop_platform::Element) -> String {
    let part = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
    match (part(&e.label), part(e.value.as_deref().unwrap_or_default())) {
        (l, v) if v.is_empty() => format!("\"{l}\""),
        (l, v) if l.is_empty() => format!("= \"{v}\""),
        (l, v) => format!("\"{l}\" = \"{v}\""),
    }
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
    async fn a_given_picture_leaves_with_personal_data_painted_over_and_told_as_stand_ins() {
        let lines = vec![("Weather".into(), Rect { x: 40.0, y: 25.0, w: 10.0, h: 5.0 }), ("write to kim@example.com".into(), Rect { x: 15.0, y: 35.0, w: 10.0, h: 5.0 })];
        let all = WholeScreen { frame: picture(), lines };
        let b = boundary(false);
        let (sent, written) = b.given(&all, (50, 25)).await.expect("checked");
        let img = image::load_from_memory_with_format(&sent, image::ImageFormat::Jpeg).expect("a jpeg").to_rgb8();
        assert_eq!((img.dimensions(), written.as_str()), ((50, 25), "Weather\nwrite to [email-1]"));
        assert!(img.get_pixel(10, 17).0[0] < 90 && img.get_pixel(35, 7).0[0] > 200);
        assert_eq!(b.reveal(&written), "Weather\nwrite to kim@example.com");
        assert!(boundary(true).given(&all, (50, 25)).await.is_err(), "nothing is sent unchecked");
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

    #[tokio::test]
    async fn the_place_a_click_lands_on_leaves_with_a_ring_and_without_personal_data() {
        let white = image::RgbImage::from_pixel(400, 200, image::Rgb([255; 3]));
        let mut png = std::io::Cursor::new(Vec::new());
        white.write_to(&mut png, image::ImageFormat::Png).expect("a png");
        let frame = Frame { encoded: png.into_inner().into(), mime: "image/png", width: 400, height: 200, origin: Point { x: 1000.0, y: 500.0 }, scale: 1.0 };
        let at = |x: f64, y: f64, w: f64| Rect { x: 1000.0 + x, y: 500.0 + y, w, h: 10.0 };
        let lines = vec![("Delete".into(), at(180.0, 95.0, 40.0)), ("write to kim@example.com".into(), at(30.0, 40.0, 60.0)), ("account 4417 12".into(), at(100.0, 150.0, 300.0))];
        let p = Picture { frame, lines, elements: vec![] };
        let place = Point { x: 1200.0, y: 600.0 };
        let sent = boundary(false).spot(&p, place).await.expect("checked");
        let img = image::load_from_memory_with_format(&sent, image::ImageFormat::Jpeg).expect("a jpeg").to_rgb8();
        let (dark, red) = (|x, y| img.get_pixel(x, y).0[0] < 90, |x, y| { let p = img.get_pixel(x, y).0; p[0] > 150 && p[1] < 110 });
        assert!(dark(60, 45), "over the address");
        assert!(dark(390, 155) && !dark(150, 155), "over the end that is cut off, not over all of the line");
        assert!(red(222, 100) && red(200, 78), "a ring around the place");
        assert!(!dark(200, 100) && !red(200, 100), "and nothing on it");
        assert!(boundary(true).spot(&p, place).await.is_err(), "nothing is sent unchecked");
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
        let p = pieces(&t, 180, 1500);
        assert!(p.len() > 4 && p.iter().all(|x| x.len() <= 180 && x.ends_with('\n')));
        assert_eq!(p.concat(), t);
        assert_eq!(pieces(&"é".repeat(2000), 180, 1500).concat().chars().count(), 2000);
        let long = format!("short\n{}\nshort\n", "word ".repeat(100));
        assert_eq!(pieces(&long, 180, 1500).len(), 3, "a line is not cut in the middle of a number");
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

    /// Notes what it is given to read.
    struct Reads(Mutex<Vec<String>>);

    #[async_trait]
    impl PiiDetector for Reads {
        async fn detect(&self, text: &str) -> GuardResult<Vec<PiiSpan>> {
            self.0.lock().expect("lock").push(text.into());
            Looks { fails: false }.detect(text).await
        }
    }

    #[tokio::test]
    async fn only_new_lines_are_read_and_those_beside_them() {
        let reads = Arc::new(Reads(Mutex::default()));
        let b = Boundary::new(reads.clone(), &[]);
        let page = |changed: &str| (0..60).map(|i| if i == 30 { format!("e{i} text \"{changed}\"\n") } else { format!("e{i} text \"line {i}\"\n") }).collect::<String>();
        b.conceal(&page("bob@example.com")).await.expect("checked");
        reads.0.lock().expect("lock").clear();
        let sent = b.conceal(&page("ann@example.com")).await.expect("checked");
        assert!(!sent.contains("ann@"), "{sent}");
        assert_eq!(*reads.0.lock().expect("lock"), ["\"line 28\"\n\"line 29\"\n\"ann@example.com\"\n\"line 31\"\n\"line 32\""]);

        // In another conversation it is still known what was found, and the picture needs no new check.
        let kept = Boundary { vault: Mutex::default(), ..b };
        assert!(!kept.conceal(&page("ann@example.com")).await.expect("checked").contains("ann@"));
        let at = Rect { x: 0.0, y: 0.0, w: 5.0, h: 5.0 };
        let mut obs = screen("Notes", None, vec![text(1, "line 3", at), text(2, "ann@example.com", at)]);
        obs.frame = Some(picture());
        assert_ne!(kept.picture(&obs).await.expect("checked").0, picture().encoded.to_vec(), "painted over");
        assert_eq!(reads.0.lock().expect("lock").len(), 1);
    }

    #[test]
    fn of_an_outline_only_the_words_are_checked() {
        let outline = "App: Mail\ne12 button @ 4,23,12,12\ne13 text_field \"To\" = \"ann@example.com\" [focused] @ 100,200,30,40\nplain words\n";
        assert_eq!(written(outline), "App: Mail\n\"To\" = \"ann@example.com\"\nplain words\n");
        // Of a page that is read, or a file.
        for other in ["e5 ann@example.com\n", "e5 mail ann@example.com \"at work\"\n", "e5 text \"Ann\" lives at 12 Elm Street\n", "e5 call 4,2,5,ann\n", "e5 call 425,455,13,13\n"] {
            assert!(written(other).contains(&other[3..]), "{other} -> {}", written(other));
        }
    }

    #[test]
    fn an_amount_is_not_an_account() {
        for (text, found) in [("0.101490720694521", "101490720694521"), ("= \"10.1490720694521%\"", "10.1490720694521"), ("$1,234,567.89 in all", "1,234,567.89"), ("合计12345.67元", "12345.67"), ("= \"-6.29830382720884\"", "\"-6.29830382720884"), ("(1,234.57)", "1,234.57)\"")] {
            assert!(is_amount(text, found), "{text}");
        }
        for (text, found) in [
            ("4111111111111111", "4111111111111111"),
            ("call 425.455.1313", "425.455.1313"),
            ("425-455-1313", "425-455-1313"),
            ("IBAN DE89 3704", "3704"),
            ("0.5 and account 12345678, also 0.12345678", "12345678"),
            ("12,34.5", "12,34.5"),
            ("12.5 Elm Street, Reno 89501", "12.5 Elm Street, Reno 89501"),
            ("Elm Street", "Elm Street"),
        ] {
            assert!(!is_amount(text, found), "{text}");
        }
    }
}
