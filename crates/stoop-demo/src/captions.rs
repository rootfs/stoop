//! Caption track for the recording: who speaks, interruptions, the task
//! being worked on and confirmations, written as SRT.

use std::fmt::Write as _;
use std::time::Duration;

use crate::tap::Speaker;

const LINE: usize = 42;
const LINES: usize = 2;
const MARKER: Duration = Duration::from_millis(2500);

#[derive(Debug, Clone, PartialEq)]
pub struct Cue {
    pub start: Duration,
    pub end: Duration,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CaptionEvent {
    /// Speech from `start` to `end` (relative to the recording start).
    Said { speaker: Speaker, start: Duration, end: Duration, text: String },
    Interruption { at: Duration, by: Speaker },
    Task { at: Duration, text: String },
    Confirmation { at: Duration, text: String },
    Note { at: Duration, text: String },
}

#[derive(Debug, Clone)]
pub struct CaptionTrack {
    pub persona_label: String,
    pub assistant_label: String,
    cues: Vec<Cue>,
}

impl Default for CaptionTrack {
    fn default() -> Self {
        Self { persona_label: "Creator".into(), assistant_label: "Stoop".into(), cues: Vec::new() }
    }
}

impl CaptionTrack {
    fn label(&self, s: Speaker) -> &str {
        match s {
            Speaker::Persona => &self.persona_label,
            Speaker::Assistant => &self.assistant_label,
        }
    }

    pub fn add(&mut self, e: &CaptionEvent) {
        match e {
            CaptionEvent::Said { speaker, start, end, text } => {
                let text = format!("{}: {}", self.label(*speaker), text.trim());
                self.split_into(*start, (*end).max(*start + Duration::from_millis(500)), &text);
            }
            CaptionEvent::Interruption { at, by } => {
                let t = format!("[{} interrupts]", self.label(*by));
                self.marker(*at, t);
            }
            CaptionEvent::Task { at, text } => self.marker(*at, format!("Task: {}", text.trim())),
            CaptionEvent::Confirmation { at, text } => self.marker(*at, format!("Confirm: {}", text.trim())),
            CaptionEvent::Note { at, text } => self.marker(*at, text.trim().to_owned()),
        }
    }

    fn marker(&mut self, at: Duration, text: String) {
        self.cues.push(Cue { start: at, end: at + MARKER, text: wrap(&text).join("\n") });
    }

    /// Long speech becomes consecutive cues of at most two lines, each shown
    /// for a share of the time proportional to its length.
    fn split_into(&mut self, start: Duration, end: Duration, text: &str) {
        let lines = wrap(text);
        let groups: Vec<String> = lines.chunks(LINES).map(|c| c.join("\n")).collect();
        let total: usize = groups.iter().map(|g| g.chars().count()).sum::<usize>().max(1);
        let span = end.saturating_sub(start);
        let mut t = start;
        let mut acc = 0usize;
        for (i, g) in groups.iter().enumerate() {
            acc += g.chars().count();
            let next = if i + 1 == groups.len() { end } else { start + span.mul_f64(acc as f64 / total as f64) };
            self.cues.push(Cue { start: t, end: next, text: g.clone() });
            t = next;
        }
    }

    pub fn cues(&self) -> Vec<Cue> {
        let mut c = self.cues.clone();
        c.sort_by_key(|c| c.start);
        c
    }

    pub fn to_srt(&self) -> String {
        let mut out = String::new();
        for (i, c) in self.cues().iter().enumerate() {
            let _ = write!(out, "{}\n{} --> {}\n{}\n\n", i + 1, srt_time(c.start), srt_time(c.end), c.text);
        }
        out
    }
}

/// Greedy word wrap at [`LINE`] characters (long words are kept whole).
fn wrap(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    for w in text.split_whitespace() {
        if !cur.is_empty() && cur.chars().count() + 1 + w.chars().count() > LINE {
            lines.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(w);
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

pub fn srt_time(d: Duration) -> String {
    let ms = d.as_millis();
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, (ms / 60_000) % 60, (ms / 1000) % 60, ms % 1000)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    #[test]
    fn srt_times_are_zero_padded() {
        assert_eq!(srt_time(Duration::ZERO), "00:00:00,000");
        assert_eq!(srt_time(s(3_723_045)), "01:02:03,045");
    }

    #[test]
    fn speech_markers_and_order() {
        let mut t = CaptionTrack::default();
        t.add(&CaptionEvent::Said { speaker: Speaker::Assistant, start: s(4000), end: s(5000), text: " On it. ".into() });
        t.add(&CaptionEvent::Interruption { at: s(4500), by: Speaker::Persona });
        t.add(&CaptionEvent::Task { at: s(1000), text: "research the waggle dance".into() });
        // Zero-length speech still shows for half a second.
        t.add(&CaptionEvent::Said { speaker: Speaker::Persona, start: s(6000), end: s(6000), text: "Stop.".into() });
        assert_eq!(
            t.to_srt(),
            "1\n00:00:01,000 --> 00:00:03,500\nTask: research the waggle dance\n\n\
             2\n00:00:04,000 --> 00:00:05,000\nStoop: On it.\n\n\
             3\n00:00:04,500 --> 00:00:07,000\n[Creator interrupts]\n\n\
             4\n00:00:06,000 --> 00:00:06,500\nCreator: Stop.\n\n"
        );
    }

    #[test]
    fn long_speech_is_split_into_two_line_cues_covering_the_span() {
        let mut t = CaptionTrack::default();
        let text = "The waggle dance tells nestmates the direction and distance of food. The angle to vertical \
                    matches the angle to the sun, and the waggle run length encodes distance.";
        t.add(&CaptionEvent::Said { speaker: Speaker::Assistant, start: s(10_000), end: s(20_000), text: text.into() });
        let cues = t.cues();
        assert!(cues.len() >= 2);
        assert_eq!(cues[0].start, s(10_000));
        assert_eq!(cues.last().map(|c| c.end), Some(s(20_000)));
        for w in cues.windows(2) {
            assert_eq!(w[0].end, w[1].start);
            assert!(w[0].end > w[0].start);
        }
        for c in &cues {
            let lines: Vec<&str> = c.text.lines().collect();
            assert!(lines.len() <= 2);
            assert!(lines.iter().all(|l| l.chars().count() <= 42), "{lines:?}");
        }
        let joined: Vec<String> = cues.iter().map(|c| c.text.replace('\n', " ")).collect();
        assert_eq!(joined.join(" "), format!("Stoop: {}", text.split_whitespace().collect::<Vec<_>>().join(" ")));
    }
}
