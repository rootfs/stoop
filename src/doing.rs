//! What a tool call does, in the few words a glance can take in.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use serde_json::Value;
use stoop_platform::Rect;

/// A place on the screen for the user to look at, and what to say of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Mark {
    pub at: Rect,
    pub label: String,
}

/// Follows what the hands do, for whoever shows it.
pub struct Watch {
    tell: Box<dyn Fn(String) + Send + Sync>,
    mark: Option<Box<dyn Fn(Mark) + Send + Sync>>,
    acting: AtomicBool,
    rest: AtomicBool,
    /// What goes on beside the conversation.
    beside: Mutex<String>,
}

impl std::fmt::Debug for Watch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Watch").field("acting", &self.acting()).finish_non_exhaustive()
    }
}

impl Default for Watch {
    fn default() -> Self {
        Self::telling(|_| {})
    }
}

impl Watch {
    pub fn telling(tell: impl Fn(String) + Send + Sync + 'static) -> Self {
        Self { tell: Box::new(tell), mark: None, acting: AtomicBool::new(false), rest: AtomicBool::new(false), beside: Mutex::default() }
    }
    pub(crate) fn beside(&self, what: String) {
        *self.beside.lock().unwrap_or_else(PoisonError::into_inner) = what;
    }
    /// What helpers are at now. Empty if there are none.
    pub fn at_work(&self) -> String {
        self.beside.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
    /// With `mark` to draw marks on the screen.
    #[must_use]
    pub fn marking(mut self, mark: impl Fn(Mark) + Send + Sync + 'static) -> Self {
        self.mark = Some(Box::new(mark));
        self
    }
    /// Whether marks are drawn at all.
    pub(crate) fn marks(&self) -> bool {
        self.mark.is_some()
    }
    pub(crate) fn mark(&self, m: Mark) {
        if let Some(f) = &self.mark {
            f(m);
        }
    }
    /// The assistant may be using the mouse or keyboard right now.
    pub fn acting(&self) -> bool {
        self.acting.load(Ordering::Relaxed)
    }
    /// The user said they are done for now.
    pub(crate) fn rest(&self) {
        self.rest.store(true, Ordering::Relaxed);
    }
    /// Whether they said so since this was last asked.
    pub fn take_rest(&self) -> bool {
        self.rest.swap(false, Ordering::Relaxed)
    }
    /// Something is read, beside whatever else is done.
    pub(crate) fn reads(&self, what: String) {
        (self.tell)(what);
    }
    pub(crate) fn begin(&self, what: String, acts: bool) -> Acting<'_> {
        (self.tell)(what);
        self.acting.store(acts, Ordering::Relaxed);
        Acting(self)
    }
}

/// While this is held, the hands are busy.
pub(crate) struct Acting<'a>(&'a Watch);

impl Drop for Acting<'_> {
    fn drop(&mut self) {
        self.0.acting.store(false, Ordering::Relaxed);
    }
}

/// Longest name or text quoted.
const QUOTED: usize = 28;

fn short(s: &str) -> String {
    let line = s.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or_default();
    if line.chars().count() <= QUOTED { line.to_owned() } else { format!("{}…", line.chars().take(QUOTED).collect::<String>().trim_end()) }
}

fn site(address: &str) -> String {
    let rest = address.split_once("://").map_or(address, |(_, r)| r);
    let host = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    host.strip_prefix("www.").unwrap_or(host).to_owned()
}

fn key(name: &str) -> String {
    match name.to_lowercase().as_str() {
        "cmd" | "command" => "⌘".into(),
        "shift" => "⇧".into(),
        "alt" | "option" => "⌥".into(),
        "ctrl" | "control" => "⌃".into(),
        "return" | "enter" => "↩".into(),
        "escape" => "esc".into(),
        "tab" => "⇥".into(),
        "delete" | "backspace" => "⌫".into(),
        "up" => "↑".into(),
        "down" => "↓".into(),
        "left" => "←".into(),
        "right" => "→".into(),
        k => k.to_uppercase(),
    }
}

/// `label` gives what is written on the control with an id.
pub fn describe(tool: &str, args: &Value, label: &dyn Fn(&str) -> Option<String>) -> String {
    let text = |k: &str| args[k].as_str().map(str::trim).filter(|s| !s.is_empty());
    let target = || text("target").and_then(label).map(|l| short(&l)).filter(|l| !l.is_empty());
    match tool {
        "look" | "picture" | "more" => "Looking at the screen".into(),
        "open" => text("target").map_or("Opening".into(), |t| format!("Opening {}", if t.contains("://") { site(t) } else { short(t) })),
        "click" => target().map_or("Clicking".into(), |l| format!("Clicking “{l}”")),
        "point" => text("label").map_or("Showing you where".into(), |l| format!("Showing you “{}”", short(l))),
        "rest" => "Going to sleep".into(),
        "voice" => "Changing the voice".into(),
        "helper" => text("name").map_or("Handing it over".into(), |n| format!("Handing over “{}”", short(n))),
        "stop_helper" => "Stopping a helper".into(),
        "drag" => "Dragging".into(),
        "scroll" => "Scrolling".into(),
        "switch" => "Switching windows".into(),
        "answer" => text("button").map_or("Answering a message".into(), |b| format!("Answering “{}”", short(b))),
        "type_text" => text("text").map_or("Typing".into(), |t| format!("Typing “{}”", short(t))),
        "replace_text" => "Editing the text".into(),
        "press" => {
            let keys = args["keys"].as_array().map(|k| k.iter().filter_map(Value::as_str).map(key).collect::<String>());
            keys.filter(|k| !k.is_empty()).map_or("Pressing a key".into(), |k| format!("Pressing {k}"))
        }
        "steps" => match args["steps"].as_array().map(Vec::len) {
            Some(n) if n > 1 => format!("Doing {n} things"),
            _ => "Working".into(),
        },
        "web__read" => text("url").map_or("Reading a page".into(), |u| format!("Reading {}", site(u))),
        "web__images" => "Finding pictures".into(),
        "web__save_image" => "Saving a picture".into(),
        t => match t.strip_prefix("mcp__").and_then(|r| r.split_once("__")) {
            // An app's own tool: "Keynote: add slide".
            Some((app, what)) => {
                let mut c = app.chars();
                let app: String = c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default();
                format!("{app}: {}", what.replace('_', " "))
            }
            None => t.replace('_', " "),
        },
    }
}

/// The same, to be spoken as work begins, in the language of what the user
/// said. `None` where it has no words in that language.
pub fn aloud(tool: &str, args: &Value, said: &str) -> Option<String> {
    // These take no time. A new voice speaks for itself, and what is handed
    // over the brain tells in its own words.
    if matches!(tool, "voice" | "helper" | "stop_helper") {
        return None;
    }
    let han = said.chars().any(|c| matches!(c, '\u{4e00}'..='\u{9fff}'));
    let kana = said.chars().any(|c| matches!(c, '\u{3040}'..='\u{30ff}'));
    if han && !kana {
        let to = args["target"].as_str().filter(|t| !t.contains("://"));
        return Some(match (tool, to) {
            ("look" | "picture" | "more", _) => "我看一下。".into(),
            ("open", Some(app)) => format!("正在打开{app}。"),
            ("type_text" | "replace_text", _) => "我来写。".into(),
            (t, _) if t.starts_with("web__") => "我查一下。".into(),
            _ => "好的。".into(),
        });
    }
    said.is_ascii().then(|| match tool {
        "look" | "picture" | "more" => "Let me look.".into(),
        "point" => "Here.".into(),
        "steps" | "click" | "press" | "drag" | "scroll" | "switch" | "answer" => "On it.".into(),
        "type_text" | "replace_text" => "Writing it now.".into(),
        t => format!("{}.", describe(t, args, &|_| None)),
    })
}

/// What is said when the work has gone on for long without a word.
pub fn still(said: &str) -> Option<&'static str> {
    let han = said.chars().any(|c| matches!(c, '\u{4e00}'..='\u{9fff}'));
    let kana = said.chars().any(|c| matches!(c, '\u{3040}'..='\u{30ff}'));
    if han && !kana { Some("还在弄，马上。") } else { said.is_ascii().then_some("Still on it.") }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_call_is_told_in_a_few_words() {
        let label = |id: &str| (id == "e5").then(|| "Save".to_owned());
        let d = |tool: &str, args: Value| describe(tool, &args, &label);
        assert_eq!(d("click", json!({ "target": "e5" })), "Clicking “Save”");
        assert_eq!(d("click", json!({ "target": "e9" })), "Clicking");
        assert_eq!(d("open", json!({ "target": "https://www.example.com/a?b" })), "Opening example.com");
        assert_eq!(d("press", json!({ "keys": ["cmd", "shift", "s"] })), "Pressing ⌘⇧S");
        assert_eq!(d("mcp__keynote__add_slide", json!({})), "Keynote: add slide");
        assert_eq!(d("type_text", json!({ "text": "\nDear Mr. Ortiz, the kitchen tap has been leaking" })), "Typing “Dear Mr. Ortiz, the kitchen…”");
        assert_eq!(d("steps", json!({ "steps": [{}, {}] })), "Doing 2 things");
        let a = |tool: &str, args: Value, said: &str| aloud(tool, &args, said);
        assert_eq!([a("voice", json!({ "manner": "slow" }), "Speak slowly."), a("voice", json!({}), "说慢一点")], [None, None]);
        assert_eq!(a("open", json!({ "target": "Calculator" }), "open it").as_deref(), Some("Opening Calculator."));
        assert_eq!(a("web__read", json!({ "url": "https://en.wikipedia.org/wiki/Moon" }), "how big?").as_deref(), Some("Reading en.wikipedia.org."));
        assert_eq!(a("open", json!({ "target": "Safari" }), "打开 Safari").as_deref(), Some("正在打开Safari。"));
        assert_eq!(a("click", json!({}), "ouvre l’élément"), None, "better nothing than the wrong language");
    }
}
