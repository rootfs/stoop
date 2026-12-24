//! Waking by voice. While it dozes, what is said near the computer is written
//! down on the computer, looked through for the wake phrase, and forgotten.

use std::sync::atomic::{AtomicBool, Ordering};

/// Whether the assistant dozes, and what wakes it.
#[derive(Debug)]
pub struct Doze {
    phrase: String,
    on: AtomicBool,
}

impl Doze {
    pub fn new(phrase: impl Into<String>, on: bool) -> Self {
        Self { phrase: phrase.into(), on: AtomicBool::new(on) }
    }
    pub fn phrase(&self) -> &str {
        &self.phrase
    }
    pub fn dozing(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }
    pub fn set(&self, on: bool) {
        self.on.store(on, Ordering::Relaxed);
    }
    /// What was said after the phrase; `None` if it was not said.
    pub fn called(&self, said: &str) -> Option<String> {
        after(&self.phrase, said)
    }
    /// The same for someone who is still talking. Their last word may be
    /// half said, and a recogniser that knows the phrase makes "Hey, sto…"
    /// into it, so the phrase counts once another word has followed.
    pub fn called_so_far(&self, said: &str) -> Option<String> {
        self.called(said).filter(|rest| rest.contains(char::is_alphanumeric))
    }
}

/// Words people begin a call with, and recognisers take for one another.
const GREETINGS: [&str; 5] = ["hey", "hi", "hay", "ok", "okay"];

fn plain(word: &str) -> String {
    word.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

/// The consonants of a word, and whether a run of vowels in it is long.
fn sound(w: &str) -> (String, bool) {
    let vowel = |c: char| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
    let mut long = false;
    let mut last = false;
    for c in w.chars() {
        long |= last && vowel(c);
        last = vowel(c);
    }
    (w.chars().filter(|&c| !vowel(c)).collect(), long)
}

/// Whether a recogniser may have written `said` for `meant`: "stoup" for
/// "stoop", but not "stop".
fn alike(meant: &str, said: &str) -> bool {
    if meant == said || (GREETINGS.contains(&meant) && GREETINGS.contains(&said)) {
        return true;
    }
    let same_start = meant.chars().next() == said.chars().next();
    same_start && meant.is_ascii() && meant.chars().count().abs_diff(said.chars().count()) <= 1 && {
        let (a, b) = (sound(meant), sound(said));
        a.0.len() >= 2 && a == b && a.1
    }
}

/// What was said after `name`, if someone called it by that.
pub fn named(name: &str, said: &str) -> Option<String> {
    after(name, said)
}

fn after(phrase: &str, said: &str) -> Option<String> {
    let want: Vec<String> = phrase.split_whitespace().map(plain).filter(|w| !w.is_empty()).collect();
    if want.is_empty() {
        return None;
    }
    // Where each word of what was said ends.
    let mut words: Vec<(String, usize)> = Vec::new();
    let mut from = 0;
    for w in said.split_inclusive(char::is_whitespace) {
        from += w.len();
        let p = plain(w);
        if !p.is_empty() {
            words.push((p, from));
        }
    }
    // The last time it was said: "Hey Stoop… hey Stoop, what time is it?"
    let at = (0..words.len().checked_sub(want.len() - 1)?).rev().find(|&i| want.iter().zip(&words[i..]).all(|(a, (b, _))| alike(a, b)))?;
    let end = words[at + want.len() - 1].1;
    Some(said[end..].trim_start_matches(|c: char| c.is_whitespace() || c.is_ascii_punctuation() || c == '，' || c == '。').to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_wakes_to_its_name_and_takes_what_follows() {
        let d = Doze::new("Hey Stoop", true);
        for (said, rest) in [
            ("Hey Stoop.", ""),
            ("Hey, Stoop.", ""),
            ("Hey Stoop, what time is it?", "what time is it?"),
            ("So I told him. Hey, Stoop. Open my calendar.", "Open my calendar."),
            ("Hi stoup, play some music", "play some music"),
            ("Hey Stoop, hey Stoop, are you there?", "are you there?"),
        ] {
            assert_eq!(d.called(said).as_deref(), Some(rest), "{said}");
        }
    }

    #[test]
    fn a_word_that_may_be_half_said_does_not_wake_it() {
        let d = Doze::new("Hey Stoop", true);
        for said in ["Hey Stoop.", "Hey, Stoop", "So I told him. Hey Stoop…"] {
            assert_eq!(d.called_so_far(said), None, "{said}");
            assert!(d.called(said).is_some(), "it is the phrase once they are done: {said}");
        }
        assert_eq!(d.called_so_far("Hey Stoop, what").as_deref(), Some("what"));
    }

    #[test]
    fn it_sleeps_through_everything_else() {
        let d = Doze::new("Hey Stoop", true);
        for said in ["Hey! Stop that!", "Hey, stop.", "Hey Steve, how are you?", "We sat on the stoop all evening.", "A stoop.", "Hey", "", "hey you, stoop down"] {
            assert_eq!(d.called(said), None, "{said}");
        }
        assert_eq!(Doze::new("", true).called("anything"), None);
        assert_eq!(Doze::new("Computer", true).called("Computer, lights").as_deref(), Some("lights"));
    }
}
