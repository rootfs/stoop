//! Streaming text-to-speech helpers: sentence segmentation and per-script
//! voice routing (design §5.3).
//!
//! Replies stream in as text deltas. [`SentenceSplitter`] releases each
//! sentence as soon as it is complete, so synthesis of the first sentence
//! starts while the rest is still being written. [`VoiceRouter`] picks the
//! voice from the dominant script of the first sentence that has letters and
//! keeps it for the reply, so one reply never switches speaker mid-way.

use unicode_script::{Script as UScript, UnicodeScript};
use unicode_segmentation::UnicodeSegmentation;
use stoop_core::model::Voice;

/// Writing systems that select different voices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Script {
    Latin,
    /// Chinese (Han without kana).
    Han,
    /// Japanese: kana, usually mixed with Han.
    Kana,
    /// Korean.
    Hangul,
}

/// The script most of `text` is written in, or `None` if it has no letters
/// of these scripts. Latin counts by word and the others by character, which
/// roughly weighs them by syllables. Japanese is recognised by its kana even
/// where Han characters outnumber them.
pub fn dominant_script(text: &str) -> Option<Script> {
    let (mut latin, mut han, mut kana, mut hangul) = (0usize, 0usize, 0usize, 0usize);
    let mut in_latin_word = false;
    for c in text.chars() {
        let script = c.script();
        let is_latin = script == UScript::Latin && c.is_alphabetic();
        if is_latin && !in_latin_word {
            latin += 1;
        }
        in_latin_word = is_latin || (in_latin_word && (c == '\'' || c == '’' || c == '-'));
        match script {
            UScript::Han => han += 1,
            UScript::Hiragana | UScript::Katakana => kana += 1,
            UScript::Hangul => hangul += 1,
            _ => {}
        }
    }
    // The prolonged sound mark and kana punctuation are Common, not Kana;
    // they never decide on their own.
    let japanese = kana > 0 && kana * 10 >= han + kana;
    let (cjk_script, cjk) = if japanese {
        (Script::Kana, han + kana)
    } else {
        (Script::Han, han)
    };
    [
        (Script::Latin, latin),
        (cjk_script, cjk),
        (Script::Hangul, hangul),
    ]
    .into_iter()
    .filter(|&(_, n)| n > 0)
    .max_by_key(|&(_, n)| n)
    .map(|(s, _)| s)
}

/// Voices per script, with a default for text without letters.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceRouter {
    pub default: Voice,
    pub latin: Option<Voice>,
    pub han: Option<Voice>,
    pub kana: Option<Voice>,
    pub hangul: Option<Voice>,
    current: Option<Voice>,
}

impl VoiceRouter {
    pub fn new(default: Voice) -> Self {
        Self {
            default,
            latin: None,
            han: None,
            kana: None,
            hangul: None,
            current: None,
        }
    }

    #[must_use]
    pub fn with(mut self, script: Script, voice: Voice) -> Self {
        *self.slot(script) = Some(voice);
        self
    }

    fn slot(&mut self, script: Script) -> &mut Option<Voice> {
        match script {
            Script::Latin => &mut self.latin,
            Script::Han => &mut self.han,
            Script::Kana => &mut self.kana,
            Script::Hangul => &mut self.hangul,
        }
    }

    /// The voice for `script`.
    pub fn voice_for(&self, script: Option<Script>) -> &Voice {
        let v = match script {
            Some(Script::Latin) => &self.latin,
            Some(Script::Han) => &self.han,
            Some(Script::Kana) => &self.kana,
            Some(Script::Hangul) => &self.hangul,
            None => &None,
        };
        v.as_ref().unwrap_or(&self.default)
    }

    /// Forgets the voice of the previous reply.
    pub fn begin_reply(&mut self) {
        self.current = None;
    }

    /// The voice for the next sentence of the current reply: decided by the
    /// first sentence with letters, then kept.
    pub fn route(&mut self, sentence: &str) -> Voice {
        if let Some(v) = &self.current {
            return v.clone();
        }
        match dominant_script(sentence) {
            Some(script) => {
                let v = self.voice_for(Some(script)).clone();
                self.current = Some(v.clone());
                v
            }
            None => self.default.clone(),
        }
    }
}

/// Splits streamed text into sentences for synthesis.
#[derive(Debug, Clone)]
pub struct SentenceSplitter {
    buf: String,
    /// A sentence longer than this is split at the last space or comma so
    /// synthesis never waits for a run-on sentence.
    pub max_chars: usize,
}

impl Default for SentenceSplitter {
    fn default() -> Self {
        Self {
            buf: String::new(),
            max_chars: 220,
        }
    }
}

impl SentenceSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds text and returns the sentences it completed.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        loop {
            // The last segment may still grow; only earlier ones are final.
            let cut = self
                .buf
                .split_sentence_bound_indices()
                .skip(1)
                .map(|(i, _)| i)
                .find(|&i| !goes_on_after(&self.buf[..i]));
            if let Some(cut) = cut {
                let s: String = self.buf.drain(..cut).collect();
                push_nonblank(&mut out, s);
                continue;
            }
            if self.buf.chars().count() > self.max_chars {
                let cut = self.overflow_cut();
                let s: String = self.buf.drain(..cut).collect();
                push_nonblank(&mut out, s);
                continue;
            }
            break;
        }
        out
    }

    fn overflow_cut(&self) -> usize {
        let limit = self
            .buf
            .char_indices()
            .nth(self.max_chars)
            .map_or(self.buf.len(), |(i, _)| i);
        let head = &self.buf[..limit];
        let soft = head
            .rfind([',', '、', '，', ';', '；', ':'])
            .map(|i| i + head[i..].chars().next().map_or(1, char::len_utf8));
        let space = head.rfind(char::is_whitespace).map(|i| i + 1);
        soft.or(space).filter(|&i| i > limit / 3).unwrap_or(limit)
    }

    /// Returns whatever is left at the end of the reply.
    pub fn finish(&mut self) -> Option<String> {
        let s = std::mem::take(&mut self.buf);
        (!s.trim().is_empty()).then_some(s)
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Shortened words that a name or a number follows, in lower case.
const SHORTENED: &[&str] = &[
    "mr", "mrs", "ms", "mx", "dr", "prof", "st", "mt", "sr", "sra", "hr", "fr", "mme", "mlle", "gen", "col", "sgt", "capt", "lt",
    "rev", "hon", "no", "nr", "fig", "vol", "vs", "approx", "ca", "e.g", "i.e",
];

/// Whether the full stop `text` ends with belongs to a shortened word or an
/// initial, so that the sentence goes on ("Mr. Ortiz", "J. Smith").
fn goes_on_after(text: &str) -> bool {
    let Some(rest) = text.trim_end_matches([' ', '\u{a0}']).strip_suffix('.') else { return false };
    let word = rest.rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '"' | '“')).next().unwrap_or(rest);
    let mut letters = word.chars();
    // "I" ends a sentence more often than it shortens a name.
    let initial = letters.next().is_some_and(|c| c.is_uppercase() && c != 'I') && letters.next().is_none();
    initial || SHORTENED.contains(&word.to_lowercase().as_str())
}

fn push_nonblank(out: &mut Vec<String>, s: String) {
    if !s.trim().is_empty() {
        out.push(s);
    }
}

/// The tone a sentence begins with, in brackets, and the sentence without it:
/// `[gently] I am sorry.`
pub fn tone(sentence: &str) -> (&str, &str) {
    let all = sentence.trim_start();
    let tag = all.strip_prefix('[').and_then(|t| t.split_once(']'));
    match tag {
        Some((t, rest)) if !t.trim().is_empty() && t.len() <= 40 && t.chars().all(|c| c.is_alphabetic() || matches!(c, ' ' | ',' | '-')) => {
            (t.trim(), rest.trim_start())
        }
        _ => ("", sentence),
    }
}

/// Removes paralinguistic tags such as `[laugh]` for voices that would read
/// them aloud.
pub fn strip_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        let tag_len = after.find(']').filter(|&n| {
            n > 0
                && n <= 24
                && after[..n]
                    .chars()
                    .all(|c| c.is_alphabetic() || c == ' ' || c == '_' || c == '-')
        });
        match tag_len {
            Some(n) => {
                out.push_str(&rest[..open]);
                rest = &after[n + 1..];
                // Avoid a double space where the tag was.
                if out.ends_with(' ') && rest.starts_with(' ') {
                    rest = &rest[1..];
                }
            }
            None => {
                out.push_str(&rest[..=open]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_leads_its_sentence() {
        assert_eq!(tone("[gently] I am sorry."), ("gently", "I am sorry."));
        assert_eq!(tone(" [calm, slow]Yes."), ("calm, slow", "Yes."));
        for plain in ["Yes.", "I wrote to [email-1].", "[1] is a note.", "[] is a list.", "[open"] {
            assert_eq!(tone(plain), ("", plain));
        }
    }

    fn voice(name: &str, lang: &str) -> Voice {
        Voice {
            model: "tts".into(),
            voice: Some(name.into()),
            language: lang.into(),
            expressive_tags: false, style: String::new(), tone: String::new(),
        }
    }

    #[test]
    fn dominant_script_of_common_texts() {
        assert_eq!(dominant_script("Hello, how are you?"), Some(Script::Latin));
        assert_eq!(dominant_script("今天天气很好。"), Some(Script::Han));
        assert_eq!(
            dominant_script("今日は天気がいいですね。"),
            Some(Script::Kana)
        );
        assert_eq!(
            dominant_script("東京都庁は新宿にある。"),
            Some(Script::Kana),
            "a few kana make a Han-heavy sentence Japanese"
        );
        assert_eq!(
            dominant_script("안녕하세요, 반갑습니다."),
            Some(Script::Hangul)
        );
        assert_eq!(
            dominant_script("Ça va très bien, merci."),
            Some(Script::Latin)
        );
        assert_eq!(dominant_script("123 + 456 = 579!"), None);
        assert_eq!(dominant_script(""), None);
    }

    #[test]
    fn a_shortened_word_does_not_end_a_sentence() {
        let split = |t: &str| {
            let mut s = SentenceSplitter::new();
            let mut out: Vec<String> = t.split_inclusive(' ').flat_map(|w| s.push(w)).collect();
            out.extend(s.finish());
            out.iter().map(|x| x.trim().to_owned()).collect::<Vec<_>>()
        };
        assert_eq!(split("It is for Mr. Ortiz. Dana signed it."), ["It is for Mr. Ortiz.", "Dana signed it."]);
        assert_eq!(split("Ask J. Smith or Dr. Lee. Thanks."), ["Ask J. Smith or Dr. Lee.", "Thanks."]);
        assert_eq!(split("So do I. We agree."), ["So do I.", "We agree."]);
        assert_eq!(split("That is it. Next one."), ["That is it.", "Next one."]);
    }

    #[test]
    fn mixed_text_goes_by_weight() {
        // A Chinese sentence naming a product.
        assert_eq!(
            dominant_script("我昨天用 GitHub Copilot 写了一个程序。"),
            Some(Script::Han)
        );
        // An English sentence quoting a Chinese word.
        assert_eq!(
            dominant_script("The word 你好 means hello in Chinese."),
            Some(Script::Latin)
        );
        assert_eq!(
            dominant_script("Use the don't-panic rule."),
            Some(Script::Latin)
        );
    }

    #[test]
    fn the_first_sentence_with_letters_picks_the_voice_for_the_reply() {
        let mut r = VoiceRouter::new(voice("default", "en"))
            .with(Script::Latin, voice("emma", "en"))
            .with(Script::Han, voice("xiaoxiao", "zh"))
            .with(Script::Kana, voice("nanami", "ja"));
        r.begin_reply();
        assert_eq!(r.route("42!").voice.as_deref(), Some("default"));
        assert_eq!(r.route("你好！").voice.as_deref(), Some("xiaoxiao"));
        assert_eq!(
            r.route("This is English now.").voice.as_deref(),
            Some("xiaoxiao"),
            "sticky"
        );
        r.begin_reply();
        assert_eq!(r.route("こんにちは。").voice.as_deref(), Some("nanami"));
        r.begin_reply();
        assert_eq!(
            r.route("안녕하세요.").voice.as_deref(),
            Some("default"),
            "unmapped script"
        );
    }

    #[test]
    fn sentences_are_released_as_soon_as_they_complete() {
        let mut s = SentenceSplitter::new();
        assert!(s.push("Hello ther").is_empty());
        assert!(
            s.push("e. ").is_empty(),
            "the next sentence may not have begun"
        );
        assert_eq!(s.push("How are"), vec!["Hello there. "]);
        assert_eq!(s.push(" you? I am fine."), vec!["How are you? "]);
        assert_eq!(s.finish().as_deref(), Some("I am fine."));
        assert_eq!(s.finish(), None);
    }

    #[test]
    fn cjk_sentences_split_without_spaces() {
        let mut s = SentenceSplitter::new();
        assert_eq!(
            s.push("你好。今天天气很好！明天"),
            vec!["你好。", "今天天气很好！"]
        );
        assert_eq!(s.finish().as_deref(), Some("明天"));
    }

    #[test]
    fn run_on_text_is_split_at_a_soft_boundary() {
        let mut s = SentenceSplitter {
            max_chars: 40,
            ..SentenceSplitter::default()
        };
        let out = s.push("one two three four five, six seven eight nine ten eleven twelve");
        assert_eq!(out, vec!["one two three four five,"]);
        let rest = s.finish().unwrap();
        assert!(rest.starts_with(" six"));
        let mut s = SentenceSplitter {
            max_chars: 10,
            ..SentenceSplitter::default()
        };
        assert_eq!(s.push("abcdefghijklmnop"), vec!["abcdefghij"]);
    }

    #[test]
    fn tags_are_stripped_but_brackets_kept() {
        assert_eq!(strip_tags("Sure [laugh] that works."), "Sure that works.");
        assert_eq!(strip_tags("[sigh]Okay."), "Okay.");
        assert_eq!(strip_tags("Use a[0] and [1, 2]."), "Use a[0] and [1, 2].");
        assert_eq!(strip_tags("Unclosed [tag"), "Unclosed [tag");
    }
}
