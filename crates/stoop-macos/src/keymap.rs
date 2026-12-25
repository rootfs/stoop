//! Key names → macOS virtual key codes, and chord parsing. Pure logic.
//!
//! Key codes are the `kVK_*` constants from `HIToolbox/Events.h`. Letter,
//! digit and punctuation codes are positional (ANSI layout): on non-US
//! layouts a chord such as `cmd+z` addresses the key in the US "Z" position.

/// Modifier keys, in the order they are pressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Modifier {
    Control,
    Option,
    Shift,
    Command,
    Function,
}

impl Modifier {
    pub(crate) fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "cmd" | "command" | "meta" | "super" | "win" | "⌘" => Self::Command,
            "shift" | "⇧" => Self::Shift,
            "ctrl" | "control" | "⌃" => Self::Control,
            "alt" | "opt" | "option" | "⌥" => Self::Option,
            "fn" | "function" => Self::Function,
            _ => return None,
        })
    }

    pub(crate) fn key_code(self) -> u16 {
        match self {
            Self::Command => 0x37,
            Self::Shift => 0x38,
            Self::Option => 0x3A,
            Self::Control => 0x3B,
            Self::Function => 0x3F,
        }
    }

    /// The `CGEventFlags` bit this modifier sets.
    pub(crate) fn flag(self) -> u64 {
        match self {
            Self::Shift => 0x0002_0000,
            Self::Control => 0x0004_0000,
            Self::Option => 0x0008_0000,
            Self::Command => 0x0010_0000,
            Self::Function => 0x0080_0000,
        }
    }
}

pub(crate) const KEY_RETURN: u16 = 0x24;
pub(crate) const KEY_TAB: u16 = 0x30;
pub(crate) const KEY_ESCAPE: u16 = 0x35;

/// Virtual key code for a non-modifier key name (lower-case).
pub(crate) fn key_code(name: &str) -> Option<u16> {
    let mut chars = name.chars();
    if let (Some(c), None) = (chars.next(), chars.next()) {
        return char_key_code(c);
    }
    Some(match name {
        "return" | "enter" | "⏎" | "↩" => KEY_RETURN,
        "tab" | "⇥" => KEY_TAB,
        "space" | "spacebar" => 0x31,
        "delete" | "backspace" | "⌫" => 0x33,
        "forwarddelete" | "forward_delete" | "del" | "⌦" => 0x75,
        "escape" | "esc" | "⎋" => KEY_ESCAPE,
        "home" => 0x73,
        "end" => 0x77,
        "pageup" | "page_up" | "pgup" => 0x74,
        "pagedown" | "page_down" | "pgdn" => 0x79,
        "left" | "arrowleft" | "←" => 0x7B,
        "right" | "arrowright" | "→" => 0x7C,
        "down" | "arrowdown" | "↓" => 0x7D,
        "up" | "arrowup" | "↑" => 0x7E,
        "help" | "insert" => 0x72,
        "minus" => 0x1B,
        "equal" | "equals" | "plus" => 0x18,
        "comma" => 0x2B,
        "period" | "dot" => 0x2F,
        "slash" => 0x2C,
        "backslash" => 0x2A,
        "semicolon" => 0x29,
        "quote" | "apostrophe" => 0x27,
        "grave" | "backtick" => 0x32,
        "leftbracket" => 0x21,
        "rightbracket" => 0x1E,
        "keypadenter" | "numpadenter" => 0x4C,
        "f1" => 0x7A,
        "f2" => 0x78,
        "f3" => 0x63,
        "f4" => 0x76,
        "f5" => 0x60,
        "f6" => 0x61,
        "f7" => 0x62,
        "f8" => 0x64,
        "f9" => 0x65,
        "f10" => 0x6D,
        "f11" => 0x67,
        "f12" => 0x6F,
        "f13" => 0x69,
        "f14" => 0x6B,
        "f15" => 0x71,
        "f16" => 0x6A,
        "f17" => 0x40,
        "f18" => 0x4F,
        "f19" => 0x50,
        "f20" => 0x5A,
        _ => return None,
    })
}

fn char_key_code(c: char) -> Option<u16> {
    Some(match c.to_ascii_lowercase() {
        'a' => 0x00,
        's' => 0x01,
        'd' => 0x02,
        'f' => 0x03,
        'h' => 0x04,
        'g' => 0x05,
        'z' => 0x06,
        'x' => 0x07,
        'c' => 0x08,
        'v' => 0x09,
        'b' => 0x0B,
        'q' => 0x0C,
        'w' => 0x0D,
        'e' => 0x0E,
        'r' => 0x0F,
        'y' => 0x10,
        't' => 0x11,
        '1' => 0x12,
        '2' => 0x13,
        '3' => 0x14,
        '4' => 0x15,
        '6' => 0x16,
        '5' => 0x17,
        '=' => 0x18,
        '9' => 0x19,
        '7' => 0x1A,
        '-' => 0x1B,
        '8' => 0x1C,
        '0' => 0x1D,
        ']' => 0x1E,
        'o' => 0x1F,
        'u' => 0x20,
        '[' => 0x21,
        'i' => 0x22,
        'p' => 0x23,
        'l' => 0x25,
        'j' => 0x26,
        '\'' => 0x27,
        'k' => 0x28,
        ';' => 0x29,
        '\\' => 0x2A,
        ',' => 0x2B,
        '/' => 0x2C,
        'n' => 0x2D,
        'm' => 0x2E,
        '.' => 0x2F,
        '`' => 0x32,
        ' ' => 0x31,
        _ => return None,
    })
}

/// A parsed chord: modifiers in press order plus exactly one key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Chord {
    pub modifiers: Vec<Modifier>,
    pub key: u16,
}

impl Chord {
    pub(crate) fn flags(&self) -> u64 {
        self.modifiers.iter().fold(0, |acc, m| acc | m.flag())
    }
}

const MAX_CHORD_PARTS: usize = 6;

/// Parses `["cmd", "shift", "t"]`. Names are case-insensitive. Exactly one
/// non-modifier key is required; duplicates and unknown names are rejected.
pub(crate) fn parse_chord(parts: &[String]) -> Result<Chord, String> {
    if parts.is_empty() || parts.len() > MAX_CHORD_PARTS {
        return Err(format!("a chord needs 1 to {MAX_CHORD_PARTS} keys"));
    }
    let mut modifiers = Vec::new();
    let mut key = None;
    for raw in parts {
        let name = raw.trim().to_lowercase();
        if let Some(m) = Modifier::parse(&name) {
            if modifiers.contains(&m) {
                return Err(format!("modifier {name:?} repeated"));
            }
            modifiers.push(m);
        } else if let Some(code) = key_code(&name) {
            if key.replace(code).is_some() {
                return Err("a chord may contain only one non-modifier key".into());
            }
        } else {
            return Err(format!("unknown key {:?}", truncate(raw, 32)));
        }
    }
    let key = key.ok_or_else(|| "a chord needs one non-modifier key".to_string())?;
    modifiers.sort();
    Ok(Chord { modifiers, key })
}

fn truncate(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

/// How a piece of literal text is typed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TypeStep {
    /// A virtual key press (Return, Tab).
    Key(u16),
    /// UTF-16 units delivered through `CGEventKeyboardSetUnicodeString`, and
    /// the key they are on.
    Unicode(Vec<u16>, u16),
}

/// Where a character is on a US keyboard. The first key for one that is not.
fn place(c: char) -> u16 {
    const SHIFTED: &str = "!@#$%^&*()_+{}|:\"<>?~";
    const PLAIN: &str = "1234567890-=[]\\;',./`";
    let below = SHIFTED.chars().zip(PLAIN.chars()).find_map(|(s, p)| (s == c).then_some(p));
    char_key_code(below.unwrap_or(c)).unwrap_or(0)
}

/// Splits text into typing steps: one step per character, newlines and tabs
/// as real key presses, other control characters dropped. `\r\n` and lone
/// `\r` become a single Return.
pub(crate) fn text_steps(text: &str) -> Vec<TypeStep> {
    let mut out = Vec::with_capacity(text.len());
    let mut prev_cr = false;
    for c in text.chars() {
        match c {
            '\n' if prev_cr => {}
            '\n' | '\r' => out.push(TypeStep::Key(KEY_RETURN)),
            '\t' => out.push(TypeStep::Key(KEY_TAB)),
            c if c.is_control() => {}
            c => {
                let mut buf = [0u16; 2];
                out.push(TypeStep::Unicode(c.encode_utf16(&mut buf).to_vec(), place(c)));
            }
        }
        prev_cr = c == '\r';
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn chord(parts: &[&str]) -> Result<Chord, String> {
        parse_chord(&parts.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn parses_common_chords_case_insensitively() {
        let c = chord(&["Cmd", "SHIFT", "t"]).unwrap();
        assert_eq!(c.modifiers, vec![Modifier::Shift, Modifier::Command]);
        assert_eq!(c.key, 0x11);
        assert_eq!(c.flags(), 0x0012_0000);

        let c = chord(&["ctrl", "option", "left"]).unwrap();
        assert_eq!(c.key, 0x7B);
        assert_eq!(c.flags(), 0x000C_0000);

        assert_eq!(chord(&["return"]).unwrap().modifiers, vec![]);
        assert_eq!(chord(&["cmd", ","]).unwrap().key, 0x2B);
        assert_eq!(chord(&["f12"]).unwrap().key, 0x6F);
    }

    #[test]
    fn text_is_typed_on_the_keys_it_is_on() {
        let at = |t: &str| text_steps(t).into_iter().map(|s| match s { TypeStep::Unicode(_, at) => at, TypeStep::Key(k) => k }).collect::<Vec<_>>();
        assert_eq!(at("zZ/?"), [0x06, 0x06, 0x2C, 0x2C]);
        assert_eq!(at("_\"|~"), [0x1B, 0x27, 0x2A, 0x32]);
        assert_eq!(at("é好"), [0, 0]);
    }

    #[test]
    fn rejects_malformed_chords() {
        assert!(chord(&[]).is_err());
        assert!(chord(&["cmd"]).is_err());
        assert!(chord(&["cmd", "a", "b"]).is_err());
        assert!(chord(&["cmd", "cmd", "a"]).is_err());
        assert!(chord(&["hyper", "a"]).is_err());
        assert!(chord(&["a", "b", "c", "d", "e", "f", "g"]).is_err());
    }

    #[test]
    fn ansi_codes_match_hitoolbox() {
        assert_eq!(key_code("a"), Some(0x00));
        assert_eq!(key_code("Z"), Some(0x06));
        assert_eq!(key_code("0"), Some(0x1D));
        assert_eq!(key_code("escape"), Some(KEY_ESCAPE));
        assert_eq!(key_code("é"), None);
        assert_eq!(Modifier::Command.key_code(), 0x37);
    }

    #[test]
    fn text_is_split_per_character_with_real_newlines() {
        let steps = text_steps("a\r\nb\tc\u{7}😀");
        assert_eq!(
            steps,
            vec![
                TypeStep::Unicode(vec![b'a' as u16], 0x00),
                TypeStep::Key(KEY_RETURN),
                TypeStep::Unicode(vec![b'b' as u16], 0x0B),
                TypeStep::Key(KEY_TAB),
                TypeStep::Unicode(vec![b'c' as u16], 0x08),
                TypeStep::Unicode(vec![0xD83D, 0xDE00], 0),
            ]
        );
        assert_eq!(text_steps("x\ry"), text_steps("x\ny"));
    }
}
