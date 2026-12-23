//! Words with which the user stops everything. They are acted on here, at once:
//! the brain would take them for a remark on what it is doing.

/// All that is said is one of these, but for politeness around it. "Wait" and
/// "hold on" are not here: more is to come, and the voice has stopped for it.
const STOPS: [&str; 44] = [
    "stop", "stop it", "stop that", "stop now", "stop talking", "cancel", "cancel that", "cancel it", "never mind", "nevermind", "forget it",
    "enough", "that's enough", "be quiet", "quiet", "shut up", "停", "停下", "停止", "取消", "算了", "别说了", "不用了", "够了", "stopp", "hör auf",
    "abbrechen", "arrête", "arrêtez", "annule", "para", "basta", "cancela", "fermati", "ferma", "annulla", "pare", "chega", "ストップ", "やめて", "止めて",
    "그만", "멈춰", "стоп",
];
const POLITE: [&str; 21] = [
    "sorry", "please", "okay", "ok", "no", "hey", "stoop", "oh", "well", "just", "now", "thanks", "thank", "you", "请", "bitte", "por", "favor",
    "per", "favore", "s'il",
];

/// Whether the user said to stop, and nothing else.
pub fn means_stop(said: &str) -> bool {
    let said = said.to_lowercase().replace('’', "'");
    let words: Vec<&str> = said.split(|c: char| !(c.is_alphanumeric() || c == '\'')).filter(|w| !w.is_empty()).collect();
    if words.is_empty() || words.len() > 8 {
        return false;
    }
    // Politeness comes before and after, and "stop" may be said twice.
    let core: Vec<&str> = words.iter().copied().filter(|w| !POLITE.contains(w)).collect();
    let all = |w: &[&str]| {
        let w = w.join(" ");
        // Chinese puts no spaces around its politeness.
        STOPS.contains(&w.as_str()) || STOPS.contains(&w.trim_start_matches('请').trim_end_matches('吧'))
    };
    let twice = core.len() > 1 && core.iter().all(|w| STOPS.contains(w));
    !core.is_empty() && (all(&core) || all(&words) || twice)
}

#[cfg(test)]
mod tests {
    use super::means_stop;

    #[test]
    fn only_a_stop_and_nothing_else_stops() {
        for s in ["Stop.", "Stop!", "Sorry, stop.", "Please stop.", "Stop, stop, stop!", "OK, stop now.", "No, cancel that, please.", "Never mind.", "停。", "请停下", "Hör auf!", "Basta.", "やめて", "That’s enough, thank you."] {
            assert!(means_stop(s), "{s}");
        }
        for s in [
            "", "Sorry.", "Stop the music.", "Stop at the second slide.", "Don't stop.", "Do not stop.", "Wait.", "Hold on.", "Cancel my lunch with Dana.",
            "Where is the bus stop?", "Is that enough?", "Sorry, stop. How many legs does a spider have?", "No.", "停车场在哪里",
        ] {
            assert!(!means_stop(s), "{s}");
        }
    }
}
