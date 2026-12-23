//! Where in a text its speech has got to.

/// Letters and numbers only, each with where it ends in the text.
fn letters(text: &str) -> Vec<(char, usize)> {
    let mut all = Vec::new();
    for (i, c) in text.char_indices().filter(|(_, c)| c.is_alphanumeric()) {
        all.extend(c.to_lowercase().map(|l| (l, i + c.len_utf8())));
    }
    all
}

/// Whether `c` stands alone, as in Chinese, and is not part of a longer word.
fn alone(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}')
}

/// Splits a text at the place its speech has got to: what was said, and the
/// rest. `heard` is what was [heard](crate::Heard) in the sound of it. A word
/// that was only begun is not said. Words that were misheard do no harm, as
/// long as most were not.
///
/// ```
/// let (said, rest) = stoop_voice::split_at_heard("Lunch with Siobhan is at noon.", "Lunch with Shivaun is");
/// assert_eq!((said, rest), ("Lunch with Siobhan is", "at noon."));
/// ```
#[must_use]
pub fn split_at_heard<'a>(text: &'a str, heard: &str) -> (&'a str, &'a str) {
    let (at, _) = place(text, heard);
    (&text[..at], text[at..].trim_start())
}

/// Where what was said ends, and whether that is all that was heard: if not,
/// the sound ends within a word.
pub(crate) fn place(text: &str, heard: &str) -> (usize, bool) {
    let (text_letters, heard) = (letters(text), letters(heard));
    // How much would have to be changed in what was heard to make it the first
    // so many letters of the text.
    let mut costs: Vec<usize> = (0..=text_letters.len()).collect();
    for (i, (h, _)) in heard.iter().enumerate() {
        let mut last = costs[0];
        costs[0] = i + 1;
        for (j, (t, _)) in text_letters.iter().enumerate() {
            let here = (last + usize::from(h != t)).min(costs[j] + 1).min(costs[j + 1] + 1);
            last = std::mem::replace(&mut costs[j + 1], here);
        }
    }
    let Some(best) = (0..costs.len()).min_by_key(|&j| (costs[j], j.abs_diff(heard.len()))) else { return (0, true) };
    // Back to the end of a word.
    let ends = |j: usize| {
        let next = text[text_letters[j - 1].1..].chars().next();
        alone(text_letters[j - 1].0) || next.is_none_or(|c| alone(c) || !(c.is_alphanumeric() || matches!(c, '\'' | '’')))
    };
    let Some(end) = (1..=best).rev().find(|&j| ends(j)) else { return (0, best == 0) };
    let mut at = text_letters[end - 1].1;
    // The signs after a word belong to it.
    at += text[at..].chars().take_while(|c| !c.is_whitespace() && !c.is_alphanumeric()).map(char::len_utf8).sum::<usize>();
    (at, end == best)
}

#[cfg(test)]
mod tests {
    use super::{place, split_at_heard};

    #[test]
    fn a_text_is_split_where_its_speech_was() {
        let text = "You have two meetings: design at nine, and lunch with Dana at noon.";
        for (heard, said) in [
            ("", ""),
            ("You have", "You have"),
            ("You have two meet", "You have two"),
            ("You have two meetings, design at nine", "You have two meetings: design at nine,"),
            ("You have 2 meetings. Design at time and lunch", "You have two meetings: design at nine, and lunch"),
            ("You have two meetings: design at nine, and lunch with Dina at noon.", text),
            ("You have two meetings: design at nine, and lunch with Dana at noon. Thank you.", text),
        ] {
            assert_eq!(split_at_heard(text, heard).0, said, "{heard}");
        }
        assert_eq!(split_at_heard("上午九点，全组开会。", "上午9点，全"), ("上午九点，全", "组开会。"));
        assert_eq!(split_at_heard("Don't stop. Don't stop now.", "Don't stop. Don't"), ("Don't stop. Don't", "stop now."));
        assert_eq!([place(text, "You have two meet").1, place(text, "You have two").1, place(text, "").1], [false, true, true]);
        assert_eq!(split_at_heard("", "Hello"), ("", ""));
        assert_eq!(split_at_heard("…", "…"), ("", "…"));
    }
}
