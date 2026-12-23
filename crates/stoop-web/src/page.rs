//! What a page says and the pictures it shows, read from its HTML.

use std::collections::{BTreeMap, HashSet};

use html5gum::emitters::default::DefaultEmitter;
use html5gum::{HtmlString, Spanned, StartTag, Token, Tokenizer};
use url::Url;

/// Pictures declared smaller than this on either side are icons.
const MIN_SIDE: u32 = 80;
const MAX_ABOUT: usize = 200;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Picture {
    pub url: Url,
    /// Its size on the page, where the page says.
    pub size: Option<(u32, u32)>,
    /// What the page says it shows: its caption, else its text alternative.
    pub about: String,
}

pub(crate) fn images(html: &str, page: &Url) -> Vec<Picture> {
    let mut emitter = DefaultEmitter::default();
    // Without this, markup inside scripts would be read as the page's own.
    emitter.naively_switch_states(true);
    let mut base = page.clone();
    let mut out: Vec<Picture> = Vec::new();
    // Where the open <figure>'s pictures start, and its caption while inside.
    let mut figure: Option<usize> = None;
    let mut caption: Option<String> = None;
    for token in Tokenizer::new_with_emitter(html, emitter) {
        let Ok(token) = token;
        match token {
            Token::StartTag(tag) => match tag.name.as_slice() {
                b"base" => {
                    if let Some(b) = attr(&tag, "href").and_then(|h| page.join(&h).ok()) {
                        base = b;
                    }
                }
                b"img" => out.extend(picture(&tag, &base)),
                b"figure" => figure = Some(out.len()),
                b"figcaption" => caption = Some(String::new()),
                _ => {}
            },
            Token::String(s) => {
                if let Some(c) = &mut caption {
                    c.push_str(&String::from_utf8_lossy(&s));
                }
            }
            Token::EndTag(tag) => match tag.name.as_slice() {
                b"figcaption" => {
                    let text = tidy(&caption.take().unwrap_or_default());
                    if !text.is_empty() {
                        out.iter_mut().skip(figure.unwrap_or(usize::MAX)).for_each(|p| p.about.clone_from(&text));
                    }
                }
                b"figure" => figure = None,
                _ => {}
            },
            _ => {}
        }
    }
    let mut seen = HashSet::new();
    out.retain(|p| seen.insert(p.url.clone()));
    out
}

/// Elements that are not what the page has to say.
const SKIPPED: [&[u8]; 12] =
    [b"script", b"style", b"noscript", b"template", b"svg", b"nav", b"footer", b"button", b"select", b"form", b"iframe", b"head"];
/// Elements that start on a line of their own.
const BLOCKS: [&[u8]; 20] = [
    b"p", b"div", b"section", b"article", b"main", b"ul", b"ol", b"table", b"tr", b"blockquote", b"pre", b"figure", b"figcaption", b"dl",
    b"dt", b"dd", b"header", b"aside", b"br", b"hr",
];

/// List items in a row with nothing but a link in them that make a menu.
const MENU: usize = 8;
/// Marks a line that has words of its own besides links.
const OWN_WORDS: char = '\u{2}';

/// The page's words: headings, paragraphs and lists, and its title. Only the
/// part it marks as its main content, if it marks one.
pub(crate) fn text(html: &str) -> String {
    let mut emitter = DefaultEmitter::default();
    emitter.naively_switch_states(true);
    let (mut title, mut out) = (String::new(), String::new());
    let mut in_title = false;
    let mut in_link = false;
    // Open skipped elements, outermost first; what is inside is dropped.
    let mut skipped: Vec<Vec<u8>> = Vec::new();
    let mut main: Option<(usize, usize)> = None;
    for token in Tokenizer::new_with_emitter(html, emitter) {
        let Ok(token) = token;
        match token {
            Token::StartTag(tag) => {
                let name = tag.name.as_slice();
                if name == b"title" && title.is_empty() {
                    in_title = true;
                } else if name == b"body" {
                    // Some pages never close their head.
                    skipped.clear();
                } else if SKIPPED.contains(&name) && !tag.self_closing {
                    skipped.push(name.to_vec());
                } else if skipped.is_empty() {
                    match name {
                        b"main" if main.is_none() => main = Some((out.len(), usize::MAX)),
                        b"a" => in_link = true,
                        b"li" => out.push_str("\n- "),
                        b"td" | b"th" => out.push_str(" | "),
                        [b'h', level @ b'1'..=b'6'] => {
                            out.push_str("\n\n");
                            out.push_str(&"#".repeat(usize::from(level - b'0')));
                            out.push(' ');
                        }
                        n if BLOCKS.contains(&n) => out.push('\n'),
                        _ => {}
                    }
                }
            }
            Token::EndTag(tag) => {
                let name = tag.name.as_slice();
                if name == b"title" {
                    in_title = false;
                } else if let Some(at) = skipped.iter().rposition(|s| s == name) {
                    skipped.truncate(at);
                } else if skipped.is_empty() {
                    in_link &= name != b"a";
                    if name == b"main" {
                        main = main.map(|(from, to)| (from, to.min(out.len())));
                    }
                    if matches!(name, [b'h', b'1'..=b'6']) || (BLOCKS.contains(&name) && name != b"tr") {
                        out.push('\n');
                    }
                }
            }
            Token::String(s) if in_title => title.push_str(&String::from_utf8_lossy(&s)),
            Token::String(s) if skipped.is_empty() => {
                let s = String::from_utf8_lossy(&s).replace(['\n', '\r', '\t', OWN_WORDS], " ");
                if !in_link && s.contains(char::is_alphanumeric) {
                    out.push(OWN_WORDS);
                }
                out.push_str(&s);
            }
            _ => {}
        }
    }
    let body = main.map_or(out.as_str(), |(from, to)| &out[from..to.min(out.len())]);
    let mut lines: Vec<String> = Vec::new();
    // Links alone, in a row, up to the end of `lines`.
    let mut links = 0;
    for l in body.lines() {
        let only_link = l.starts_with("- ") && !l.contains(OWN_WORDS);
        let l = l.replace(OWN_WORDS, "").split_whitespace().collect::<Vec<_>>().join(" ");
        let empty = l.chars().all(|c| matches!(c, '-' | '|' | '#' | ' '));
        if !empty {
            if !only_link && links >= MENU {
                lines.truncate(lines.len() - links);
            }
            links = if only_link { links + 1 } else { 0 };
            lines.push(if l.starts_with('#') { format!("\n{l}") } else { l });
        }
    }
    if links >= MENU {
        lines.truncate(lines.len() - links);
    }
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    format!("{title}\n{}", lines.join("\n")).trim().to_owned()
}

fn picture(tag: &StartTag<()>, base: &Url) -> Option<Picture> {
    let side = |name: &str| attr(tag, name).and_then(|v| v.trim().trim_end_matches("px").parse::<u32>().ok());
    let size = side("width").zip(side("height"));
    if size.is_some_and(|(w, h)| w < MIN_SIDE || h < MIN_SIDE) {
        return None;
    }
    // Pages that load pictures late keep the real address aside.
    let lazy = ["data-src", "data-original", "data-lazy-src"].iter().find_map(|a| attr(tag, a));
    let best = attr(tag, "srcset").or_else(|| attr(tag, "data-srcset")).and_then(|s| largest(&s));
    let raw = best.or(lazy).or_else(|| attr(tag, "src"))?;
    let mut url = base.join(raw.trim()).ok()?;
    if url.scheme() == "http" {
        url.set_scheme("https").ok()?;
    }
    // Drawings are not pictures a document can take.
    if url.scheme() != "https" || url.path().to_ascii_lowercase().ends_with(".svg") {
        return None;
    }
    url.set_fragment(None);
    Some(Picture { url, size, about: tidy(&attr(tag, "alt").unwrap_or_default()) })
}

/// The largest candidate of a `srcset`: "a.png 1x, b.png 2x" or "… 640w".
fn largest(srcset: &str) -> Option<String> {
    let mut best: Option<(f64, &str)> = None;
    let mut rest = srcset.trim_start();
    // Addresses may contain commas, so split at whitespace: address, then an
    // optional descriptor that ends at a comma.
    while !rest.is_empty() {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let (mut url, tail) = rest.split_at(end);
        let (descriptor, next) = if let Some(u) = url.strip_suffix(',') {
            url = u;
            ("", tail)
        } else {
            tail.split_once(',').unwrap_or((tail, ""))
        };
        let weight = descriptor.trim().trim_end_matches(['x', 'w']).parse().unwrap_or(1.0);
        if !url.is_empty() && best.is_none_or(|(w, _)| weight > w) {
            best = Some((weight, url));
        }
        rest = next.trim_start_matches(|c: char| c == ',' || c.is_whitespace());
    }
    best.map(|(_, u)| u.to_owned())
}

fn attr(tag: &StartTag<()>, name: &str) -> Option<String> {
    let all: &BTreeMap<HtmlString, Spanned<HtmlString, ()>> = &tag.attributes;
    all.get(name.as_bytes()).map(|v| String::from_utf8_lossy(&v.value).into_owned()).filter(|v| !v.trim().is_empty())
}

fn tidy(s: &str) -> String {
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.chars().count() <= MAX_ABOUT { s } else { format!("{}…", s.chars().take(MAX_ABOUT).collect::<String>()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(html: &str) -> Vec<(String, String)> {
        let page = Url::parse("https://site.example/a/page").unwrap();
        images(html, &page).into_iter().map(|p| (p.url.to_string(), p.about)).collect()
    }

    fn one(url: &str, about: &str) -> Vec<(String, String)> {
        vec![(url.into(), about.into())]
    }

    #[test]
    fn a_page_is_read_as_its_headings_paragraphs_and_lists() {
        let html = r#"<html><head><title>Volcano - Site</title><style>p{color:red}</style></head><body>
            <nav><a href="/">Home</a></nav><main><h1>Volcano</h1><p>A volcano is a
            <a href="/r">rupture</a> in the <b>crust</b>.</p><ul><li>Shield</li><li>Cinder cone</li></ul>
            <script>if (a < b) track("</p>")</script><table><tr><th>Name</th><th>Height</th></tr><tr><td>Etna</td><td>3,357 m</td></tr></table>
            </main><footer>Contact us</footer></body></html>"#;
        assert_eq!(
            text(html),
            "Volcano - Site\n\n# Volcano\nA volcano is a rupture in the crust.\n- Shield\n- Cinder cone\n| Name | Height\n| Etna | 3,357 m"
        );
    }

    #[test]
    fn a_long_run_of_bare_links_is_a_menu_but_a_list_of_words_or_a_short_one_is_not() {
        let links = |n: usize| (0..n).map(|i| format!("<li><a href='/{i}'>L{i}</a></li>")).collect::<String>();
        assert_eq!(text(&format!("<p>A</p><ul>{}</ul><p>B</p>", links(MENU))), "A\nB");
        assert_eq!(text(&format!("<ul>{}</ul>", links(2))), "- L0\n- L1");
        let words = (0..MENU + 1).map(|i| format!("<li><a href='/{i}'>L{i}</a> is one</li>")).collect::<String>();
        assert_eq!(text(&format!("<ul>{words}</ul>")).lines().count(), MENU + 1);
    }

    #[test]
    fn a_page_without_a_main_part_or_a_closed_head_is_still_read() {
        assert_eq!(text("<head><title>T</title><body><div>One</div><div>Two"), "T\nOne\nTwo");
        assert_eq!(text("just words"), "just words");
        assert_eq!(text("<nav><ul><li>a</li></nav><p>b"), "b");
    }

    #[test]
    fn a_figures_pictures_carry_its_caption_and_others_their_alternative_text() {
        let html = r#"<figure><a href="/f"><img src="//cdn.example/bee.jpg" alt="A bee"></a>
            <figcaption>The <b>waggle</b>
            run</figcaption></figure><img src="hive.png" alt="A hive">"#;
        assert_eq!(
            found(html),
            [("https://cdn.example/bee.jpg".into(), "The waggle run".into()), ("https://site.example/a/hive.png".into(), "A hive".into())]
        );
    }

    #[test]
    fn the_largest_version_is_chosen_and_late_loaded_pictures_are_found() {
        assert_eq!(found(r#"<img src="s.jpg" srcset="m.jpg 640w, l.jpg 1280w, s.jpg 320w">"#), one("https://site.example/a/l.jpg", ""));
        assert_eq!(found(r#"<img src="s.jpg" srcset="/i/w_200,h_100/a.jpg 1x, /i/w_400,h_200/a.jpg 2x">"#), one("https://site.example/i/w_400,h_200/a.jpg", ""));
        assert_eq!(found(r#"<img src="s.jpg" srcset="only.jpg">"#), one("https://site.example/a/only.jpg", ""));
        assert_eq!(found(r#"<img src="data:image/gif;base64,R0" data-src="real.jpg">"#), one("https://site.example/a/real.jpg", ""));
    }

    #[test]
    fn icons_drawings_repeats_and_markup_in_scripts_are_left_out() {
        let html = r#"<img src="i.png" width="16" height="16"><img src="d.svg"><img src="data:image/png;base64,AA">
            <script>document.write('<img src="s.png">')</script><img src="http://site.example/x.png#a"><img src="/x.png">"#;
        assert_eq!(found(html), one("https://site.example/x.png", ""));
    }
}
