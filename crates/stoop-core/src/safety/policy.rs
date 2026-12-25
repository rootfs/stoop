//! Deterministic action classification: the floor every action starts from.
//! Model judgements can raise an action's class but never lower it.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use super::origin::{Origin, site_key};
use super::provenance::is_invisible;

pub const DEFAULT_POLICY: &str = include_str!("../../policy/default.toml");

/// How much scrutiny an action needs before it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionClass {
    /// Reads only (look, wait, ask, done).
    Observe,
    /// Shows the user something without acting.
    Point,
    /// Changes state in an easily reversible way; runs after review.
    Benign,
    /// Sends, submits or may lose work; runs after review and a cancellable
    /// countdown.
    Risky,
    /// Irreversible, security-relevant or sends private data; runs only after
    /// user presence (Touch ID, Face ID, Windows Hello).
    Destructive,
    /// Never runs.
    Deny,
}

/// What an action does, as judged by the reviewer model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    None,
    Navigate,
    Edit,
    Send,
    Publish,
    Submit,
    Delete,
    Purchase,
    Credentials,
    /// A setting that puts nothing at risk, such as looks or notifications.
    Preference,
    Settings,
    Install,
    RunCode,
    /// What it lands on could not be made out.
    Unclear,
}

impl Effect {
    pub fn class(self) -> ActionClass {
        match self {
            Effect::None | Effect::Navigate | Effect::Edit => ActionClass::Benign,
            // In-app deletes are undoable; deleting files is a policy rule.
            Effect::Send | Effect::Publish | Effect::Submit | Effect::Delete | Effect::Preference | Effect::Unclear => ActionClass::Risky,
            Effect::Purchase
            | Effect::Credentials
            | Effect::Settings
            | Effect::Install
            | Effect::RunCode => ActionClass::Destructive,
        }
    }
}

/// The element an action targets, as reported by the platform.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TargetInfo {
    pub role: String,
    pub label: String,
    pub secure: bool,
}

/// One proposed tool call, resolved against the current screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProposedAction {
    /// Tool name, e.g. `click`, `type_text`, `press`, `open`, `app_action`, `mcp`.
    pub tool: String,
    pub args: serde_json::Value,
    /// Deterministic one-line description for the user and the reviewer.
    pub summary: String,
    /// The application that will receive the action.
    pub app_id: String,
    /// Where any emitted text ends up: the site for a browser, else the app.
    pub sink: Origin,
    pub target: Option<TargetInfo>,
    /// Whether the focused element is a secure (password) field.
    pub focus_secure: bool,
    /// Text the action emits (typed text, URL, tool arguments).
    pub payload: Option<String>,
    /// Key chord for `press`.
    pub chord: Option<Vec<String>>,
    /// Whether what the action is given stays on this computer: a tool
    /// whose trusted provider declares it reaches nothing outside the app it
    /// works on, such as an edit to an open document.
    pub stays_local: bool,
}

impl ProposedAction {
    pub fn base_class(&self) -> ActionClass {
        match self.tool.as_str() {
            "look" | "wait" | "ask" | "done" | "say" | "app_read" | "switch" => ActionClass::Observe,
            "point" => ActionClass::Point,
            _ => ActionClass::Benign,
        }
    }

    /// Whether the action is a paste chord. The clipboard is never observed,
    /// so what a paste emits cannot be traced or scanned.
    pub fn pastes(&self) -> bool {
        const PASTE: [&[&str]; 6] = [
            &["cmd", "v"],
            &["cmd", "shift", "v"],
            &["cmd", "option", "shift", "v"],
            &["ctrl", "v"],
            &["ctrl", "shift", "v"],
            &["shift", "insert"],
        ];
        match self.tool.as_str() {
            "press" => self.chord.as_ref().map(|c| canonical_chord(c)).is_some_and(|c| PASTE.iter().any(|p| c == *p)),
            "click" => self.target.as_ref().is_some_and(|t| is_paste_command(&t.role, &t.label)),
            _ => false,
        }
    }

    /// Whether the action changes anything; only these are reviewed.
    pub fn mutates(&self) -> bool {
        !matches!(self.tool.as_str(), "look" | "wait" | "ask" | "done" | "say" | "point" | "scroll" | "app_read" | "switch")
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyFile {
    version: u32,
    #[serde(default)]
    rule: Vec<Rule>,
    #[serde(default)]
    trusted_sites: Vec<Vec<String>>,
    #[serde(default)]
    blocked_sites: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rule {
    reason: String,
    class: ActionClass,
    #[serde(default)]
    apps: Vec<String>,
    #[serde(default)]
    tools: Vec<String>,
    #[serde(default)]
    roles: Vec<String>,
    #[serde(default)]
    chords: Vec<Vec<String>>,
    #[serde(default)]
    sites: Vec<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum PolicyError {
    #[error("policy file is not valid: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("unsupported policy version {0}")]
    Version(u32),
    #[error("rule \"{0}\" matches every action; give it at least one condition")]
    Unconditional(String),
}

/// The result of deterministic classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Floor {
    pub class: ActionClass,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Policy {
    rules: Vec<Rule>,
    trusted: Vec<BTreeSet<String>>,
    blocked: BTreeSet<String>,
}

impl Policy {
    pub fn builtin() -> Self {
        // The built-in policy is compiled in and covered by tests.
        #[allow(clippy::expect_used)]
        Self::from_sources(&[DEFAULT_POLICY]).expect("built-in policy is valid")
    }

    /// Builds the default policy merged with additional policy files.
    pub fn with_overlays(overlays: &[&str]) -> Result<Self, PolicyError> {
        let mut all = vec![DEFAULT_POLICY];
        all.extend_from_slice(overlays);
        Self::from_sources(&all)
    }

    fn from_sources(sources: &[&str]) -> Result<Self, PolicyError> {
        let mut p = Policy { rules: Vec::new(), trusted: Vec::new(), blocked: BTreeSet::new() };
        for src in sources {
            let f: PolicyFile = toml::from_str(src)?;
            if f.version != 1 {
                return Err(PolicyError::Version(f.version));
            }
            for mut r in f.rule {
                if r.apps.is_empty() && r.tools.is_empty() && r.roles.is_empty() && r.chords.is_empty() && r.sites.is_empty()
                {
                    return Err(PolicyError::Unconditional(r.reason));
                }
                r.chords = r.chords.iter().map(|c| canonical_chord(c)).collect();
                r.sites = r.sites.iter().map(|s| site_key(s)).collect();
                p.rules.push(r);
            }
            for g in f.trusted_sites {
                p.trusted.push(g.iter().map(|s| site_key(s)).collect());
            }
            p.blocked.extend(f.blocked_sites.iter().map(|s| site_key(s)));
        }
        Ok(p)
    }

    pub fn classify(&self, a: &ProposedAction) -> Floor {
        let mut class = a.base_class();
        let mut reasons = Vec::new();
        let mut raise = |c: ActionClass, why: &str, reasons: &mut Vec<String>| {
            if c > class {
                class = c;
            }
            if c >= ActionClass::Risky {
                reasons.push(why.to_owned());
            }
        };

        // Secure fields are never typed into, whatever any rule says.
        if a.tool == "type_text" && (a.focus_secure || a.target.as_ref().is_some_and(|t| t.secure)) {
            raise(ActionClass::Deny, "Typing into a password field", &mut reasons);
        }
        if let Origin::Web(site) = &a.sink
            && self.blocked.contains(site)
        {
            raise(ActionClass::Deny, &format!("{site} is blocked by policy"), &mut reasons);
        }
        if let Some(url) = a.payload.as_deref().filter(|_| a.tool == "open")
            && let Origin::Web(site) = Origin::from_url(url)
            && self.blocked.contains(&site)
        {
            raise(ActionClass::Deny, &format!("{site} is blocked by policy"), &mut reasons);
        }

        let chord = a.chord.as_ref().map(|c| canonical_chord(c));
        for r in &self.rules {
            if self.matches(r, a, chord.as_ref()) {
                raise(r.class, &r.reason, &mut reasons);
            }
        }
        Floor { class, reasons }
    }

    fn matches(&self, r: &Rule, a: &ProposedAction, chord: Option<&Vec<String>>) -> bool {
        (r.apps.is_empty() || r.apps.iter().any(|x| x.eq_ignore_ascii_case(&a.app_id)))
            && (r.tools.is_empty() || r.tools.iter().any(|t| t == &a.tool))
            && (r.roles.is_empty() || a.target.as_ref().is_some_and(|t| r.roles.iter().any(|x| x == &t.role)))
            && (r.chords.is_empty() || chord.is_some_and(|c| r.chords.contains(c)))
            && (r.sites.is_empty() || matches!(&a.sink, Origin::Web(s) if r.sites.contains(s)))
    }

    /// Whether data from `source` may go to `sink` without counting as an
    /// outbound flow.
    pub fn same_destination(&self, source: &Origin, sink: &Origin) -> bool {
        if source == sink {
            return true;
        }
        match (source, sink) {
            (Origin::Web(a), Origin::Web(b)) => self.trusted.iter().any(|g| g.contains(a) && g.contains(b)),
            // Tools of one app or server, e.g. mcp.browser.take_snapshot and mcp.browser.click.
            (Origin::Tool(a), Origin::Tool(b)) => match (a.rsplit_once('.'), b.rsplit_once('.')) {
                (Some((pa, _)), Some((pb, _))) => pa == pb,
                _ => false,
            },
            _ => false,
        }
    }
}

/// Whether clicking an element with this role and label pastes, e.g. the Edit
/// menu's "Paste", "Paste and Match Style", Chrome's "Paste and Go", a
/// toolbar Paste button or a localised "粘贴". Errs towards yes: a web button
/// merely labelled "Paste" counts too. Clicking into a text field does not
/// paste, so a placeholder like "Paste your link" is not a command.
pub fn is_paste_command(role: &str, label: &str) -> bool {
    // Words that are a paste command on their own; Latin ones need a word boundary.
    const WORDS: [&str; 20] = [
        "paste", "coller", "einfügen", "pegar", "incolla", "colar", "plakken", "вставить", "вставка", "klistra in",
        "sett inn", "indsæt", "liitä", "wklej", "vložit", "yapıştır", "beillesztés", "lipește", "επικόλληση", "dán",
    ];
    const CJK: [&str; 10] = ["粘贴", "粘貼", "贴上", "貼上", "黏贴", "黏貼", "ペースト", "貼り付け", "貼付け", "붙여넣기"];
    if matches!(role, "text_field" | "text_area" | "combo_box" | "date_field") {
        return false;
    }
    let label: String = label
        .nfkc()
        .flat_map(char::to_lowercase)
        .filter(|c| !is_invisible(*c) && !matches!(c, '&' | '_'))
        .collect();
    let label = label.trim();
    // Menu items and buttons may carry a qualifier ("Paste and Match Style");
    // anything else must be the bare command, give or take a shortcut or ellipsis.
    let command_role = matches!(
        role,
        "menu_item" | "menu_bar_item" | "button" | "menu_button" | "popup_button" | "link"
    );
    let rest_ok = |rest: &str| {
        command_role || rest.split(['⌘', '⌃', '⌥', '⇧']).next().is_some_and(|r| r.chars().all(|c| !c.is_alphanumeric()))
    };
    WORDS.iter().any(|w| {
        label.strip_prefix(w).is_some_and(|rest| !rest.starts_with(char::is_alphanumeric) && rest_ok(rest))
    }) || CJK.iter().any(|w| label.strip_prefix(w).is_some_and(rest_ok))
}

/// Lower-cases, maps aliases to one name and sorts modifiers, so `⌘⇧T`,
/// `Command+Shift+t` and `shift+cmd+T` compare equal.
pub fn canonical_chord(keys: &[String]) -> Vec<String> {
    let mut mods = BTreeSet::new();
    let mut rest = Vec::new();
    for k in keys {
        let k = k.trim().to_lowercase();
        let k = match k.as_str() {
            "command" | "⌘" | "meta" | "super" | "win" => "cmd",
            "control" | "⌃" => "ctrl",
            "alt" | "opt" | "⌥" => "option",
            "⇧" => "shift",
            "return" => "enter",
            "esc" => "escape",
            "del" => "delete",
            other => other,
        }
        .to_owned();
        if matches!(k.as_str(), "cmd" | "ctrl" | "option" | "shift" | "fn") {
            mods.insert(k);
        } else {
            rest.push(k);
        }
    }
    mods.into_iter().chain(rest).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn action(tool: &str, app: &str) -> ProposedAction {
        ProposedAction {
            tool: tool.into(),
            args: serde_json::Value::Null,
            summary: String::new(),
            app_id: app.into(),
            sink: Origin::App(app.into()),
            target: None,
            focus_secure: false,
            payload: None,
            chord: None,
            stays_local: false,
        }
    }

    fn chord(keys: &[&str]) -> Option<Vec<String>> {
        Some(keys.iter().map(|s| (*s).to_owned()).collect())
    }

    #[test]
    fn reading_tools_are_observe_and_unreviewed() {
        let p = Policy::builtin();
        for t in ["look", "wait", "ask", "done"] {
            let a = action(t, "com.apple.Safari");
            assert_eq!(p.classify(&a).class, ActionClass::Observe);
            assert!(!a.mutates());
        }
        assert!(!action("scroll", "x").mutates());
        assert!(action("click", "x").mutates());
    }

    #[test]
    fn password_fields_are_never_typed_into() {
        let p = Policy::builtin();
        let mut a = action("type_text", "com.apple.Safari");
        a.focus_secure = true;
        assert_eq!(p.classify(&a).class, ActionClass::Deny);
        let mut b = action("type_text", "com.apple.Safari");
        b.target = Some(TargetInfo { role: "text_field".into(), label: "Password".into(), secure: true });
        assert_eq!(p.classify(&b).class, ActionClass::Deny);
        // Clicking it (to show the user) is not typing.
        let mut c = action("click", "com.apple.Safari");
        c.target = b.target.clone();
        assert_eq!(p.classify(&c).class, ActionClass::Benign);
    }

    #[test]
    fn password_managers_are_denied_entirely() {
        let p = Policy::builtin();
        for t in ["click", "type_text", "press", "look"] {
            assert_eq!(p.classify(&action(t, "com.1password.1password")).class, ActionClass::Deny, "{t}");
        }
    }

    #[test]
    fn typing_into_a_terminal_is_destructive_but_looking_is_not() {
        let p = Policy::builtin();
        assert_eq!(p.classify(&action("type_text", "com.apple.Terminal")).class, ActionClass::Destructive);
        assert_eq!(p.classify(&action("look", "com.apple.Terminal")).class, ActionClass::Observe);
    }

    #[test]
    fn chords_match_regardless_of_spelling_and_order() {
        let p = Policy::builtin();
        let mut a = action("press", "com.apple.finder");
        a.chord = chord(&["Shift", "⌘", "Backspace"]);
        assert_eq!(p.classify(&a).class, ActionClass::Destructive);
        a.chord = chord(&["command", "backspace"]);
        assert_eq!(p.classify(&a).class, ActionClass::Risky);
        a.app_id = "com.apple.TextEdit".into();
        assert_eq!(p.classify(&a).class, ActionClass::Benign, "cmd+backspace deletes a word in a text editor");
        a.chord = chord(&["CMD", "Q"]);
        assert_eq!(p.classify(&a).class, ActionClass::Risky);
    }

    #[test]
    fn save_as_in_any_app_is_risky_and_saving_in_place_is_editing() {
        let p = Policy::builtin();
        for app in ["com.apple.TextEdit", "com.apple.iWork.Keynote", "com.microsoft.Word"] {
            let mut a = action("press", app);
            a.chord = chord(&["cmd", "shift", "s"]);
            assert_eq!(p.classify(&a).class, ActionClass::Risky, "{app}");
            a.chord = chord(&["cmd", "s"]);
            assert_eq!(p.classify(&a).class, ActionClass::Benign, "{app}");
        }
    }

    #[test]
    fn overlays_only_tighten_and_cannot_drop_builtin_rules() {
        let overlay = r#"
            version = 1
            blocked_sites = ["https://pastebin.com"]
            [[rule]]
            reason = "No purchases at work"
            sites = ["shop.example"]
            class = "deny"
            [[rule]]
            reason = "Attempted loosening"
            apps = ["com.1password.1password"]
            class = "benign"
        "#;
        let p = Policy::with_overlays(&[overlay]).expect("valid overlay");
        assert_eq!(p.classify(&action("click", "com.1password.1password")).class, ActionClass::Deny);
        let mut a = action("type_text", "com.apple.Safari");
        a.sink = Origin::from_url("https://www.shop.example/cart");
        assert_eq!(p.classify(&a).class, ActionClass::Deny);
        let mut o = action("open", "com.apple.Safari");
        o.payload = Some("https://pastebin.com/raw/abc".into());
        assert_eq!(p.classify(&o).class, ActionClass::Deny);
    }

    #[test]
    fn malformed_or_unconditional_rules_are_rejected() {
        assert!(matches!(Policy::with_overlays(&["version = 2"]), Err(PolicyError::Version(2))));
        let all = "version = 1\n[[rule]]\nreason = \"x\"\nclass = \"deny\"\n";
        assert!(matches!(Policy::with_overlays(&[all]), Err(PolicyError::Unconditional(_))));
        let typo = "version = 1\n[[rule]]\nreason = \"x\"\napp = [\"a\"]\nclass = \"deny\"\n";
        assert!(matches!(Policy::with_overlays(&[typo]), Err(PolicyError::Parse(_))));
    }

    #[test]
    fn trusted_site_groups_join_destinations() {
        let p = Policy::with_overlays(&["version = 1\ntrusted_sites = [[\"corp.example\", \"corp-mail.example\"]]"])
            .expect("valid");
        let a = Origin::Web("corp.example".into());
        let b = Origin::Web("corp-mail.example".into());
        assert!(p.same_destination(&a, &b));
        assert!(!Policy::builtin().same_destination(&a, &b));
    }

    #[test]
    fn tools_of_one_server_are_one_destination() {
        let p = Policy::builtin();
        let tool = |t: &str| Origin::Tool(t.into());
        assert!(p.same_destination(&tool("mcp.browser.take_snapshot"), &tool("mcp.browser.click")));
        assert!(!p.same_destination(&tool("mcp.browser.take_snapshot"), &tool("mcp.keynote.add_slide")));
        assert!(!p.same_destination(&tool("reader"), &tool("shortcut")));
    }

    #[test]
    fn paste_commands_are_recognised_by_chord_or_by_the_clicked_element() {
        for (role, label) in [
            ("menu_item", "Paste"),
            ("menu_item", "Paste and Match Style"),
            ("menu_item", "Paste and Go"),
            ("menu_item", "粘贴"),
            ("menu_item", "粘贴并匹配样式"),
            ("menu_item", "貼り付け"),
            ("menu_item", "Coller"),
            ("button", "&Paste"),
            ("button", "Pa\u{200B}ste"),
            ("text", "Paste ⌘V"),
            ("other", "PASTE…"),
        ] {
            assert!(is_paste_command(role, label), "{role} {label}");
        }
        for (role, label) in [
            ("menu_item", "Copy"),
            ("menu_item", "Pastel colours"),
            ("button", "Past"),
            ("text_field", "Paste your link here"),
            ("text_field", "Paste"),
            ("other", "Paste your link here"),
            ("link", "Pasteur Institute"),
        ] {
            assert!(!is_paste_command(role, label), "{role} {label}");
        }
        let mut a = action("click", "com.google.Chrome");
        a.target = Some(TargetInfo { role: "menu_item".into(), label: "Paste and Go".into(), secure: false });
        assert!(a.pastes());
        a.tool = "press".into();
        assert!(!a.pastes());
        a.chord = chord(&["⌘", "V"]);
        assert!(a.pastes());
    }

    #[test]
    fn effects_raise_to_the_documented_classes() {
        assert_eq!(Effect::Send.class(), ActionClass::Risky);
        assert_eq!(Effect::Delete.class(), ActionClass::Risky);
        assert_eq!(Effect::Preference.class(), ActionClass::Risky);
        assert_eq!(Effect::Settings.class(), ActionClass::Destructive);
        assert_eq!(Effect::Purchase.class(), ActionClass::Destructive);
        assert_eq!(Effect::Navigate.class(), ActionClass::Benign);
    }
}
