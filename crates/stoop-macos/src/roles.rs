//! Accessibility role/action mapping and text hygiene. Pure logic.

use stoop_platform::ElementAction;

pub(crate) const SECURE_TEXT_FIELD: &str = "AXSecureTextField";

/// Maps an `AXRole` (+ `AXSubrole`) to the platform-neutral role name.
pub(crate) use stoop_platform::util::clean_text;

pub(crate) fn neutral_role(role: &str, subrole: Option<&str>) -> &'static str {
    match subrole {
        Some(SECURE_TEXT_FIELD) => return "text_field",
        Some("AXSearchField") => return "search_field",
        Some("AXTabButton") => return "tab",
        Some("AXSwitch") | Some("AXToggle") => return "switch",
        Some("AXCloseButton")
        | Some("AXMinimizeButton")
        | Some("AXZoomButton")
        | Some("AXFullScreenButton") => return "button",
        _ => {}
    }
    match role {
        "AXButton" => "button",
        "AXCheckBox" => "checkbox",
        "AXRadioButton" => "radio",
        "AXTextField" | SECURE_TEXT_FIELD => "text_field",
        "AXTextArea" => "text_area",
        "AXComboBox" => "combo_box",
        "AXPopUpButton" => "popup_button",
        "AXMenuButton" => "menu_button",
        "AXLink" => "link",
        "AXMenuItem" => "menu_item",
        "AXMenuBarItem" => "menu_bar_item",
        "AXMenu" => "menu",
        "AXMenuBar" => "menu_bar",
        "AXTabGroup" => "tab_group",
        "AXSlider" => "slider",
        "AXIncrementor" | "AXStepper" => "stepper",
        "AXStaticText" => "text",
        "AXHeading" => "heading",
        "AXImage" => "image",
        "AXCell" => "cell",
        "AXRow" => "row",
        "AXColumn" => "column",
        "AXList" => "list",
        "AXTable" => "table",
        "AXOutline" => "outline",
        "AXDisclosureTriangle" => "disclosure",
        "AXColorWell" => "color_well",
        "AXDateField" | "AXTimeField" => "date_field",
        "AXWebArea" => "web_area",
        "AXToolbar" => "toolbar",
        "AXGroup" | "AXSplitGroup" | "AXLayoutArea" | "AXLayoutItem" | "AXGrid" | "AXMatte" => {
            "group"
        }
        "AXScrollArea" => "scroll_area",
        "AXScrollBar" => "scroll_bar",
        "AXSplitter" => "splitter",
        "AXWindow" => "window",
        "AXSheet" => "sheet",
        "AXDrawer" => "drawer",
        "AXPopover" => "popover",
        "AXProgressIndicator" | "AXBusyIndicator" => "progress",
        "AXValueIndicator" | "AXLevelIndicator" | "AXRelevanceIndicator" => "indicator",
        _ => "other",
    }
}

pub(crate) fn is_secure(role: &str, subrole: Option<&str>) -> bool {
    role == SECURE_TEXT_FIELD || subrole == Some(SECURE_TEXT_FIELD)
}

/// Whether an element is worth reporting to the model. Layout containers are
/// skipped unless they are both labelled and actionable.
pub(crate) fn is_reportable(neutral: &str, has_label: bool, actionable: bool) -> bool {
    match neutral {
        "group" | "scroll_area" | "scroll_bar" | "splitter" | "window" | "web_area"
        | "menu_bar" | "list" | "table" | "outline" | "column" | "row" | "other" => {
            has_label && actionable
        }
        "text" | "image" | "heading" | "cell" | "progress" | "indicator" => has_label,
        _ => true,
    }
}

/// Roles whose `AXValue` is user-facing state worth reporting.
pub(crate) fn reports_value(neutral: &str) -> bool {
    matches!(
        neutral,
        "text_field"
            | "search_field"
            | "text_area"
            | "combo_box"
            | "checkbox"
            | "radio"
            | "switch"
            | "slider"
            | "stepper"
            | "popup_button"
            | "date_field"
            | "tab"
            | "disclosure"
            | "progress"
            | "indicator"
    )
}

/// Roles whose `AXValue` is read: reported state, and the words of static
/// text and headings, which carry them there rather than in a title.
pub(crate) fn reads_value(neutral: &str) -> bool {
    reports_value(neutral) || matches!(neutral, "text" | "heading")
}

/// Roles for which `AXFocused` is meaningful to set.
pub(crate) fn focusable(neutral: &str) -> bool {
    matches!(
        neutral,
        "text_field" | "search_field" | "text_area" | "combo_box" | "date_field" | "web_area"
    )
}

pub(crate) fn map_action(ax_action: &str) -> Option<ElementAction> {
    Some(match ax_action {
        "AXPress" | "AXConfirm" | "AXPick" | "AXOpen" => ElementAction::Press,
        "AXShowMenu" => ElementAction::ShowMenu,
        "AXIncrement" => ElementAction::Increment,
        "AXDecrement" => ElementAction::Decrement,
        _ => return None,
    })
}

/// AX action names to try, in order, for a neutral action. `Focus` is not an
/// AX action; it is performed by setting `AXFocused`.
pub(crate) fn ax_actions_for(action: &ElementAction) -> &'static [&'static str] {
    match action {
        ElementAction::Press => &["AXPress", "AXConfirm", "AXPick", "AXOpen"],
        ElementAction::ShowMenu => &["AXShowMenu"],
        ElementAction::Increment => &["AXIncrement"],
        ElementAction::Decrement => &["AXDecrement"],
        ElementAction::Focus => &[],
    }
}

/// Normalises a document URL for reporting: removes embedded credentials
/// (`user:pass@`). Returns `None` for empty or non-URL strings.
pub(crate) fn sanitize_url(raw: &str) -> Option<String> {
    let raw = raw.trim();
    let (scheme, rest) = raw.split_once(':')?;
    if scheme.is_empty()
        || !scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        || !scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
        || raw.chars().any(char::is_control)
    {
        return None;
    }
    let Some(after) = rest.strip_prefix("//") else {
        return Some(raw.to_string());
    };
    let auth_end = after.find(['/', '?', '#']).unwrap_or(after.len());
    let (authority, tail) = after.split_at(auth_end);
    let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    Some(format!("{scheme}://{host}{tail}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_roles_and_subroles() {
        assert_eq!(neutral_role("AXButton", None), "button");
        assert_eq!(
            neutral_role("AXTextField", Some(SECURE_TEXT_FIELD)),
            "text_field"
        );
        assert_eq!(
            neutral_role("AXTextField", Some("AXSearchField")),
            "search_field"
        );
        assert_eq!(neutral_role("AXRadioButton", Some("AXTabButton")), "tab");
        assert_eq!(neutral_role("AXCheckBox", Some("AXSwitch")), "switch");
        assert_eq!(neutral_role("AXSplitGroup", None), "group");
        assert_eq!(neutral_role("AXSomethingNew", None), "other");
    }

    #[test]
    fn secure_detection_uses_role_or_subrole() {
        assert!(is_secure("AXTextField", Some(SECURE_TEXT_FIELD)));
        assert!(is_secure(SECURE_TEXT_FIELD, None));
        assert!(!is_secure("AXTextField", None));
        assert!(!is_secure("AXTextField", Some("AXSearchField")));
    }

    #[test]
    fn reportability() {
        assert!(is_reportable("button", false, false));
        assert!(!is_reportable("group", true, false));
        assert!(is_reportable("group", true, true));
        assert!(!is_reportable("text", false, false));
        assert!(is_reportable("text", true, false));
    }

    #[test]
    fn action_mapping_round_trips() {
        for a in [
            ElementAction::Press,
            ElementAction::ShowMenu,
            ElementAction::Increment,
            ElementAction::Decrement,
        ] {
            let first = ax_actions_for(&a)[0];
            assert_eq!(map_action(first), Some(a));
        }
        assert_eq!(map_action("AXRaise"), None);
        assert!(ax_actions_for(&ElementAction::Focus).is_empty());
    }

    #[test]
    fn sanitizes_urls() {
        assert_eq!(
            sanitize_url("https://user:pw@example.com/a?b=1#c").as_deref(),
            Some("https://example.com/a?b=1#c")
        );
        assert_eq!(
            sanitize_url("https://example.com").as_deref(),
            Some("https://example.com")
        );
        assert_eq!(
            sanitize_url("file:///Users/x/doc.txt").as_deref(),
            Some("file:///Users/x/doc.txt")
        );
        assert_eq!(
            sanitize_url("mailto:a@b.c").as_deref(),
            Some("mailto:a@b.c")
        );
        assert_eq!(sanitize_url("not a url"), None);
        assert_eq!(sanitize_url("1http://x"), None);
        assert_eq!(sanitize_url(""), None);
    }
}
