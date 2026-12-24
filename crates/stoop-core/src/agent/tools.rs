//! The agent's tools (design §7.1): schemas offered to the model and the
//! parsing of its calls.

use serde_json::{Value, json};
use stoop_platform::{ElementId, MouseButton};

use crate::model::{ToolCall, ToolSpec};

/// What an action points at: an accessibility element, or a pixel in the
/// screenshot the model was shown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    Element(ElementId),
    Pixel { x: f64, y: f64 },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Tool {
    Click { target: Target, button: MouseButton, count: u8 },
    Drag { from: Target, to: Target },
    Scroll { target: Option<Target>, dx: f64, dy: f64 },
    TypeText { text: String, target: Option<Target> },
    /// Change some words of a text and nothing else.
    ReplaceText { target: Target, find: String, replace: String },
    Press { keys: Vec<String> },
    Open { target: String },
    /// Bring a listed window's app to the front; its number in the outline.
    Switch { window: u32 },
    /// Press a button of a dialog, which need not be in front.
    Answer { app: String, button: String },
    AppAction { id: String, input: Option<String> },
    Recall { query: String },
    /// Read the next part of the latest tool result that was too long to show whole.
    More,
    Point { target: Target, label: String },
    /// Record or revise the steps of the task; kept in view with each screen.
    Plan { steps: Vec<PlanStep> },
    Wait { seconds: f64 },
    Ask { question: String },
    Done { summary: String },
}

impl Tool {
    pub fn name(&self) -> &'static str {
        match self {
            Tool::Click { button: MouseButton::Right, .. } => "right_click",
            Tool::Click { count: 2, .. } => "double_click",
            Tool::Click { .. } => "click",
            Tool::Drag { .. } => "drag",
            Tool::Scroll { .. } => "scroll",
            Tool::TypeText { .. } => "type_text",
            Tool::ReplaceText { .. } => "replace_text",
            Tool::Press { .. } => "press",
            Tool::Open { .. } => "open",
            Tool::Switch { .. } => "switch",
            Tool::Answer { .. } => "answer",
            Tool::AppAction { .. } => "app_action",
            Tool::Recall { .. } => "recall",
            Tool::More => "more",
            Tool::Point { .. } => "point",
            Tool::Plan { .. } => "plan",
            Tool::Wait { .. } => "wait",
            Tool::Ask { .. } => "ask",
            Tool::Done { .. } => "done",
        }
    }
}

/// One step of the model's plan for a task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanStep {
    pub step: String,
    pub done: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid call to {tool}: {reason}")]
pub struct ToolError {
    pub tool: String,
    pub reason: String,
}

fn err(tool: &str, reason: impl Into<String>) -> ToolError {
    ToolError { tool: tool.to_owned(), reason: reason.into() }
}

const TARGET_SCHEMA_DESC: &str =
    "What is written on the element, such as \"Save\", or button \"Save\" to be exact: it is found on the screen of that moment and \
waited for. Or its id from the latest outline, such as \"e12\", when names are not enough, or {\"x\":..,\"y\":..} in screenshot pixels.";

fn target_schema() -> Value {
    json!({
        "description": TARGET_SCHEMA_DESC,
        "anyOf": [
            { "type": "string" },
            { "type": "object", "properties": { "x": { "type": "number" }, "y": { "type": "number" } }, "required": ["x", "y"] }
        ]
    })
}

fn spec(name: &str, description: &str, properties: Value, required: &[&str]) -> ToolSpec {
    ToolSpec {
        name: name.to_owned(),
        description: description.to_owned(),
        parameters: json!({ "type": "object", "properties": properties, "required": required, "additionalProperties": false }),
    }
}

/// What the platform can do, and so which tools the model is offered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ToolSet {
    /// The screen can be captured, so targets can be resolved and shown.
    pub see: bool,
    /// Pointer and keyboard input can be injected, and the user can take
    /// over or stop the agent with their own input.
    pub drive: bool,
    pub app_actions: bool,
    /// Remembered facts and past conversations can be searched.
    pub memory: bool,
    /// App tools return results, which may be too long to show at once.
    pub results: bool,
    /// There is a way to mark a place on the screen.
    pub point: bool,
}

impl ToolSet {
    pub fn offers(&self, name: &str) -> bool {
        match name {
            "click" | "double_click" | "right_click" | "drag" | "type_text" | "replace_text" | "press" | "scroll" | "answer" => self.see && self.drive,
            "wait" | "switch" => self.see,
            "point" => self.see && self.point,
            "app_action" => self.app_actions,
            "recall" => self.memory,
            "more" => self.results,
            _ => true,
        }
    }
}

/// Tool schemas for what the platform can do.
pub fn specs(set: ToolSet) -> Vec<ToolSpec> {
    let t = target_schema();
    let all = vec![
        spec("click", "Click an element or point. Not for entering text or digits: use type_text for those.", json!({ "target": t }), &["target"]),
        spec("double_click", "Double-click an element or point.", json!({ "target": t }), &["target"]),
        spec("right_click", "Right-click (context menu) an element or point.", json!({ "target": t }), &["target"]),
        spec("drag", "Drag from one place to another.", json!({ "from": t, "to": t }), &["from", "to"]),
        spec(
            "scroll",
            "Scroll at an element or point (or the pointer). dy > 0 scrolls down; units are lines.",
            json!({ "target": t, "dx": { "type": "number" }, "dy": { "type": "number" } }),
            &["dy"],
        ),
        spec(
            "type_text",
            "Type text or numbers with the keyboard, all at once, into the target or, without one, into the app in front. Also for apps with keys on the screen: a calculator takes the whole sum, such as 12*7=",
            json!({ "text": { "type": "string" }, "target": t }),
            &["text"],
        ),
        spec(
            "replace_text",
            "Change words in a text that is already there, such as a text_area, and nothing else in it: to correct, \
reword or remove them. find is copied exactly from the text and must be there once; replace may be empty.",
            json!({ "target": t, "find": { "type": "string" }, "replace": { "type": "string" } }),
            &["target", "find", "replace"],
        ),
        spec(
            "press",
            "Press a key or chord, e.g. [\"cmd\",\"t\"], [\"return\"], [\"escape\"].",
            json!({ "keys": { "type": "array", "items": { "type": "string" }, "minItems": 1 } }),
            &["keys"],
        ),
        spec("open", "Open an application by name or a URL.", json!({ "target": { "type": "string" } }), &["target"]),
        spec(
            "switch",
            "Bring one of the listed windows, such as \"w2\", and its app to the front, to work in it.",
            json!({ "window": { "type": "string", "description": "Its id, or its app or title." } }),
            &["window"],
        ),
        spec(
            "answer",
            "Press a button of a message that is waiting for an answer, as listed under the windows. Its app need not be in front.",
            json!({ "app": { "type": "string" }, "button": { "type": "string" } }),
            &["app", "button"],
        ),
        spec(
            "point",
            "Mark a thing on the screen for a few seconds, with a word or two beside it, and do nothing to it: for when the user asks where something is, or wants to do it themselves.",
            json!({ "target": t, "label": { "type": "string" } }),
            &["target", "label"],
        ),
        spec(
            "wait",
            "Wait for the screen to change (for a page or app to load).",
            json!({
                "seconds": { "type": "number", "minimum": 0.1, "maximum": 10 },
                "for": { "type": "string", "description": "Words to wait for on the screen, for as long as 10 seconds." }
            }),
            &[],
        ),
        spec(
            "plan",
            "Write down the steps of a task with several parts before starting, and call it again with the whole \
list to mark steps done or revise them. The latest plan is shown to you with each screen.",
            json!({ "steps": { "type": "array", "minItems": 1, "items": {
                "type": "object",
                "properties": { "step": { "type": "string" }, "done": { "type": "boolean" } },
                "required": ["step", "done"],
                "additionalProperties": false,
            } } }),
            &["steps"],
        ),
        spec(
            "ask",
            "Ask the user a question and stop until they answer.",
            json!({ "question": { "type": "string" } }),
            &["question"],
        ),
        spec(
            "done",
            "Finish the task. The summary is spoken to the user; one short sentence.",
            json!({ "summary": { "type": "string" } }),
            &["summary"],
        ),
        spec(
            "app_action",
            "Run one of the listed app actions; input is text or JSON as the action's description says. \
Prefer it over driving the UI when one fits.",
            json!({ "id": { "type": "string" }, "input": { "type": "string" } }),
            &["id"],
        ),
        spec(
            "recall",
            "Search what you remember about the user and earlier conversations, when the request depends on it \
(\"my usual\", \"what we discussed\", a person or place of theirs).",
            json!({ "query": { "type": "string" } }),
            &["query"],
        ),
        spec("more", "Read the next part of the latest tool result that was too long to show whole.", json!({}), &[]),
    ];
    all.into_iter().filter(|s| set.offers(&s.name)).collect()
}

/// The tool name an app action with its own schema is offered under, e.g.
/// `mcp__browser__click` for `mcp.browser.click` (tool names allow only
/// letters, digits, `_` and `-`).
pub fn native_name(id: &str) -> String {
    let name: String = id
        .split('.')
        .map(|part| part.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect::<String>())
        .collect::<Vec<_>>()
        .join("__");
    name.chars().take(64).collect()
}

/// Parses arguments tolerantly: models often emit almost-JSON.
fn args(call: &ToolCall) -> Result<Value, ToolError> {
    let raw = call.arguments.trim();
    let raw = if raw.is_empty() { "{}" } else { raw };
    let v = serde_json::from_str(raw)
        .or_else(|_| llm_json::loads(raw, &llm_json::RepairOptions::default()))
        .map_err(|e| err(&call.name, format!("arguments are not JSON: {e}")))?;
    match v {
        Value::Object(_) => Ok(v),
        _ => Err(err(&call.name, "arguments must be an object")),
    }
}

/// "w2", "W2", "2" or 2.
fn window_number(tool: &str, v: Option<&Value>) -> Result<u32, ToolError> {
    let n = match v {
        Some(Value::String(s)) => s.trim().strip_prefix(['w', 'W']).unwrap_or(s.trim()).parse::<u32>().ok(),
        Some(Value::Number(n)) => n.as_u64().and_then(|n| u32::try_from(n).ok()),
        _ => None,
    };
    n.ok_or_else(|| err(tool, "window must be a window id from the outline, such as \"w2\""))
}

pub(super) fn parse_target(tool: &str, v: &Value) -> Result<Target, ToolError> {
    match v {
        Value::String(s) => {
            let s = s.trim();
            let digits = s.strip_prefix(['e', 'E']).unwrap_or(s);
            if let Ok(n) = digits.parse::<u32>() {
                return Ok(Target::Element(ElementId(n)));
            }
            // "x,y" or "(x, y)"
            let nums: Vec<f64> =
                s.trim_matches(['(', ')', '[', ']']).split(',').filter_map(|p| p.trim().parse().ok()).collect();
            match nums.as_slice() {
                [x, y] => Ok(Target::Pixel { x: *x, y: *y }),
                _ => Err(err(tool, format!("unknown target {s:?}; use an element id like \"e12\" or {{\"x\":..,\"y\":..}}"))),
            }
        }
        Value::Number(n) => n
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .map(|n| Target::Element(ElementId(n)))
            .ok_or_else(|| err(tool, "invalid element id")),
        Value::Object(o) => match (o.get("x").and_then(Value::as_f64), o.get("y").and_then(Value::as_f64)) {
            (Some(x), Some(y)) => Ok(Target::Pixel { x, y }),
            _ => match o.get("id").or_else(|| o.get("element")) {
                Some(inner) => parse_target(tool, inner),
                None => Err(err(tool, "target object needs x and y")),
            },
        },
        Value::Array(a) => match (a.first().and_then(Value::as_f64), a.get(1).and_then(Value::as_f64), a.len()) {
            (Some(x), Some(y), 2) => Ok(Target::Pixel { x, y }),
            _ => Err(err(tool, "target array must be [x, y]")),
        },
        _ => Err(err(tool, "missing target")),
    }
}

fn string(tool: &str, v: &Value, key: &str) -> Result<String, ToolError> {
    match v.get(key) {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Number(n)) => Ok(n.to_string()),
        _ => Err(err(tool, format!("missing string \"{key}\""))),
    }
}

fn number(v: &Value, key: &str) -> Option<f64> {
    match v.get(key)? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// A call to an app action offered as a tool of its own; its arguments are
/// the action's input.
pub fn parse_native(call: &ToolCall, id: &str) -> Result<Tool, ToolError> {
    let a = args(call)?;
    let input = a.as_object().is_some_and(|o| !o.is_empty()).then(|| a.to_string());
    Ok(Tool::AppAction { id: id.to_owned(), input })
}

pub fn parse(call: &ToolCall) -> Result<Tool, ToolError> {
    let name = call.name.as_str();
    let a = args(call)?;
    let target = |key: &str| a.get(key).map(|v| parse_target(name, v)).transpose();
    let need = |t: Option<Target>, key: &str| {
        t.ok_or_else(|| err(name, format!("missing \"{key}\": give the id of an element in the latest outline, such as \"e12\"")))
    };
    Ok(match name {
        "click" | "double_click" | "right_click" => Tool::Click {
            target: need(target("target")?, "target")?,
            button: if name == "right_click" { MouseButton::Right } else { MouseButton::Left },
            count: if name == "double_click" { 2 } else { 1 },
        },
        "drag" => Tool::Drag { from: need(target("from")?, "from")?, to: need(target("to")?, "to")? },
        "scroll" => Tool::Scroll {
            target: target("target")?,
            dx: number(&a, "dx").unwrap_or(0.0),
            dy: number(&a, "dy").ok_or_else(|| err(name, "missing \"dy\""))?,
        },
        "type_text" => Tool::TypeText { text: string(name, &a, "text")?, target: target("target")? },
        "replace_text" => Tool::ReplaceText {
            target: need(target("target")?, "target")?,
            find: string(name, &a, "find")?,
            replace: a.get("replace").and_then(Value::as_str).ok_or_else(|| err(name, "missing \"replace\""))?.to_owned(),
        },
        "press" => {
            let keys: Vec<String> = match a.get("keys") {
                Some(Value::Array(k)) => k.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect(),
                Some(Value::String(s)) => s.split(['+', ' ']).filter(|p| !p.is_empty()).map(str::to_owned).collect(),
                _ => Vec::new(),
            };
            if keys.is_empty() {
                return Err(err(name, "missing \"keys\""));
            }
            Tool::Press { keys }
        }
        "open" => Tool::Open { target: string(name, &a, "target")? },
        "switch" => Tool::Switch { window: window_number(name, a.get("window").or_else(|| a.get("target")))? },
        "answer" => Tool::Answer { app: string(name, &a, "app")?, button: string(name, &a, "button")? },
        "app_action" => Tool::AppAction {
            id: string(name, &a, "id")?,
            // Models often pass structured input as an object; actions take it as JSON text.
            input: match a.get("input") {
                Some(v @ (Value::Object(_) | Value::Array(_))) => Some(v.to_string()),
                _ => string(name, &a, "input").ok(),
            },
        },
        "recall" => Tool::Recall { query: string(name, &a, "query")? },
        "more" => Tool::More,
        "point" => Tool::Point { target: need(target("target")?, "target")?, label: string(name, &a, "label").unwrap_or_default() },
        "plan" => {
            let steps: Vec<PlanStep> = match a.get("steps") {
                Some(Value::Array(items)) => items
                    .iter()
                    .filter_map(|i| match i {
                        Value::String(s) => Some(PlanStep { step: s.clone(), done: false }),
                        Value::Object(o) => Some(PlanStep {
                            step: o.get("step").or_else(|| o.get("text")).and_then(Value::as_str)?.to_owned(),
                            done: o.get("done").and_then(Value::as_bool).unwrap_or(false),
                        }),
                        _ => None,
                    })
                    .map(|p| PlanStep { step: p.step.trim().to_owned(), ..p })
                    .filter(|p| !p.step.is_empty())
                    .collect(),
                _ => Vec::new(),
            };
            if steps.is_empty() {
                return Err(err(name, "steps must list at least one step"));
            }
            Tool::Plan { steps }
        }
        "wait" => Tool::Wait { seconds: number(&a, "seconds").unwrap_or(1.0).clamp(0.1, 10.0) },
        "ask" => Tool::Ask { question: string(name, &a, "question")? },
        "done" => Tool::Done { summary: string(name, &a, "summary").unwrap_or_default() },
        other => return Err(err(other, "no such tool")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, args: &str) -> ToolCall {
        ToolCall { id: "1".into(), name: name.into(), arguments: args.into() }
    }

    #[test]
    fn targets_accept_the_forms_models_emit() {
        let t = |a: &str| parse(&call("click", a)).map(|t| match t {
            Tool::Click { target, .. } => target,
            _ => Target::Pixel { x: -1.0, y: -1.0 },
        });
        assert_eq!(t(r#"{"target":"e12"}"#), Ok(Target::Element(ElementId(12))));
        assert_eq!(t(r#"{"target":12}"#), Ok(Target::Element(ElementId(12))));
        assert_eq!(t(r#"{"target":{"x":10,"y":20.5}}"#), Ok(Target::Pixel { x: 10.0, y: 20.5 }));
        assert_eq!(t(r#"{"target":[10,20]}"#), Ok(Target::Pixel { x: 10.0, y: 20.0 }));
        assert_eq!(t(r#"{"target":"(10, 20)"}"#), Ok(Target::Pixel { x: 10.0, y: 20.0 }));
        // Trailing comma and single quotes are repaired.
        assert_eq!(t("{'target': 'e3',}"), Ok(Target::Element(ElementId(3))));
        assert!(t(r#"{"target":"the blue button"}"#).is_err());
        assert!(t("{}").is_err());
    }

    #[test]
    fn calls_map_to_tools() {
        assert_eq!(
            parse(&call("right_click", r#"{"target":"e1"}"#)),
            Ok(Tool::Click { target: Target::Element(ElementId(1)), button: MouseButton::Right, count: 1 })
        );
        assert_eq!(parse(&call("press", r#"{"keys":"cmd+shift+t"}"#)), Ok(Tool::Press { keys: vec!["cmd".into(), "shift".into(), "t".into()] }));
        assert_eq!(parse(&call("wait", r#"{"seconds":99}"#)), Ok(Tool::Wait { seconds: 10.0 }));
        assert!(parse(&call("rm_rf", "{}")).is_err());
        assert!(parse(&call("press", r#"{"keys":[]}"#)).is_err());
        assert!(parse(&call("type_text", "[1,2]")).is_err());
        let action = |a: &str| match parse(&call("app_action", a)) {
            Ok(Tool::AppAction { input, .. }) => input,
            _ => Some("not an app_action".into()),
        };
        assert_eq!(action(r#"{"id":"keynote.slide","input":{"slide":3}}"#), Some(r#"{"slide":3}"#.into()));
        assert_eq!(action(r#"{"id":"keynote.slide","input":3}"#), Some("3".into()));
        assert_eq!(action(r#"{"id":"keynote.deck"}"#), None);
    }

    #[test]
    fn native_app_action_calls_carry_their_arguments_as_input() {
        assert_eq!(native_name("mcp.browser.take_screenshot"), "mcp__browser__take_screenshot");
        assert_eq!(native_name("mcp.my server.a/b"), "mcp__my_server__a_b");
        let input = |a: &str| match parse_native(&call("mcp__deck__add", a), "mcp.deck.add") {
            Ok(Tool::AppAction { id, input }) if id == "mcp.deck.add" => input,
            _ => Some("wrong".into()),
        };
        assert_eq!(input(r#"{"title":"Dance"}"#), Some(r#"{"title":"Dance"}"#.into()));
        assert_eq!(input("{}"), None);
        assert_eq!(input(""), None);
    }

    #[test]
    fn plans_parse_with_done_marks_and_bare_strings() {
        assert_eq!(
            parse(&call("plan", r#"{"steps":[{"step":"Read the page","done":true},"Write the note",{"step":"  "}]}"#)),
            Ok(Tool::Plan {
                steps: vec![
                    PlanStep { step: "Read the page".into(), done: true },
                    PlanStep { step: "Write the note".into(), done: false },
                ]
            })
        );
        assert!(parse(&call("plan", r#"{"steps":[]}"#)).is_err());
    }

    #[test]
    fn app_action_is_offered_only_when_the_platform_has_them() {
        let mac = ToolSet { see: true, drive: true, app_actions: false, memory: false, results: false, point: false };
        assert!(!specs(mac).iter().any(|s| s.name == "app_action"));
        assert!(specs(ToolSet { app_actions: true, ..mac }).iter().any(|s| s.name == "app_action"));
    }
}
