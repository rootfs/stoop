use super::*;

fn fake(extra: impl FnOnce(&mut ServerConfig)) -> ServerConfig {
    let mut c = ServerConfig {
        name: "deck".into(),
        command: "python3".into(),
        args: vec![concat!(env!("CARGO_MANIFEST_DIR"), "/src/fake_server.py").into()],
        env: BTreeMap::new(),
        cwd: None,
        app: None,
        roots: vec![],
        tools: vec![],
        deny: vec!["shell".into()],
        trust_annotations: true,
        timeout_secs: 20,
    };
    extra(&mut c);
    c
}

async fn start(c: ServerConfig) -> McpActions {
    let (a, failed) = McpActions::start(&Config { servers: vec![c] }).await;
    assert!(failed.is_empty(), "{failed:?}");
    a
}

#[tokio::test]
async fn tools_become_app_actions_and_denied_ones_are_hidden() {
    let a = start(fake(|c| c.app = Some("com.example.deck".into()))).await;
    let list = a.list().await.unwrap_or_default();
    assert!(list.iter().all(|x| x.app.as_deref() == Some("com.example.deck")), "each tool works on the server's app");
    let ids: Vec<&str> = list.iter().map(|x| x.id.as_str()).collect();
    assert_eq!(ids, ["mcp.deck.read_deck", "mcp.deck.add_slide", "mcp.deck.env", "mcp.deck.fail", "mcp.deck.roots"]);
    let add = list.iter().find(|x| x.id == "mcp.deck.add_slide");
    assert_eq!(add.map(|x| x.description.as_str()), Some("Add a slide."));
    let schema = add.and_then(|x| x.input_schema.clone()).unwrap_or_default();
    assert_eq!(schema["required"], serde_json::json!(["title"]), "the server's own schema is offered");
    assert!(a.run("mcp.deck.shell", None).await.is_err());
}

#[tokio::test]
async fn arguments_are_the_json_object_the_schema_describes() {
    let a = start(fake(|_| {})).await;
    assert_eq!(
        a.run("mcp.deck.add_slide", Some(r#"{"title":"Dance"}"#.into())).await.ok().as_deref(),
        Some("added Dance")
    );
    assert!(matches!(a.run("mcp.deck.add_slide", Some("Waggle".into())).await, Err(PlatformError::Refused(_))));
}

#[tokio::test]
async fn a_tool_error_is_an_error() {
    let a = start(fake(|_| {})).await;
    assert!(matches!(a.run("mcp.deck.fail", None).await, Err(PlatformError::Refused(_))));
}

#[tokio::test]
async fn the_servers_annotations_say_what_reads_and_what_destroys() {
    let a = start(fake(|_| {})).await;
    assert!(a.read_only("mcp.deck.read_deck") && !a.hold("mcp.deck.read_deck"));
    assert!(!a.read_only("mcp.deck.add_slide") && !a.hold("mcp.deck.add_slide"), "unannotated: judged by its description");
    assert!(a.hold("mcp.deck.fail"), "declared destructive");
    assert!(a.hold("mcp.deck.nonexistent"));
    assert!(a.stays_local("mcp.deck.add_slide"), "declared closed-world");
    assert!(!a.stays_local("mcp.deck.env") && !a.stays_local("mcp.deck.nonexistent"), "open world unless declared");

    let a = start(fake(|c| c.trust_annotations = false)).await;
    assert!(!a.read_only("mcp.deck.read_deck") && !a.stays_local("mcp.deck.add_slide"));
    assert!(a.hold("mcp.deck.read_deck") && a.hold("mcp.deck.add_slide"));
}

#[tokio::test]
async fn servers_see_only_a_scrubbed_environment() {
    let a = start(fake(|c| {
        c.env.insert("KEYNOTE_MODE".into(), "1".into());
    }))
    .await;
    let names = a.run("mcp.deck.env", None).await.unwrap_or_default();
    for n in names.split(',') {
        assert!(
            PASS_ENV.contains(&n) || n == "KEYNOTE_MODE" || n == "__CF_USER_TEXT_ENCODING" || n.starts_with("PYTHON"),
            "{n} leaked into the server's environment"
        );
    }
    assert!(names.contains("KEYNOTE_MODE"));
}

#[tokio::test]
async fn a_server_that_does_not_start_is_reported_and_skipped() {
    let bad = fake(|c| {
        c.name = "gone".into();
        c.command = "/nonexistent/mcp-server".into();
    });
    let (a, failed) = McpActions::start(&Config { servers: vec![bad, fake(|_| {})] }).await;
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].0, "gone");
    assert_eq!(a.list().await.map(|l| l.len()).unwrap_or(0), 5);
}

#[test]
fn config_rejects_bad_and_duplicate_names() {
    let one = "[[server]]\nname = \"deck\"\ncommand = \"x\"\n";
    assert!(Config::parse(one).is_ok());
    assert!(Config::parse(&format!("{one}{one}")).is_err());
    assert!(Config::parse("[[server]]\nname = \"a.b\"\ncommand = \"x\"\n").is_err());
    assert!(Config::parse("[[server]]\nname = \"a\"\ncommand = \"x\"\nbogus = 1\n").is_err());
}

#[test]
fn the_example_config_is_valid() {
    let c = Config::parse(include_str!("../mcp.example.toml"));
    assert_eq!(c.map(|c| c.servers.len()), Ok(3));
}

#[tokio::test]
async fn servers_may_write_only_to_the_configured_roots() {
    let a = start(fake(|_| {})).await;
    assert_eq!(a.run("mcp.deck.roots", None).await.ok().as_deref(), Some("none"));

    let dir = std::env::temp_dir().join(format!("stoop-mcp-root-{}", std::process::id()));
    let a = start(fake(|c| c.roots = vec![dir.join("out")])).await;
    let want = dir.join("out").canonicalize().map(|p| format!("file://{}", p.display())).unwrap_or_default();
    let listed = a.list().await.unwrap_or_default();
    let roots = listed.iter().find(|x| x.id == "mcp.deck.roots").map(|x| x.description.clone()).unwrap_or_default();
    let dir_text = want.trim_start_matches("file://");
    assert!(roots.ends_with(&format!("Files only under {dir_text}.")), "{roots}");
    let got = a.run("mcp.deck.roots", None).await;
    assert_eq!(got.as_ref().ok(), Some(&want), "{got:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
