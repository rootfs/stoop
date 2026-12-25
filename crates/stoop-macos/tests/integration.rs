//! System integration tests. They adapt to the permissions the host process
//! has; tests that need a granted permission are `#[ignore]`d — run them
//! with `cargo test -p stoop-macos -- --ignored`.
#![cfg(target_os = "macos")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use futures::StreamExt;
use futures::executor::block_on;
use stoop_macos::MacPlatform;
use stoop_platform::{
    CaptureTarget, ElementAction, ElementId, Grant, KeyOp, Permission, Platform, PlatformError,
    PointerOp, TreeScope,
};

fn grant(p: &MacPlatform, which: Permission) -> Grant {
    p.permissions()
        .status()
        .into_iter()
        .find(|(q, _)| *q == which)
        .map(|(_, g)| g)
        .unwrap()
}

#[test]
fn reports_capabilities_and_identity() {
    let p = MacPlatform::new();
    assert_eq!(p.name(), "macos");
    assert!(p.capabilities().accessibility_tree);
    assert!(!p.permissions().identity().is_empty());
    assert_eq!(p.permissions().status().len(), 4);
}

#[test]
fn accessibility_respects_trust_state() {
    let p = MacPlatform::new();
    let ax = p.accessibility().unwrap();
    let snap = block_on(ax.snapshot(TreeScope {
        max_elements: 50,
        region: None,
    }));
    if grant(&p, Permission::Accessibility) == Grant::Granted {
        let tree = snap.expect("snapshot with Accessibility granted");
        assert!(tree.elements.len() <= 50);
        assert!(
            tree.elements
                .iter()
                .filter(|e| e.secure)
                .all(|e| e.value.is_none())
        );
    } else {
        assert!(matches!(
            snap,
            Err(PlatformError::PermissionMissing(Permission::Accessibility))
        ));
        let r = block_on(ax.perform(ElementId(1), ElementAction::Press));
        assert!(matches!(
            r,
            Err(PlatformError::PermissionMissing(Permission::Accessibility))
        ));
    }
}

#[test]
fn unknown_element_ids_are_stale_when_trusted() {
    let p = MacPlatform::new();
    if grant(&p, Permission::Accessibility) != Grant::Granted {
        return;
    }
    let ax = p.accessibility().unwrap();
    let r = block_on(ax.perform(ElementId(u32::MAX), ElementAction::Press));
    assert!(matches!(r, Err(PlatformError::StaleElement(_))));
}

#[test]
fn invalid_input_is_refused_before_posting() {
    let p = MacPlatform::new();
    let r = block_on(
        p.input()
            .unwrap()
            .keys(KeyOp::Chord(vec!["cmd".into(), "nosuchkey".into()])),
    );
    assert!(r.is_err());
    assert!(p.input().unwrap().pointer_position().is_ok());
}

#[test]
fn frontmost_app_is_known() {
    let app = MacPlatform::new().apps().frontmost().unwrap();
    assert!(app.pid > 0);
    assert!(!app.id.is_empty());
}

#[test]
fn opening_disallowed_targets_is_refused() {
    let apps = MacPlatform::new().apps();
    for t in [
        "file:///etc/passwd",
        "/Applications/Calculator.app",
        "javascript:alert(1)",
    ] {
        let r = block_on(apps.open(t));
        assert!(matches!(r, Err(PlatformError::Refused(_))), "{t}: {r:?}");
    }
}

#[test]
#[ignore = "needs Screen Recording permission"]
fn captures_a_downscaled_frame_in_memory() {
    let p = MacPlatform::new();
    let screen = p.screen().unwrap();
    let displays = block_on(screen.displays()).unwrap();
    let main = displays.iter().find(|d| d.main).unwrap();
    let frame = block_on(screen.capture(CaptureTarget::Display(main.id), 800)).unwrap();
    assert_eq!(frame.mime, "image/png");
    assert_eq!(frame.width.max(frame.height), 800);
    assert!(&frame.encoded[..8] == b"\x89PNG\r\n\x1a\n");
    let expected_scale = f64::from(frame.width) / main.frame.w;
    assert!((frame.scale - expected_scale).abs() < 1e-9);
    // Round trip between pixels and points lands on the display.
    let centre = frame.to_global(f64::from(frame.width) / 2.0, f64::from(frame.height) / 2.0);
    assert!(main.frame.contains(centre));

    let native = block_on(screen.capture(CaptureTarget::PointerDisplay, 0)).unwrap();
    assert!(native.scale >= 1.0);
}

#[test]
#[ignore = "needs Screen Recording permission"]
fn a_part_of_the_screen_is_what_the_whole_shows_there() {
    let pixels = |f: &stoop_platform::Frame| {
        let mut r = png::Decoder::new(std::io::Cursor::new(f.encoded.to_vec())).read_info().unwrap();
        let mut out = vec![0; r.output_buffer_size().unwrap()];
        r.next_frame(&mut out).unwrap();
        out
    };
    let p = MacPlatform::new();
    let screen = p.screen().unwrap();
    let main = block_on(screen.displays()).unwrap().into_iter().find(|d| d.main).unwrap();
    let whole = block_on(screen.capture(CaptureTarget::Display(main.id), 0)).unwrap();
    // The first reaches over the corner of the display.
    for (x, y, w, h) in [(-100.0, -60.0, 400.0, 160.0), (300.0, 0.0, 300.0, 120.0)] {
        let asked = stoop_platform::Rect { x: main.frame.x + x, y: main.frame.y + y, w, h };
        let t = std::time::Instant::now();
        let part = block_on(screen.capture_part(asked, std::sync::Arc::new(|_| false))).unwrap();
        println!("{} x {} in {} ms", part.width, part.height, t.elapsed().as_millis());
        let on = asked.intersection(&main.frame).unwrap();
        assert_eq!((part.origin.x, part.origin.y, part.scale), (on.x, on.y, whole.scale));
        let (left, top) = whole.to_pixel(part.origin);
        let (all, some, row) = (pixels(&whole), pixels(&part), part.width as usize * 3);
        let same = (0..part.height as usize)
            .flat_map(|y| {
                let from = ((top as usize + y) * whole.width as usize + left as usize) * 3;
                all[from..from + row].iter().zip(&some[y * row..(y + 1) * row])
            })
            .filter(|(a, b)| a.abs_diff(**b) < 24)
            .count();
        // Something may move meanwhile.
        assert!(same * 100 > some.len() * 95, "{same} of {}", some.len());
    }
}

#[test]
#[ignore = "prints whether this process is trusted for Accessibility"]
fn ax_trust_check() {
    let p = MacPlatform::new();
    let g = grant(&p, Permission::Accessibility);
    assert!(matches!(g, Grant::Granted | Grant::Denied));
    let ctx = block_on(p.accessibility().unwrap().focus_context());
    match g {
        Grant::Granted => assert!(ctx.is_ok()),
        _ => assert!(matches!(
            ctx,
            Err(PlatformError::PermissionMissing(Permission::Accessibility))
        )),
    }
}

#[test]
fn input_requires_accessibility() {
    let p = MacPlatform::new();
    if grant(&p, Permission::Accessibility) == Grant::Granted {
        return; // Would really move the pointer.
    }
    let here = p.input().unwrap().pointer_position().unwrap();
    let r = block_on(p.input().unwrap().pointer(PointerOp::Move(here)));
    assert!(
        matches!(
            r,
            Err(PlatformError::PermissionMissing(Permission::Accessibility))
        ),
        "{r:?}"
    );
    p.input().unwrap().release_all();
}

#[test]
fn kill_switch_requires_input_monitoring() {
    let p = MacPlatform::new();
    if grant(&p, Permission::InputMonitoring) == Grant::Granted {
        p.kill_switch().unwrap().install(Box::new(|| {})).unwrap();
        return;
    }
    let r = p.kill_switch().unwrap().install(Box::new(|| {}));
    assert!(
        matches!(
            r,
            Err(PlatformError::PermissionMissing(
                Permission::InputMonitoring
            ))
        ),
        "{r:?}"
    );
    assert!(matches!(
        p.kill_switch().unwrap().user_input(),
        Err(PlatformError::PermissionMissing(Permission::InputMonitoring))
    ));
}

#[test]
#[ignore = "needs Microphone permission and an input device"]
fn captures_ten_millisecond_mono_frames() {
    let p = MacPlatform::new();
    let audio = p.audio().unwrap();
    let mut frames = block_on(audio.open_capture()).unwrap();
    let frame = block_on(frames.next()).unwrap();
    assert_eq!(frame.samples.len() as u32, frame.sample_rate / 100);
    drop(frames);
}
