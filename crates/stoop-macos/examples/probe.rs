//! Prints the platform's capability and permission report and captures one
//! frame, printing only its dimensions. Nothing is written to disk.
#![allow(clippy::print_stdout)]

#[cfg(target_os = "macos")]
fn main() {
    use stoop_macos::MacPlatform;
    use stoop_platform::{CaptureTarget, Platform};

    let platform = MacPlatform::new();
    println!("platform:      {}", platform.name());
    println!("capabilities:  {:?}", platform.capabilities());
    let perms = platform.permissions();
    println!("identity:      {}", perms.identity());
    for (p, g) in perms.status() {
        println!("permission:    {p:?} = {g:?}");
    }
    println!("secure input:  {}", platform.secure_input_active());
    match platform.apps().frontmost() {
        Ok(app) => println!("frontmost:     {} ({}, pid {})", app.name, app.id, app.pid),
        Err(e) => println!("frontmost:     error: {e}"),
    }

    futures::executor::block_on(async {
        let Some(screen) = platform.screen() else {
            println!("screen:        not available on this platform");
            return;
        };
        match screen.displays().await {
            Ok(displays) => {
                for d in displays {
                    println!(
                        "display:       id {} {:?} scale {} main {}",
                        d.id, d.frame, d.scale, d.main
                    );
                }
            }
            Err(e) => println!("displays:      error: {e}"),
        }
        match screen.capture(CaptureTarget::PointerDisplay, 1568).await {
            Ok(frame) => println!(
                "capture:       {}x{} px, {} bytes {}, origin ({}, {}), {:.3} px/pt",
                frame.width,
                frame.height,
                frame.encoded.len(),
                frame.mime,
                frame.origin.x,
                frame.origin.y,
                frame.scale
            ),
            Err(e) => println!("capture:       error: {e}"),
        }
        if let Some(ax) = platform.accessibility() {
            match ax.focus_context().await {
                Ok(ctx) => println!(
                    "focus:         role {:?}, secure {}, has url {}",
                    ctx.focused_role,
                    ctx.focused_secure,
                    ctx.document_url.is_some()
                ),
                Err(e) => println!("focus:         error: {e}"),
            }
        }
        if let Some(audio) = platform.audio() {
            match audio.devices() {
                Ok(devs) => println!("audio devices: {}", devs.len()),
                Err(e) => println!("audio devices: error: {e}"),
            }
        }
    });
}

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("this example only runs on macOS");
}
