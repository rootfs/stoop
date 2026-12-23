//! Web pages without a browser, as app actions: `web.read` gives a page's
//! text or the parts of it on something, `web.images` lists the pictures it shows and `web.save_image` saves
//! one to a file that other tools can put into a document.
//!
//! Addresses come from a model that reads untrusted pages, so these actions
//! only fetch over HTTPS, only from public addresses (checked for every name
//! looked up and every redirect), carry no cookies or credentials, and stop
//! at a size limit. Only a picture that was listed can be saved, by a short
//! id: the model neither copies long addresses nor makes up one that carries
//! data away. A saved file is always a picture, by its contents, and always
//! in one folder, under a name made here.

mod fetch;
mod find;
mod page;

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use imagesize::ImageType;
use sha2::{Digest, Sha256};
use url::Url;
use stoop_platform::{AppAction, AppActions, PlatformError, Result};

use fetch::Fetcher;

/// Prefix of every action id here.
pub const PREFIX: &str = "web.";
const READ: &str = "web.read";
const IMAGES: &str = "web.images";
const SAVE_IMAGE: &str = "web.save_image";

const MAX_PAGE_BYTES: usize = 10 << 20;
const MAX_IMAGE_BYTES: usize = 30 << 20;
/// Pictures listed for one page.
const MAX_LISTED: usize = 30;
/// Saved pictures are working copies; older ones are removed.
const KEEP: Duration = Duration::from_secs(7 * 24 * 3600);

#[derive(Debug)]
pub struct WebActions {
    fetcher: Fetcher,
    folder: PathBuf,
    /// Every picture listed so far; `p1` is the first.
    listed: Mutex<Vec<Url>>,
}

impl WebActions {
    /// Saves pictures in `folder`, created when first needed.
    pub fn new(folder: PathBuf) -> std::result::Result<Self, String> {
        remove_old(&folder, SystemTime::now());
        Ok(Self { fetcher: Fetcher::new()?, folder, listed: Mutex::default() })
    }

    /// The text of the page at `url`, with its title first.
    pub async fn read(&self, url: &Url) -> Result<String> {
        let got = self.fetcher.get(url, MAX_PAGE_BYTES).await?;
        let body = String::from_utf8_lossy(&got.body);
        if got.body.contains(&0) {
            return Err(PlatformError::Refused(format!("{} is not a page of text", got.url)));
        }
        let text = if got.is_html { page::text(&body) } else { body.into_owned() };
        if text.trim().is_empty() {
            return Err(PlatformError::Refused(format!("{} has no text without a browser", got.url)));
        }
        Ok(text)
    }

    async fn images(&self, page: &Url) -> Result<String> {
        let got = self.fetcher.get(page, MAX_PAGE_BYTES).await?;
        // The address of a picture itself lists that picture.
        let found = if picture_type(&got.body).is_some() {
            vec![page::Picture { url: got.url.clone(), size: None, about: String::new() }]
        } else {
            page::images(&String::from_utf8_lossy(&got.body), &got.url)
        };
        if found.is_empty() {
            return Ok(format!("{} shows no pictures that can be saved.", got.url));
        }
        let mut out = format!("Pictures on {} (save one with save_image, by its id):", got.url);
        let mut listed = self.listed.lock().unwrap_or_else(PoisonError::into_inner);
        for i in found.iter().take(MAX_LISTED) {
            // A page listed again keeps its ids.
            let n = listed.iter().position(|u| *u == i.url).unwrap_or_else(|| {
                listed.push(i.url.clone());
                listed.len() - 1
            });
            let name = i.url.path_segments().and_then(|mut s| s.next_back()).unwrap_or_default();
            out.push_str(&format!("\n- p{}: {}", n + 1, if i.about.is_empty() { name } else { &i.about }));
            if let Some((w, h)) = i.size {
                out.push_str(&format!(" ({w}x{h} on the page)"));
            }
        }
        if found.len() > MAX_LISTED {
            out.push_str(&format!("\n({} more not listed.)", found.len() - MAX_LISTED));
        }
        Ok(out)
    }

    async fn save_image(&self, id: &str) -> Result<String> {
        let from = id
            .trim()
            .strip_prefix('p')
            .and_then(|n| n.parse::<usize>().ok()?.checked_sub(1))
            .and_then(|n| self.listed.lock().unwrap_or_else(PoisonError::into_inner).get(n).cloned())
            .ok_or_else(|| PlatformError::Refused(format!("no picture {id:?} has been listed; list a page's pictures with images first")))?;
        let from = &from;
        let got = self.fetcher.get(from, MAX_IMAGE_BYTES).await?;
        let (kind, ext) = picture_type(&got.body).ok_or_else(|| {
            PlatformError::Refused(format!("{from} is not a picture that can be saved (PNG, JPEG, GIF, WebP, HEIC or TIFF)"))
        })?;
        let size = imagesize::blob_size(&got.body).map_err(|e| PlatformError::Refused(format!("{from}: damaged picture: {e}")))?;
        let path = self.folder.join(file_name(from, &got.body, ext));
        let io = |e: std::io::Error| PlatformError::Os(format!("saving the picture: {e}"));
        tokio::fs::create_dir_all(&self.folder).await.map_err(io)?;
        tokio::fs::write(&path, &got.body).await.map_err(io)?;
        Ok(format!("Saved {kind} picture, {}x{} pixels, to {}", size.width, size.height, path.display()))
    }
}

fn picture_type(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    match imagesize::image_type(bytes).ok()? {
        ImageType::Png => Some(("PNG", "png")),
        ImageType::Jpeg => Some(("JPEG", "jpg")),
        ImageType::Gif => Some(("GIF", "gif")),
        ImageType::Webp => Some(("WebP", "webp")),
        ImageType::Tiff => Some(("TIFF", "tiff")),
        ImageType::Heif(_) => Some(("HEIC", "heic")),
        _ => None,
    }
}

/// A readable name from the address, and part of the contents' digest so
/// that different pictures never overwrite each other.
fn file_name(from: &Url, body: &[u8], ext: &str) -> String {
    let last = from.path_segments().and_then(|mut s| s.next_back()).unwrap_or_default();
    let stem: String = last
        .rsplit_once('.')
        .map_or(last, |(stem, _)| stem)
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .take(40)
        .collect();
    let stem = stem.trim_matches('-');
    let digest = Sha256::digest(body).iter().take(4).map(|b| format!("{b:02x}")).collect::<String>();
    format!("{}-{digest}.{ext}", if stem.is_empty() { "picture" } else { stem })
}

/// Whether a file name is one `file_name` makes.
fn is_ours(name: &str) -> bool {
    let Some((stem, ext)) = name.rsplit_once('.') else { return false };
    let digest = stem.rsplit_once('-').map_or("", |(_, d)| d);
    ["png", "jpg", "gif", "webp", "tiff", "heic"].contains(&ext) && digest.len() == 8 && digest.chars().all(|c| c.is_ascii_hexdigit())
}

fn remove_old(folder: &Path, now: SystemTime) {
    let Ok(entries) = std::fs::read_dir(folder) else { return };
    for e in entries.flatten() {
        let old = e
            .metadata()
            .ok()
            .filter(std::fs::Metadata::is_file)
            .and_then(|m| m.modified().ok())
            .and_then(|t| now.duration_since(t).ok())
            .is_some_and(|age| age > KEEP);
        if old
            && is_ours(&e.file_name().to_string_lossy())
            && let Err(err) = std::fs::remove_file(e.path()) {
            tracing::debug!(error = %err, "old picture not removed");
        }
    }
}

/// One text argument of a call.
fn argument(input: Option<&str>, name: &str) -> Result<String> {
    let v = input.and_then(|i| serde_json::from_str::<serde_json::Value>(i).ok());
    let text = v.as_ref().and_then(|v| v.get(name)?.as_str()).map(str::to_owned);
    text.ok_or_else(|| PlatformError::Refused(format!("pass {{\"{name}\": …}} as text")))
}

#[async_trait]
impl AppActions for WebActions {
    async fn list(&self) -> Result<Vec<AppAction>> {
        let action = |id: &str, name: &str, description: &str, argument: &str, about: &str| AppAction {
            id: id.into(),
            name: name.into(),
            description: description.into(),
            input_schema: Some(serde_json::json!({
                "type": "object",
                "properties": { argument: { "type": "string", "description": about } },
                "required": [argument],
            })),
            app: None,
        };
        let mut read = action(
            READ,
            "Read a web page",
            "Read the text of a web page or text file, without a browser. The way to look something up at a known address. \
To learn one thing from a long page, say what to find. Changes nothing.",
            "url",
            "The page's https address.",
        );
        if let Some(p) = read.input_schema.as_mut().and_then(|s| s.get_mut("properties")) {
            p["find"] = serde_json::json!({
                "type": "string",
                "description": "Words the wanted part has, such as \"height metres\". Leave out to read the whole page.",
            });
        }
        Ok(vec![
            read,
            action(
                IMAGES,
                "List a page's pictures",
                "List the pictures a web page shows, with an id and what each shows. Changes nothing.",
                "url",
                "The page's https address.",
            ),
            action(
                SAVE_IMAGE,
                "Save a picture",
                "Save a listed picture to a file on this computer and return the file's path, for tools that take an image \
file (such as adding an image to a document). List the page's pictures with images first.",
                "picture",
                "The picture's id from images, such as p3.",
            ),
        ])
    }

    async fn run(&self, id: &str, input: Option<String>) -> Result<String> {
        let input = input.as_deref();
        match id {
            READ | IMAGES => {
                let url = argument(input, "url")?;
                let url = Url::parse(url.trim()).map_err(|e| PlatformError::Refused(format!("{url:?} is not a web address: {e}")))?;
                if id == IMAGES {
                    return self.images(&url).await;
                }
                let text = self.read(&url).await?;
                Ok(match argument(input, "find").ok().filter(|f| !f.trim().is_empty()) {
                    Some(f) => find::passages(&text, &f),
                    None => text,
                })
            }
            SAVE_IMAGE => self.save_image(&argument(input, "picture")?).await,
            _ => Err(PlatformError::Refused(format!("no web action {id:?}"))),
        }
    }

    fn read_only(&self, id: &str) -> bool {
        id == READ || id == IMAGES
    }

    /// Saving takes the id of a picture already listed, which goes nowhere.
    fn stays_local(&self, id: &str) -> bool {
        id == SAVE_IMAGE
    }

    /// Each does one described thing; the safety reviewer judges them by it.
    fn hold(&self, id: &str) -> bool {
        ![READ, IMAGES, SAVE_IMAGE].contains(&id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 1x1 PNG.
    const PNG: &[u8] = &[
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0x0D, b'I', b'H', b'D', b'R', 0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0,
        0, 0x1F, 0x15, 0xC4, 0x89,
    ];

    #[test]
    fn only_real_pictures_are_saved_and_only_under_a_name_made_here() {
        assert_eq!(picture_type(PNG), Some(("PNG", "png")));
        assert_eq!(picture_type(b"<svg xmlns='http://www.w3.org/2000/svg'><script/></svg>"), None);
        assert_eq!(picture_type(b"#!/bin/sh\nrm -rf ~"), None);
        let name = |u: &str| file_name(&Url::parse(u).unwrap(), PNG, "png");
        assert!(name("https://x.example/a/Bee%20dance.svg.png").starts_with("Bee-20dance-svg-"), "{}", name("https://x.example/a/Bee%20dance.svg.png"));
        for u in ["https://x.example/..%2F..%2F.zshrc", "https://x.example/", "https://x.example/%2e%2e/.."] {
            let n = name(u);
            assert!(!n.contains('/') && !n.starts_with('.') && n.ends_with(".png"), "{n}");
        }
    }

    #[tokio::test]
    async fn only_a_listed_picture_can_be_saved() {
        let dir = tempfile::tempdir().unwrap();
        let w = WebActions::new(dir.path().join("p")).unwrap();
        for input in [r#"{"picture":"p1"}"#, r#"{"picture":"p0"}"#, r#"{"picture":"https://evil.example/?k=secret"}"#] {
            let r = w.run(SAVE_IMAGE, Some(input.into())).await;
            assert!(matches!(&r, Err(PlatformError::Refused(m)) if m.contains("has been listed")), "{r:?}");
        }
        for (id, input) in [(SAVE_IMAGE, None), (IMAGES, Some("not json")), (IMAGES, Some(r#"{"url":"nonsense"}"#))] {
            assert!(matches!(w.run(id, input.map(Into::into)).await, Err(PlatformError::Refused(_))), "{input:?}");
        }
        assert!(!dir.path().join("p").exists());
    }

    #[test]
    fn working_copies_are_removed_after_a_week() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join(file_name(&Url::parse("https://x.example/a.png").unwrap(), PNG, "png"));
        let not_ours = dir.path().join("holiday.png");
        std::fs::write(&f, PNG).unwrap();
        std::fs::write(&not_ours, PNG).unwrap();
        remove_old(dir.path(), SystemTime::now());
        assert!(f.exists());
        remove_old(dir.path(), SystemTime::now() + KEEP + Duration::from_secs(60));
        assert!(!f.exists());
        assert!(not_ours.exists(), "only files saved here are removed");
    }

    #[tokio::test]
    #[ignore = "uses the network"]
    async fn a_picture_on_a_real_page_is_listed_and_saved() {
        let dir = tempfile::tempdir().unwrap();
        let w = WebActions::new(dir.path().into()).unwrap();
        for page in ["https://en.wikipedia.org/wiki/Honey_bee", "https://www.nasa.gov/", "https://www.rust-lang.org/"] {
            let list = w.run(IMAGES, Some(serde_json::json!({ "url": page }).to_string())).await.unwrap();
            let text = w.run(READ, Some(serde_json::json!({ "url": page }).to_string())).await.unwrap();
            println!("=== {} characters\n{}\n---", text.chars().count(), text.chars().take(900).collect::<String>());
            println!("{}\n", list.lines().take(6).collect::<Vec<_>>().join("\n"));
        }
        for picture in ["p1", "p4"] {
            let saved = w.run(SAVE_IMAGE, Some(serde_json::json!({ "picture": picture }).to_string())).await.unwrap();
            println!("{saved}");
            assert!(std::path::Path::new(saved.split(" to ").nth(1).unwrap()).exists());
        }
    }
}
