//! What Stoop hears and speaks with. There are several engines, and each may
//! be missing or fail: its models are not downloaded yet, its server is not
//! running, its permission was refused. They are tried in order, the best
//! first, and one that is ready later takes over by itself.

use std::sync::{Arc, OnceLock, PoisonError, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use serde::Deserialize;
use stoop_core::model::{ModelError, ModelResult, Pcm, TextToSpeech, Transcribe, Voice, Words};
use stoop_models::discovery::{Kind, ask};
use stoop_models::{Endpoint, OpenAiStt, OpenAiTts};
use tokio_util::sync::CancellationToken;

/// An engine that failed is left alone for this long.
const REST: Duration = Duration::from_secs(20);
/// An engine must start to speak by then, or the next one does.
const FIRST_SOUND: Duration = Duration::from_secs(8);
/// How long to wait for a better engine before starting with the last one.
const PATIENCE: Duration = Duration::from_secs(20);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    /// Qwen3 inside the app.
    #[serde(alias = "rust")]
    Stoop,
    /// Any server with OpenAI's API for speech, if one is set up.
    Server,
    /// The voice and the dictation of macOS.
    Mac,
}

/// The best first: lively and in any language, then what the user has set up,
/// then the plain voice of the system.
pub const ORDER: [EngineKind; 3] = [EngineKind::Stoop, EngineKind::Server, EngineKind::Mac];

type Ears = Arc<dyn Transcribe>;
type Mouth = Arc<dyn TextToSpeech>;

/// One engine, once it is there, and since when it is out of order.
struct Slot<T: ?Sized> {
    name: &'static str,
    /// What it gets may leave this Mac.
    elsewhere: bool,
    engine: OnceLock<Arc<T>>,
    failed: RwLock<Option<Instant>>,
}

impl<T: ?Sized> Slot<T> {
    fn new(name: &'static str, elsewhere: bool) -> Self {
        Self { name, elsewhere, engine: OnceLock::new(), failed: RwLock::default() }
    }

    fn fail(&self, e: &ModelError) {
        tracing::warn!(engine = self.name, error = %e, "using another speech engine");
        *self.failed.write().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
    }

    fn rests(&self) -> bool {
        self.failed.read().unwrap_or_else(PoisonError::into_inner).is_some_and(|t| t.elapsed() < REST)
    }
}

/// The engines in order. Those that failed lately come last, for when there is
/// no other.
fn in_turn<T: ?Sized>(slots: &[Arc<Slot<T>>]) -> Vec<(Arc<Slot<T>>, Arc<T>)> {
    let mut all: Vec<_> = slots.iter().filter_map(|s| Some((s.clone(), s.engine.get()?.clone()))).collect();
    all.sort_by_key(|(s, _)| s.rests());
    all
}

fn none() -> ModelError {
    ModelError::Unreachable("no speech engine is ready".into())
}

/// Hears with the first engine that can.
#[derive(Clone)]
pub struct Hearing {
    engines: Vec<Arc<Slot<dyn Transcribe>>>,
    /// Names that may come up, such as those on the screen.
    names: Arc<RwLock<String>>,
}

/// Speaks with the first engine that can.
#[derive(Clone)]
pub struct Speaking {
    engines: Vec<Arc<Slot<dyn TextToSpeech>>>,
    /// How the user wants it to sound, if they said so.
    manner: Arc<RwLock<String>>,
}

impl std::fmt::Debug for Hearing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.engines.iter().map(|s| s.name)).finish()
    }
}

impl std::fmt::Debug for Speaking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.engines.iter().map(|s| s.name)).finish()
    }
}

impl Hearing {
    fn new(engines: Vec<Arc<Slot<dyn Transcribe>>>) -> Self {
        Self { engines, names: Arc::default() }
    }

    /// Names that the user may well say next. They stay on this Mac: a server
    /// is not told what is on the screen.
    pub fn expect(&self, names: String) {
        *self.names.write().unwrap_or_else(PoisonError::into_inner) = names;
    }
}

#[async_trait]
impl Transcribe for Hearing {
    async fn transcribe(&self, samples: &[f32], before: &str) -> ModelResult<String> {
        Ok(self.hear(samples, before).await?.text)
    }

    async fn hear(&self, samples: &[f32], before: &str) -> ModelResult<Words> {
        let names = self.names.read().unwrap_or_else(PoisonError::into_inner).clone();
        let with_names = if names.is_empty() { before.to_owned() } else { format!("{names}\n{before}") };
        let mut last = none();
        for (slot, engine) in in_turn(&self.engines) {
            let before = if slot.elsewhere { before } else { &with_names };
            match engine.hear(samples, before).await {
                Err(ModelError::Cancelled) => return Err(ModelError::Cancelled),
                Err(e) => {
                    slot.fail(&e);
                    last = e;
                }
                words => return words,
            }
        }
        Err(last)
    }

    fn rest(&self) {
        self.engines.iter().filter_map(|s| s.engine.get()).for_each(|e| e.rest());
    }

    fn wake(&self) {
        self.engines.iter().filter_map(|s| s.engine.get()).for_each(|e| e.wake());
    }
}

impl Speaking {
    fn new(engines: Vec<Arc<Slot<dyn TextToSpeech>>>) -> Self {
        Self { engines, manner: Arc::default() }
    }

    /// Speaks like this from now on; empty for as it is set up.
    pub fn sound(&self, manner: String) {
        *self.manner.write().unwrap_or_else(PoisonError::into_inner) = manner;
    }

    /// The whole of how a sentence is to be said.
    fn style(&self, voice: &Voice) -> String {
        let manner = self.manner.read().unwrap_or_else(PoisonError::into_inner);
        let style = if manner.is_empty() { &voice.style } else { &*manner };
        // Next to how it always speaks, so that it stays the same person.
        if voice.tone.is_empty() { style.clone() } else { format!("{style} This time {}.", voice.tone).trim_start().to_owned() }
    }
}

#[async_trait]
impl TextToSpeech for Speaking {
    async fn speak(&self, text: &str, voice: &Voice, cancel: CancellationToken) -> ModelResult<BoxStream<'static, ModelResult<Pcm>>> {
        let voice = &Voice { style: self.style(voice), ..voice.clone() };
        let mut last = none();
        for (slot, engine) in in_turn(&self.engines) {
            // Each try can be stopped alone: one that is slow must not go on
            // beside the next.
            let this = cancel.child_token();
            let start = async {
                let mut sound = engine.speak(text, voice, this.clone()).await?;
                let first = sound.next().await;
                Ok::<_, ModelError>((first, sound))
            };
            let begun = tokio::time::timeout(FIRST_SOUND, start).await;
            let error = match begun {
                Ok(Ok((Some(Ok(first)), rest))) => {
                    // From here on the user has heard some of it. Another
                    // engine would say it again, so a failure just ends it.
                    let rest = rest.inspect(move |p| {
                        if let Err(e) = p
                            && !matches!(e, ModelError::Cancelled)
                        {
                            slot.fail(e);
                        }
                    });
                    return Ok(futures::stream::iter([Ok(first)]).chain(rest).boxed());
                }
                _ if cancel.is_cancelled() => return Ok(futures::stream::empty().boxed()),
                // Nothing to say, as in a line of dots.
                Ok(Ok((None, _))) => return Ok(futures::stream::empty().boxed()),
                Ok(Ok((Some(Err(e)), _)) | Err(e)) => e,
                Err(_) => ModelError::Timeout,
            };
            this.cancel();
            slot.fail(&error);
            last = error;
        }
        Err(last)
    }
}

/// Below this the engine is more often wrong than right about a name. In
/// German, French, Spanish, Italian and Russian read aloud a third of all words
/// below it were wrong, and of names nearly two thirds; it sees less than one in
/// a hundred words of plain English.
const SURE: f32 = 0.6;

/// The words that matter most when they are wrong, and which nothing around
/// them puts right: names and numbers.
#[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
fn doubtful<'a>(words: impl Iterator<Item = (&'a str, f32)>) -> Vec<String> {
    let mut all = Vec::new();
    let mut begins = true;
    for (word, sure) in words {
        let bare = word.trim_matches(|c: char| !c.is_alphanumeric());
        // A capital at the start of a sentence says nothing.
        let name = !begins && bare.chars().next().is_some_and(char::is_uppercase) && bare.chars().count() > 1;
        if sure < SURE && (name || bare.chars().any(char::is_numeric)) {
            all.push(bare.to_owned());
        }
        begins = word.ends_with(['.', '!', '?', '。', '！', '？']);
    }
    all
}

/// Everything to hear and speak with.
#[derive(Debug, Clone)]
pub struct Speech {
    pub hearing: Hearing,
    pub speaking: Speaking,
}

/// A server with OpenAI's API for speech: OpenAI itself, or one of the many
/// that are like it. What the user says is sent there, so there is none unless
/// the user names it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VoiceServer {
    /// Such as `http://127.0.0.1:8000/v1`.
    pub url: String,
    /// The models; found by what the server tells if left out.
    pub hearing: Option<String>,
    pub speaking: Option<String>,
    /// Its name for the voice, if it has not the ones of Stoop.
    pub voice: Option<String>,
}

/// The variable and the item in the keychain that hold the key of the server.
/// It has no place in a settings file.
const KEY: &str = "STOOP_VOICE_KEY";
const KEYCHAIN: &str = "Stoop voice server";

async fn key() -> Option<String> {
    if let Ok(k) = std::env::var(KEY) {
        return Some(k);
    }
    let args = ["find-generic-password", "-s", KEYCHAIN, "-w"];
    let out = tokio::process::Command::new("/usr/bin/security").args(args).output().await.ok()?;
    let key = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    (out.status.success() && !key.is_empty()).then_some(key)
}

/// Speech that is not encrypted stays on this Mac or in the house.
fn near(url: &str) -> bool {
    let host = url.trim_start_matches("http://").split(['/', '?']).next().unwrap_or_default();
    let host = host.rsplit_once(':').map_or(host, |(h, port)| if port.parse::<u16>().is_ok() { h } else { host });
    match host.trim_matches(['[', ']']).parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private(),
        Ok(std::net::IpAddr::V6(ip)) => ip.is_loopback() || ip.is_unique_local(),
        Err(_) => host == "localhost" || host.ends_with(".local"),
    }
}

/// Speaks with the model and the voice that the server knows.
struct Served {
    tts: OpenAiTts,
    model: String,
    voice: Option<String>,
}

#[async_trait]
impl TextToSpeech for Served {
    async fn speak(&self, text: &str, voice: &Voice, cancel: CancellationToken) -> ModelResult<BoxStream<'static, ModelResult<Pcm>>> {
        let voice = Voice { model: self.model.clone(), voice: self.voice.clone().or(voice.voice.clone()), ..voice.clone() };
        self.tts.speak(text, &voice, cancel).await
    }
}

impl VoiceServer {
    async fn connect(&self, key: Option<String>) -> Result<(Ears, Mouth)> {
        let endpoint = Endpoint::new(&self.url, true)?;
        if endpoint.base().starts_with("http://") && !near(endpoint.base()) {
            bail!("{} is not encrypted, and not on this network: use https", self.url);
        }
        let endpoint = endpoint.with_api_key(key);
        let offered = match (&self.hearing, &self.speaking) {
            (Some(_), Some(_)) => Vec::new(),
            _ => ask(endpoint.clone()).await?.models,
        };
        let find = |named: &Option<String>, kind, what| {
            let first = || offered.iter().find(|m| m.kind == kind).map(|m| m.id.clone());
            named.clone().or_else(first).with_context(|| format!("{} tells of no model for {what}; name one", self.url))
        };
        let hearing = find(&self.hearing, Kind::Transcription, "hearing")?;
        let model = find(&self.speaking, Kind::Speech, "speaking")?;
        let mouth = Served { tts: OpenAiTts::new(endpoint.clone()), model, voice: self.voice.clone() };
        Ok((Arc::new(OpenAiStt::new(endpoint, hearing, None)), Arc::new(mouth)))
    }
}

impl Speech {
    /// Finds the engines named in `order`, and returns once one of them can be
    /// used. Better ones may join later, as when their models have to be
    /// downloaded first.
    pub async fn find(order: &[EngineKind], server: &VoiceServer) -> Result<Self> {
        let name = |k: &EngineKind| match k {
            EngineKind::Stoop => "Stoop's own",
            EngineKind::Server => "the voice server",
            EngineKind::Mac => "macOS",
        };
        let hearing: Vec<_> = order.iter().map(|k| Arc::new(Slot::<dyn Transcribe>::new(name(k), *k == EngineKind::Server))).collect();
        let speaking: Vec<_> = order.iter().map(|k| Arc::new(Slot::<dyn TextToSpeech>::new(name(k), *k == EngineKind::Server))).collect();
        let at = |k: EngineKind| order.iter().position(|o| *o == k);
        let put = |i: usize, (ears, mouth): (Ears, Mouth)| {
            let _ = hearing[i].engine.set(ears);
            let _ = speaking[i].engine.set(mouth);
        };

        let served = match at(EngineKind::Server) {
            Some(i) if !server.url.is_empty() => match server.connect(key().await).await {
                Ok(both) => Some((i, both)),
                Err(e) => {
                    tracing::warn!(error = %format!("{e:#}"), "no voice server");
                    None
                }
            },
            _ => None,
        };
        // The last resort is slow to say that it may not be used, so it is
        // only there if macOS is what this runs on.
        #[cfg(target_vendor = "apple")]
        if let Some(i) = at(EngineKind::Mac) {
            put(i, (Arc::new(stoop_apple::speech::SystemEars), Arc::new(stoop_apple::speech::SystemVoice)));
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(i) = at(EngineKind::Stoop) {
            let (ears, mouth) = (hearing[i].clone(), speaking[i].clone());
            let own = tokio::spawn(async move {
                match own::engine().await {
                    Ok(engine) => {
                        let own = Arc::new(own::Own(engine));
                        let _ = ears.engine.set(own.clone());
                        let _ = mouth.engine.set(own);
                    }
                    Err(e) => tracing::warn!(error = %format!("{e:#}"), "Stoop's own speech engine is not there"),
                }
            });
            if served.as_ref().is_none_or(|(s, _)| i < *s) {
                let _ = tokio::time::timeout(PATIENCE, own).await;
            }
        }
        if let Some((i, both)) = served {
            put(i, both);
        }

        if hearing.iter().all(|s| s.engine.get().is_none()) {
            bail!("nothing to hear and speak with: none of the engines under `speech` is there");
        }
        if let Some((first, _)) = in_turn(&speaking).first() {
            tracing::info!(engine = first.name, "speech");
        }
        Ok(Self { hearing: Hearing::new(hearing), speaking: Speaking::new(speaking) })
    }
}

/// Runs what the main thread has to run for the engine of macOS, until `over`.
pub fn main_loop(over: impl Fn() -> bool) {
    #[cfg(target_vendor = "apple")]
    stoop_apple::main_loop(over);
    #[cfg(not(target_vendor = "apple"))]
    while !over() {
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The engine inside the app.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod own {
    use std::path::{Path, PathBuf};

    use anyhow::{Context, Result, anyhow, bail};
    use async_trait::async_trait;
    use futures::StreamExt;
    use futures::stream::BoxStream;
    use stoop_core::model::{ModelError, ModelResult, Pcm, TextToSpeech, Transcribe, Voice, Words};
    use stoop_guard::fetch::{ModelFile, ModelSpec, fetch};
    use stoop_voice::{Manner, SPEAKING_RATE};
    use tokio_util::sync::CancellationToken;

    /// Qwen3-ASR 1.7B, 8-bit (Apache-2.0, 2.5 GB).
    fn hearing() -> ModelSpec {
        ModelSpec {
            repo: "mlx-community/Qwen3-ASR-1.7B-8bit".into(),
            revision: "a8379a2e2f9e313c9292cdf1af4055ab56d50d55".into(),
            files: vec![
                ModelFile::new("config.json", "1b76b3b6c655fc54595da025f7a96474ad9fa86363303fbdd61a7d8483ccfaf7", 7188),
                ModelFile::new("merges.txt", "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", 1_671_853),
                ModelFile::new("model.safetensors", "bf304b009cc7eca79283056f787b44c952d24ac22cec787b39732bba3c23c13c", 2_463_307_541),
                ModelFile::new("model.safetensors.index.json", "0a5d0ec11188602242ff81a9969883d0fdeb98cd5d85cd1413089d897c201af5", 78_968),
                ModelFile::new("tokenizer_config.json", "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c", 12_487),
                ModelFile::new("vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", 2_776_833),
            ],
        }
    }

    /// Qwen3-TTS 1.7B CustomVoice, 8-bit (Apache-2.0, 3.1 GB).
    fn speaking() -> ModelSpec {
        ModelSpec {
            repo: "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit".into(),
            revision: "41d3337e8b7f2843a75841595fc14e4b9a7a4b96".into(),
            files: vec![
                ModelFile::new("config.json", "43f29f9ab55cf387bd2ce1d07e9d95a5ca8974fa2fda4e2b45c13ae64aad3bfa", 6058),
                ModelFile::new("generation_config.json", "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa", 245),
                ModelFile::new("merges.txt", "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3", 1_671_839),
                ModelFile::new("model.safetensors", "b696f4bf45f54497b6de758981e76f1410bd68af05a657477dee466b0202df1a", 2_393_308_931),
                ModelFile::new("model.safetensors.index.json", "2551ed02dc288b90cd6b7ec98652433f08ef2ae98fb3eda5248a4b9e5b47d08b", 71_786),
                ModelFile::new("speech_tokenizer/config.json", "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167", 2336),
                ModelFile::new(
                    "speech_tokenizer/model.safetensors",
                    "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258",
                    682_293_092,
                ),
                ModelFile::new("tokenizer_config.json", "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670", 7344),
                ModelFile::new("vocab.json", "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", 2_776_833),
            ],
        }
    }

    /// Another app, oMLX, may have downloaded the same models. They are used
    /// where they are, and only read.
    fn shared(spec: &ModelSpec) -> Option<PathBuf> {
        let name = spec.repo.rsplit('/').next()?;
        let dir = dirs::home_dir()?.join(".omlx/models").join(name);
        let whole = |dir: &Path| spec.files.iter().all(|f| std::fs::metadata(dir.join(&f.path)).is_ok_and(|m| m.len() == f.size));
        whole(&dir).then_some(dir)
    }

    async fn folder(spec: &ModelSpec) -> Result<PathBuf> {
        if let Some(dir) = shared(spec) {
            return Ok(dir);
        }
        let cache = crate::paths::model_cache()?;
        // Each file was checked when it came; to read 5 GB at each start
        // would take longer than to load them.
        if spec.is_cached(&cache) {
            return spec.dir_in(&cache).map_err(|e| anyhow!(e.0));
        }
        eprintln!("Downloading {} (once)…", spec.repo);
        fetch(spec, &cache).await.map_err(|e| anyhow!(e.0))
    }

    /// The names of languages by their codes, such as `zh-Hans-CN`, the first
    /// last: that is the one used most.
    fn languages(codes: &[String]) -> Vec<&'static str> {
        const NAMES: [(&str, &str); 30] = [
            ("en", "English"), ("zh", "Chinese"), ("yue", "Cantonese"), ("ja", "Japanese"), ("ko", "Korean"), ("de", "German"),
            ("fr", "French"), ("es", "Spanish"), ("pt", "Portuguese"), ("it", "Italian"), ("ru", "Russian"), ("nl", "Dutch"),
            ("ar", "Arabic"), ("id", "Indonesian"), ("th", "Thai"), ("vi", "Vietnamese"), ("tr", "Turkish"), ("hi", "Hindi"),
            ("ms", "Malay"), ("sv", "Swedish"), ("da", "Danish"), ("fi", "Finnish"), ("pl", "Polish"), ("cs", "Czech"),
            ("fil", "Filipino"), ("fa", "Persian"), ("el", "Greek"), ("ro", "Romanian"), ("hu", "Hungarian"), ("mk", "Macedonian"),
        ];
        let name = |code: &String| {
            let short = code.split(['-', '_']).next()?;
            NAMES.iter().find(|(c, _)| *c == short).map(|(_, n)| *n)
        };
        codes.iter().rev().filter_map(name).collect()
    }

    /// The engine as Stoop uses it.
    pub struct Own(pub stoop_voice::Engine);

    fn error(e: stoop_voice::Error) -> ModelError {
        match e {
            stoop_voice::Error::Model(e) => ModelError::Protocol(e),
            e => ModelError::Unreachable(e.to_string()),
        }
    }

    #[async_trait]
    impl Transcribe for Own {
        async fn transcribe(&self, samples: &[f32], before: &str) -> ModelResult<String> {
            Ok(self.hear(samples, before).await?.text)
        }

        async fn hear(&self, samples: &[f32], before: &str) -> ModelResult<Words> {
            let heard = self.0.hear(samples, before).await.map_err(error)?;
            Ok(Words { doubtful: super::doubtful(heard.words.iter().map(|w| (w.text.as_str(), w.sure))), text: heard.text })
        }

        fn rest(&self) {
            self.0.rest();
        }

        fn wake(&self) {
            self.0.wake();
        }
    }

    #[async_trait]
    impl TextToSpeech for Own {
        async fn speak(&self, text: &str, voice: &Voice, cancel: CancellationToken) -> ModelResult<BoxStream<'static, ModelResult<Pcm>>> {
            let manner = Manner { voice: voice.voice.clone().unwrap_or_default(), style: voice.style.clone(), goes_on: true, ..Manner::default() };
            let sound = self.0.say(text, &manner).map(|p| match p {
                Ok(samples) => Ok(Pcm { sample_rate: SPEAKING_RATE, samples }),
                Err(e) => Err(error(e)),
            });
            // Dropping the speech is what stops it.
            Ok(sound.take_until(cancel.cancelled_owned()).boxed())
        }
    }

    pub async fn engine() -> Result<stoop_voice::Engine> {
        if !stoop_voice::has_kernels() {
            bail!("{} is not beside the program", stoop_voice::KERNELS);
        }
        let (hearing, speaking) = (hearing(), speaking());
        let (ears, mouth) = tokio::try_join!(folder(&hearing), folder(&speaking))?;
        let engine = stoop_voice::Engine::load(ears, mouth).await.context("loading the speech models")?;
        engine.expect_languages(languages(&stoop_apple::speech::languages()));
        Ok(engine)
    }

    #[cfg(test)]
    #[allow(clippy::unwrap_used)]
    mod tests {
        #[test]
        fn the_models_are_pinned_right() {
            let cache = std::path::Path::new("/x");
            assert!(super::hearing().dir_in(cache).is_ok() && super::speaking().dir_in(cache).is_ok());
        }

        /// As on a new Mac: run it with `HOME` and `STOOP_MODEL_CACHE` set to
        /// empty folders.
        #[tokio::test(flavor = "multi_thread")]
        #[ignore = "downloads 5.5 GB"]
        async fn it_gets_its_models_itself() {
            let cache = crate::paths::model_cache().unwrap();
            assert!(super::shared(&super::hearing()).is_none() && !super::hearing().is_cached(&cache), "not an empty folder");
            let engine = super::engine().await.unwrap();
            assert_eq!(engine.hear(&[0.0; 16_000], "").await.unwrap().text, "");
            assert!(super::hearing().is_cached(&cache) && super::speaking().is_cached(&cache));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// Does what it is told to, and counts how often it is asked.
    struct Fake {
        name: &'static str,
        /// What goes wrong: at once, never a sound, or after the first sound.
        trouble: Option<&'static str>,
        asked: AtomicUsize,
    }

    #[async_trait]
    impl Transcribe for Fake {
        async fn transcribe(&self, _: &[f32], _: &str) -> ModelResult<String> {
            self.asked.fetch_add(1, Ordering::Relaxed);
            if self.trouble.is_some() { Err(ModelError::Timeout) } else { Ok(self.name.into()) }
        }
    }

    #[async_trait]
    impl TextToSpeech for Fake {
        async fn speak(&self, _: &str, _: &Voice, _: CancellationToken) -> ModelResult<BoxStream<'static, ModelResult<Pcm>>> {
            self.asked.fetch_add(1, Ordering::Relaxed);
            let sound = Ok(Pcm { sample_rate: self.name.len() as u32, samples: vec![0.1] });
            match self.trouble {
                None => Ok(futures::stream::iter([sound]).boxed()),
                Some("at once") => Err(ModelError::Unreachable("down".into())),
                Some("silent") => Ok(futures::stream::pending().boxed()),
                Some(_) => Ok(futures::stream::iter([sound, Err(ModelError::Protocol("broke".into()))]).boxed()),
            }
        }
    }

    /// A server like OpenAI's: it wants a key, tells only the names of its
    /// models, and does not know the voices of Stoop. Gives what it was asked.
    async fn like_openai() -> (String, tokio::sync::mpsc::UnboundedReceiver<String>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let (tell, asked) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Ok((mut c, _)) = listener.accept().await {
                let (mut got, mut buf) = (Vec::new(), [0; 65536]);
                // The whole request: what it says of its length, or a pause.
                while let Ok(Ok(n)) = tokio::time::timeout(Duration::from_millis(200), c.read(&mut buf)).await {
                    if n == 0 {
                        break;
                    }
                    got.extend(&buf[..n]);
                }
                let got = String::from_utf8_lossy(&got).into_owned();
                let line = got.lines().next().unwrap_or_default().to_owned();
                let mut wav = stoop_models::stt::wav(&[0.25; 480]);
                let body = if !got.to_lowercase().contains("authorization: bearer sesame") {
                    Vec::new()
                } else if line.contains("/models") {
                    br#"{"data": [{"id": "gpt-6"}, {"id": "gpt-4o-mini-tts"}, {"id": "whisper-1"}]}"#.to_vec()
                } else if line.contains("/transcriptions") {
                    br#"{"text": " Hello. "}"#.to_vec()
                } else {
                    std::mem::take(&mut wav)
                };
                let status = if body.is_empty() { "401 Unauthorized" } else { "200 OK" };
                let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = c.write_all(&[head.as_bytes(), &body].concat()).await;
                let _ = tell.send(got);
            }
        });
        (url, asked)
    }

    #[tokio::test]
    async fn any_server_with_the_api_of_openai_will_do() {
        let (url, mut asked) = like_openai().await;
        let server = VoiceServer { url, voice: Some("marin".into()), ..VoiceServer::default() };
        assert!(server.connect(None).await.is_err(), "it wants a key");
        let (ears, mouth) = server.connect(Some("sesame".into())).await.unwrap();
        assert_eq!(ears.transcribe(&[0.0; 1600], "").await.unwrap(), "Hello.");
        let voice = Voice { voice: Some("vivian".into()), style: "calm".into(), ..voice() };
        let sound: Vec<_> = mouth.speak("Hi.", &voice, CancellationToken::new()).await.unwrap().collect().await;
        assert_eq!(sound.iter().map(|p| p.as_ref().unwrap().samples.len()).sum::<usize>(), 480);
        let mut all = String::new();
        while let Ok(a) = asked.try_recv() {
            all.push_str(&a);
        }
        for w in ["whisper-1", "gpt-4o-mini-tts", "\"marin\"", "\"calm\""] {
            assert!(all.contains(w), "{w} was not sent");
        }
        assert!(!all.contains("vivian"));
    }

    #[test]
    fn speech_leaves_the_house_only_encrypted() {
        for url in ["http://127.0.0.1:8000/v1", "http://localhost/v1", "http://192.168.1.7:8000/v1", "http://studio.local:80/v1", "http://[::1]:8000/v1"] {
            assert!(near(url), "{url}");
        }
        for url in ["http://api.example.com/v1", "http://8.8.8.8:8000/v1", "http://localhost.example.com/v1", "http://127.0.0.1@example.com/v1"] {
            assert!(!near(url), "{url}");
        }
    }

    fn fake(name: &'static str, trouble: Option<&'static str>) -> Arc<Fake> {
        Arc::new(Fake { name, trouble, asked: AtomicUsize::new(0) })
    }

    fn slot<T: ?Sized>(engine: Arc<T>) -> Arc<Slot<T>> {
        let s = Slot::new("fake", false);
        let _ = s.engine.set(engine);
        Arc::new(s)
    }

    fn voice() -> Voice {
        Voice { model: String::new(), voice: None, language: String::new(), expressive_tags: false, style: String::new(), tone: String::new() }
    }

    async fn sound(s: &Speaking) -> Vec<Option<u32>> {
        let all: Vec<_> = s.speak("Hello.", &voice(), CancellationToken::new()).await.unwrap().collect().await;
        all.into_iter().map(|p| p.ok().map(|p| p.sample_rate)).collect()
    }

    #[tokio::test]
    async fn the_next_engine_takes_over_and_the_broken_one_rests() {
        let (bad, good) = (fake("a", Some("at once")), fake("bb", None));
        let hearing = Hearing::new(vec![slot::<dyn Transcribe>(bad.clone()), slot::<dyn Transcribe>(good.clone())]);
        for _ in 0..3 {
            assert_eq!(hearing.transcribe(&[], "").await.unwrap(), "bb");
        }
        assert_eq!((bad.asked.load(Ordering::Relaxed), good.asked.load(Ordering::Relaxed)), (1, 3));
    }

    #[tokio::test]
    async fn an_engine_that_is_ready_later_takes_its_place() {
        let first = Arc::new(Slot::<dyn Transcribe>::new("fake", false));
        let hearing = Hearing::new(vec![first.clone(), slot::<dyn Transcribe>(fake("last", None))]);
        assert_eq!(hearing.transcribe(&[], "").await.unwrap(), "last");
        let _ = first.engine.set(fake("best", None));
        assert_eq!(hearing.transcribe(&[], "").await.unwrap(), "best");
    }

    #[tokio::test(start_paused = true)]
    async fn a_sentence_is_spoken_by_another_only_if_none_of_it_was_heard() {
        for trouble in ["at once", "silent"] {
            let s = Speaking::new(vec![slot::<dyn TextToSpeech>(fake("a", Some(trouble))), slot::<dyn TextToSpeech>(fake("bb", None))]);
            assert_eq!(sound(&s).await, [Some(2)], "{trouble}");
        }
        let s = Speaking::new(vec![slot::<dyn TextToSpeech>(fake("a", Some("midway"))), slot::<dyn TextToSpeech>(fake("bb", None))]);
        assert_eq!(sound(&s).await, [Some(1), None]);
        assert_eq!(sound(&s).await, [Some(2)], "the one that broke should rest");
    }

    #[test]
    fn only_names_and_numbers_are_doubtful() {
        let words = [("Tell", 0.3), ("Dena", 0.5), ("that", 0.2), ("Qwen", 0.9), ("costs", 0.9), ("40", 0.4), ("dollars.", 0.1), ("Yes,", 0.1), ("I", 0.1), ("do.", 0.9)];
        assert_eq!(doubtful(words.into_iter()), ["Dena", "40"]);
    }

    #[test]
    fn a_tone_is_added_to_how_it_always_speaks() {
        let s = Speaking::new(Vec::new());
        let plain = Voice { style: "Calm.".into(), ..voice() };
        let gentle = Voice { tone: "gently".into(), ..plain.clone() };
        assert_eq!([s.style(&plain), s.style(&gentle)], ["Calm.", "Calm. This time gently."]);
        s.sound("Slow and low.".into());
        assert_eq!([s.style(&plain), s.style(&gentle)], ["Slow and low.", "Slow and low. This time gently."]);
    }

    /// Says what it was given to go by.
    struct Echo;

    #[async_trait]
    impl Transcribe for Echo {
        async fn transcribe(&self, _: &[f32], before: &str) -> ModelResult<String> {
            Ok(before.into())
        }
    }

    #[tokio::test]
    async fn a_server_is_not_told_the_names_on_the_screen() {
        for elsewhere in [false, true] {
            let s = Slot::<dyn Transcribe>::new("fake", elsewhere);
            let _ = s.engine.set(Arc::new(Echo));
            let hearing = Hearing::new(vec![Arc::new(s)]);
            hearing.expect("Siobhan".into());
            assert_eq!(hearing.transcribe(&[], "Hi.").await.unwrap().contains("Siobhan"), !elsewhere);
        }
    }

    #[tokio::test]
    async fn if_all_fail_it_says_so_and_tries_them_again() {
        let bad = fake("a", Some("at once"));
        let hearing = Hearing::new(vec![slot::<dyn Transcribe>(bad.clone())]);
        assert!(hearing.transcribe(&[], "").await.is_err());
        assert!(hearing.transcribe(&[], "").await.is_err());
        assert_eq!(bad.asked.load(Ordering::Relaxed), 2);
        assert!(Hearing::new(Vec::new()).transcribe(&[], "").await.is_err());
    }
}
